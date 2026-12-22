"""Offline parser and routing integration checks for the six project PDFs."""
from __future__ import annotations

import unittest
from collections import Counter
import sqlite3
import tempfile
from unittest.mock import patch
from pathlib import Path

from common import RAWDATA_DIR, get_document_profile
import ingest
from ingest import discover_pdfs, extract_document
from ingest import _build_relations, init_docstore
from rag import HybridRetriever, format_reply, route_query


EXPECTED = {
    "實驗室生物安全規範": ("tw_core", "legal_matrix"),
    "實驗室生物安全指引": ("tw_core", "narrative"),
    "canadian-biosafety-standard": ("en_standard", "legal_matrix"),
    "cbh-gcb-eng": ("en_handbook", "narrative"),
    "DRM2.108022024": ("en_standard", "design_manual"),
    "DRMDeskGuide1.0": ("en_handbook", "design_guide"),
}


class SixDocumentParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths = discover_pdfs(RAWDATA_DIR)
        cls.by_profile = {}
        for path in paths:
            profile_key = next((key for key in EXPECTED if key.lower() in path.name.lower()), None)
            if not profile_key:
                continue
            profile = get_document_profile(path.name)
            sections, units, page_texts = extract_document(path, profile, vision_llm=None)
            cls.by_profile[profile_key] = {
                "path": path,
                "profile": profile,
                "sections": sections,
                "units": units,
                "page_texts": page_texts,
                "types": Counter(unit.get("unit_type") for unit in units),
            }

    def test_all_six_profiles_are_present_and_routed(self):
        self.assertEqual(set(self.by_profile), set(EXPECTED))
        for key, (partition, content_type) in EXPECTED.items():
            with self.subTest(document=key):
                profile = self.by_profile[key]["profile"]
                self.assertEqual(profile["partition"], partition)
                self.assertEqual(profile["content_type"], content_type)

    def test_taiwan_standard_keeps_matrix_and_glossary_units(self):
        item = self.by_profile["實驗室生物安全規範"]
        self.assertGreater(item["types"]["matrix_row"], 0)
        self.assertGreater(item["types"]["glossary"], 0)
        self.assertGreater(len(item["sections"]), 10)

    def test_taiwan_handbook_uses_sectioned_narrative_pages(self):
        item = self.by_profile["實驗室生物安全指引"]
        self.assertGreater(len(item["sections"]), 50)
        self.assertGreater(len(item["page_texts"]), 100)

    def test_canadian_standard_preserves_long_matrix_clause(self):
        item = self.by_profile["canadian-biosafety-standard"]
        self.assertGreater(item["types"]["matrix_row"], 100)
        row = next((unit for unit in item["units"] if unit.get("clause_id") == "5.1.7"), None)
        self.assertIsNotNone(row)
        self.assertGreater(len(row["content"]), 1000)

    def test_canadian_handbook_uses_deep_section_map(self):
        item = self.by_profile["cbh-gcb-eng"]
        self.assertGreater(len(item["sections"]), 80)
        self.assertGreater(len(item["page_texts"]), 1000)

    def test_drm_manual_uses_bookmarked_sections_and_long_text(self):
        item = self.by_profile["DRM2.108022024"]
        self.assertGreater(len(item["sections"]), 300)
        self.assertGreater(len(item["page_texts"]), 5000)

    def test_desk_guide_does_not_invent_matrix_rows(self):
        item = self.by_profile["DRMDeskGuide1.0"]
        self.assertGreater(len(item["sections"]), 20)
        self.assertGreater(len(item["page_texts"]), 500)
        self.assertEqual(item["types"]["matrix_row"], 0)


class RoutingAndCitationTests(unittest.TestCase):
    def test_query_routes_cover_local_comparison_and_design(self):
        self.assertEqual(route_query("台灣規範 BSL-3 的 3.2.1 適用條件")["intent"], "local")
        self.assertEqual(route_query("比較台灣規範與 CBS 3.2.1")["intent"], "comparison")
        self.assertEqual(route_query("HVAC 壓差設計建議")["intent"], "technical")

    def test_reference_list_is_sorted_by_relevance(self):
        reply = format_reply("依據 [S1] 及 [S2]。", [
            {"source": "lower.pdf", "page": 2, "page_end": 2, "score": 0.2},
            {"source": "higher.pdf", "page": 8, "page_end": 9, "score": 0.9},
        ])
        self.assertLess(reply.index("higher.pdf"), reply.index("lower.pdf"))


class ConfidenceGateTests(unittest.TestCase):
    def report(self, **overrides):
        value = {"score": 0.9, "rerank_score": 0.9, "missing_clause_ids": [], "level_match": True, "has_rerank_score": True}
        value.update(overrides)
        return value

    def test_low_score_abstains(self):
        self.assertTrue(HybridRetriever.should_abstain(self.report(score=0.2, rerank_score=0.1)))

    def test_missing_rerank_abstains(self):
        self.assertTrue(HybridRetriever.should_abstain(self.report(rerank_score=None, has_rerank_score=False)))

    def test_missing_requested_clause_abstains(self):
        self.assertTrue(HybridRetriever.should_abstain(self.report(missing_clause_ids=["6.6.6"])))

    def test_level_mismatch_abstains(self):
        self.assertTrue(HybridRetriever.should_abstain(self.report(level_match=False)))

    def test_sufficient_evidence_passes_gate(self):
        self.assertFalse(HybridRetriever.should_abstain(self.report()))


class CostGuardTests(unittest.TestCase):
    def test_zero_metadata_budget_uses_local_fallback_without_model_call(self):
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE metadata_cache(cache_key TEXT PRIMARY KEY, content_hash TEXT, metadata_json TEXT)")
        chunk = {
            "child_id": "offline-test", "content_hash": "hash", "source": "test.pdf",
            "section": "3.2.1", "unit_type": "matrix_row", "content": "完整條文及例外。",
            "metadata": {"doc_role": "tw_primary_standard", "unit_type": "matrix_row", "lang": "zh-TW", "ref_targets": [], "applicable_levels": ["BSL-2"]},
        }
        old_budget = ingest.METADATA_BUDGET_REMAINING_USD
        try:
            ingest.METADATA_BUDGET_REMAINING_USD = 0
            with patch.dict(ingest.CFG, {"enable_chunk_metadata": True, "metadata_batch_size": 12}):
                with patch("ingest.init_chat_model") as model_factory:
                    ingest.contextualize_chunks(conn, [chunk])
                    model_factory.assert_not_called()
            self.assertTrue(chunk["search_text"])
            cached = conn.execute("SELECT metadata_json FROM metadata_cache WHERE cache_key='offline-test'").fetchone()[0]
            self.assertFalse(__import__("json").loads(cached)["_llm_enriched"])
        finally:
            ingest.METADATA_BUDGET_REMAINING_USD = old_budget
            conn.close()


class RelationGraphTests(unittest.TestCase):
    def test_same_section_narrative_siblings_do_not_create_relation_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn = init_docstore(Path(tmp) / "test.db")
            try:
                rows = [
                    ("narrative-a", "doc.pdf", "sec-1", "narrative", "1.1", 1, 1, "Section 1.1", "See Section 1.1 and Section 1.2.", "{}"),
                    ("narrative-b", "doc.pdf", "sec-1", "narrative", "1.1", 1, 1, "Section 1.1", "Additional sibling chunk.", "{}"),
                    ("matrix-1-2", "doc.pdf", "sec-2", "matrix_row", "1.2", 2, 2, "1.2", "Target requirement.", "{}"),
                ]
                conn.executemany("INSERT INTO units VALUES(?,?,?,?,?,?,?,?,?,?)", rows)
                _build_relations(conn, {"doc.pdf": {"related_documents": []}})
                edges = conn.execute("SELECT src_unit_id,dst_unit_id,rel_type FROM unit_relations").fetchall()
                self.assertIn(("narrative-a", "matrix-1-2", "explicit_reference"), edges)
                self.assertNotIn(("narrative-a", "narrative-b", "explicit_reference"), edges)
                self.assertNotIn(("narrative-b", "narrative-a", "explicit_reference"), edges)
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()

"""Priority-routed, bilingual, partitioned hybrid RAG with one-hop relations and abstention."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import sqlite3
import time
from collections import defaultdict

import numpy as np
import voyageai
from langchain.chat_models import init_chat_model
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common import CFG, INDEX_DIR, PARTITIONS, get_embeddings, tokenize_bilingual

NO_ANSWER_HINT = "找不到相關內容"
NO_CONFIDENCE_ANSWER = "檢索到的資料不足以可靠回答這個問題，為避免誤述規範，請改用更具體的條號、主題或適用等級提問。"
_STOPWORDS = {"what", "which", "when", "where", "does", "have", "with", "from", "this", "that", "about", "please", "explain", "tell", "如何", "什麼", "哪些", "為何", "為什麼", "是否", "可以", "需要", "規定", "請問", "請說明", "有關", "相關", "以及", "或者"}
_LEVEL_RE = re.compile(r"\b(?:A?BSL|CL)[- ]?[234](?:-?AG)?\b|\bBSL[- ]?[234]\b", re.I)
_CLAUSE_RE = re.compile(r"(?<!\d)(?:[1-9]|[12]\d)(?:\.\d+){1,3}(?!\d)")


def route_query(question: str) -> dict:
    """Rule-based intent, level and structure routing; no additional model call."""
    q = question.lower()
    comparison = any(x in q for x in ("比較", "差異", "對照", "compare", "comparison", "versus", "vs."))
    technical = any(x in q for x in ("設計", "施工", "通風", "壓差", "壓力", "前室", "排氣", "hvac", "airflow", "pressure", "exhaust", "anteroom", "engineering", "design", "construction", "facility"))
    local = any(x in q for x in ("台灣", "我國", "本地", "疾管署", "衛福部", "台灣規範", "taiwan"))
    document_hints = []
    if "cbs" in q or "canadian biosafety standard" in q:
        document_hints.append("canadian-biosafety-standard-third-edition.pdf")
    if "cbh" in q or "canadian biosafety handbook" in q or "加拿大生物安全手冊" in question:
        document_hints.append("cbh-gcb-eng.pdf")
    if "desk guide" in q or "drmdeskguide" in q:
        document_hints.append("DRMDeskGuide1.0.pdf")
    elif "drm2" in q or "design requirements manual" in q:
        document_hints.append("DRM2.108022024.pdf")
    if "台灣" in question or "taiwan" in q:
        if "指引" in question or "handbook" in q:
            document_hints.append("實驗室生物安全指引_110.12.21")
        elif "規範" in question or "standard" in q:
            document_hints.append("實驗室生物安全規範_110.06.04")
    intent = "comparison" if comparison else "technical" if technical or document_hints and not local else "local" if local or any("\u4e00" <= ch <= "\u9fff" for ch in question) else "general"
    levels = []
    for hit in _LEVEL_RE.findall(question):
        value = re.sub(r"\s+", "", hit).upper().replace("-", "")
        aliases = {"BSL2": ["BSL-2", "CL2"], "BSL3": ["BSL-3", "CL3"], "BSL4": ["BSL-4", "CL4"], "CL2": ["CL2", "BSL-2"], "CL3": ["CL3", "BSL-3"], "CL4": ["CL4", "BSL-4"], "ABSL2": ["ABSL-2", "CL2-Ag"], "ABSL3": ["ABSL-3", "CL3-Ag"], "CL2AG": ["CL2-Ag", "ABSL-2"], "CL3AG": ["CL3-Ag", "ABSL-3"]}
        levels.extend(aliases.get(value, [value]))
    explicit_matrix = any(x in q for x in ("表格", "矩陣", "適用等級", "勾選", "requirement", "測試", "tests", "test", "驗證", "規格"))
    explicit_narrative = any(x in q for x in ("原因", "背景", "說明", "如何", "何時", "用途", "why", "explain", "rationale", "when", "how"))
    clause_ids = _CLAUSE_RE.findall(question)
    if explicit_matrix or (clause_ids and any("canadian-biosafety-standard" in hint or "生物安全規範" in hint for hint in document_hints)):
        structure = "matrix_row"
    elif explicit_narrative or clause_ids:
        structure = "narrative"
    else:
        structure = "any"
    return {"intent": intent, "levels": sorted(set(levels)), "clause_ids": clause_ids, "structure": structure, "document_hints": sorted(set(document_hints))}


class HybridRetriever:
    def __init__(self):
        self.emb = None
        self.vector_dbs = {}
        self.bm25_indexes = {}
        for partition in PARTITIONS:
            part_dir = INDEX_DIR / "partitions" / partition
            faiss_path, bm25_path = part_dir / "index.faiss", part_dir / "bm25.pkl"
            if faiss_path.exists():
                if self.emb is None:
                    self.emb = get_embeddings()
                self.vector_dbs[partition] = FAISS.load_local(str(part_dir), self.emb, allow_dangerous_deserialization=True)
            if bm25_path.exists():
                with bm25_path.open("rb") as stream:
                    self.bm25_indexes[partition] = pickle.load(stream)
        required_legacy = all((INDEX_DIR / name).exists() for name in ("index.faiss", "bm25.pkl", "docstore.db"))
        if not self.vector_dbs and not self.bm25_indexes and not required_legacy:
            raise FileNotFoundError("找不到新版分區索引；請執行 python ingest.py --rebuild")
        # One-time compatibility with the former single FAISS/BM25 index.
        self.legacy_db = None
        self.legacy_bm25 = None
        if not self.vector_dbs and required_legacy:
            if self.emb is None:
                self.emb = get_embeddings()
            self.legacy_db = FAISS.load_local(str(INDEX_DIR), self.emb, allow_dangerous_deserialization=True)
            with (INDEX_DIR / "bm25.pkl").open("rb") as stream:
                self.legacy_bm25 = pickle.load(stream)
        self.conn = sqlite3.connect(str(INDEX_DIR / "docstore.db"), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._ensure_db_schema()
        self.voyage_client = voyageai.Client() if CFG.get("enable_rerank", True) and os.getenv("VOYAGE_API_KEY") else None
        self.glossary = self._load_glossary()

    def _ensure_db_schema(self):
        self.conn.executescript("""
          CREATE TABLE IF NOT EXISTS units(unit_id TEXT PRIMARY KEY,doc_id TEXT,section_id TEXT,unit_type TEXT,clause_id TEXT,page_start INTEGER,page_end INTEGER,title TEXT,content TEXT,metadata_json TEXT);
          CREATE TABLE IF NOT EXISTS sections(section_id TEXT PRIMARY KEY,doc_id TEXT,title TEXT,context TEXT,page_start INTEGER,page_end INTEGER,metadata_json TEXT);
          CREATE TABLE IF NOT EXISTS unit_relations(src_unit_id TEXT,dst_unit_id TEXT,rel_type TEXT,confidence REAL,evidence TEXT,PRIMARY KEY(src_unit_id,dst_unit_id,rel_type));
          CREATE TABLE IF NOT EXISTS answer_cache(cache_key TEXT PRIMARY KEY,index_version TEXT,response TEXT,sources_json TEXT,created_at REAL,query_vector TEXT,route_key TEXT);
        """)
        for table, columns in {
            "parents": {"partition_name": "TEXT DEFAULT 'en_handbook'", "doc_id": "TEXT", "unit_id": "TEXT", "page_end": "INTEGER", "unit_type": "TEXT", "metadata_json": "TEXT"},
            "children": {"search_text": "TEXT", "partition_name": "TEXT DEFAULT 'en_handbook'", "doc_id": "TEXT", "unit_id": "TEXT", "metadata_json": "TEXT", "content_hash": "TEXT"},
        }.items():
            existing = {row[1] for row in self.conn.execute(f"PRAGMA table_info({table})")}
            for name, declaration in columns.items():
                if name not in existing:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")
        self.conn.commit()

    def _load_glossary(self) -> list[tuple[str, str]]:
        try:
            return [(str(r[0]), str(r[1])) for r in self.conn.execute("SELECT title,content FROM units WHERE unit_type='glossary'")]
        except sqlite3.Error:
            return []

    def _glossary_query(self, question: str) -> str:
        additions = []
        qlow = question.lower()
        for term, definition in self.glossary:
            if term and term.lower() in qlow:
                additions.append(f"{term} {definition[:180]}")
            if len(additions) >= 4:
                break
        return (question + " " + " ".join(additions)).strip()

    @staticmethod
    def _doc_dict(doc) -> dict:
        md = doc.metadata
        return {"child_id": md["child_id"], "parent_id": md["parent_id"], "unit_id": md.get("unit_id", ""), "source": md["source"], "page": md["page"], "section": md.get("section", ""), "content": doc.page_content, "metadata": md, "retrieval_methods": set()}

    def _partition_search(self, partition: str, query: str, route: dict) -> list[dict]:
        db = self.vector_dbs.get(partition)
        payload = self.bm25_indexes.get(partition)
        if payload is None:
            return []
        vector_n, bm25_n = CFG.get("vector_top_n", 24), CFG.get("bm25_top_n", 24)
        fused, scores = {}, defaultdict(float)
        searches = []
        if db is not None:
            searches.append(("vector", db.similarity_search(query, k=vector_n)))
        searches.append(("bm25", self._bm25_search_payload(payload, query, bm25_n)))
        for method, results in searches:
            for rank, result in enumerate(results, 1):
                if method == "vector":
                    item = self._doc_dict(result)
                else:
                    md = result["metadata"]
                    row = self.conn.execute("SELECT parent_id,source,page,section,unit_id,content FROM children WHERE child_id=?", (result["child_id"],)).fetchone()
                    if not row:
                        continue
                    item = {"child_id": result["child_id"], "parent_id": row[0], "source": row[1], "page": row[2], "section": row[3], "unit_id": row[4], "content": result["search_text"], "metadata": md, "retrieval_methods": set()}
                cid = item["child_id"]
                fused.setdefault(cid, item)["retrieval_methods"].add(method)
                priority = float(item["metadata"].get("priority", 0.65))
                level_match = not route["levels"] or bool(set(route["levels"]) & set(item["metadata"].get("applicable_levels", [])))
                type_match = route["structure"] == "any" or route["structure"] == item["metadata"].get("unit_type")
                document_match = item["source"] in route.get("document_hints", [])
                boost = 1.0 + 0.15 * priority + (0.10 if level_match else 0.0) + (0.05 if type_match else 0.0) + (0.35 if document_match else 0.0)
                scores[cid] += boost / (CFG.get("rrf_k", 60) + rank)
        return [fused[cid] for cid in sorted(scores, key=scores.get, reverse=True)]

    @staticmethod
    def _bm25_search_payload(payload: dict, query: str, k: int) -> list[dict]:
        tokens = tokenize_bilingual(query)
        if not tokens:
            return []
        scores = payload["bm25"].get_scores(tokens)
        indexes = np.argsort(scores)[::-1][:k]
        return [payload["docs"][int(i)] for i in indexes if scores[i] > 0]

    def _legacy_search(self, queries: list[str]) -> list[dict]:
        fused, scores = {}, defaultdict(float)
        for query in queries:
            for rank, doc in enumerate(self.legacy_db.similarity_search(query, k=CFG.get("vector_top_n", 20)), 1):
                item = self._doc_dict(doc); cid = item["child_id"]; fused.setdefault(cid, item)["retrieval_methods"].add("vector"); scores[cid] += 1 / (60 + rank)
            for rank, item in enumerate(self._bm25_search_payload(self.legacy_bm25, query, CFG.get("bm25_top_n", 20)), 1):
                row = self.conn.execute("SELECT parent_id,source,page,section,unit_id,content FROM children WHERE child_id=?", (item["child_id"],)).fetchone()
                if not row: continue
                doc = {"child_id": item["child_id"], "parent_id": row[0], "source": row[1], "page": row[2], "section": row[3], "unit_id": row[4], "content": row[5], "metadata": item.get("metadata", {}), "retrieval_methods": set()}
                fused.setdefault(doc["child_id"], doc)["retrieval_methods"].add("bm25"); scores[doc["child_id"]] += 1 / (60 + rank)
        return [fused[cid] for cid in sorted(scores, key=scores.get, reverse=True)[:CFG.get("rerank_candidates", 24)]]

    def _fuse(self, queries: list[str], route: dict) -> list[dict]:
        if self.legacy_db:
            return self._legacy_search(queries)
        quotas = CFG.get("partition_candidate_quotas", {}).get(route["intent"], CFG.get("partition_candidate_quotas", {}).get("general", {}))
        by_id, fused_scores = {}, defaultdict(float)
        for partition in PARTITIONS:
            merged, local_scores = {}, defaultdict(float)
            for query in queries:
                for rank, item in enumerate(self._partition_search(partition, query, route), 1):
                    cid = item["child_id"]
                    merged.setdefault(cid, item)
                    local_scores[cid] += 1 / (CFG.get("rrf_k", 60) + rank)
            limit = quotas.get(partition, CFG.get("rerank_candidates", 24))
            for cid in sorted(local_scores, key=local_scores.get, reverse=True)[:limit]:
                item = merged[cid]
                item["rrf_score"] = local_scores[cid]
                by_id[cid] = item
                fused_scores[cid] = local_scores[cid] * (0.8 + 0.2 * float(item["metadata"].get("priority", 0.65)))
        ranked = [by_id[cid] for cid in sorted(fused_scores, key=fused_scores.get, reverse=True)]
        # Source caps are applied before the external reranker to protect source diversity.
        source_counts = defaultdict(int)
        hinted_sources = set(route.get("document_hints", []))
        result = []
        for item in ranked:
            source_limit = CFG.get("max_per_source", 3)
            if item["source"] in hinted_sources:
                source_limit = max(source_limit, 8)
            if source_counts[item["source"]] >= source_limit:
                continue
            source_counts[item["source"]] += 1
            result.append(item)
            if len(result) >= CFG.get("rerank_candidates", 24):
                break
        return result

    def _rerank(self, question: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        if self.voyage_client:
            try:
                response = self.voyage_client.rerank(query=question, documents=[x["content"] for x in candidates], model=CFG.get("rerank_model", "rerank-2-lite"), top_k=min(top_k, len(candidates)))
                result = []
                for rank, hit in enumerate(response.results, 1):
                    item = dict(candidates[hit.index]); item["rerank_score"] = float(hit.relevance_score); item["rerank_rank"] = rank
                    result.append(item)
                return result
            except Exception as exc:
                print(f"[警告] Voyage rerank 失敗：{type(exc).__name__}", flush=True)
        return candidates[:top_k]

    def _parents(self, children: list[dict], route: dict) -> list[dict]:
        result, seen = [], set()
        for child in children:
            pid = child["parent_id"]
            if pid in seen: continue
            seen.add(pid)
            row = self.conn.execute("""SELECT p.parent_id,p.source,p.page,p.page_end,p.section,p.content,p.unit_id,p.partition_name,p.unit_type,p.metadata_json,
                 u.section_id,s.context,u.clause_id FROM parents p LEFT JOIN units u ON u.unit_id=p.unit_id LEFT JOIN sections s ON s.section_id=u.section_id WHERE p.parent_id=?""", (pid,)).fetchone()
            if not row: continue
            md = dict(child.get("metadata", {}))
            md.update(json.loads(row[9] or "{}"))
            md.setdefault("clause_id", row[12] or "")
            md.setdefault("unit_type", row[8] or "narrative")
            result.append({"parent_id": row[0], "source": row[1], "page": row[2], "page_end": row[3] or row[2], "section": row[4] or "", "content": row[5], "unit_id": row[6] or "", "partition": row[7] or "en_handbook", "unit_type": row[8] or "narrative", "metadata": md, "section_context": row[11] or "", "rerank_score": child.get("rerank_score"), "rerank_rank": child.get("rerank_rank"), "rrf_score": child.get("rrf_score", 0), "retrieval_methods": child.get("retrieval_methods", set()), "relation": ""})
        return result

    def _expand_relations(self, parents: list[dict]) -> list[dict]:
        if not parents or not CFG.get("relation_hops", 1): return parents
        seen = {p["unit_id"] for p in parents}
        extras = []
        source_counts = defaultdict(int)
        for parent in parents:
            source_counts[parent["source"]] += 1
        for parent in parents:
            links = self.conn.execute("SELECT r.dst_unit_id,r.rel_type,r.confidence,r.evidence FROM unit_relations r WHERE r.src_unit_id=? ORDER BY r.confidence DESC LIMIT ?", (parent["unit_id"], CFG.get("relation_max_per_hit", 2))).fetchall()
            for link in links:
                if link[0] in seen: continue
                if len(extras) >= CFG.get("relation_max_total", 4):
                    return parents + extras
                seen.add(link[0])
                row = self.conn.execute("SELECT p.parent_id,p.source,p.page,p.page_end,p.section,p.content,p.unit_id,p.partition_name,p.unit_type,p.metadata_json,u.section_id,s.context FROM parents p LEFT JOIN units u ON u.unit_id=p.unit_id LEFT JOIN sections s ON s.section_id=u.section_id WHERE p.unit_id=? ORDER BY p.page LIMIT 1", (link[0],)).fetchone()
                if row:
                    if source_counts[row[1]] >= CFG.get("max_per_source", 3):
                        continue
                    relation_names = {
                        "annotated_by": "對應附錄註釋",
                        "same_identifier_crosswalk_candidate": "同號對照候選，需人工核對",
                        "explicit_reference": "原文引用",
                        "explicit_cross_document_reference": "原文明示的跨文件引用",
                        "referenced_by": "被相關條文引用",
                    }
                    base_score = parent.get("rerank_score") or parent.get("rrf_score") or 0.0
                    extras.append({"parent_id": row[0], "source": row[1], "page": row[2], "page_end": row[3] or row[2], "section": row[4] or "", "content": row[5], "unit_id": row[6], "partition": row[7] or "en_handbook", "unit_type": row[8], "metadata": json.loads(row[9] or "{}"), "section_context": row[11] or "", "rerank_score": float(base_score) * float(link[2]), "rerank_rank": None, "rrf_score": 0, "retrieval_methods": {"relation"}, "relation": f"{relation_names.get(link[1], '相關單元')}：{link[3]}"})
                    source_counts[row[1]] += 1
        return parents + extras

    def retrieve(self, question: str, queries: list[str]) -> tuple[list[dict], dict]:
        route = route_query(question)
        normalized = self._glossary_query(question)
        routed_queries = list(dict.fromkeys([normalized, *queries]))
        candidates = self._fuse(routed_queries, route)
        selected = self._rerank(question, candidates, CFG.get("top_k", 6) * 2)
        parents = self._parents(selected, route)
        # Enforce unique-source diversity after parent expansion as well.
        source_counts, diversified = defaultdict(int), []
        for parent in parents:
            if source_counts[parent["source"]] >= CFG.get("max_per_source", 3): continue
            source_counts[parent["source"]] += 1; diversified.append(parent)
            if len(diversified) >= CFG.get("top_k", 6): break
        return self._expand_relations(diversified), route

    @staticmethod
    def _query_terms(question: str) -> list[str]:
        return [x for x in dict.fromkeys(tokenize_bilingual(question)) if len(x) > 1 and x.lower() not in _STOPWORDS]

    def confidence_report(self, question: str, parents: list[dict], route: dict) -> dict:
        primary = [p for p in parents if p.get("relation") == ""]
        best = max((p["rerank_score"] for p in primary if p.get("rerank_score") is not None), default=None)
        terms = self._query_terms(question)
        evidence = "\n".join(p["content"].lower() for p in primary)
        coverage = sum(t.lower() in evidence for t in terms) / len(terms) if terms else 0.0
        agreement = sum({"vector", "bm25"}.issubset(p.get("retrieval_methods", set())) for p in primary) / len(primary) if primary else 0.0
        sources = {p["source"] for p in primary}
        diversity = min(len(sources) / 2, 1.0)
        weights = {"rerank": CFG.get("confidence_rerank_weight", .55), "coverage": CFG.get("confidence_coverage_weight", .20), "agreement": CFG.get("confidence_agreement_weight", .15), "source_diversity": CFG.get("confidence_source_weight", .10)}
        total = sum(weights.values()) or 1.0
        score = ((max(0.0, min(1.0, best)) * weights["rerank"] if best is not None else 0) + coverage * weights["coverage"] + agreement * weights["agreement"] + diversity * weights["source_diversity"]) / total
        alltext = "\n".join(p["content"] for p in primary)
        missing_clauses = [cid for cid in route["clause_ids"] if cid not in alltext]
        requested_levels = set(route["levels"])
        evidence_levels = set(level for p in primary for level in p.get("metadata", {}).get("applicable_levels", []))
        level_match = not requested_levels or bool(requested_levels & evidence_levels) or any(level in alltext for level in requested_levels)
        # A simple conflict flag: same exact clause in multiple sources with differing applicable-level sets.
        clause_levels = defaultdict(set)
        for p in primary:
            clause_id = p.get("metadata", {}).get("clause_id")
            if clause_id and p.get("metadata", {}).get("applicable_levels"):
                clause_levels[clause_id].add(tuple(sorted(p["metadata"]["applicable_levels"])))
        conflicts = [cid for cid, values in clause_levels.items() if len(values) > 1]
        return {"score": score, "rerank_score": best, "coverage": coverage, "agreement": agreement, "source_diversity": diversity, "missing_clause_ids": missing_clauses, "level_match": level_match, "conflicting_matrix_applicability": conflicts, "has_rerank_score": best is not None}

    @staticmethod
    def should_abstain(report: dict) -> bool:
        if not CFG.get("enable_confidence_gate", True): return False
        if not report["has_rerank_score"]: return True
        if report["rerank_score"] < CFG.get("rerank_score_threshold", .15): return True
        if report["missing_clause_ids"] or not report["level_match"]: return True
        return report["score"] < CFG.get("confidence_threshold", .48)


def _build_query_expander(llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "依據問題產生最多兩條高精確度檢索式：一條跨語翻譯、一條領域同義詞擴展。保留條號、數值、限定條件；只輸出一行一條，不解釋。"),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    def expand(question: str) -> list[str]:
        if not CFG.get("enable_query_expansion", True): return [question]
        try:
            raw = chain.invoke({"question": question})
            return list(dict.fromkeys([question] + [line.strip(" -•1234567890.\t") for line in raw.splitlines() if len(line.strip()) > 2]))[:3]
        except Exception as exc:
            print(f"[警告] 查詢擴展略過：{type(exc).__name__}", flush=True)
            return [question]
    return expand


def _index_version() -> str:
    path = INDEX_DIR / "manifest.json"
    manifest = path.read_bytes() if path.exists() else b"legacy"
    policy_keys = (
        "llm_model", "query_llm_model", "enable_query_expansion", "system_prompt", "embedding_model",
        "top_k", "vector_top_n", "bm25_top_n", "rrf_k", "rerank_candidates", "rerank_model",
        "max_per_source", "relation_hops", "relation_max_per_hit", "relation_max_total",
        "enable_confidence_gate", "confidence_threshold", "rerank_score_threshold",
        "confidence_rerank_weight", "confidence_coverage_weight", "confidence_agreement_weight",
        "confidence_source_weight", "partition_candidate_quotas",
    )
    policy = {key: CFG.get(key) for key in policy_keys}
    return hashlib.sha256(manifest + json.dumps(policy, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _cache_key(question: str) -> str:
    normalized = re.sub(r"\s+", " ", question.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _route_key(route: dict) -> str:
    return json.dumps({k: route.get(k) for k in ("intent", "levels", "clause_ids", "structure", "document_hints")}, ensure_ascii=False, sort_keys=True)


def _find_cached_answer(retriever: HybridRetriever, question: str, version: str, route: dict):
    key = _cache_key(question)
    cutoff = time.time() - float(CFG.get("answer_cache_days", 14)) * 86400
    exact = retriever.conn.execute("SELECT response,sources_json FROM answer_cache WHERE cache_key=? AND index_version=? AND created_at>=?", (key, version, cutoff)).fetchone()
    if exact:
        return exact[0], json.loads(exact[1]), None
    if not CFG.get("semantic_cache_enabled", True):
        return None
    route_signature = _route_key(route)
    previous = retriever.conn.execute("SELECT response,sources_json,query_vector FROM answer_cache WHERE index_version=? AND created_at>=? AND route_key=? AND query_vector IS NOT NULL", (version, cutoff, route_signature)).fetchall()
    if not previous:
        return None
    try:
        vector = np.asarray(retriever.emb.embed_query(question), dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return None
        best = None
        for response, sources_json, vector_json in previous:
            old = np.asarray(json.loads(vector_json), dtype=np.float32)
            denom = norm * np.linalg.norm(old)
            similarity = float(np.dot(vector, old) / denom) if denom else 0.0
            if best is None or similarity > best[0]:
                best = (similarity, response, sources_json)
        if best and best[0] >= float(CFG.get("semantic_cache_threshold", 0.985)):
            print(f"[語意快取] cosine={best[0]:.4f}", flush=True)
            return best[1], json.loads(best[2]), vector.tolist()
        return None, None, vector.tolist()
    except Exception as exc:
        print(f"[語意快取] 略過：{type(exc).__name__}", flush=True)
        return None


def load_chain():
    retriever = HybridRetriever()
    llm = init_chat_model(CFG["llm_model"], max_tokens=int(CFG.get("answer_max_tokens", 1200)))
    if CFG.get("enable_query_expansion", True):
        query_model = CFG.get("query_llm_model") or CFG["llm_model"]
        query_llm = llm if query_model == CFG["llm_model"] else init_chat_model(query_model, max_tokens=int(CFG.get("query_expansion_max_tokens", 300)))
        expand_queries = _build_query_expander(query_llm)
    else:
        expand_queries = lambda question: [question]
    prompt = ChatPromptTemplate.from_messages([
        ("system", CFG["system_prompt"] + "\n【檢索證據】\n{context}\n\n重要：每一個法規事實句末標記其直接依據 [S1]、[S2]。只引用實際支持該句的證據；不同文件要求不同時明確說明差異，不可融合成單一規定。"),
        ("human", "{question}"),
    ])
    answer_chain = prompt | llm | StrOutputParser()
    version = _index_version()

    def answer(question: str):
        key = _cache_key(question)
        route = route_query(question)
        cached = _find_cached_answer(retriever, question, version, route)
        query_vector = None
        if cached:
            if cached[0] is not None:
                return cached[0], cached[1]
            query_vector = cached[2]
        queries = expand_queries(question)
        parents, route = retriever.retrieve(question, queries)
        if not parents: return "在知識庫中找不到相關內容。", []
        confidence = retriever.confidence_report(question, parents, route)
        print("[檢索信心] " + json.dumps({**confidence, "route": route}, ensure_ascii=False), flush=True)
        if retriever.should_abstain(confidence): return NO_CONFIDENCE_ANSWER, []

        primary = [p for p in parents if not p.get("relation")]
        ordered = sorted(parents, key=lambda p: (p.get("rerank_score") is None, -(p.get("rerank_score") or p.get("rrf_score") or 0)))
        context_blocks, source_map = [], {}
        for i, parent in enumerate(ordered, 1):
            sid = f"S{i}"
            source_map[sid] = {"source": parent["source"], "page": parent["page"], "page_end": parent["page_end"], "score": parent.get("rerank_score") or 0.0, "relation": parent.get("relation", "")}
            section_context = f"章節導讀: {parent['section_context']}\n" if parent.get("section_context") else ""
            context_blocks.append(f"[{sid}] {parent['source']} | PDF頁 {parent['page']}-{parent['page_end']} | {parent['section']} | {parent.get('relation','')}\n{section_context}{parent['content']}")
        text = answer_chain.invoke({"context": "\n\n---\n\n".join(context_blocks), "question": question})
        citations = set(re.findall(r"\[(S\d+)\]", text))
        valid_citations = [sid for sid in citations if sid in source_map]
        if not valid_citations:
            return NO_CONFIDENCE_ANSWER, []
        referenced = [source_map[sid] for sid in valid_citations]
        referenced.sort(key=lambda x: x["score"], reverse=True)
        # A repeated question with the same index version reuses the answer and citation ranking.
        if query_vector is None and CFG.get("semantic_cache_enabled", True):
            try:
                query_vector = retriever.emb.embed_query(question)
            except Exception:
                query_vector = None
        retriever.conn.execute("INSERT OR REPLACE INTO answer_cache(cache_key,index_version,response,sources_json,created_at,query_vector,route_key) VALUES(?,?,?,?,?,?,?)", (key, version, text, json.dumps(referenced, ensure_ascii=False), time.time(), json.dumps(query_vector) if query_vector is not None else None, _route_key(route)))
        retriever.conn.commit()
        return text, referenced[:CFG.get("max_source_references", 5)]
    return answer


def format_reply(text: str, sources: list) -> str:
    """Render grounded citations in descending reranker score; cap output to best evidence."""
    if NO_ANSWER_HINT in text or not sources: return text
    normalized = []
    for source in sources:
        if isinstance(source, dict):
            normalized.append(source)
        else:
            name, page = source
            normalized.append({"source": name, "page": page, "page_end": page, "score": 0.0, "relation": ""})
    normalized.sort(key=lambda x: float(x.get("score", 0)), reverse=True)
    seen, refs = set(), []
    for source in normalized:
        key = (source["source"], source["page"], source.get("page_end", source["page"]))
        if key in seen: continue
        seen.add(key)
        page_text = f"p.{key[1]}" if key[1] == key[2] else f"pp.{key[1]}–{key[2]}"
        rel = f"（{source['relation']}）" if source.get("relation") else ""
        refs.append(f"{len(refs)+1}. {key[0]} ({page_text}){rel}")
        if len(refs) >= CFG.get("max_source_references", 5): break
    return text + "\n\n參考來源（依相關度排序）：\n" + "\n".join(refs)

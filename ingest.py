"""Document-aware RAG ingestion: PDF structure -> L0-L3 -> partitioned FAISS/BM25."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import pymupdf
from langchain.chat_models import init_chat_model
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import RateLimitError as OpenAIRateLimitError
from rank_bm25 import BM25Okapi
from voyageai.error import RateLimitError as VoyageRateLimitError

from common import CFG, INDEX_DIR, RAWDATA_DIR, get_document_profile, get_embeddings, tokenize_bilingual
from table_image_parser import analyse_matrix_page_with_llm, extract_figure_units, parse_definition_tables, parse_page_tables, parse_symbol_legend, analyse_figure_with_llm

logging.basicConfig(level=logging.INFO, format="%(message)s")
LOG = logging.getLogger("rag-ingest")
PIPELINE_VERSION = "2026-12-19.2"
METADATA_BUDGET_REMAINING_USD = float(CFG.get("metadata_max_estimated_cost_usd", 3.0))
SEPARATORS = ["\n\n", "\n", "。", "！", "？", ". ", "；", "; ", " ", ""]
CLAUSE_RE = re.compile(r"(?<!\d)(\d{1,2}\.\d+(?:\.\d+){0,2})(?!\d)")
REF_RE = re.compile(r"(?:section|chapter|matrix|第|依據|符合|參照|見)\s*([0-9]{1,2}(?:\.[0-9]+){1,3})", re.I)


def discover_pdfs(rawdata_dir: Path) -> list[Path]:
    if not rawdata_dir.exists():
        raise FileNotFoundError(f"找不到資料夾：{rawdata_dir}")
    return [p for p in sorted(rawdata_dir.rglob("*")) if p.is_file() and not p.name.startswith(".") and _is_pdf(p)]


def _is_pdf(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\xad", "")
    text = re.sub(r"([A-Za-z])[-\u00ad]\n([A-Za-z])", r"\1\2", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_toc_page(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 8:
        return False
    head = " ".join(lines[:3]).lower()
    title = any(x in head for x in ("table of contents", "contents", "目錄", "目次"))
    dot_pages = sum(bool(re.search(r"(?:\.{3,}|…{2,})\s*\d+\s*$", x)) for x in lines)
    dot_ratio = dot_pages / len(lines)
    # Contents often spill onto following pages without repeating the TOC title.
    return (title and (dot_ratio >= 0.18 or len(lines) >= 15)) or (dot_ratio >= 0.32 and len(lines) >= 8)


def _outline_sections(doc: pymupdf.Document) -> dict[int, str]:
    try:
        toc = doc.get_toc(simple=True)
    except Exception:
        return {}
    events = []
    stack: dict[int, str] = {}
    for level, title, page_no in toc:
        if not title or not 1 <= int(page_no) <= len(doc):
            continue
        title = re.sub(r"\s+", " ", str(title)).strip()
        stack[int(level)] = title
        stack = {k: v for k, v in stack.items() if k <= int(level)}
        events.append((int(page_no), " > ".join(stack[k] for k in sorted(stack))))
    events.sort(key=lambda x: x[0])
    mapped, current, idx = {}, "", 0
    for page_no in range(1, len(doc) + 1):
        while idx < len(events) and events[idx][0] <= page_no:
            current = events[idx][1]
            idx += 1
        if current:
            mapped[page_no] = current
    return mapped


def _heading_candidates(text: str, regex: str) -> list[str]:
    compiled = re.compile(regex, re.I)
    result = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 3 or len(line) > 180:
            continue
        if re.search(r"第\s*\d+\s*章\s*至\s*第\s*\d+\s*章", line) or "符號說明" in line or "表格與符號說明" in line:
            continue
        if compiled.match(line):
            result.append(line)
    return result


def init_docstore(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
      CREATE TABLE IF NOT EXISTS documents(
        doc_id TEXT PRIMARY KEY, filename TEXT UNIQUE, partition_name TEXT, doc_role TEXT,
        lang TEXT, content_type TEXT, priority REAL, profile_json TEXT);
      CREATE TABLE IF NOT EXISTS sections(
        section_id TEXT PRIMARY KEY, doc_id TEXT, title TEXT, context TEXT,
        page_start INTEGER, page_end INTEGER, metadata_json TEXT);
      CREATE TABLE IF NOT EXISTS units(
        unit_id TEXT PRIMARY KEY, doc_id TEXT, section_id TEXT, unit_type TEXT, clause_id TEXT,
        page_start INTEGER, page_end INTEGER, title TEXT, content TEXT, metadata_json TEXT);
      CREATE TABLE IF NOT EXISTS parents(
        parent_id TEXT PRIMARY KEY, source TEXT, page INTEGER, section TEXT, content TEXT,
        partition_name TEXT DEFAULT 'en_handbook', doc_id TEXT, unit_id TEXT,
        page_end INTEGER, unit_type TEXT, metadata_json TEXT);
      CREATE TABLE IF NOT EXISTS children(
        child_id TEXT PRIMARY KEY, parent_id TEXT, source TEXT, page INTEGER, section TEXT,
        content TEXT, search_text TEXT, partition_name TEXT DEFAULT 'en_handbook', doc_id TEXT,
        unit_id TEXT, metadata_json TEXT, content_hash TEXT);
      CREATE TABLE IF NOT EXISTS unit_relations(
        src_unit_id TEXT, dst_unit_id TEXT, rel_type TEXT, confidence REAL, evidence TEXT,
        PRIMARY KEY(src_unit_id,dst_unit_id,rel_type));
      CREATE TABLE IF NOT EXISTS metadata_cache(
        cache_key TEXT PRIMARY KEY, content_hash TEXT, metadata_json TEXT);
      CREATE TABLE IF NOT EXISTS answer_cache(
        cache_key TEXT PRIMARY KEY, index_version TEXT, response TEXT, sources_json TEXT, created_at REAL,
        query_vector TEXT, route_key TEXT);
      CREATE INDEX IF NOT EXISTS idx_units_doc ON units(doc_id);
      CREATE INDEX IF NOT EXISTS idx_units_clause ON units(clause_id);
      CREATE INDEX IF NOT EXISTS idx_rel_src ON unit_relations(src_unit_id);
    """)
    # Upgrade older docstores without dropping original text or the LLM metadata cache.
    _ensure_columns(conn, "parents", {"partition_name": "TEXT DEFAULT 'en_handbook'", "doc_id": "TEXT", "unit_id": "TEXT", "page_end": "INTEGER", "unit_type": "TEXT", "metadata_json": "TEXT"})
    _ensure_columns(conn, "children", {"search_text": "TEXT", "partition_name": "TEXT DEFAULT 'en_handbook'", "doc_id": "TEXT", "unit_id": "TEXT", "metadata_json": "TEXT", "content_hash": "TEXT"})
    _ensure_columns(conn, "answer_cache", {"query_vector": "TEXT", "route_key": "TEXT"})
    conn.execute("CREATE INDEX IF NOT EXISTS idx_children_partition ON children(partition_name)")
    return conn


def _ensure_columns(conn, table: str, columns: dict[str, str]):
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, declaration in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")


def _block_text_without_boxes(page, boxes: list[tuple[float, float, float, float]]) -> list[tuple[float, float, str]]:
    result = []
    for block in page.get_text("blocks"):
        if len(block) < 5 or not isinstance(block[4], str):
            continue
        rect = pymupdf.Rect(block[:4])
        if any(rect.intersects(pymupdf.Rect(box)) and rect.get_area() > 0 for box in boxes):
            # Only discard mostly-overlapping blocks; retain explanatory prose outside a table region.
            overlap = max((rect & pymupdf.Rect(box)).get_area() for box in boxes if rect.intersects(pymupdf.Rect(box)))
            if overlap / max(rect.get_area(), 1) > 0.18:
                continue
        value = _clean_text(block[4])
        if value:
            result.append((float(block[1]), float(block[3]), value))
    result.sort(key=lambda x: x[0])
    return result


def extract_document(pdf_path: Path, profile: dict, vision_llm=None) -> tuple[list[dict], list[dict], list[dict]]:
    """Parse to sections, typed units and plain section text using per-document policy."""
    sections: dict[str, dict] = {}
    units: list[dict] = []
    page_texts: list[dict] = []
    source = pdf_path.name
    with pymupdf.open(str(pdf_path)) as doc:
        outline = _outline_sections(doc)
        xref_count: dict[int, int] = defaultdict(int)
        for page in doc:
            try:
                for image in page.get_images(full=True):
                    xref_count[int(image[0])] += 1
            except Exception:
                pass
        repeated = {xref for xref, count in xref_count.items() if count > 1}
        current_section = ""
        for page_no, page in enumerate(doc, 1):
            raw_text = _clean_text(page.get_text("text"))
            if len(re.sub(r"\s", "", raw_text)) < 20 or _is_toc_page(raw_text):
                continue
            candidates = _heading_candidates(raw_text, profile.get("section_regex", r"$^"))
            if candidates:
                current_section = candidates[0]
            section = outline.get(page_no) or current_section or "Unsectioned"
            sid = f"{source}::{hashlib.sha1(section.encode('utf-8')).hexdigest()[:12]}"
            sections.setdefault(sid, {"section_id": sid, "doc_id": source, "title": section, "context": "", "page_start": page_no, "page_end": page_no, "metadata": {"profile": profile.get("content_type")}})
            sections[sid]["page_end"] = page_no

            structured: list[dict] = []
            boxes: list[tuple[float, float, float, float]] = []
            ctype = profile.get("content_type")
            normalized_upper = re.sub(r"\s+", " ", raw_text.upper())
            has_matrix_header = (
                ("BSL-2" in normalized_upper and ("BSL-3" in normalized_upper or "ABSL-2" in normalized_upper))
                or ("CL2" in normalized_upper and "CL3" in normalized_upper)
            )
            parse_matrices = ctype == "legal_matrix" and has_matrix_header
            if "實驗室生物安全規範" in source and page_no < 29:
                # Page 24 shows a miniature example of the matrix layout, not the requirements matrix itself.
                parse_matrices = False
            if parse_matrices:
                table_units, table_boxes = parse_page_tables(page, page_no, section, source, enabled=True)
                structured.extend(table_units)
                boxes.extend(table_boxes)
                expected_ids = {re.sub(r"\s+", "", str(w[4])) for w in page.get_text("words") if w[0] < 85 and re.fullmatch(r"\d{1,2}\.\d+\.\d+(?:\.\d+)?", re.sub(r"\s+", "", str(w[4])))}
                missing_ids = expected_ids - {u.get("clause_id", "") for u in table_units}
                if missing_ids and vision_llm is not None:
                    fallback_units = analyse_matrix_page_with_llm(vision_llm, page, page_no, source, section)
                    for fallback in fallback_units:
                        if fallback["clause_id"] in missing_ids:
                            structured.append(fallback)
                            boxes.append(fallback["bbox"])
            # The Taiwanese standard's p.4-12 definition tables are a controlled glossary source.
            if "實驗室生物安全規範" in source and 4 <= page_no <= 12:
                definitions = parse_definition_tables(page, page_no, source)
                structured.extend(definitions)
                for item in definitions:
                    if item.get("bbox"):
                        boxes.append(item["bbox"])
            if "實驗室生物安全規範" in source and page_no == 23:
                structured.extend(parse_symbol_legend(raw_text, page_no, source))

            figures, image_boxes = extract_figure_units(page, page_no, source, section, repeated, include_image_data=vision_llm is not None)
            structured.extend(figures)
            boxes.extend(image_boxes)
            if vision_llm is not None:
                for figure in figures:
                    try:
                        result = analyse_figure_with_llm(vision_llm, figure.get("image_data", ""), figure.get("content", ""))
                    except Exception as exc:
                        LOG.warning("figure vision fallback p.%s (%s)", page_no, type(exc).__name__)
                        result = {}
                    if result:
                        figure["vision_metadata"] = result
                        figure["title"] = result.get("caption") or figure["title"]
                        figure["content"] = "\n".join(x for x in [result.get("summary", ""), result.get("ocr_text", ""), figure["content"]] if x)
                        decorative = result.get("is_decorative", False)
                        figure["is_decorative"] = decorative is True or str(decorative).strip().lower() == "true"
                    figure.pop("image_data", None)
            units.extend(u for u in structured if not u.get("is_decorative"))

            # Matrix overview lives at L1. Keep it as a section context, not duplicated in each vector.
            if structured and parse_matrices:
                start = re.search(r"(?m)^\s*\d{1,2}\.\d+(?:\.\d+){0,2}\s*$", raw_text)
                if start:
                    overview = raw_text[:start.start()].strip()
                    if len(overview) > 30 and not sections[sid]["context"]:
                        sections[sid]["context"] = overview[:2500]
                        for unit in structured:
                            unit["section_context"] = sections[sid]["context"]

            # Bind explanatory text below matrix rows to the closest preceding row on that page.
            for y0, y1, block_text in _block_text_without_boxes(page, boxes):
                if structured and any(u.get("unit_type") == "matrix_row" for u in structured):
                    clause_units = [u for u in structured if u.get("unit_type") == "matrix_row"]
                    last = clause_units[-1]
                    bbox = last.get("row_bbox") or last.get("bbox")
                    if bbox and y0 >= bbox[3] - 4 and not CLAUSE_RE.search(block_text[:40]) and len(block_text) > 50:
                        last["explanation_text"] = (last.get("explanation_text", "") + "\n" + block_text).strip()
                        last["content"] = (last["content"] + "\n\nExplanation: " + block_text).strip()
                        continue
                page_texts.append({"page": page_no, "section_id": sid, "section": section, "text": block_text})
            # Non-matrix pages with embedded images still keep their image-linked caption in normal text if appropriate.

    return list(sections.values()), units, page_texts


def _stable_id(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:20]


_LAST_VOYAGE_EMBED_AT = 0.0


def embed_with_retry(fn, label: str):
    """Throttle low-tier Voyage requests and retry provider rate limits."""
    global _LAST_VOYAGE_EMBED_AT
    is_voyage = str(CFG.get("embedding_model", "")).startswith("voyage-")
    for attempt in range(10):
        if is_voyage:
            interval = max(0.0, float(CFG.get("embedding_min_interval_seconds", 20.5)))
            wait_for_slot = interval - (time.monotonic() - _LAST_VOYAGE_EMBED_AT)
            if _LAST_VOYAGE_EMBED_AT and wait_for_slot > 0:
                time.sleep(wait_for_slot)
            _LAST_VOYAGE_EMBED_AT = time.monotonic()
        try:
            return fn()
        except (OpenAIRateLimitError, VoyageRateLimitError):
            wait = min(65 * (attempt + 1), 300)
            LOG.warning("embedding rate limit; wait %ss (%s)", wait, label)
            time.sleep(wait)
    raise RuntimeError(f"embedding rate limit retries exceeded: {label}")


def _index_signature(profile: dict) -> str:
    policy = {
        "pipeline_version": PIPELINE_VERSION, "profile": profile,
        "child_chunk_size": CFG.get("child_chunk_size"), "child_chunk_overlap": CFG.get("child_chunk_overlap"),
        "parent_chunk_size": CFG.get("parent_chunk_size"), "parent_chunk_overlap": CFG.get("parent_chunk_overlap"),
        "metadata_model": CFG.get("metadata_llm_model"), "metadata_enabled": CFG.get("enable_chunk_metadata"),
        "vision_model": CFG.get("vision_llm_model"), "vision_enabled": CFG.get("enable_figure_vision"),
        "embedding_model": CFG.get("embedding_model"), "embedding_dimensions": CFG.get("embedding_dimensions"),
    }
    return hashlib.sha256(json.dumps(policy, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _make_chunk(unit: dict, text: str, pidx: int, cidx: int, page_start: int, page_end: int, profile: dict) -> dict:
    unit_id = unit["unit_id"]
    parent_id = f"{_stable_id(unit_id)}::p{pidx}"
    child_id = f"{parent_id}::c{cidx}"
    metadata = {
        "doc_role": profile["doc_role"], "lang": profile["lang"], "priority": profile["priority"],
        "unit_type": unit.get("unit_type", "narrative"), "clause_id": unit.get("clause_id", ""),
        "applicable_levels": unit.get("applicable_levels", []), "level_symbols": unit.get("level_symbols", {}),
        "symbol_explanations": unit.get("symbol_explanations", {}),
        "ref_targets": sorted(set(REF_RE.findall(text))), "title": unit.get("title", ""),
        "section_context": unit.get("section_context", ""),
    }
    return {
        "child_id": child_id, "parent_id": parent_id, "unit_id": unit_id,
        "source": unit["source"], "doc_id": unit["source"], "partition": profile["partition"],
        "page_start": page_start, "page_end": page_end, "section": unit.get("section", ""),
        "unit_type": unit.get("unit_type", "narrative"), "content": text.strip(), "metadata": metadata,
        "content_hash": hashlib.sha256(text.strip().encode("utf-8")).hexdigest(),
    }


def make_chunks(sections: list[dict], units: list[dict], page_texts: list[dict], source: str, profile: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Create L2 atomic units and L3 retrieval chunks without crossing section boundaries."""
    unit_rows, parent_rows, chunks = [], [], []
    section_by_id = {s["section_id"]: s for s in sections}
    symbol_legend = {u.get("title", ""): u.get("content", "") for u in units if u.get("unit_type") == "glossary"}
    # Typed table rows, definitions and figure notes remain atomic L2 units.
    for number, unit in enumerate(units):
        sid = next((s["section_id"] for s in sections if s["title"] == unit.get("section")), sections[0]["section_id"] if sections else source)
        unit.setdefault("unit_id", f"{source}::unit{number}")
        unit["section_id"] = sid
        extra = unit.get("explanation_text", "")
        original_content = unit.get("content", "")
        clause_prefix = f"條次 {unit['clause_id']}\n" if unit.get("clause_id") and unit.get("unit_type") == "matrix_row" else ""
        unit_text = (clause_prefix + original_content + ("\n\n" + extra if extra and extra not in original_content else "")).strip()
        if unit.get("unit_type") == "matrix_row":
            explanations = {}
            for level, symbol in unit.get("level_symbols", {}).items():
                options = [symbol, *re.split(r"[/]", symbol)]
                meanings = [symbol_legend[x][len(x) + 1:] for x in options if x in symbol_legend and ":" in symbol_legend[x]]
                if meanings:
                    explanations[level] = "；".join(dict.fromkeys(meanings))
            unit["symbol_explanations"] = explanations
            unit_text += "\n\n適用標記：" + "；".join(f"{level}={mark}" for level, mark in unit.get("level_symbols", {}).items())
            if explanations:
                unit_text += "\n符號意義：" + "；".join(f"{level} {meaning}" for level, meaning in explanations.items())
        unit["metadata"] = {k: unit.get(k) for k in ("applicable_levels", "level_symbols", "symbol_explanations", "table_header", "section_context", "is_decorative", "vision_metadata") if k in unit}
        unit_rows.append(unit)
        chunk = _make_chunk(unit, unit_text, 0, 0, unit["page_start"], unit.get("page_end", unit["page_start"]), profile)
        chunk["metadata"].update(unit["metadata"])
        parent_rows.append({"parent_id": chunk["parent_id"], "source": source, "page": chunk["page_start"], "page_end": chunk["page_end"], "section": unit.get("section", ""), "content": unit_text, "partition": profile["partition"], "doc_id": source, "unit_id": unit["unit_id"], "unit_type": unit.get("unit_type", "matrix_row"), "metadata": chunk["metadata"]})
        chunks.append(chunk)

    # Regroup page text by section so prose may cross page boundaries but never section boundaries.
    text_by_section: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for item in page_texts:
        text_by_section[item["section_id"]].append((item["page"], item["text"]))
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=CFG["parent_chunk_size"], chunk_overlap=CFG["parent_chunk_overlap"], separators=SEPARATORS, add_start_index=True)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=CFG["child_chunk_size"], chunk_overlap=CFG["child_chunk_overlap"], separators=SEPARATORS, add_start_index=True)
    for section_id, page_items in text_by_section.items():
        page_items.sort(key=lambda x: x[0])
        raw = "\n".join(f"\n[[PAGE:{page}]]\n{text}" for page, text in page_items)
        if not raw.strip():
            continue
        section = section_by_id.get(section_id, {"title": ""})
        # Taiwan Appendix 1 is an indexed clause-commentary source; keep each commentary complete.
        commentary_units = []
        if "實驗室生物安全規範" in source and "附錄1-條文註釋" in section.get("title", ""):
            starts = list(re.finditer(r"(?m)^\s*(\d{1,2}\.\d+(?:\.\d+){0,2})\s*$", raw))
            for idx, match in enumerate(starts):
                end = starts[idx + 1].start() if idx + 1 < len(starts) else len(raw)
                commentary_units.append((match.group(1), raw[match.start():end].strip()))
        if commentary_units:
            for idx, (clause_id, content) in enumerate(commentary_units):
                pages = [int(x) for x in re.findall(r"\[\[PAGE:(\d+)\]\]", content)]
                clean = re.sub(r"\[\[PAGE:\d+\]\]", "", content).strip()
                unit = {"unit_id": f"{source}::annotation::{clause_id}::{idx}", "section_id": section_id, "unit_type": "annotation", "clause_id": clause_id, "source": source, "page_start": min(pages or [1]), "page_end": max(pages or [1]), "section": section.get("title", ""), "title": f"註釋 {clause_id}", "content": clean, "metadata": {}}
                unit_rows.append(unit)
                chunk = _make_chunk(unit, clean, 0, 0, unit["page_start"], unit["page_end"], profile)
                parent_rows.append({"parent_id": chunk["parent_id"], "source": source, "page": unit["page_start"], "page_end": unit["page_end"], "section": unit["section"], "content": clean, "partition": profile["partition"], "doc_id": source, "unit_id": unit["unit_id"], "unit_type": "annotation", "metadata": chunk["metadata"]})
                chunks.append(chunk)
            continue

        for pidx, parent_doc in enumerate(parent_splitter.create_documents([raw])):
            ptext = parent_doc.page_content
            pages = [int(x) for x in re.findall(r"\[\[PAGE:(\d+)\]\]", ptext)]
            parent_text = re.sub(r"\[\[PAGE:\d+\]\]", "", ptext).strip()
            if len(parent_text) < 30:
                continue
            page_start, page_end = min(pages or [page_items[0][0]]), max(pages or [page_items[-1][0]])
            unit_id = f"{source}::{_stable_id(section_id)}::n{pidx}"
            section_clause = re.search(r"(?<!\d)(\d{1,2}(?:\.\d+){1,3})\b", section.get("title", ""))
            unit = {"unit_id": unit_id, "section_id": section_id, "unit_type": "narrative", "clause_id": section_clause.group(1) if section_clause else "", "source": source, "page_start": page_start, "page_end": page_end, "section": section.get("title", ""), "title": section.get("title", ""), "content": parent_text, "metadata": {}}
            unit_rows.append(unit)
            parent_id = f"{_stable_id(unit_id)}::p{pidx}"
            parent_rows.append({"parent_id": parent_id, "source": source, "page": page_start, "page_end": page_end, "section": unit["section"], "content": parent_text, "partition": profile["partition"], "doc_id": source, "unit_id": unit_id, "unit_type": "narrative", "metadata": {}})
            for cidx, child_doc in enumerate(child_splitter.create_documents([parent_text])):
                chunks.append(_make_chunk(unit, child_doc.page_content, pidx, cidx, page_start, page_end, profile))
    return unit_rows, parent_rows, chunks


def _fallback_metadata(chunk: dict) -> dict:
    text = chunk["content"]
    sentence = re.split(r"(?<=[。！？.!?])\s+|\n", text)[0][:220]
    metadata = chunk["metadata"]
    keys = list(dict.fromkeys(tokenize_bilingual(text)))[:12]
    return {
        "summary": sentence or text[:180], "key_terms": keys,
        "doc_role": metadata["doc_role"], "chunk_kind": metadata["unit_type"],
        "ref_targets": metadata["ref_targets"],
    }


def contextualize_chunks(conn: sqlite3.Connection, chunks: list[dict]) -> None:
    """Batch LLM context + JSON metadata within an estimated per-run budget."""
    global METADATA_BUDGET_REMAINING_USD
    budget_before = METADATA_BUDGET_REMAINING_USD
    pending = []
    enabled = CFG.get("enable_chunk_metadata", True)
    for chunk in chunks:
        meta = _fallback_metadata(chunk)
        enriched = False
        metadata_hash = hashlib.sha256((chunk["content_hash"] + str(CFG.get("metadata_llm_model")) + str(CFG.get("enable_chunk_metadata")) + "chunk-json-v1").encode("utf-8")).hexdigest()
        chunk["metadata_hash"] = metadata_hash
        cached = conn.execute("SELECT content_hash,metadata_json FROM metadata_cache WHERE cache_key=?", (chunk["child_id"],)).fetchone()
        if cached and cached[0] == metadata_hash:
            cached_value = json.loads(cached[1])
            if isinstance(cached_value, dict) and "_cache_metadata" in cached_value:
                meta = cached_value["_cache_metadata"]
                enriched = cached_value.get("_llm_enriched", False)
            else:  # Legacy cache entries cannot prove an LLM call succeeded.
                meta, enriched = cached_value, False
            if enabled and not enriched:
                pending.append(chunk)
                chunk["_metadata_enriched"] = False
            else:
                chunk["_metadata_enriched"] = bool(enriched)
        else:
            pending.append(chunk)
            chunk["_metadata_enriched"] = False
        chunk["llm_metadata"] = meta

    if enabled and pending:
        batch_size = max(1, int(CFG.get("metadata_batch_size", 12)))
        all_groups = [pending[offset:offset + batch_size] for offset in range(0, len(pending), batch_size)]
        groups, inputs = [], []
        input_rate = float(CFG.get("metadata_input_usd_per_million_tokens", 0.10))
        output_rate = float(CFG.get("metadata_output_usd_per_million_tokens", 0.50))
        output_cap = int(CFG.get("metadata_max_output_tokens_per_batch", 1200))
        for batch in all_groups:
            payload = [{"id": c["child_id"], "source": c["source"], "section": c["section"], "unit_type": c["unit_type"], "text": c["content"][:2200]} for c in batch]
            serialized = json.dumps(payload, ensure_ascii=False)
            # Conservative character-based estimate (CJK often approaches one token per character),
            # plus fixed prompt overhead and the configured maximum output for this request.
            input_tokens = int(len(serialized) * 1.5) + 400
            estimate = (input_tokens * input_rate + output_cap * output_rate) / 1_000_000
            if estimate > METADATA_BUDGET_REMAINING_USD:
                break
            groups.append(batch)
            inputs.append({"items": serialized})
            METADATA_BUDGET_REMAINING_USD -= estimate
        if len(groups) < len(all_groups):
            LOG.warning("metadata budget reached; %s chunks use deterministic metadata for this run", sum(map(len, all_groups[len(groups):])))
        if groups:
            LOG.info("metadata estimated spend reserve: $%.4f; remaining run budget: $%.4f", budget_before - METADATA_BUDGET_REMAINING_USD, METADATA_BUDGET_REMAINING_USD)
        if inputs:
            model = init_chat_model(
                CFG.get("metadata_llm_model") or CFG["llm_model"],
                max_tokens=int(CFG.get("metadata_max_output_tokens_per_batch", 1200)),
            )
            prompt = ChatPromptTemplate.from_messages([
                ("system", "你是文件檢索索引編輯器。逐筆閱讀原文，輸出 JSON array。每筆欄位 id, summary(繁中或原語言一句), key_terms(最多8項), doc_role, chunk_kind, ref_targets(只列原文明確引用)。不可補充原文沒有的規範、數值或關係。"),
                ("human", "文件資料：\n{items}\n只輸出 JSON。"),
            ])
            chain = prompt | model | StrOutputParser()
            # Small bounded parallelism keeps metadata builds practical without flooding the provider.
            responses = chain.batch(inputs, config={"max_concurrency": int(CFG.get("metadata_max_concurrency", 2))}, return_exceptions=True)
        else:
            responses = []
        for batch_index, (batch, response) in enumerate(zip(groups, responses)):
            if isinstance(response, Exception):
                LOG.warning("metadata batch fallback (%s)", type(response).__name__)
                by_id = {}
            else:
                try:
                    raw = re.sub(r"^```(?:json)?|```$", "", response.strip(), flags=re.I | re.M).strip()
                    start = raw.find("[")
                    parsed = json.loads(raw[start:]) if start >= 0 else []
                    if isinstance(parsed, dict):
                        parsed = parsed.get("items", [parsed])
                    by_id = {str(x.get("id")): x for x in parsed if isinstance(x, dict)}
                except Exception:
                    by_id = {}
            for chunk in batch:
                result = by_id.get(chunk["child_id"])
                if result:
                    base = _fallback_metadata(chunk)
                    for key in ("summary", "key_terms", "doc_role", "chunk_kind", "ref_targets"):
                        if key in result and result[key] not in (None, ""):
                            base[key] = result[key]
                    if isinstance(base.get("key_terms"), str):
                        base["key_terms"] = [x.strip() for x in re.split(r"[,;，；]", base["key_terms"]) if x.strip()]
                    refs = base.get("ref_targets", [])
                    if isinstance(refs, str):
                        refs = [refs]
                    base["ref_targets"] = sorted(set(refs + chunk["metadata"]["ref_targets"]))
                    chunk["llm_metadata"] = base
                    chunk["_metadata_enriched"] = True
                cache_value = {"_cache_metadata": chunk["llm_metadata"], "_llm_enriched": chunk["_metadata_enriched"]}
                conn.execute("INSERT OR REPLACE INTO metadata_cache(cache_key,content_hash,metadata_json) VALUES(?,?,?)", (chunk["child_id"], chunk["metadata_hash"], json.dumps(cache_value, ensure_ascii=False)))
            conn.commit()
            LOG.info("chunk metadata %s/%s", min((batch_index + 1) * batch_size, len(pending)), len(pending))
    if pending:
        attempted_ids = {c["child_id"] for batch in groups for c in batch} if enabled else set()
        for chunk in pending:
            if chunk["child_id"] in attempted_ids:
                continue
            cache_value = {"_cache_metadata": chunk["llm_metadata"], "_llm_enriched": False}
            conn.execute("INSERT OR REPLACE INTO metadata_cache(cache_key,content_hash,metadata_json) VALUES(?,?,?)", (chunk["child_id"], chunk["metadata_hash"], json.dumps(cache_value, ensure_ascii=False)))
        conn.commit()

    for chunk in chunks:
        meta = chunk["llm_metadata"]
        metadata_json = json.dumps(meta, ensure_ascii=False, sort_keys=True)
        chunk["metadata"]["context_summary"] = meta.get("summary", "")
        chunk["metadata"]["key_terms"] = meta.get("key_terms", [])
        chunk["metadata"]["ref_targets"] = meta.get("ref_targets", chunk["metadata"].get("ref_targets", []))
        chunk["metadata_json"] = json.dumps(chunk["metadata"], ensure_ascii=False, sort_keys=True)
        chunk["search_text"] = (
            f"[來源: {chunk['source']} | {chunk['lang'] if 'lang' in chunk else chunk['metadata']['lang']} | "
            f"{chunk['section']} | {chunk['unit_type']} | {chunk['metadata']['doc_role']}]\n"
            f"[脈絡摘要] {meta.get('summary','')}\n[關鍵詞] {' '.join(meta.get('key_terms', []))}\n"
            f"[適用等級] {' '.join(chunk['metadata'].get('applicable_levels', []))}\n"
            f"[結構化JSON] {metadata_json}\n[原文] {chunk['content']}"
        )


def _store_document(conn, source: str, profile: dict, sections: list[dict], units: list[dict], parents: list[dict], chunks: list[dict]):
    conn.execute("DELETE FROM children WHERE source=?", (source,))
    conn.execute("DELETE FROM parents WHERE source=?", (source,))
    conn.execute("DELETE FROM units WHERE doc_id=?", (source,))
    conn.execute("DELETE FROM sections WHERE doc_id=?", (source,))
    conn.execute("DELETE FROM documents WHERE filename=?", (source,))
    conn.execute("INSERT INTO documents VALUES(?,?,?,?,?,?,?,?)", (source, source, profile["partition"], profile["doc_role"], profile["lang"], profile["content_type"], profile["priority"], json.dumps(profile, ensure_ascii=False)))
    for section in sections:
        conn.execute("INSERT OR REPLACE INTO sections VALUES(?,?,?,?,?,?,?)", (section["section_id"], source, section["title"], section["context"], section["page_start"], section["page_end"], json.dumps(section["metadata"], ensure_ascii=False)))
    for unit in units:
        conn.execute("INSERT OR REPLACE INTO units VALUES(?,?,?,?,?,?,?,?,?,?)", (unit["unit_id"], source, unit.get("section_id", ""), unit["unit_type"], unit.get("clause_id", ""), unit["page_start"], unit["page_end"], unit.get("title", ""), unit["content"], json.dumps(unit.get("metadata", {}), ensure_ascii=False)))
    for parent in parents:
        conn.execute("INSERT OR REPLACE INTO parents(parent_id,source,page,section,content,partition_name,doc_id,unit_id,page_end,unit_type,metadata_json) VALUES(?,?,?,?,?,?,?,?,?,?,?)", (parent["parent_id"], source, parent["page"], parent["section"], parent["content"], parent["partition"], source, parent["unit_id"], parent["page_end"], parent["unit_type"], json.dumps(parent.get("metadata", {}), ensure_ascii=False)))
    for chunk in chunks:
        conn.execute("INSERT OR REPLACE INTO children(child_id,parent_id,source,page,section,content,search_text,partition_name,doc_id,unit_id,metadata_json,content_hash) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (chunk["child_id"], chunk["parent_id"], source, chunk["page_start"], chunk["section"], chunk["content"], chunk["search_text"], chunk["partition"], source, chunk["unit_id"], chunk["metadata_json"], chunk["content_hash"]))
    conn.commit()


def _build_relations(conn: sqlite3.Connection, profiles: dict[str, dict]):
    conn.execute("DELETE FROM unit_relations")
    by_doc_clause: dict[tuple[str, str], list[str]] = defaultdict(list)
    # A long narrative section may be split into many L2 units, all inheriting
    # the same heading clause ID. Keep one narrative anchor per section; retain
    # exact matrix rows and annotations as distinct clause targets.
    narrative_anchors = set()
    unit_sections = {}
    for unit_id, doc_id, clause_id, unit_type, section_id in conn.execute(
        "SELECT unit_id,doc_id,clause_id,unit_type,section_id FROM units WHERE clause_id != '' ORDER BY doc_id,clause_id,section_id,page_start,unit_id"
    ):
        unit_sections[unit_id] = (section_id, unit_type)
        key = (doc_id, clause_id)
        if unit_type in {"matrix_row", "annotation", "glossary"}:
            by_doc_clause[key].append(unit_id)
        elif unit_type == "narrative":
            anchor_key = (doc_id, clause_id, section_id)
            if anchor_key not in narrative_anchors:
                by_doc_clause[key].append(unit_id)
                narrative_anchors.add(anchor_key)

    def link(src: str, dst: str, rel_type: str, confidence: float, evidence: str):
        if src == dst:
            return
        conn.execute("INSERT OR IGNORE INTO unit_relations VALUES(?,?,?,?,?)", (src, dst, rel_type, confidence, evidence))
        conn.execute("INSERT OR IGNORE INTO unit_relations VALUES(?,?,?,?,?)", (dst, src, "referenced_by", confidence, evidence))

    # Taiwanese appendix commentary explicitly explains the matching numbered requirement.
    for unit_id, clause_id in conn.execute("SELECT unit_id,clause_id FROM units WHERE unit_type='annotation'"):
        for doc_id, profile in profiles.items():
            if "實驗室生物安全規範" in doc_id:
                matches = by_doc_clause.get((doc_id, clause_id), [])
                for target in matches:
                    link(target, unit_id, "annotated_by", 0.98, "同一份規範之附錄1條號完全一致")
    # Cross-document numeric matches are explicitly labelled candidate crosswalks, not proven derivations.
    for doc_id, profile in profiles.items():
        for related_pattern in profile.get("related_documents", []):
            target_doc = next((name for name in profiles if related_pattern.lower() in name.lower()), None)
            if not target_doc:
                continue
            for (source_doc, clause_id), src_ids in list(by_doc_clause.items()):
                if source_doc != doc_id:
                    continue
                for dst_id in by_doc_clause.get((target_doc, clause_id), []):
                    for src_id in src_ids:
                        link(src_id, dst_id, "same_identifier_crosswalk_candidate", 0.70, "不同文件出現相同條號；需人工確認語義對應")

    # Explicit, local references (e.g. Taiwan clauses pointing to Appendix 1 notes).
    for unit_id, doc_id, section_id, unit_type, content in conn.execute("SELECT unit_id,doc_id,section_id,unit_type,content FROM units"):
        for clause_id in set(REF_RE.findall(content or "")):
            for dst_id in by_doc_clause.get((doc_id, clause_id), []):
                dst_section, dst_type = unit_sections.get(dst_id, ("", ""))
                # Do not create graph edges among sibling chunks that merely
                # share the same narrative heading; Parent-Child already links them.
                if section_id == dst_section and unit_type == dst_type == "narrative":
                    continue
                link(unit_id, dst_id, "explicit_reference", 0.88, f"原文明示參照 {clause_id}")

    # Cross-document references only when the source explicitly names a related document.
    aliases = {
        "canadian-biosafety-standard": ("canadian biosafety standard", "cbs"),
        "cbh-gcb-eng": ("canadian biosafety handbook", "cbh"),
        "DRM2.108022024": ("design requirements manual", "drm"),
        "DRMDeskGuide1.0": ("desk guide", "drm desk guide"),
        "實驗室生物安全規範": ("生安規範", "biosafety standard"),
        "實驗室生物安全指引": ("生安指引", "biosafety handbook"),
    }
    for unit_id, doc_id, content in conn.execute("SELECT unit_id,doc_id,content FROM units"):
        lower = (content or "").lower()
        refs = set(REF_RE.findall(content or ""))
        profile = profiles.get(doc_id, {})
        for pattern in profile.get("related_documents", []):
            target_doc = next((name for name in profiles if pattern.lower() in name.lower()), None)
            candidates = aliases.get(pattern, ()) + aliases.get(target_doc or "", ())
            if target_doc and any(alias.lower() in lower for alias in candidates if alias):
                for clause_id in refs:
                    for dst_id in by_doc_clause.get((target_doc, clause_id), []):
                        link(unit_id, dst_id, "explicit_cross_document_reference", 0.92, f"原文點名相關文件並引用 {clause_id}")
    conn.commit()


def _rebuild_partition_index(conn: sqlite3.Connection, partition: str, emb, index_root: Path):
    rows = conn.execute("SELECT child_id,search_text,metadata_json FROM children WHERE partition_name=? ORDER BY rowid", (partition,)).fetchall()
    if not rows:
        part_dir = index_root / "partitions" / partition
        for filename in ("index.faiss", "index.pkl", "bm25.pkl"):
            target = part_dir / filename
            if target.exists():
                target.unlink()
        return
    part_dir = index_root / "partitions" / partition
    part_dir.mkdir(parents=True, exist_ok=True)
    if emb is not None:
        vector_db = None
        checkpoint_dir = part_dir / ".faiss-resume"
        checkpoint_meta = checkpoint_dir / "progress.json"
        batch_size = max(1, int(CFG.get("ingest_batch_size", 8)))
        expected_ids = [r[0] for r in rows]
        if checkpoint_meta.exists() and (checkpoint_dir / "index.faiss").exists() and (checkpoint_dir / "index.pkl").exists():
            try:
                state = json.loads(checkpoint_meta.read_text(encoding="utf-8"))
                if state.get("embedding_model") == CFG.get("embedding_model") and state.get("expected_ids_hash") == hashlib.sha256("\n".join(expected_ids).encode()).hexdigest():
                    vector_db = FAISS.load_local(str(checkpoint_dir), emb, allow_dangerous_deserialization=True)
                    completed = set(state.get("completed_ids", []))
                    if completed == set(vector_db.docstore._dict):
                        LOG.info("FAISS %s resume: %s/%s batches already saved", partition, len(completed), len(rows))
                    else:
                        vector_db = None
                        completed = set()
                else:
                    completed = set()
            except Exception as exc:
                LOG.warning("discard invalid FAISS checkpoint %s (%s)", partition, type(exc).__name__)
                vector_db, completed = None, set()
        else:
            completed = set()
        if not completed and vector_db is None:
            for filename in ("index.faiss", "index.pkl"):
                target = checkpoint_dir / filename
                if target.exists():
                    target.unlink()
        for offset in range(0, len(rows), batch_size):
            batch_rows = [r for r in rows[offset:offset + batch_size] if r[0] not in completed]
            if not batch_rows:
                continue
            docs = []
            ids = []
            for child_id, search_text, metadata_json in batch_rows:
                meta = json.loads(metadata_json)
                parent = conn.execute("SELECT parent_id,source,page,section,unit_id FROM children WHERE child_id=?", (child_id,)).fetchone()
                docs.append(Document(page_content=search_text, metadata={"child_id": child_id, "parent_id": parent[0], "source": parent[1], "page": parent[2], "section": parent[3], "unit_id": parent[4], **meta}))
                ids.append(child_id)
            if vector_db is None:
                vector_db = embed_with_retry(lambda: FAISS.from_documents(docs, emb, ids=ids), f"{partition} batch {offset // batch_size + 1}")
            else:
                embed_with_retry(lambda: vector_db.add_documents(docs, ids=ids), f"{partition} batch {offset // batch_size + 1}")
            completed.update(ids)
            vector_db.save_local(str(checkpoint_dir))
            checkpoint_meta.write_text(json.dumps({"embedding_model": CFG.get("embedding_model"), "expected_ids_hash": hashlib.sha256("\n".join(expected_ids).encode()).hexdigest(), "completed_ids": sorted(completed)}, ensure_ascii=False), encoding="utf-8")
            LOG.info("FAISS %s %s/%s children checkpointed", partition, len(completed), len(rows))
        if vector_db is not None and len(completed) == len(rows):
            vector_db.save_local(str(part_dir))
            for filename in ("index.faiss", "index.pkl", "progress.json"):
                target = checkpoint_dir / filename
                if target.exists():
                    target.unlink()
            checkpoint_dir.rmdir()
    else:
        # Keep exact-term retrieval available while vector API quotas are unavailable.
        for filename in ("index.faiss", "index.pkl"):
            target = part_dir / filename
            if target.exists():
                target.unlink()

    corpus = [tokenize_bilingual(r[1]) for r in rows]
    bm25 = BM25Okapi(corpus)
    with (part_dir / "bm25.pkl").open("wb") as stream:
        pickle.dump({"bm25": bm25, "docs": [{"child_id": r[0], "search_text": r[1], "metadata": json.loads(r[2])} for r in rows]}, stream)
    LOG.info("BM25 %s: %s chunks", partition, len(rows))


def main():
    parser = argparse.ArgumentParser(description="依文件結構建置分區 RAG 索引")
    parser.add_argument("--status", action="store_true", help="查看 SQLite chunks、完成索引與可續跑 checkpoint，不呼叫 API")
    parser.add_argument("--resume-index", action="store_true", help="只從現有 docstore children 續建向量索引；不解析 PDF、不重切 chunk、不呼叫 metadata/vision LLM")
    parser.add_argument("--rebuild", action="store_true", help="重建文件解析與所有分區向量索引")
    parser.add_argument("--bm25-only", action="store_true", help="不呼叫 embedding API，只建本機 BM25 索引（精確詞彙備援）")
    parser.add_argument("--skip-llm-metadata", action="store_true", help="只產生規則型脈絡JSON；不呼叫metadata LLM")
    parser.add_argument("--enable-vision", action="store_true", help="主動啟用 Terra 圖片摘要（會使用額外 API 額度）")
    parser.add_argument("--skip-vision", action="store_true", help="跳過內嵌圖像的視覺模型解讀")
    args = parser.parse_args()

    if args.status:
        db_path = INDEX_DIR / "docstore.db"
        if not db_path.exists():
            print(f"尚無 docstore：{db_path}")
            return
        conn = init_docstore(db_path)
        for part in ("tw_core", "en_standard", "en_handbook"):
            total = conn.execute("SELECT COUNT(*) FROM children WHERE partition_name=?", (part,)).fetchone()[0]
            directory = INDEX_DIR / "partitions" / part
            indexed = (directory / "index.faiss").exists() and (directory / "index.pkl").exists()
            checkpoint = directory / ".faiss-resume" / "progress.json"
            saved = 0
            if checkpoint.exists():
                try:
                    saved = len(json.loads(checkpoint.read_text(encoding="utf-8")).get("completed_ids", []))
                except (OSError, json.JSONDecodeError):
                    saved = -1
            print(f"{part}: children={total}, FAISS={'ready' if indexed else 'missing'}, resumable={saved}")
        conn.close()
        return

    if args.resume_index:
        db_path = INDEX_DIR / "docstore.db"
        if not db_path.exists():
            raise FileNotFoundError(f"找不到既有 docstore：{db_path}；請先完成一次 PDF 解析建置")
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        conn = init_docstore(db_path)
        emb = None if args.bm25_only else get_embeddings()
        partitions = [p for p in ("tw_core", "en_standard", "en_handbook")
                      if conn.execute("SELECT EXISTS(SELECT 1 FROM children WHERE partition_name=?)", (p,)).fetchone()[0]
                      and ((INDEX_DIR / "partitions" / p / ".faiss-resume" / "progress.json").exists()
                           or args.bm25_only
                           or not ((INDEX_DIR / "partitions" / p / "index.faiss").exists()
                                   and (INDEX_DIR / "partitions" / p / "index.pkl").exists()))]
        for partition in partitions:
            LOG.info("resume existing chunks: %s", partition)
            _rebuild_partition_index(conn, partition, emb, INDEX_DIR)
        conn.close()
        LOG.info("resume-index done; partitions=%s", partitions)
        return

    start = time.time()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = INDEX_DIR / "manifest.json"
    db_path = INDEX_DIR / "docstore.db"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    conn = init_docstore(db_path)
    if args.skip_llm_metadata:
        CFG["enable_chunk_metadata"] = False
    pdfs = discover_pdfs(RAWDATA_DIR)
    if not pdfs:
        raise FileNotFoundError(f"在 {RAWDATA_DIR} 找不到 PDF")
    vision_llm = None
    if (CFG.get("enable_figure_vision", False) or args.enable_vision) and not args.skip_vision:
        vision_llm = init_chat_model(CFG.get("vision_llm_model") or CFG["llm_model"])

    profiles: dict[str, dict] = {}
    changed_partitions: set[str] = set()
    for pdf_path in pdfs:
        profile = get_document_profile(pdf_path.name)
        profiles[pdf_path.name] = profile
        stat = pdf_path.stat()
        old = manifest.get(pdf_path.name, {})
        signature = _index_signature(profile)
        unchanged = old.get("index_signature") == signature and old.get("size") == stat.st_size and old.get("mtime_ns") == stat.st_mtime_ns and (INDEX_DIR / "partitions" / profile["partition"] / "index.faiss").exists()
        if unchanged and not args.rebuild:
            LOG.info("unchanged: %s", pdf_path.name)
            continue

        old_partition = old.get("partition")
        if old_partition and old_partition != profile["partition"]:
            changed_partitions.add(old_partition)

        LOG.info("parse: %s [%s / %s]", pdf_path.name, profile["partition"], profile["content_type"])
        sections, units, page_texts = extract_document(pdf_path, profile, vision_llm=vision_llm)
        unit_rows, parents, chunks = make_chunks(sections, units, page_texts, pdf_path.name, profile)
        LOG.info("  pages=%s sections=%s units=%s parents=%s children=%s", len(page_texts), len(sections), len(unit_rows), len(parents), len(chunks))
        if CFG.get("enable_chunk_metadata", True):
            contextualize_chunks(conn, chunks)
        else:
            for chunk in chunks:
                chunk["llm_metadata"] = _fallback_metadata(chunk)
                chunk["metadata_json"] = json.dumps(chunk["metadata"], ensure_ascii=False, sort_keys=True)
                chunk["search_text"] = f"[來源 {pdf_path.name} | {chunk['section']} | {chunk['metadata']['doc_role']}]\n[摘要] {chunk['llm_metadata']['summary']}\n[JSON] {chunk['metadata_json']}\n[原文] {chunk['content']}"
        _store_document(conn, pdf_path.name, profile, sections, unit_rows, parents, chunks)
        manifest[pdf_path.name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sections": len(sections), "units": len(unit_rows), "parents": len(parents), "children": len(chunks), "partition": profile["partition"], "profile": profile["content_type"], "pipeline_version": PIPELINE_VERSION, "index_signature": signature}
        changed_partitions.add(profile["partition"])

    present_files = {p.name for p in pdfs}
    for (stale_source, stale_partition) in conn.execute("SELECT filename,partition_name FROM documents").fetchall():
        if stale_source in present_files:
            continue
        LOG.info("remove stale document: %s", stale_source)
        conn.execute("DELETE FROM children WHERE source=?", (stale_source,))
        conn.execute("DELETE FROM parents WHERE source=?", (stale_source,))
        conn.execute("DELETE FROM units WHERE doc_id=?", (stale_source,))
        conn.execute("DELETE FROM sections WHERE doc_id=?", (stale_source,))
        conn.execute("DELETE FROM documents WHERE filename=?", (stale_source,))
        manifest.pop(stale_source, None)
        changed_partitions.add(stale_partition)
    conn.commit()

    # If older index layout exists or a partition has no vector index, rebuild that partition.
    for profile in profiles.values():
        part = profile["partition"]
        expected_index = "bm25.pkl" if args.bm25_only else "index.faiss"
        if not (INDEX_DIR / "partitions" / part / expected_index).exists():
            changed_partitions.add(part)
    # Ensure unchanged documents are represented in relation mapping for crosswalk generation.
    for name in profiles:
        conn.execute("INSERT OR IGNORE INTO documents(doc_id,filename,partition_name,doc_role,lang,content_type,priority,profile_json) VALUES(?,?,?,?,?,?,?,?)", (name, name, profiles[name]["partition"], profiles[name]["doc_role"], profiles[name]["lang"], profiles[name]["content_type"], profiles[name]["priority"], json.dumps(profiles[name], ensure_ascii=False)))
    _build_relations(conn, profiles)
    emb = None if args.bm25_only else get_embeddings()
    for partition in sorted(changed_partitions):
        _rebuild_partition_index(conn, partition, emb, INDEX_DIR)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    conn.close()
    LOG.info("done in %.1fs; partitions rebuilt=%s", time.time() - start, sorted(changed_partitions))


if __name__ == "__main__":
    main()

"""Layout-aware extraction helpers for matrix tables and embedded PDF figures."""
from __future__ import annotations

import base64
import re

import pymupdf

CLAUSE_RE = re.compile(r"(?<!\d)(\d{1,2}\.\d+\.\d+(?:\.\d+){0,1})(?!\d)")
LEVELS = ("BSL-2", "ABSL-2", "BSL-3", "ABSL-3", "BSL-4", "CL2", "CL2-Ag", "CL3", "CL3-Ag", "CL4")
MARKS = {"■", "█", "✓", "✔", "L", "L/A", "P", "P■", "PL", "PL/PA", "W", "W/A", "S", "A", "PA"}


def _norm(value: str) -> str:
    return re.sub(r"\s+", "", (value or "")).replace("–", "-").replace("—", "-").upper()


def _matrix_rows_from_table(page, table, page_no: int, section: str, source: str) -> list[dict]:
    rows = table.extract()
    if not rows:
        return []
    header_text = " ".join(" ".join(cell or "" for cell in row[:3]) for row in rows[:3])
    level_headers = [level for level in LEVELS if _norm(level) in _norm(" ".join(" ".join(c or "" for c in row) for row in rows[:3]))]
    if not level_headers:
        return []

    found = []
    last_unit = None
    for row_index, row in enumerate(rows):
        id_cells = " ".join(str(cell or "") for cell in row[:2])
        id_match = re.search(r"(?<!\d)(\d{1,2}\.\d+\.\d+(?:\.\d+)?)(?!\d)", id_cells)
        clause_id = id_match.group(1) if id_match else ""
        if not clause_id:
            continuation = "\n".join(
                (cell or "").strip() for cell in row
                if cell and _norm(cell) not in {_norm(level) for level in level_headers}
                and re.sub(r"\s+", "", cell) not in MARKS
            )
            if last_unit and len(continuation.strip()) > 12:
                last_unit["explanation_text"] = (last_unit.get("explanation_text", "") + "\n" + continuation).strip()
                last_unit["content"] = (last_unit["content"] + "\n\nException / continuation: " + continuation).strip()
            continue
        if clause_id in {_norm(x) for x in LEVELS}:
            continue
        # The number is usually in the first two cells; avoid treating cross-reference prose as a row.
        number_cell = next((i for i, cell in enumerate(row) if cell and clause_id in cell), None)
        if number_cell is None:
            continue
        level_cols = {}
        for i, cell in enumerate(row):
            normalized = _norm(cell or "")
            for level in level_headers:
                if _norm(level) == normalized:
                    level_cols[i] = level
        # Match each marker to its column heading using the table header cells.
        header_rows = rows[:min(row_index + 1, 3)]
        col_levels = {}
        for col in range(max(len(r) for r in header_rows)):
            cell_text = " ".join((r[col] or "") for r in header_rows if col < len(r))
            for level in level_headers:
                if _norm(level) in _norm(cell_text):
                    col_levels[col] = level

        content_cells = []
        applicable = []
        symbols = {}
        for col, cell in enumerate(row):
            value = (cell or "").strip()
            level = col_levels.get(col)
            if level:
                if value:
                    mark = re.sub(r"\s+", "", value)
                    symbols[level] = mark
                    if any(m in mark for m in MARKS):
                        applicable.append(level)
            elif value and clause_id not in value:
                content_cells.append(value)
        text = "\n".join(dict.fromkeys(content_cells)).strip()
        text = re.sub(r"\b" + re.escape(clause_id) + r"\b", "", text, count=1).strip()
        if len(text) < 8:
            continue
        unit = {
            "unit_id": f"{source}::p{page_no}::{clause_id}",
            "clause_id": clause_id,
            "unit_type": "matrix_row",
            "source": source,
            "page_start": page_no,
            "page_end": page_no,
            "section": section,
            "title": f"Matrix {section} {clause_id}".strip(),
            "content": text,
            "explanation_text": "",
            "applicable_levels": applicable,
            "level_symbols": symbols,
            "table_header": level_headers,
            "bbox": tuple(table.bbox),
            "row_bbox": tuple(table.rows[row_index].cells[0]) if row_index < len(table.rows) and table.rows[row_index].cells and table.rows[row_index].cells[0] else tuple(table.bbox),
        }
        found.append(unit)
        last_unit = unit
    return found


def _word_matrix_rows(page, page_no: int, section: str, source: str) -> list[dict]:
    """Fallback for borderless matrices whose cells PyMuPDF cannot grid reliably."""
    words = page.get_text("words")
    if not words:
        return []
    header_tokens = [w for w in words if _norm(str(w[4])) in {_norm(x) for x in LEVELS} or _norm(str(w[4])) in {"CL2-", "CL3-"}]
    if not header_tokens:
        return []
    header_y = min(w[1] for w in header_tokens)
    header_band = [w for w in header_tokens if w[1] <= header_y + 22]
    headers = []
    for level in LEVELS:
        key = _norm(level)
        hits = [w for w in header_band if key == _norm(str(w[4]))]
        if not hits and level in ("CL2-Ag", "CL3-Ag"):
            prefix = "CL2-" if level == "CL2-Ag" else "CL3-"
            prefix_hits = [w for w in header_band if _norm(str(w[4])) == _norm(prefix)]
            ag_hits = [w for w in words if _norm(str(w[4])) == "AG" and header_y <= w[1] <= header_y + 50]
            paired = [(p, ag) for p in prefix_hits for ag in ag_hits if abs((p[0]+p[2]) / 2 - (ag[0]+ag[2]) / 2) < 24]
            hits = [p for p, _ in paired]
        if hits:
            headers.append((level, sum((w[0] + w[2]) / 2 for w in hits) / len(hits)))
    headers.sort(key=lambda x: x[1])
    if len(headers) < 3:
        return []
    blocks = [b for b in page.get_text("blocks") if len(b) >= 5 and isinstance(b[4], str)]
    starts = []
    for w in words:
        token = re.sub(r"\s+", "", str(w[4]))
        if w[0] < 85 and re.fullmatch(r"\d{1,2}\.\d+\.\d+(?:\.\d+)?", token):
            starts.append((w, token))
    starts.sort(key=lambda pair: (pair[0][1], pair[0][0]))
    out = []
    for id_word, clause_id in starts:
        id_block = next((b for b in blocks if b[0] <= id_word[0] + 1 and b[2] >= id_word[2] - 1 and b[1] <= id_word[1] + 1 and b[3] >= id_word[3] - 1), None)
        if id_block is None:
            continue
        related_blocks = [b for b in blocks if b[1] < id_block[3] + 3 and b[3] > id_block[1] - 3]
        row_words = [w for w in words if any(b[0] <= w[0] and b[1] <= w[1] and b[2] >= w[2] and b[3] >= w[3] for b in related_blocks)]
        if not row_words:
            continue
        body_right = (headers[0][1] + headers[1][1]) / 2
        text_words = [w for w in row_words if 75 < w[0] < body_right and str(w[4]) != clause_id and re.sub(r"\s+", "", str(w[4])) not in MARKS and not re.fullmatch(r"\d{1,2}\.\d+\.\d+(?:\.\d+)?", re.sub(r"\s+", "", str(w[4])))]
        lines = {}
        for w in sorted(text_words, key=lambda x: (round(x[1], 1), x[0])):
            lines.setdefault(round(w[1], 1), []).append(str(w[4]))
        content = " ".join(" ".join(parts) for parts in lines.values()).strip()
        applicable, symbols = [], {}
        for w in row_words:
            mark = re.sub(r"\s+", "", str(w[4]))
            if w[0] < headers[0][1] - 28 or mark not in MARKS:
                continue
            center = (w[0] + w[2]) / 2
            level = min(headers, key=lambda pair: abs(pair[1] - center))[0]
            symbols[level] = mark
            if level not in applicable:
                applicable.append(level)
        if len(content) < 8:
            continue
        top = min(b[1] for b in related_blocks)
        bottom = max(b[3] for b in related_blocks)
        row_box = (0.0, top, page.rect.width, bottom)
        out.append({
            "unit_id": f"{source}::p{page_no}::{clause_id}",
            "clause_id": clause_id,
            "unit_type": "matrix_row",
            "source": source,
            "page_start": page_no,
            "page_end": page_no,
            "section": section,
            "title": f"Matrix {section} {clause_id}".strip(),
            "content": content,
            "explanation_text": "",
            "applicable_levels": applicable,
            "level_symbols": symbols,
            "table_header": [h[0] for h in headers],
            "bbox": row_box,
            "row_bbox": row_box,
        })
    return out


def _attach_matrix_continuations(page, units: list[dict]) -> None:
    """Attach short unnumbered exception/continuation rows to the preceding matrix item."""
    if not units:
        return
    ordered = sorted(units, key=lambda item: (item.get("row_bbox") or item.get("bbox") or (0, 0, 0, 0))[1])
    blocks = [b for b in page.get_text("blocks") if len(b) >= 5 and isinstance(b[4], str)]
    for block in blocks:
        text = re.sub(r"\s+", " ", str(block[4])).strip()
        if not text or len(text) > 450 or CLAUSE_RE.search(text[:100]):
            continue
        if not re.match(r"(?i)^(?:\[|\(|not required|not applicable|exception|except|note\b|[a-z ]{0,30}exception\b)", text):
            continue
        x0, y0, x1, y1 = block[:4]
        prior = []
        following_y = float("inf")
        for item in ordered:
            box = item.get("row_bbox") or item.get("bbox")
            if not box:
                continue
            if box[3] <= y0 + 3:
                prior.append(item)
            elif box[1] > y1 - 3:
                following_y = min(following_y, box[1])
        if not prior or not following_y > y0:
            continue
        target = prior[-1]
        target["explanation_text"] = (target.get("explanation_text", "") + "\n" + text).strip()
        if text not in target["content"]:
            target["content"] += "\n\nException / continuation: " + text


def _text_order_matrix_rows(page, page_no: int, section: str, source: str, units: list[dict]) -> None:
    """Use the PDF's logical text order to restore multiline row bodies lost by table cell grouping."""
    lines = page.get_text("text").splitlines()
    starts = []
    for index, line in enumerate(lines):
        token = re.sub(r"\s+", "", line.strip())
        if re.fullmatch(r"\d{1,2}\.\d+\.\d+(?:\.\d+)?", token):
            starts.append((index, token))
    if not starts:
        return
    by_clause = {u["clause_id"]: u for u in units}
    for position, (line_index, clause_id) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        body_lines = [line.strip() for line in lines[line_index + 1:end] if line.strip()]
        content = "\n".join([clause_id, *body_lines]).strip()
        if len(content) < 15:
            continue
        unit = by_clause.get(clause_id)
        if unit is None:
            unit = {"unit_id": f"{source}::p{page_no}::{clause_id}", "clause_id": clause_id, "unit_type": "matrix_row", "source": source, "page_start": page_no, "page_end": page_no, "section": section, "title": f"Matrix {section} {clause_id}", "content": content, "explanation_text": "", "applicable_levels": [], "level_symbols": {}, "table_header": [], "bbox": None}
            units.append(unit)
            by_clause[clause_id] = unit
        elif len(content) > len(unit.get("content", "")):
            unit["content"] = content
            unit["source_method"] = "text-order+layout"


def parse_page_tables(page, page_no: int, section: str, source: str, enabled: bool = True) -> tuple[list[dict], list[tuple[float, float, float, float]]]:
    if not enabled:
        return [], []
    units: list[dict] = []
    boxes = []
    # This particular PDF has irregular 19-column grids; cell extraction can merge columns and invent duplicate rows.
    if "實驗室生物安全規範" in source:
        units = _word_matrix_rows(page, page_no, section, source)
        _attach_matrix_continuations(page, units)
        return units, [u["bbox"] for u in units if u.get("bbox")] if units else []
    try:
        tables = page.find_tables().tables
    except Exception:
        tables = []
    for table in tables:
        rows = _matrix_rows_from_table(page, table, page_no, section, source)
        if rows:
            units.extend(rows)
            boxes.append(tuple(table.bbox))
    word_units = _word_matrix_rows(page, page_no, section, source)
    existing = {u["clause_id"] for u in units}
    units.extend(u for u in word_units if u["clause_id"] not in existing)
    boxes.extend(u["bbox"] for u in word_units if u["clause_id"] not in existing and u.get("bbox"))
    if "canadian-biosafety-standard" in source:
        _text_order_matrix_rows(page, page_no, section, source, units)
    _attach_matrix_continuations(page, units)
    return units, boxes


def parse_definition_tables(page, page_no: int, source: str) -> list[dict]:
    """Extract glossary/abbreviation rows from the Taiwanese standard's definition pages."""
    try:
        tables = page.find_tables().tables
    except Exception:
        return []
    results = []
    for table_index, table in enumerate(tables):
        rows = table.extract()
        if not rows or not any(len(r) >= 3 for r in rows):
            continue
        sample = " ".join(str(c or "") for row in rows[:2] for c in row)
        if not any(token in sample for token in ("中文", "英文", "解釋", "定義", "Abbreviation", "Definition")):
            continue
        for row_index, row in enumerate(rows):
            cells = [re.sub(r"\s+", " ", str(c or "")).strip() for c in row]
            nonempty = [c for c in cells if c]
            if len(nonempty) < 2 or any(c in {"中文", "英文", "解釋", "定義"} for c in cells[:2]):
                continue
            term = next((c for c in nonempty if len(c) < 80), nonempty[0])
            explanation = "\n".join(c for c in nonempty if c != term)
            if len(explanation) < 3:
                continue
            results.append({
                "unit_id": f"{source}::p{page_no}::glossary{table_index}-{row_index}",
                "clause_id": "",
                "unit_type": "glossary",
                "source": source,
                "page_start": page_no,
                "page_end": page_no,
                "section": "名詞定義／縮寫詞典",
                "title": term,
                "content": f"{term}: {explanation}",
                "explanation_text": "",
                "applicable_levels": [],
                "level_symbols": {},
                "table_header": [],
                "bbox": tuple(table.bbox),
            })
    return results


def parse_symbol_legend(text: str, page_no: int, source: str) -> list[dict]:
    """Build deterministic symbol expansions used in the Taiwan matrices."""
    markers = []
    pattern = re.compile(r"^\s*(■|P■|PL/PA|PL|PA|W/A|L/A|W|L|A|C|S)\s*[:：]\s*(.*)$")
    current = None
    for line in text.splitlines():
        match = pattern.match(line)
        if match:
            if current:
                markers.append(current)
            current = {"symbol": match.group(1).strip(), "description": match.group(2).strip()}
        elif current and line.strip() and (line.lstrip().startswith(("•", "", "-")) or line.startswith((" ", "　"))):
            current["description"] = (current["description"] + " " + line.strip()).strip()
    if current:
        markers.append(current)
    return [{
        "unit_id": f"{source}::p{page_no}::symbol::{item['symbol']}",
        "clause_id": "",
        "unit_type": "glossary",
        "source": source,
        "page_start": page_no,
        "page_end": page_no,
        "section": "表格符號圖例",
        "title": item["symbol"],
        "content": f"{item['symbol']}: {item['description']}",
        "explanation_text": "",
        "applicable_levels": [],
        "level_symbols": {},
        "table_header": [],
        "bbox": None,
    } for item in markers]


def extract_figure_units(page, page_no: int, source: str, section: str, repeated_xrefs: set[int] | None = None, include_image_data: bool = False) -> tuple[list[dict], list[tuple[float, float, float, float]]]:
    """Capture non-decorative embedded images as image-note units with nearby caption/OCR text.

    The crop is kept for optional vision analysis; nearby PDF text remains the deterministic OCR fallback.
    """
    repeated_xrefs = repeated_xrefs or set()
    units, boxes = [], []
    page_area = page.rect.width * page.rect.height
    try:
        image_refs = page.get_images(full=True)
    except Exception:
        return units, boxes
    for item in image_refs:
        xref = int(item[0])
        if xref in repeated_xrefs:
            continue
        for rect in page.get_image_rects(xref):
            if rect.width * rect.height < page_area * 0.035 or rect.width < 48 or rect.height < 36:
                continue
            nearby = []
            for block in page.get_text("blocks"):
                if len(block) < 5 or not isinstance(block[4], str):
                    continue
                b = pymupdf.Rect(block[:4])
                gap = min(abs(b.y1 - rect.y0), abs(rect.y1 - b.y0))
                horizontal_overlap = max(0, min(b.x1, rect.x1) - max(b.x0, rect.x0))
                if b.intersects(rect) or (gap < 70 and horizontal_overlap > 0):
                    nearby.append(block[4].strip())
            caption = " ".join(x for x in nearby if x)
            image_data = ""
            if include_image_data:
                try:
                    pix = page.get_pixmap(clip=rect, matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
                    data = base64.b64encode(pix.tobytes("png")).decode("ascii")
                    image_data = f"data:image/png;base64,{data}"
                except Exception:
                    image_data = ""
            units.append({
                "unit_id": f"{source}::p{page_no}::image{xref}",
                "clause_id": "",
                "unit_type": "image",
                "source": source,
                "page_start": page_no,
                "page_end": page_no,
                "section": section,
                "title": caption[:120] or f"PDF figure on page {page_no}",
                "content": caption or "PDF embedded figure; inspect image crop.",
                "image_data": image_data,
                "is_decorative": False,
                "applicable_levels": [],
                "level_symbols": {},
                "bbox": tuple(rect),
            })
            boxes.append(tuple(rect))
    return units, boxes


def analyse_figure_with_llm(llm, image_data: str, context: str) -> dict:
    """Optional VLM captioning; structured JSON text is parsed defensively."""
    if not image_data or llm is None:
        return {}
    import json
    from langchain_core.messages import HumanMessage, SystemMessage

    response = llm.invoke([
        SystemMessage(content=(
            "Inspect the figure from a biosafety or facility design PDF. Do not infer unstated requirements. "
            "Return JSON only with keys caption, ocr_text, summary, key_terms, linked_section, is_decorative."
        )),
        HumanMessage(content=[
            {"type": "text", "text": f"Nearby PDF text for context (not guaranteed to be in the figure): {context[:1500]}"},
            {"type": "image_url", "image_url": {"url": image_data, "detail": "high"}},
        ]),
    ])
    raw = response.content if isinstance(response.content, str) else ""
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {}


def analyse_matrix_page_with_llm(llm, page, page_no: int, source: str, section: str) -> list[dict]:
    """Vision fallback for matrix pages whose grid/text parser misses visible requirement rows."""
    if llm is None:
        return []
    import json
    from langchain_core.messages import HumanMessage, SystemMessage
    try:
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False)
        encoded = base64.b64encode(pix.tobytes("png")).decode("ascii")
        image_data = f"data:image/png;base64,{encoded}"
        response = llm.invoke([
            SystemMessage(content=(
                "Extract only the visible rows of this biosafety requirements matrix. Return JSON only: "
                "{rows:[{clause_id,text,applicable_levels,level_symbols,explanation_text}]}. "
                "Preserve exceptions and symbols exactly. Do not infer blank cells, missing rows, or unstated requirements."
            )),
            HumanMessage(content=[{"type": "text", "text": f"PDF page {page_no}; section {section}; source {source}. Extract the matrix rows."}, {"type": "image_url", "image_url": {"url": image_data, "detail": "high"}}]),
        ])
        raw = response.content if isinstance(response.content, str) else ""
        match = re.search(r"\{.*\}", raw, flags=re.S)
        payload = json.loads(match.group(0)) if match else {}
        rows = payload.get("rows", []) if isinstance(payload, dict) else []
        out = []
        for item in rows:
            if not isinstance(item, dict) or not re.fullmatch(r"\d{1,2}\.\d+\.\d+(?:\.\d+)?", str(item.get("clause_id", ""))):
                continue
            clause_id = str(item["clause_id"])
            content = str(item.get("text", "")).strip()
            if len(content) < 8:
                continue
            out.append({
                "unit_id": f"{source}::p{page_no}::{clause_id}::vision-fallback",
                "clause_id": clause_id, "unit_type": "matrix_row", "source": source,
                "page_start": page_no, "page_end": page_no, "section": section,
                "title": f"Matrix {section} {clause_id}", "content": content,
                "explanation_text": str(item.get("explanation_text", "")),
                "applicable_levels": [str(x) for x in item.get("applicable_levels", [])],
                "level_symbols": item.get("level_symbols", {}) if isinstance(item.get("level_symbols", {}), dict) else {},
                "table_header": [], "bbox": tuple(page.rect), "source_method": "vision_fallback",
            })
        return out
    except Exception:
        return []

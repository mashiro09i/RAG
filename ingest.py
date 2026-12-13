"""多文件建索引：自動掃描 rawdata/ 所有 PDF -> PyMuPDF 解析 -> 階層式 Parent-Child 切塊 -> FAISS + BM25 + SQLite。
執行：
  python ingest.py           # 增量更新（僅處理新增或修改的文件）
  python ingest.py --rebuild # 清除並重建全部索引
"""
import argparse
import json
import pickle
import re
import sqlite3
import time
from pathlib import Path

import pymupdf
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import RateLimitError as OpenAIRateLimitError
from rank_bm25 import BM25Okapi
from voyageai.error import RateLimitError as VoyageRateLimitError

from common import CFG, INDEX_DIR, RAWDATA_DIR, get_embeddings, tokenize_bilingual

SEPARATORS = ["\n\n", "\n", "。", "！", "？", ". ", "；", "; ", " ", ""]


def discover_pdfs(rawdata_dir: Path) -> list[Path]:
    """透過檔頭 magic bytes (%PDF-) 自動探索所有 PDF，包含無 .pdf 副檔名的檔案。"""
    if not rawdata_dir.exists():
        raise FileNotFoundError(f"找不到資料夾：{rawdata_dir}")
    pdfs = []
    for p in sorted(rawdata_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        with open(p, "rb") as f:
            if f.read(5) == b"%PDF-":
                pdfs.append(p)
    return pdfs


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\xad", "")
    # 修復英文跨行斷字（如 techni-\ncal -> technical）
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
    # 壓縮目錄頁或表格中的長串點線（........）
    text = re.sub(r"[.\u2026·•]{4,}", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_toc_page(text: str) -> bool:
    """偵測純目錄頁（大量以頁碼結尾的條目），避免目錄頁擠佔檢索名額。"""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 8:
        return False
    toc_like = sum(1 for ln in lines if re.search(r"\s+\d{1,4}$", ln))
    first_lines = " ".join(lines[:3]).lower()
    has_toc_title = any(k in first_lines for k in ("table of contents", "contents", "目錄"))
    return has_toc_title and (toc_like / len(lines) >= 0.45)


_HEADING_RE = re.compile(
    r"^(第\s*\d+\s*章\s+\S.*|CHAPTER\s+\d+\s*[–\-:]?\s*\S.*|\d+\.\d+(?:\.\d+)?\s+\S.{2,60})$",
    re.MULTILINE,
)


def _build_section_map(doc: pymupdf.Document) -> dict[int, str]:
    """從 PDF 書籤目錄建立每頁對應的章節名稱。"""
    toc = doc.get_toc(simple=True)
    if not toc:
        return {}
    stack: dict[int, str] = {}
    events: list[tuple[int, str]] = []
    for level, title, page_num in toc:
        clean_title = re.sub(r"\s+", " ", title).strip()
        if not clean_title or page_num < 1:
            continue
        stack[level] = clean_title
        for lv in list(stack.keys()):
            if lv > level:
                del stack[lv]
        breadcrumb = " > ".join(stack[k] for k in sorted(stack))
        events.append((page_num, breadcrumb))

    events.sort(key=lambda x: x[0])
    section_map: dict[int, str] = {}
    idx = 0
    current = ""
    for p in range(1, len(doc) + 1):
        while idx < len(events) and events[idx][0] <= p:
            current = events[idx][1]
            idx += 1
        if current:
            section_map[p] = current
    return section_map


def extract_pdf_pages(pdf_path: Path) -> list[dict]:
    """用 PyMuPDF 解析單一 PDF 每頁文字與章節資訊（支援 AES 加密 PDF）。"""
    pages = []
    with pymupdf.open(str(pdf_path)) as doc:
        section_map = _build_section_map(doc)
        fallback_section = ""
        for i, page in enumerate(doc, start=1):
            text = _clean_text(page.get_text("text"))
            if len(re.sub(r"\s+", "", text)) < 20 or _is_toc_page(text):
                continue
            section = section_map.get(i, "")
            if not section:
                matches = _HEADING_RE.findall(text)
                if matches:
                    fallback_section = re.sub(r"\s+", " ", matches[-1]).strip()
                section = fallback_section
            pages.append({
                "source": pdf_path.name,
                "page": i,
                "section": section,
                "text": text,
            })
    return pages


def build_parent_child_chunks(pages: list[dict]) -> tuple[list[tuple], list[Document]]:
    """建立 Parent-Child 階層式切塊，並為每個 Child 加上 Contextual Header。"""
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CFG["parent_chunk_size"],
        chunk_overlap=CFG["parent_chunk_overlap"],
        separators=SEPARATORS,
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CFG["child_chunk_size"],
        chunk_overlap=CFG["child_chunk_overlap"],
        separators=SEPARATORS,
    )

    parent_rows: list[tuple] = []
    child_docs: list[Document] = []

    for p in pages:
        source = p["source"]
        page_num = p["page"]
        section = p["section"]
        section_tag = f" | 章節: {section}" if section else ""

        parent_texts = parent_splitter.split_text(p["text"])
        for pidx, ptext in enumerate(parent_texts):
            parent_id = f"{source}::p{page_num}::par{pidx}"
            parent_rows.append((parent_id, source, page_num, section, ptext))

            child_texts = child_splitter.split_text(ptext)
            for cidx, ctext in enumerate(child_texts):
                child_id = f"{parent_id}::c{cidx}"
                contextual_text = f"[來源: {source} | 第 {page_num} 頁{section_tag}]\n{ctext}"
                child_docs.append(
                    Document(
                        page_content=contextual_text,
                        metadata={
                            "child_id": child_id,
                            "parent_id": parent_id,
                            "source": source,
                            "page": page_num,
                            "section": section,
                        },
                    )
                )
    return parent_rows, child_docs


def init_docstore(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS parents ("
        "parent_id TEXT PRIMARY KEY, source TEXT, page INTEGER, section TEXT, content TEXT)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS children ("
        "child_id TEXT PRIMARY KEY, parent_id TEXT, source TEXT, page INTEGER, section TEXT, content TEXT)"
    )
    conn.commit()
    return conn


def save_chunks_to_db(conn: sqlite3.Connection, source: str, parent_rows: list[tuple], child_docs: list[Document]):
    conn.execute("DELETE FROM parents WHERE source = ?", (source,))
    conn.execute("DELETE FROM children WHERE source = ?", (source,))
    conn.executemany(
        "INSERT OR REPLACE INTO parents (parent_id, source, page, section, content) VALUES (?, ?, ?, ?, ?)",
        parent_rows,
    )
    child_rows = [
        (
            d.metadata["child_id"],
            d.metadata["parent_id"],
            d.metadata["source"],
            d.metadata["page"],
            d.metadata["section"],
            d.page_content,
        )
        for d in child_docs
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO children (child_id, parent_id, source, page, section, content) VALUES (?, ?, ?, ?, ?, ?)",
        child_rows,
    )
    conn.commit()


def rebuild_bm25(conn: sqlite3.Connection, index_dir: Path):
    """從 SQLite 的所有 child chunks 重建 BM25 索引。"""
    rows = conn.execute(
        "SELECT child_id, parent_id, source, page, section, content FROM children ORDER BY rowid"
    ).fetchall()
    corpus_tokens = [tokenize_bilingual(r[5]) for r in rows]
    bm25 = BM25Okapi(corpus_tokens)
    payload = {
        "bm25": bm25,
        "docs": [
            {
                "child_id": r[0],
                "parent_id": r[1],
                "source": r[2],
                "page": r[3],
                "section": r[4],
                "content": r[5],
            }
            for r in rows
        ],
    }
    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump(payload, f)
    print(f"BM25 索引已更新（共 {len(rows)} 個 child chunks）", flush=True)


def embed_with_retry(fn, label: str):
    """遇到限速就等 65 秒重試，最多 10 次。"""
    for attempt in range(10):
        try:
            return fn()
        except (OpenAIRateLimitError, VoyageRateLimitError):
            print(f"限速，等 65 秒後重試 {label}（第 {attempt + 1} 次）", flush=True)
            time.sleep(65)
    raise RuntimeError(f"{label} 重試 10 次仍被限速，放棄")


def main():
    parser = argparse.ArgumentParser(description="建置多文件混合 RAG 索引")
    parser.add_argument("--rebuild", action="store_true", help="清除現有索引並全部重建")
    args = parser.parse_args()

    t0 = time.time()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    db_path = INDEX_DIR / "docstore.db"
    manifest_path = INDEX_DIR / "manifest.json"
    faiss_file = INDEX_DIR / "index.faiss"

    if args.rebuild:
        for fname in ("index.faiss", "index.pkl", "docstore.db", "bm25.pkl", "manifest.json"):
            target = INDEX_DIR / fname
            if target.exists():
                target.unlink()
        print("已清除舊索引，準備全量重建。", flush=True)

    pdfs = discover_pdfs(RAWDATA_DIR)
    if not pdfs:
        raise FileNotFoundError(f"在 {RAWDATA_DIR} 找不到任何 PDF 檔案")
    print(f"在 {RAWDATA_DIR} 發現 {len(pdfs)} 份 PDF：", flush=True)
    for p in pdfs:
        print(f"  - {p.name} ({p.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    conn = init_docstore(db_path)
    emb = get_embeddings()

    db = None
    if faiss_file.exists() and not args.rebuild:
        db = FAISS.load_local(str(INDEX_DIR), emb, allow_dangerous_deserialization=True)

    batch_size = CFG["ingest_batch_size"]
    updated_any = False

    for pdf_path in pdfs:
        stat = pdf_path.stat()
        prev = manifest.get(pdf_path.name)
        if prev and prev["size"] == stat.st_size and prev["mtime_ns"] == stat.st_mtime_ns and db is not None:
            print(f"跳過未變更文件：{pdf_path.name}", flush=True)
            continue

        print(f"\n正在解析：{pdf_path.name} ...", flush=True)
        pages = extract_pdf_pages(pdf_path)
        parent_rows, child_docs = build_parent_child_chunks(pages)
        print(
            f"  有效頁數 {len(pages)} 頁 -> {len(parent_rows)} 個 Parent chunks / {len(child_docs)} 個 Child chunks",
            flush=True,
        )

        # 若該檔案先前已入庫且檔案內容被修改，建議用 --rebuild 避免 FAISS 殘留舊向量
        if prev and db is not None:
            print(f"  注意：{pdf_path.name} 曾入庫且已變更，為避免舊向量殘留，建議事後執行 --rebuild。", flush=True)

        batches = [child_docs[i:i + batch_size] for i in range(0, len(child_docs), batch_size)]
        for n, batch in enumerate(batches, 1):
            label = f"{pdf_path.name} 第 {n}/{len(batches)} 批"
            if db is None:
                db = embed_with_retry(lambda b=batch: FAISS.from_documents(b, emb), label)
            else:
                embed_with_retry(lambda b=batch: db.add_documents(b), label)
            if n % 10 == 0 or n == len(batches):
                print(f"  {label} 完成，FAISS 累計 {db.index.ntotal} 筆", flush=True)
                db.save_local(str(INDEX_DIR))

        save_chunks_to_db(conn, pdf_path.name, parent_rows, child_docs)
        manifest[pdf_path.name] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "pages": len(pages),
            "parents": len(parent_rows),
            "children": len(child_docs),
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        updated_any = True

    if updated_any or not (INDEX_DIR / "bm25.pkl").exists():
        if db is not None:
            db.save_local(str(INDEX_DIR))
        rebuild_bm25(conn, INDEX_DIR)

    conn.close()
    print(f"\n全部完成！索引位置：{INDEX_DIR}，總耗時 {time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    main()

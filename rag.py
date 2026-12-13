"""RAG 核心：中英查詢擴展 -> FAISS + BM25 混合檢索 (RRF) -> Voyage Rerank -> Parent 完整上下文 -> LLM。"""
import os
import pickle
import sqlite3
from collections import defaultdict

import numpy as np
import voyageai
from langchain.chat_models import init_chat_model
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common import CFG, INDEX_DIR, get_embeddings, tokenize_bilingual

NO_ANSWER_HINT = "找不到相關內容"


class HybridRetriever:
    """結合 FAISS 向量檢索、BM25 關鍵字檢索、RRF 融合、Voyage Rerank 與 Parent-Child 展開。"""

    def __init__(self):
        required = [INDEX_DIR / "index.faiss", INDEX_DIR / "bm25.pkl", INDEX_DIR / "docstore.db"]
        if not all(p.exists() for p in required):
            raise FileNotFoundError("索引不完整或尚未建立，請先執行 python ingest.py --rebuild")

        self.emb = get_embeddings()
        self.db = FAISS.load_local(str(INDEX_DIR), self.emb, allow_dangerous_deserialization=True)

        with open(INDEX_DIR / "bm25.pkl", "rb") as f:
            bm25_payload = pickle.load(f)
        self.bm25 = bm25_payload["bm25"]
        self.bm25_docs = bm25_payload["docs"]

        self.conn = sqlite3.connect(str(INDEX_DIR / "docstore.db"), check_same_thread=False)
        self.voyage_client = (
            voyageai.Client()
            if CFG.get("enable_rerank", True) and os.getenv("VOYAGE_API_KEY")
            else None
        )

    def _vector_search(self, query: str, k: int) -> list[dict]:
        docs = self.db.similarity_search(query, k=k)
        return [
            {
                "child_id": d.metadata["child_id"],
                "parent_id": d.metadata["parent_id"],
                "source": d.metadata["source"],
                "page": d.metadata["page"],
                "section": d.metadata.get("section", ""),
                "content": d.page_content,
            }
            for d in docs
        ]

    def _bm25_search(self, query: str, k: int) -> list[dict]:
        tokens = tokenize_bilingual(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top_idx = np.argsort(scores)[::-1][:k]
        return [self.bm25_docs[i] for i in top_idx if scores[i] > 0]

    def _rrf_fuse(self, queries: list[str]) -> list[dict]:
        rrf_k = CFG.get("rrf_k", 60)
        vec_n = CFG.get("vector_top_n", 20)
        bm25_n = CFG.get("bm25_top_n", 20)

        scores: dict[str, float] = defaultdict(float)
        by_id: dict[str, dict] = {}

        for q in queries:
            for rank, item in enumerate(self._vector_search(q, vec_n), start=1):
                cid = item["child_id"]
                by_id[cid] = item
                scores[cid] += 1.0 / (rrf_k + rank)
            for rank, item in enumerate(self._bm25_search(q, bm25_n), start=1):
                cid = item["child_id"]
                by_id[cid] = item
                scores[cid] += 1.0 / (rrf_k + rank)

        ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
        limit = CFG.get("rerank_candidates", 24)
        return [by_id[cid] for cid in ranked_ids[:limit]]

    def _rerank(self, question: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        if self.voyage_client and len(candidates) > 1:
            try:
                res = self.voyage_client.rerank(
                    query=question,
                    documents=[c["content"] for c in candidates],
                    model=CFG.get("rerank_model", "rerank-2-lite"),
                    top_k=min(top_k, len(candidates)),
                )
                return [candidates[r.index] for r in res.results]
            except Exception as e:
                print(f"[警告] Voyage Rerank 失敗，改用 RRF 排序：{e}", flush=True)
        return candidates[:top_k]

    def _expand_to_parents(self, children: list[dict]) -> list[dict]:
        seen_parents: set[str] = set()
        parents: list[dict] = []
        for c in children:
            pid = c["parent_id"]
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            row = self.conn.execute(
                "SELECT parent_id, source, page, section, content FROM parents WHERE parent_id = ?",
                (pid,),
            ).fetchone()
            if row:
                parents.append({
                    "parent_id": row[0],
                    "source": row[1],
                    "page": row[2],
                    "section": row[3],
                    "content": row[4],
                })
        return parents

    def retrieve(self, question: str, queries: list[str]) -> list[dict]:
        candidates = self._rrf_fuse(queries)
        selected = self._rerank(question, candidates, CFG.get("top_k", 6))
        return self._expand_to_parents(selected)


def _build_query_expander(llm):
    expand_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是雙語生物安全與風險管理（DRM）檢索專家。知識庫同時包含中文（台灣規範/指引）與英文（加拿大 CBS/CBH、NIH DRM）文件。\n"
            "請根據使用者問題產生 2 條額外檢索查詢：\n"
            "1. 若原問題為中文，翻譯為精確英文專業檢索詞；若為英文，則翻譯為繁體中文。\n"
            "2. 跨標準同義詞擴展（例如：BSL-2/3/4 <-> CL2/CL3/CL4 containment level、生物安全櫃 <-> BSC biosafety cabinet、高壓滅菌器 <-> autoclave）。\n"
            "只輸出查詢字串，每行一條，不要編號或任何解釋。",
        ),
        ("human", "{question}"),
    ])
    chain = expand_prompt | llm | StrOutputParser()

    def expand(question: str) -> list[str]:
        if not CFG.get("enable_query_expansion", True):
            return [question]
        try:
            raw = chain.invoke({"question": question})
            lines = [ln.strip(" -•1234567890.\t") for ln in raw.splitlines() if ln.strip()]
            seen = {question}
            queries = [question]
            for ln in lines:
                if ln not in seen and len(ln) >= 2:
                    seen.add(ln)
                    queries.append(ln)
                if len(queries) >= 3:
                    break
            return queries
        except Exception:
            return [question]

    return expand


def load_chain():
    retriever = HybridRetriever()
    llm = init_chat_model(CFG["llm_model"])
    query_model = CFG.get("query_llm_model") or CFG["llm_model"]
    query_llm = llm if query_model == CFG["llm_model"] else init_chat_model(query_model)
    expand_queries = _build_query_expander(query_llm)

    prompt = ChatPromptTemplate.from_messages([
        ("system", CFG["system_prompt"] + "\n【檢索內容】\n{context}"),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()

    def answer(question: str):
        queries = expand_queries(question)
        parents = retriever.retrieve(question, queries)
        if not parents:
            return "在知識庫中找不到相關內容。", []

        context_blocks = []
        sources: list[tuple[str, int]] = []
        for p in parents:
            sec = f" | 章節: {p['section']}" if p["section"] else ""
            context_blocks.append(f"[文件: {p['source']} | 第 {p['page']} 頁{sec}]\n{p['content']}")
            sources.append((p["source"], p["page"]))

        context = "\n\n---\n\n".join(context_blocks)
        text = chain.invoke({"context": context, "question": question})
        return text, sources

    return answer


def format_reply(text: str, sources: list[tuple[str, int]]) -> str:
    """組出要回給使用者的字串；依文件分組列出頁碼，找不到答案時不附來源。"""
    if NO_ANSWER_HINT in text or not sources:
        return text

    grouped: dict[str, set[int]] = defaultdict(set)
    for src, page in sources:
        grouped[src].add(page)

    parts = []
    for src, pages in grouped.items():
        page_str = ", ".join(f"p.{p}" for p in sorted(pages))
        parts.append(f"{src} ({page_str})")
    return f"{text}\n\n來源：" + "、".join(parts)

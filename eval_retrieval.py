"""Offline-ready RAG retrieval evaluation (MRR, Hit@k, source diversity).

Dataset JSON shape:
[{"question":"...", "relevant_sources":["...pdf"], "relevant_clause_ids":["3.2.1"]}]
Only labelled questions are scored. The script does not call the answer LLM.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag import HybridRetriever, route_query


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="eval_questions.json")
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--no-rerank", action="store_true", help="只評估本機向量/BM25/RRF，不呼叫外部 reranker")
    parser.add_argument("--bm25-only", action="store_true", help="完全離線，只評估本機 BM25（不呼叫 embedding 或 reranker API）")
    parser.add_argument("--rerank-candidates", type=int, help="臨時設定送至 Voyage 的候選上限，以控制 API tokens")
    parser.add_argument("--limit", type=int, help="最多評估幾題")
    args = parser.parse_args()
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if args.limit:
        dataset = dataset[:args.limit]
    if args.rerank_candidates:
        from common import CFG
        CFG["rerank_candidates"] = max(1, args.rerank_candidates)
    retriever = HybridRetriever()
    if args.bm25_only:
        retriever.vector_dbs = {}
        retriever.legacy_db = None
        retriever.voyage_client = None
    elif args.no_rerank:
        retriever.voyage_client = None
    reciprocal_ranks, hits, source_counts = [], [], []
    rows = []
    for entry in dataset:
        if not entry.get("relevant_sources") and not entry.get("relevant_clause_ids"):
            continue
        question = entry["question"]
        route = route_query(question)
        parents, _ = retriever.retrieve(question, [question])
        top = parents[:args.k]
        expected_sources = set(entry.get("relevant_sources", []))
        expected_clauses = set(entry.get("relevant_clause_ids", []))
        rank = None
        for index, item in enumerate(top, 1):
            source_hit = item["source"] in expected_sources
            clause_id = item.get("metadata", {}).get("clause_id", "")
            clause_hit = clause_id in expected_clauses
            # When both labels are supplied, require them together; a same-numbered
            # clause in the wrong document must not count as a successful hit.
            matched = (source_hit and clause_hit) if expected_sources and expected_clauses else (source_hit or clause_hit)
            if matched:
                rank = index
                break
        if entry.get("require_all_sources") and expected_sources:
            found_sources = {item["source"] for item in top}
            if not expected_sources.issubset(found_sources):
                rank = None
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        hits.append(1.0 if rank else 0.0)
        source_counts.append(len({x["source"] for x in top}))
        rows.append({"question": question, "intent": route["intent"], "rank": rank, "sources": [x["source"] for x in top]})
    if not rows:
        raise SystemExit("Dataset needs at least one question with relevant_sources or relevant_clause_ids.")
    report = {
        "questions_scored": len(rows),
        f"hit_rate@{args.k}": sum(hits) / len(hits),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        f"mean_distinct_sources@{args.k}": sum(source_counts) / len(source_counts),
        "results": rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

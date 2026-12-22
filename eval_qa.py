"""End-to-end answer checks against human-authored, per-document gold facts.

This sends each question through the configured live RAG answer chain. It uses
no LLM judge: each answer must cite an expected source and contain one phrase
from each manually checked concept group.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rag import load_chain


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).casefold()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="eval_qa.json")
    parser.add_argument("--limit", type=int, help="最多評估幾題")
    args = parser.parse_args()
    cases = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[:args.limit]
    answer = load_chain()
    outcomes = []
    for case in cases:
        try:
            text, sources = answer(case["question"])
        except Exception as exc:
            outcomes.append({"id": case["id"], "question": case["question"], "pass": False, "error": f"{type(exc).__name__}: {exc}"})
            continue

        cited = {item.get("source", "") for item in sources if isinstance(item, dict)}
        expected = set(case["expected_sources"])
        answer_norm = normalize(text)
        checks = [
            any(normalize(phrase) in answer_norm for phrase in group)
            for group in case.get("concept_groups", [])
        ]
        outcomes.append({
            "id": case["id"],
            "question": case["question"],
            "pass": bool(expected & cited) and all(checks) and bool(checks),
            "expected_source_cited": bool(expected & cited),
            "concepts_passed": sum(checks),
            "concepts_total": len(checks),
            "cited_sources": sorted(cited),
            "concept_checks": checks,
            "answer": text,
        })

    passed = sum(item["pass"] for item in outcomes)
    sources_passed = sum(bool(item.get("expected_source_cited")) for item in outcomes)
    concepts_total = sum(item.get("concepts_total", 0) for item in outcomes)
    concepts_passed = sum(item.get("concepts_passed", 0) for item in outcomes)
    print(json.dumps({"passed": passed, "total": len(outcomes), "pass_rate": passed / len(outcomes) if outcomes else 0,
                      "source_hit_rate": sources_passed / len(outcomes) if outcomes else 0,
                      "concept_accuracy": concepts_passed / concepts_total if concepts_total else 0,
                      "concepts_passed": concepts_passed, "concepts_total": concepts_total,
                      "results": outcomes}, ensure_ascii=False, indent=2))
    if passed != len(outcomes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

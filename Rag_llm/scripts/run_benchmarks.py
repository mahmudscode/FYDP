#!/usr/bin/env python3
"""Automated Benchmark Evaluator for Rag_llm on facts_test.csv (63 questions)."""

import os
import sys
import csv
import argparse
from typing import List, Dict, Any

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Rag_llm.src.retrieval.bm25 import BM25Index
from Rag_llm.src.retrieval.hybrid import HybridRetriever

DEFAULT_FACTS_TEST = os.path.join(ROOT_DIR, "data", "instruct", "facts_test.csv")
DEFAULT_INDEX = os.path.join(ROOT_DIR, "Rag_llm", "indices", "bm25_default.json.gz")

def check_keys_in_text(text: str, keys_str: str) -> bool:
    """Evaluates the key matching logic: ';' means AND, '|' means OR."""
    and_groups = keys_str.split(";")
    for group in and_groups:
        or_keys = [k.strip() for k in group.split("|") if k.strip()]
        if not or_keys:
            continue
        # At least one OR key must match
        if not any(k in text for k in or_keys):
            return False
    return True

def run_benchmark(index_path: str, facts_csv: str, top_k: int = 5):
    if not os.path.exists(index_path):
        print(f"Error: Index not found at {index_path}")
        return

    print(f"Loading index from {index_path}...")
    bm25 = BM25Index.load(index_path)
    retriever = HybridRetriever(bm25_index=bm25)

    print(f"Reading test questions from {facts_csv}...")
    questions = []
    with open(facts_csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append(row)

    print(f"Evaluating {len(questions)} factual test questions (Recall@{top_k})...\n")

    hits = 0
    total = len(questions)

    for idx, item in enumerate(questions, 1):
        q_id = item["id"]
        question = item["question"]
        gold = item["gold_answer"]
        keys = item["keys"]

        passages = retriever.retrieve(question, top_k=top_k)
        combined_evidence = " ".join([p.get("text", "") for p in passages])

        hit = check_keys_in_text(combined_evidence, keys)
        if hit:
            hits += 1
            status = "✅ HIT"
        else:
            status = "❌ MISS"

        print(f"[{idx:02d}/{total:02d}] {q_id} {status}: {question[:45]}...")
        if not hit:
            print(f"     Required Keys: {keys}")
            print(f"     Gold Answer:   {gold}")
            if passages:
                print(f"     Top-1 Title:   {passages[0].get('title')}")

    recall_at_k = (hits / total) * 100.0 if total > 0 else 0.0
    print("\n" + "=" * 60)
    print(f"BENCHMARK RESULTS (facts_test.csv - 63 Questions)")
    print(f"Total Questions Evaluated: {total}")
    print(f"Questions with Gold Fact in Top-{top_k} Evidence: {hits}/{total}")
    print(f"Retrieval Recall@{top_k}: {recall_at_k:.2f}%")
    print("=" * 60)

def main():
    parser = argparse.ArgumentParser(description="Evaluate Rag_llm on facts_test.csv")
    parser.add_argument("--index", type=str, default=DEFAULT_INDEX)
    parser.add_argument("--facts", type=str, default=DEFAULT_FACTS_TEST)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    run_benchmark(args.index, args.facts, top_k=args.top_k)

if __name__ == "__main__":
    main()

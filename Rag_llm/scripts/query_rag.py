#!/usr/bin/env python3
"""Interactive or single-turn query CLI for Rag_llm."""

import os
import sys
import argparse

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Rag_llm.src.retrieval.bm25 import BM25Index
from Rag_llm.src.retrieval.hybrid import HybridRetriever
from Rag_llm.src.generation.generator import GroundedRAGGenerator

def main():
    parser = argparse.ArgumentParser(description="Query Rag_llm")
    parser.add_argument("--query", "-q", type=str, default=None, help="User question in Bangla")
    parser.add_argument("--index", type=str, default=os.path.join(ROOT_DIR, "Rag_llm", "indices", "bm25_default.json.gz"),
                        help="Path to BM25 index")
    parser.add_argument("--top_k", type=int, default=5, help="Number of evidence passages")
    args = parser.parse_args()

    if not os.path.exists(args.index):
        print(f"Index file {args.index} not found! Please build it first with:")
        print("  python Rag_llm/scripts/build_index.py")
        sys.exit(1)

    bm25 = BM25Index.load(args.index)
    retriever = HybridRetriever(bm25_index=bm25)
    generator = GroundedRAGGenerator(retriever=retriever)

    if args.query:
        print(f"\n[প্রশ্ন]: {args.query}\n" + "=" * 50)
        result = generator.answer_query_sync(args.query, top_k=args.top_k)
        print("\n[উদ্ধৃত অনুচ্ছেদসমূহ (Evidence Passages)]:")
        for idx, passage in enumerate(result["passages"], 1):
            ocr = passage.get("ocr_quality", 1.0)
            print(f"[{idx}] {passage.get('title')} ({passage.get('kind')}, OCR: {ocr:.2f}):")
            print(f"    {passage.get('text')[:160]}...\n")

        print("=" * 50)
        print(f"[উত্তর]:\n{result['answer']}")
        print(f"\n[উদ্ধৃতি অডিট (Citations Validated)]: {result['citations']}")
    else:
        print("Interactive mode. Enter 'exit' to quit.\n" + "=" * 50)
        while True:
            try:
                user_q = input("\nপ্রশ্ন লিখুন (Enter Bangla question): ").strip()
                if not user_q or user_q.lower() in ("exit", "quit"):
                    break
                result = generator.answer_query_sync(user_q, top_k=args.top_k)
                print("\n[উদ্ধৃত অনুচ্ছেদসমূহ]:")
                for idx, passage in enumerate(result["passages"], 1):
                    print(f"[{idx}] {passage.get('title')}: {passage.get('text')[:140]}...")
                print("\n[উত্তর]:")
                print(result["answer"])
            except (KeyboardInterrupt, EOFError):
                break

if __name__ == "__main__":
    main()

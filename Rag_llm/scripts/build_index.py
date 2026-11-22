#!/usr/bin/env python3
"""Builds BM25 and/or Dense index over the RAG passages collection."""

import os
import sys
import json
import argparse
from typing import List, Dict, Any

# Ensure project root is in python path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Rag_llm.src.retrieval.bm25 import BM25Index

DEFAULT_CORPUS_DIR = os.path.join(ROOT_DIR, "rag_corpus", "passages")
DEFAULT_OUTPUT_INDEX = os.path.join(ROOT_DIR, "Rag_llm", "indices", "bm25_default.json.gz")

def load_passages(file_paths: List[str], max_passages: int = 0, min_ocr_quality: float = 0.80) -> List[Dict[str, Any]]:
    passages = []
    for fpath in file_paths:
        if not os.path.exists(fpath):
            print(f"Warning: File {fpath} not found. Skipping.")
            continue
        print(f"Reading passages from {os.path.basename(fpath)}...")
        count = 0
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    doc = json.loads(line)
                    ocr = float(doc.get("ocr_quality", 1.0))
                    if ocr < min_ocr_quality:
                        continue
                    passages.append(doc)
                    count += 1
                    if 0 < max_passages <= len(passages):
                        break
                except json.JSONDecodeError:
                    continue
        print(f"  Loaded {count} valid passages from {os.path.basename(fpath)}.")
        if 0 < max_passages <= len(passages):
            break
    return passages

def main():
    parser = argparse.ArgumentParser(description="Build BM25 Index for Rag_llm")
    parser.add_argument("--sources", nargs="+", default=["nctb_tigerllm.jsonl", "nctb_archive.jsonl"],
                        help="List of jsonl files in rag_corpus/passages/ to index")
    parser.add_argument("--max_docs", type=int, default=0,
                        help="Max passages to index (0 for all)")
    parser.add_argument("--min_ocr", type=float, default=0.80,
                        help="Minimum OCR quality threshold")
    parser.add_argument("--out", type=str, default=DEFAULT_OUTPUT_INDEX,
                        help="Output path for the compressed index")
    args = parser.parse_args()

    full_paths = [os.path.join(DEFAULT_CORPUS_DIR, src) for src in args.sources]
    passages = load_passages(full_paths, max_passages=args.max_docs, min_ocr_quality=args.min_ocr)
    print(f"Total passages loaded for indexing: {len(passages)}")

    index = BM25Index()
    index.build_from_passages(passages)
    index.save(args.out)
    print(f"Index successfully written to {args.out}")

if __name__ == "__main__":
    main()

"""Offline ingestion (Phase 1 / 2): corpus jsonl -> normalised, chunked, filtered passages.

    python -m crag.ingest_kb --in rag_corpus/passages/nctb_archive.jsonl --tier curated --out data/chunks/nctb_archive.jsonl

Reads lines of {"id", "text", "title"?, "source"?, "ocr_quality"?}; writes {"id": "<id>#<n>", "text", "title", "source", "tier"}.
Embedding and the Qdrant / compact-BM25 builds are separate steps (Phase 2, Kaggle for the bulk embedding) that read this output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Dict, Iterator

from .normalize import chunk, clean


def iter_chunks(path: str, tier: str, min_ocr: float = 0.80, min_words: int = 8, seen: set | None = None) -> Iterator[Dict[str, str]]:
    seen = seen if seen is not None else set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("ocr_quality") is not None and float(d["ocr_quality"]) < min_ocr:
                continue
            for n, text in enumerate(chunk(d.get("text", ""))):
                if len(text.split()) < min_words:
                    continue
                h = hashlib.sha1(clean(text).encode("utf-8")).hexdigest()
                if h in seen:
                    continue                                   # exact duplicate (near-duplicates are removed again at retrieval time)
                seen.add(h)
                yield dict(id=f"{d['id']}#{n}", text=text, title=d.get("title", ""), source=d.get("source", os.path.basename(path)), tier=tier)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", default="curated", choices=["verified", "curated", "bulk"])
    ap.add_argument("--min-ocr", type=float, default=0.80)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    n = 0
    with open(a.out, "w", encoding="utf-8") as out:
        for rec in iter_chunks(a.inp, a.tier, a.min_ocr):
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
    print(f"{a.inp}: {n} chunks -> {a.out}")


if __name__ == "__main__":
    main()

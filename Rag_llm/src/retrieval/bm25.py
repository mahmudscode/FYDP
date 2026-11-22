"""Optimized BM25 (Okapi) Lexical Inverted Index for Bangla text.

Completely self-contained using Python standard library and math,
with no external binary dependencies required.
"""

import math
import json
import gzip
import os
from collections import defaultdict, Counter
from typing import List, Dict, Any, Tuple, Optional
from Rag_llm.src.retrieval.bangla_stemmer import tokenize_and_stem

class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_count: int = 0
        self.avg_doc_len: float = 0.0
        self.doc_lens: List[int] = []
        # Inverted index: term -> list of (doc_index, term_freq)
        self.inverted_index: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        # IDF cache: term -> float
        self.idf_cache: Dict[str, float] = {}
        # Metadata / documents: doc_index -> metadata dict (id, title, text, source, etc.)
        self.doc_metadata: List[Dict[str, Any]] = []

    def build_from_passages(self, passages: List[Dict[str, Any]], verbose: bool = True):
        """Builds BM25 index from a list of passage dictionaries."""
        self.doc_count = len(passages)
        self.doc_metadata = []
        self.doc_lens = []
        self.inverted_index = defaultdict(list)
        self.idf_cache = {}

        total_len = 0
        df_counts = Counter()

        for doc_idx, doc in enumerate(passages):
            # Save metadata
            self.doc_metadata.append({
                "id": doc.get("id", f"doc-{doc_idx}"),
                "title": doc.get("title", ""),
                "text": doc.get("text", ""),
                "source": doc.get("source", ""),
                "kind": doc.get("kind", ""),
                "url": doc.get("url", ""),
                "ocr_quality": float(doc.get("ocr_quality", 1.0))
            })

            tokens = tokenize_and_stem(doc.get("text", "") + " " + doc.get("title", ""))
            doc_len = len(tokens)
            self.doc_lens.append(doc_len)
            total_len += doc_len

            term_counts = Counter(tokens)
            for term, freq in term_counts.items():
                self.inverted_index[term].append((doc_idx, freq))
                df_counts[term] += 1

            if verbose and (doc_idx + 1) % 50000 == 0:
                print(f"BM25: Indexed {doc_idx + 1}/{self.doc_count} passages...")

        self.avg_doc_len = total_len / max(1, self.doc_count)

        # Precompute IDF for all terms
        # Okapi BM25 IDF formula: ln(1 + (N - df + 0.5) / (df + 0.5))
        for term, df in df_counts.items():
            idf = math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))
            self.idf_cache[term] = max(1e-4, idf)

        if verbose:
            print(f"BM25 index built: {self.doc_count} docs, {len(self.idf_cache)} vocabulary terms, avgdl={self.avg_doc_len:.2f}")

    def search(self, query: str, top_k: int = 50) -> List[Tuple[Dict[str, Any], float]]:
        """Scores documents for a query and returns top_k (doc_metadata, score)."""
        tokens = tokenize_and_stem(query)
        if not tokens or self.doc_count == 0:
            return []

        doc_scores: Dict[int, float] = defaultdict(float)

        for token in tokens:
            if token not in self.inverted_index:
                continue
            idf = self.idf_cache.get(token, 0.0)
            postings = self.inverted_index[token]

            for doc_idx, freq in postings:
                doc_len = self.doc_lens[doc_idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                score = idf * (freq * (self.k1 + 1.0)) / max(1e-6, denom)
                doc_scores[doc_idx] += score

        if not doc_scores:
            return []

        # Sort descending by score
        ranked = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.doc_metadata[doc_idx], score) for doc_idx, score in ranked]

    def save(self, filepath: str):
        """Saves compressed index to file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = {
            "k1": self.k1,
            "b": self.b,
            "doc_count": self.doc_count,
            "avg_doc_len": self.avg_doc_len,
            "doc_lens": self.doc_lens,
            "idf_cache": self.idf_cache,
            "inverted_index": {k: v for k, v in self.inverted_index.items()},
            "doc_metadata": self.doc_metadata
        }
        with gzip.open(filepath, "wt", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"Saved BM25 index to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "BM25Index":
        """Loads index from file."""
        print(f"Loading BM25 index from {filepath}...")
        with gzip.open(filepath, "rt", encoding="utf-8") as f:
            data = json.load(f)

        idx = cls(k1=data["k1"], b=data["b"])
        idx.doc_count = data["doc_count"]
        idx.avg_doc_len = data["avg_doc_len"]
        idx.doc_lens = data["doc_lens"]
        idx.idf_cache = data["idf_cache"]
        idx.inverted_index = {k: [tuple(x) for x in v] for k, v in data["inverted_index"].items()}
        idx.doc_metadata = data["doc_metadata"]
        print(f"Loaded BM25 index with {idx.doc_count} docs and {len(idx.idf_cache)} terms.")
        return idx

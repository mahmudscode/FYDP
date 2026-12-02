"""Hybrid retrieval: several search indices fused with Reciprocal Rank Fusion (docs/PIPELINE.md section 2).

Anything with `search(query, k) -> [(Passage, score)]` is an index. Provided here:
  * InMemoryBM25   small pure-Python BM25 (verified KB, pending store, tests, lite mode)
  * HybridRetriever  the fusion + near-duplicate removal
The big compact BM25 over the whole corpus and the Qdrant dense index are Phase 2 (see crag/stores.py).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

from .config import CFG, TIER_WEIGHTS, Config
from .normalize import content_terms, overlap, signature
from .types import Passage


class Index(Protocol):
    def search(self, query: str, k: int) -> List[Tuple[Passage, float]]: ...


class InMemoryBM25:
    def __init__(self, passages: Iterable[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages: List[Passage] = list(passages)
        self.k1, self.b = k1, b
        self._tf = [Counter(content_terms(p.title + " " + p.text)) for p in self.passages]
        self._len = [sum(c.values()) for c in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 1.0
        df: Counter = Counter()
        for c in self._tf:
            df.update(c.keys())
        n = max(1, len(self.passages))
        self._idf: Dict[str, float] = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def __len__(self) -> int:
        return len(self.passages)

    def idf(self, term: str) -> Optional[float]:
        """idf of a stemmed term, or None if no passage in this index contains it."""
        return self._idf.get(term)

    def search(self, query: str, k: int = 10) -> List[Tuple[Passage, float]]:
        terms = content_terms(query, drop_question_words=True)
        scored = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    s += self._idf.get(t, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self._len[i] / self._avg))
            if s > 0:
                scored.append((self.passages[i], s))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


class HybridRetriever:
    """lexical: big lexical indices (top lexical_k each); dense: vector indices (top dense_k); extras: small indices such as the
    verified KB and the pending store (top extra_k). Returns the fused candidates with `score` = RRF score."""

    def __init__(self, lexical: Sequence[Index] = (), dense: Sequence[Index] = (), extras: Sequence[Index] = (), cfg: Config = CFG):
        self.lexical, self.dense, self.extras, self.cfg = list(lexical), list(dense), list(extras), cfg

    def idf(self, term: str) -> Optional[float]:
        """Highest idf of `term` over the indices that can report one; None if none of them has ever seen it."""
        vals = [v for ix in (*self.lexical, *self.extras) if hasattr(ix, "idf") for v in [ix.idf(term)] if v is not None]
        return max(vals) if vals else None

    def retrieve(self, query: str) -> List[Passage]:
        c = self.cfg
        rrf: Dict[str, float] = defaultdict(float)
        docs: Dict[str, Passage] = {}
        for group, k in ((self.lexical, c.lexical_k), (self.dense, c.dense_k), (self.extras, c.extra_k)):
            for ix in group:
                for rank, (p, _s) in enumerate(ix.search(query, k), 1):
                    docs[p.id] = p
                    rrf[p.id] += 1.0 / (c.rrf_k + rank)
        out: List[Passage] = []
        seen: List[set] = []
        for pid, s in sorted(rrf.items(), key=lambda x: -x[1]):
            cand = docs[pid]
            sig = signature(cand.text)
            dup = next((i for i, o in enumerate(seen) if overlap(sig, o) > c.dup_overlap), None)
            if dup is not None:                       # the same text is already in the list (the corpus holds a textbook paragraph several times; the web store may hold a copy of a corpus passage)
                kept = out[dup]
                lead = kept.lead or cand.lead         # whichever copy survives keeps the "lead of an article" mark
                if TIER_WEIGHTS.get(cand.tier, 1.0) > TIER_WEIGHTS.get(kept.tier, 1.0):
                    out[dup] = replace(cand, score=kept.score, lead=lead)      # keep the more trusted copy, at the better rank
                elif lead != kept.lead:
                    out[dup] = replace(kept, lead=lead)
                continue
            seen.append(sig)
            out.append(replace(cand, score=s))
            if len(out) >= max(c.fused_k * 3, c.fused_k):
                break
        return out

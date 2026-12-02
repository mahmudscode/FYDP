"""Big stores (Phase 2 of the roadmap). Interfaces are fixed now so the retriever does not change later.

  * CompactBM25   BM25 over the whole kept corpus (about 1M passages): numpy postings on disk, loaded read-only.  -> TODO Phase 2
  * QdrantDense   dense (+ sparse) search over the curated tiers in a local Qdrant SERVER (embedded mode is for small data only).

QdrantDense is written against the documented qdrant-client API (query_points / upsert) but has NOT been run: qdrant-client is not
installed yet. Check it against the installed version when Phase 2 starts.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Tuple

from .models import BgeM3Encoder
from .types import Passage


class CompactBM25:
    """Phase 2. Same `search(query, k)` interface as InMemoryBM25."""

    def __init__(self, path: str):
        raise NotImplementedError("Phase 2: build the compact index from rag_corpus with crag/ingest_kb.py, then implement the loader here")

    def search(self, query: str, k: int = 50) -> List[Tuple[Passage, float]]:
        raise NotImplementedError


class QdrantDense:
    def __init__(self, collection: str = "bangla_academic_kb", url: str = "http://localhost:6333", encoder: BgeM3Encoder | None = None):
        from qdrant_client import QdrantClient          # lazy: only needed once Phase 2 starts
        self.collection, self.client, self.encoder = collection, QdrantClient(url=url), encoder or BgeM3Encoder()

    def create(self, dim: int = 1024) -> None:
        from qdrant_client.models import Distance, ScalarQuantization, ScalarQuantizationConfig, ScalarType, VectorParams
        self.client.create_collection(self.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                                      quantization_config=ScalarQuantization(scalar=ScalarQuantizationConfig(type=ScalarType.INT8, always_ram=True)))

    def upsert(self, passages: Sequence[Passage], vectors: Sequence[Sequence[float]]) -> None:
        from qdrant_client.models import PointStruct
        pts = [PointStruct(id=i, vector=list(v), payload=p.to_dict()) for i, (p, v) in enumerate(zip(passages, vectors))]
        self.client.upsert(self.collection, points=pts)

    def search(self, query: str, k: int = 50) -> List[Tuple[Passage, float]]:
        vec = self.encoder.encode([query])[0]
        hits = self.client.query_points(self.collection, query=vec, limit=k, with_payload=True).points
        return [(Passage(**{f: h.payload.get(f, "") for f in ("id", "text", "title", "source", "tier", "url", "text_en")}), float(h.score)) for h in hits]


class LocalDense:
    """Small dense index in memory (numpy), for a few hundred to a few thousand passages (the verified KB): no Qdrant server needed.
    Same `search(query, k)` interface. Vectors are cached in `cache_path` (.npz) and rebuilt when the passage ids change."""

    def __init__(self, passages: Sequence[Passage], encoder: BgeM3Encoder | None = None, cache_path: str | None = None):
        import numpy as np
        self.passages, self.encoder = list(passages), encoder or BgeM3Encoder()
        ids = [p.id for p in self.passages]
        vecs = None
        if cache_path and __import__("os").path.exists(cache_path):
            z = np.load(cache_path, allow_pickle=False)
            if list(z["ids"]) == ids:
                vecs = z["vecs"]
        if vecs is None:
            vecs = np.asarray(self.encoder.encode([(p.title + ". " + p.text) for p in self.passages]), dtype="float32")
            if cache_path:
                np.savez(cache_path, ids=np.asarray(ids), vecs=vecs)
        self.vecs = vecs

    def search(self, query: str, k: int = 50) -> List[Tuple[Passage, float]]:
        import numpy as np
        q = np.asarray(self.encoder.encode([query])[0], dtype="float32")
        sims = self.vecs @ q
        top = np.argsort(-sims)[:k]
        return [(self.passages[i], float(sims[i])) for i in top]

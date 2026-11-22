"""Hybrid Retrieval Engine combining Lexical BM25 and Semantic Dense Search.

Merges rankings using Reciprocal Rank Fusion (RRF) and feeds candidates
into the Cross-Encoder Reranker.
"""

from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict
from Rag_llm.src.retrieval.bm25 import BM25Index
from Rag_llm.src.retrieval.dense_faiss import DenseRetriever
from Rag_llm.src.retrieval.reranker import CrossEncoderReranker
from Rag_llm.src.retrieval.term_expander import expand_query_terms

class HybridRetriever:
    def __init__(
        self,
        bm25_index: Optional[BM25Index] = None,
        dense_retriever: Optional[DenseRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        rrf_k: int = 60
    ):
        self.bm25 = bm25_index
        self.dense = dense_retriever
        self.reranker = reranker or CrossEncoderReranker()
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 50,
        expand_terms: bool = True
    ) -> List[Dict[str, Any]]:
        """Executes full hybrid search pipeline."""
        # 1. Expand technical query terms if applicable
        search_query = query
        if expand_terms:
            expansions = expand_query_terms(query)
            if expansions:
                search_query = f"{query} {' '.join(expansions)}"

        # 2. Gather candidates from BM25 and Dense
        bm25_results: List[Tuple[Dict[str, Any], float]] = []
        if self.bm25 is not None:
            bm25_results = self.bm25.search(search_query, top_k=candidate_k)

        dense_results: List[Tuple[Dict[str, Any], float]] = []
        if self.dense is not None:
            dense_results = self.dense.search(search_query, top_k=candidate_k)

        # 3. Reciprocal Rank Fusion (RRF)
        doc_map: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = defaultdict(float)

        for rank, (doc, score) in enumerate(bm25_results, 1):
            doc_id = doc["id"]
            doc_map[doc_id] = doc
            rrf_scores[doc_id] += 1.0 / (self.rrf_k + rank)

        for rank, (doc, score) in enumerate(dense_results, 1):
            doc_id = doc["id"]
            doc_map[doc_id] = doc
            rrf_scores[doc_id] += 1.0 / (self.rrf_k + rank)

        if not rrf_scores:
            return []

        # 4. Sort by fused RRF score
        fused_candidates = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:candidate_k]
        candidate_tuples = [(doc_map[doc_id], score) for doc_id, score in fused_candidates]

        # 5. Cross-Encoder Rerank and Source Weighting
        final_passages = self.reranker.rerank(query, candidate_tuples, top_k=top_k)
        return final_passages

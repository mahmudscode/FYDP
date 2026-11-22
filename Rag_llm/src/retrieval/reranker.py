"""Cross-Encoder reranking and source-aware quality scoring."""

from typing import List, Dict, Any, Tuple, Optional
import os
import torch

# Source-type domain reliability weights
DEFAULT_SOURCE_WEIGHTS: Dict[str, float] = {
    "textbook": 1.20,
    "journal": 1.15,
    "wikipedia": 1.00,
    "wikibooks": 1.00,
    "wikisource": 0.90,
    "news": 0.85,
    "web": 0.70
}

class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.is_available = None

    def _load_model(self):
        if self.is_available is False:
            return
        if self.model is None or self.tokenizer is None:
            try:
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                # Try loading strictly locally first
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name, local_files_only=True)
                self.model.to(self.device)
                self.model.eval()
                self.is_available = True
                print(f"Loaded cross-encoder reranker: {self.model_name} on {self.device}")
            except Exception:
                # Model is not cached locally; use fallback heuristic scoring
                self.is_available = False

    def score_pairs(self, query: str, passages: List[Dict[str, Any]], batch_size: int = 16) -> List[float]:
        """Computes relevance scores for (query, passage) pairs."""
        self._load_model()
        if not self.is_available or self.model is None or self.tokenizer is None:
            # Fallback: neutral base relevance score
            return [1.0] * len(passages)

        try:
            pairs = [[query, f"{p.get('title', '')}: {p.get('text', '')}"] for p in passages]
            scores = []
            with torch.no_grad():
                for i in range(0, len(pairs), batch_size):
                    batch_pairs = pairs[i:i + batch_size]
                    inputs = self.tokenizer(
                        batch_pairs,
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt"
                    ).to(self.device)
                    outputs = self.model(**inputs)
                    batch_scores = outputs.logits.squeeze(-1).tolist()
                    if isinstance(batch_scores, float):
                        batch_scores = [batch_scores]
                    scores.extend(batch_scores)
            return scores
        except Exception:
            return [1.0] * len(passages)

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Dict[str, Any], float]],
        top_k: int = 5,
        min_ocr_quality: float = 0.80,
        source_weights: Optional[Dict[str, float]] = None
    ) -> List[Dict[str, Any]]:
        """Reranks candidates applying cross-encoder, source weights, and OCR gating."""
        if not candidates:
            return []

        weights = source_weights or DEFAULT_SOURCE_WEIGHTS
        passages = [c[0] for c in candidates]
        raw_scores = self.score_pairs(query, passages)

        rescored_passages = []
        for (passage, candidate_score), raw_score in zip(candidates, raw_scores):
            ocr = float(passage.get("ocr_quality", 1.0))
            if ocr < min_ocr_quality:
                continue

            kind = passage.get("kind", "web")
            source_weight = weights.get(kind, 1.0)
            # Combine initial candidate score (e.g. BM25 / RRF) with rerank and source priors
            adjusted_score = candidate_score * raw_score * source_weight * ocr

            passage_copy = dict(passage)
            passage_copy["rerank_score"] = adjusted_score
            passage_copy["raw_rerank_score"] = raw_score
            rescored_passages.append(passage_copy)

        rescored_passages.sort(key=lambda x: x["rerank_score"], reverse=True)
        return rescored_passages[:top_k]

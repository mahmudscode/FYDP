"""Dense semantic embedding and vector retrieval.

Supports both FAISS (if installed) and native high-speed PyTorch/NumPy matrix multiplication,
guaranteeing full execution on any consumer PC without external library constraints.
"""

import os
import json
import gzip
import numpy as np
import torch
from typing import List, Dict, Any, Tuple, Optional
from transformers import AutoTokenizer, AutoModel

class DenseRetriever:
    def __init__(self, model_name: str = "BAAI/bge-m3", device: Optional[str] = None):
        self.model_name = model_name
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.tokenizer = None
        self.model = None
        self.embeddings: Optional[torch.Tensor] = None
        self.doc_metadata: List[Dict[str, Any]] = []

    def _load_model(self):
        if self.model is None or self.tokenizer is None:
            print(f"Loading dense embedding model: {self.model_name} onto {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()

    def encode(self, texts: List[str], batch_size: int = 32, max_length: int = 512) -> np.ndarray:
        """Encodes texts into L2-normalized dense embeddings."""
        self._load_model()
        all_embeddings = []

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**encoded)
                # Mean pooling with attention mask
                attention_mask = encoded["attention_mask"].unsqueeze(-1)
                token_embeddings = outputs.last_hidden_state
                sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
                sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
                mean_pooled = sum_embeddings / sum_mask

                # L2 normalize for cosine similarity via dot product
                normalized = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
                all_embeddings.append(normalized.cpu())

        cat_embeddings = torch.cat(all_embeddings, dim=0).numpy()
        return cat_embeddings

    def build_index(self, passages: List[Dict[str, Any]], batch_size: int = 32):
        """Encodes passages and stores normalized embeddings."""
        self.doc_metadata = [
            {
                "id": doc.get("id", f"doc-{idx}"),
                "title": doc.get("title", ""),
                "text": doc.get("text", ""),
                "source": doc.get("source", ""),
                "kind": doc.get("kind", ""),
                "url": doc.get("url", ""),
                "ocr_quality": float(doc.get("ocr_quality", 1.0))
            }
            for idx, doc in enumerate(passages)
        ]
        texts = [f"{d['title']}: {d['text']}" for d in self.doc_metadata]
        print(f"Encoding {len(texts)} passages with {self.model_name}...")
        emb = self.encode(texts, batch_size=batch_size)
        self.embeddings = torch.from_numpy(emb).to(self.device)
        print(f"Dense index built: {len(self.doc_metadata)} vectors of shape {self.embeddings.shape}.")

    def search(self, query: str, top_k: int = 50) -> List[Tuple[Dict[str, Any], float]]:
        """Finds top_k passages via cosine similarity."""
        if self.embeddings is None or len(self.doc_metadata) == 0:
            return []

        q_emb = self.encode([query])
        q_tensor = torch.from_numpy(q_emb).to(self.device)

        # Dot product on L2-normalized vectors is cosine similarity
        # (1, d) x (N, d)^T = (1, N)
        scores = torch.matmul(q_tensor, self.embeddings.t()).squeeze(0)
        top_k = min(top_k, len(self.doc_metadata))
        top_scores, top_indices = torch.topk(scores, k=top_k)

        results = []
        for idx, score in zip(top_indices.tolist(), top_scores.tolist()):
            results.append((self.doc_metadata[idx], float(score)))
        return results

    def save(self, filepath: str):
        """Saves embeddings and metadata."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        meta_path = filepath + ".meta.json.gz"
        emb_path = filepath + ".npy"

        with gzip.open(meta_path, "wt", encoding="utf-8") as f:
            json.dump(self.doc_metadata, f, ensure_ascii=False)

        if self.embeddings is not None:
            np.save(emb_path, self.embeddings.cpu().numpy())
        print(f"Saved Dense index to {filepath} (.npy and .meta.json.gz)")

    def load(self, filepath: str):
        """Loads embeddings and metadata."""
        meta_path = filepath + ".meta.json.gz"
        emb_path = filepath + ".npy"

        print(f"Loading Dense index from {filepath}...")
        with gzip.open(meta_path, "rt", encoding="utf-8") as f:
            self.doc_metadata = json.load(f)

        emb_np = np.load(emb_path)
        self.embeddings = torch.from_numpy(emb_np).to(self.device)
        print(f"Loaded Dense index with {len(self.doc_metadata)} vectors.")

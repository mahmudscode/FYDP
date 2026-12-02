"""Heavy models behind the small interfaces used elsewhere. All imports are lazy and everything runs on the CPU by default
(only the writer owns the GPU, docs/DEPLOYMENT.md). NOT exercised by the unit tests (they need the model downloads);
first real run is Phase 3 (reranker), Phase 2 (encoder) and Phase 6 (NLI) of the roadmap.
"""
from __future__ import annotations

from typing import Dict, List, Sequence


class BgeReranker:
    """BAAI/bge-reranker-v2-m3 cross-encoder -> probability in [0, 1] (sigmoid of the single logit)."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "cpu", batch_size: int = 16):
        self.model_name, self.device, self.batch_size = model_name, device, batch_size
        self._tok = self._model = None

    def _load(self) -> None:
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device).eval()

    def score_raw(self, query: str, texts: Sequence[str]) -> List[float]:
        """The cross-encoder's logits. Used to ORDER passages: the probability saturates at 1.00 for every passage that is about the topic, the logit still separates them."""
        import torch
        self._load()
        out: List[float] = []
        for i in range(0, len(texts), self.batch_size):
            enc = self._tok([query] * len(texts[i:i + self.batch_size]), list(texts[i:i + self.batch_size]), padding=True, truncation=True,
                            max_length=512, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out += self._model(**enc).logits[:, 0].float().cpu().tolist()
        return out

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        import math
        return [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x)))) for x in self.score_raw(query, texts)]


class HFNLI:
    """Any sequence-classification NLI model whose labels contain 'entail', 'neutral', 'contradict'. The model is chosen in Phase 6
    on the 100-pair hand-labelled Bangla test (docs/VERIFICATION.md); `model_name` is deliberately required."""

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name, self.device = model_name, device
        self._tok = self._model = None
        self._idx: Dict[str, int] = {}

    def _load(self) -> None:
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device).eval()
            for i, name in self._model.config.id2label.items():
                n = name.lower()
                for key, tag in (("entail", "entail"), ("neutral", "neutral"), ("contra", "contradict")):
                    if key in n:
                        self._idx[tag] = int(i)
            missing = {"entail", "neutral", "contradict"} - set(self._idx)
            if missing:
                raise ValueError(f"{self.model_name}: cannot find labels {sorted(missing)} in {self._model.config.id2label}")

    def probs(self, premise: str, hypothesis: str) -> Dict[str, float]:
        import torch
        self._load()
        enc = self._tok(premise, hypothesis, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        with torch.no_grad():
            p = torch.softmax(self._model(**enc).logits[0], dim=-1).float().cpu().tolist()
        return {tag: p[i] for tag, i in self._idx.items()}


class BgeM3Encoder:
    """bge-m3 dense vectors (CLS pooling, L2 normalised), 1024 floats. Used at query time on the CPU; bulk encoding runs on Kaggle (Phase 2).
    The sparse (lexical-weight) head is added in Phase 2 together with the Qdrant collection."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cpu", max_length: int = 512):
        self.model_name, self.device, self.max_length = model_name, device, max_length
        self._tok = self._model = None

    def _load(self) -> None:
        if self._model is None:
            from transformers import AutoModel, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name).to(self.device).eval()

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> List[List[float]]:
        import torch
        self._load()
        out: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            enc = self._tok(list(texts[i:i + batch_size]), padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
            with torch.no_grad():
                cls = self._model(**enc).last_hidden_state[:, 0]
                out += torch.nn.functional.normalize(cls, dim=-1).float().cpu().tolist()
        return out

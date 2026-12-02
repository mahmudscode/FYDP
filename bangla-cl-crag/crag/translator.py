"""English <-> Bangla translation for the web route (docs/PIPELINE.md section 4b).

NLLB-200 runs on the CPU, is loaded only when the web route needs it, and is unloaded after `nllb_idle_seconds` without use
(only the writer owns the GPU). A glossary repairs domain terms the model gets wrong (law -> সূত্র, not আইন).
Not exercised by the unit tests (it needs the 2.6 GB model); tests use fakes with the same two methods.
"""
from __future__ import annotations

import os
import re
import threading
from typing import List, Optional, Protocol, Tuple

from .config import CFG, Config

_BN = "ঀ-৿"
_EN_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_english(text: str) -> List[str]:
    return [s.strip() for s in _EN_SENT.split(text) if s.strip()]


class Translator(Protocol):
    def en_to_bn(self, text: str) -> str: ...
    def bn_to_en(self, words: str, n_best: int = 1) -> List[str]: ...


class Glossary:
    """Tab separated rules: `wrong<TAB>right[<TAB>when-English-regex]`; '#' starts a comment; a first column starting with `re:` is a regex.
    The optional third column limits a fix to passages whose ENGLISH source matches it (লিডার -> লেজার only when the text says 'ledger')."""

    def __init__(self, path: Optional[str] = None):
        self.rules: List[Tuple[re.Pattern, str, Optional[re.Pattern]]] = []
        if path and os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 2:
                    continue
                wrong, right = cols[0].strip(), cols[1].strip()
                when = re.compile(cols[2].strip(), re.I) if len(cols) > 2 and cols[2].strip() else None
                pat = re.compile(wrong[3:]) if wrong.startswith("re:") else re.compile(r"(?<![" + _BN + r"])" + re.escape(wrong))
                self.rules.append((pat, right, when))
        self.rules.sort(key=lambda r: -len(r[0].pattern))      # longer patterns first

    def apply(self, bangla: str, english: str = "") -> str:
        for pat, right, when in self.rules:
            if when is None or when.search(english or ""):
                bangla = pat.sub(right, bangla)
        return bangla


class NLLBTranslator:
    def __init__(self, cfg: Config = CFG, glossary: Optional[Glossary] = None):
        self.cfg = cfg
        self.glossary = glossary or Glossary()
        self._tok = self._model = None
        self._lock = threading.Lock()
        self._timer: Optional[threading.Timer] = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(self.cfg.nllb_model)
        dtype = torch.bfloat16 if self.cfg.nllb_dtype == "bf16" else torch.float32
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.cfg.nllb_model, dtype=dtype).eval()

    def unload(self) -> None:
        with self._lock:
            self._model = self._tok = None
        import gc
        gc.collect()

    def _touch(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = threading.Timer(self.cfg.nllb_idle_seconds, self.unload)
        self._timer.daemon = True
        self._timer.start()

    def _translate(self, sentences: List[str], src: str, tgt: str, max_new_tokens: int = 180, n_best: int = 1) -> List[str]:
        import torch
        out: List[str] = []
        with self._lock:
            self._load()
            self._tok.src_lang = src
            forced = self._tok.convert_tokens_to_ids(tgt)
            for i in range(0, len(sentences), 3):
                enc = self._tok(sentences[i:i + 3], return_tensors="pt", padding=True, truncation=True, max_length=256)
                with torch.no_grad():
                    gen = self._model.generate(**enc, forced_bos_token_id=forced, max_new_tokens=max_new_tokens, num_beams=max(4, n_best), num_return_sequences=n_best)
                out += self._tok.batch_decode(gen, skip_special_tokens=True)
        self._touch()
        return out

    def en_to_bn(self, text: str) -> str:
        sents = split_english(text)
        if not sents:
            return ""
        bn = " ".join(self._translate(sents, "eng_Latn", "ben_Beng"))
        return re.sub(r"\s+", " ", self.glossary.apply(bn, text)).strip()

    def bn_to_en(self, words: str, n_best: int = 1) -> List[str]:
        res = self._translate([words], "ben_Beng", "eng_Latn", max_new_tokens=60, n_best=n_best)
        seen, out = set(), []
        for r in res:
            r = r.strip().rstrip(".")
            if r and r.lower() not in seen:
                seen.add(r.lower()); out.append(r)
        return out

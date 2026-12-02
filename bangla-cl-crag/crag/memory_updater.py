"""The quarantine store `web_pending` (docs/DATA.md). Passages fetched from the web and translated are written HERE and nowhere else.

They are searchable at once (a topic fetched once works offline later) but stay at tier `web_pending` (weight below curated) and are
always shown as unreviewed. Only a person promotes a record (scripts/review_pending.py). Nothing here ever becomes `verified` by itself.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .normalize import clean, overlap, signature, split_sentences
from .retriever import InMemoryBM25
from .types import Passage


class PendingStore:
    def __init__(self, path: str):
        self.path = path
        self._records: List[Dict[str, Any]] = []
        self._index: Optional[InMemoryBM25] = None
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self._records = [json.loads(l) for l in f if l.strip()]

    def __len__(self) -> int:
        return len(self._records)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(clean(text).encode("utf-8")).hexdigest()

    def add(self, passage: Passage, checks: Optional[Dict[str, Any]] = None) -> bool:
        """Append a quarantined record. Returns False if the same text is already stored."""
        key = self._key(passage.text)
        if any(r["key"] == key for r in self._records):
            return False
        rec = dict(asdict(passage), tier="web_pending", status="pending", key=key, fetched_at=time.strftime("%Y-%m-%dT%H:%M:%S"), checks=checks or {})
        self._records.append(rec)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._index = None
        return True

    def add_new(self, passage: Passage, checks: Optional[Dict[str, Any]] = None, known: Sequence[Passage] = (), near: float = 0.8) -> Dict[str, Any]:
        """Store only what is NEW. Compared with every sentence already in the store and in `known` (the local passages found for the question,
        i.e. the knowledge base): a sentence with the same text, or with word 3-gram overlap >= `near`, is not stored again.
        status: duplicate (nothing new, nothing written) | added (all sentences new) | extended (only the new sentences are written, linked to the same url)."""
        seen_sigs = [signature(s) for r in self._records if r.get("status", "pending") != "rejected" for s in split_sentences(r["text"])]
        seen_sigs += [signature(s) for k in known for s in split_sentences(k.text)]
        seen_keys = {clean(s) for r in self._records for s in split_sentences(r["text"])} | {clean(s) for k in known for s in split_sentences(k.text)}
        sents = split_sentences(passage.text)
        fresh = [s for s in sents if clean(s) not in seen_keys and not any(overlap(signature(s), o) >= near for o in seen_sigs if len(o) >= 2)]
        if not fresh:
            return dict(status="duplicate", new_sentences=0, total_sentences=len(sents))
        if len(fresh) == len(sents):
            return dict(status="added" if self.add(passage, checks) else "duplicate", new_sentences=len(fresh), total_sentences=len(sents))
        part = Passage(passage.id + "-x" + self._key(" ".join(fresh))[:6], " ".join(fresh), passage.title, passage.source, "web_pending", passage.url, "")
        ok = self.add(part, dict(checks or {}, extends=passage.id, kept=len(fresh), of=len(sents)))
        return dict(status="extended" if ok else "duplicate", new_sentences=len(fresh) if ok else 0, total_sentences=len(sents))

    def _passages(self) -> List[Passage]:
        return [Passage(r["id"], r["text"], r.get("title", ""), r.get("source", ""), "web_pending", r.get("url", ""), r.get("text_en", ""))
                for r in self._records if r.get("status", "pending") == "pending"]

    def search(self, query: str, k: int = 10) -> List[Tuple[Passage, float]]:
        if self._index is None:
            self._index = InMemoryBM25(self._passages())
        return self._index.search(query, k)

    def records(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        return [r for r in self._records if status is None or r.get("status", "pending") == status]

    def remove_site(self, site: str) -> int:
        """Delete every record that came from `site` (its `source`, e.g. "geeksforgeeks"): to drop a site's text before the project is shared."""
        keep = [r for r in self._records if r.get("source") != site]
        n = len(self._records) - len(keep)
        if n:
            self._records = keep
            with open(self.path, "w", encoding="utf-8") as f:
                for r in keep:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            self._index = None
        return n

    def set_status(self, rec_id: str, status: str) -> bool:
        """status: pending | promoted | rejected. Promoted / rejected records are no longer searched."""
        hit = False
        for r in self._records:
            if r["id"] == rec_id:
                r["status"], hit = status, True
        if hit:
            with open(self.path, "w", encoding="utf-8") as f:
                for r in self._records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            self._index = None
        return hit

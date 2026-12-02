"""Review of an everyday paragraph that was written WITHOUT sources (the model's own memory): a background LLM marks the sentences that are nonsense.

The 8B writer sometimes produces sentences that read like Bangla but mean nothing ("মানুষের চারপাশ ঢেউয়ে আসতে পারে") or state a doubtful exact fact. Nothing looks such text up, so a reviewer reads it and
MARKS bad sentences; it never rewrites and never adds a fact. The pipeline drops the marked sentences and keeps the writer's own wording (if more than half would be dropped the paragraph is kept as it is and
flagged `review_low_quality`). Only sentence numbers that exist are accepted. Off unless CRAG_REVIEW=1 and a provider key exists (same providers as crag/evidence.py); every failure changes nothing.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

from .evidence import EvidenceAgent, make_llm_chain

SYSTEM = (
    "You review a short Bangla paragraph about an everyday topic. A small language model wrote it WITHOUT any sources. List the numbered sentences that are nonsense, ungrammatical, "
    "contradict another sentence, or state a doubtful specific fact (an exact number, date or name). Do not rewrite anything and do not add any fact. "
    "Return ONLY JSON: {\"bad\": [{\"sentence\": <number>, \"reason\": \"<short English reason>\"}]}. Use an empty list when every sentence is fine."
)


class Reviewer:
    def __init__(self, llm: EvidenceAgent):
        self.llm, self.last_error = llm, ""

    def review(self, sentences: Sequence[str]) -> Optional[Dict[str, Any]]:
        """{'bad': [{'sentence': n, 'reason': ...}], 'provider': ...} for the 1-based sentence numbers, or None when no valid answer came."""
        self.last_error = ""
        if not sentences:
            return None
        try:
            text, provider = self.llm.ask_json(SYSTEM, "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sentences)))
            raw = json.loads(text[text.index("{"): text.rindex("}") + 1])
        except Exception as e:                                                  # no key, rate limit, bad JSON
            self.last_error = f"{type(e).__name__}: {str(e)[:150]}"
            return None
        bad: Dict[int, str] = {}
        for b in raw.get("bad", []) if isinstance(raw, dict) and isinstance(raw.get("bad"), list) else []:
            try:
                n = int(b["sentence"])
            except (KeyError, TypeError, ValueError):
                continue
            if 1 <= n <= len(sentences) and n not in bad:
                bad[n] = str(b.get("reason", ""))[:140]
        return dict(bad=[dict(sentence=n, reason=r) for n, r in sorted(bad.items())], provider=provider)


def make_reviewer(llm: Optional[EvidenceAgent] = None) -> Optional[Reviewer]:
    if os.environ.get("CRAG_REVIEW") != "1":
        return None
    llm = llm or make_llm_chain()
    return Reviewer(llm) if llm is not None else None

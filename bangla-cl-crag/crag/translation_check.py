"""Meaning check for a translation: a background LLM reads the English sentence and the Bangla translation and says whether the meaning was kept.

A term list fixes wrong or transliterated words. It cannot fix a sentence that says something else ("inversely proportional" -> "proportional", "state language" -> "capital language",
a name that is not in the English), a sentence that left out the end of the English, or one that was left in English. The checker only JUDGES; it never writes the translation and never
adds anything. The pipeline asks the writer once more with the problem named, keeps the version with fewer problems, and flags what is still wrong.
Off unless CRAG_TRANSCHECK=1 and a provider key exists (same providers as crag/evidence.py; CRAG_DISABLE=transcheck or the page's backend "off" switches it off). Every failure changes nothing.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from .evidence import EvidenceAgent, make_llm_chain

SYSTEM = (
    "You check a translation from English into formal Bangla. You receive the ENGLISH text and the BANGLA translation. You do not translate and you do not rewrite. "
    "Return ONLY JSON: {\"ok\": true or false, \"problems\": [\"<short English description>\", ...]} with at most 3 problems.\n"
    "ok is false when the Bangla: (1) changes the meaning (for example 'inversely proportional' becomes 'proportional', 'state language' becomes 'capital language', 'acidic' becomes 'humid'); "
    "(2) leaves out a fact, a number or the end of the English; (3) adds a name, number or claim that is not in the English; (4) uses a wrong or merely transliterated technical term where a standard Bangla term exists; "
    "(5) is not understandable Bangla; (6) leaves a sentence untranslated in English. Ignore style and word choice that keeps the meaning. Name each problem precisely, quoting the Bangla words involved."
)


class TranslationChecker:
    def __init__(self, llm: EvidenceAgent):
        self.llm, self.last_error = llm, ""
        self._cache: Dict[tuple, Optional[Dict[str, Any]]] = {}

    def check(self, english: str, bangla: str) -> Optional[Dict[str, Any]]:
        """{'ok': bool, 'problems': [str], 'provider': str}, or None when no model gave a valid answer."""
        key = (english.strip(), bangla.strip())
        if key in self._cache:
            return self._cache[key]
        self.last_error = ""
        try:
            text, provider = self.llm.ask_json(SYSTEM, f"ENGLISH: {english.strip()}\nBANGLA: {bangla.strip()}")
            d = json.loads(text[text.index("{"): text.rindex("}") + 1])
            ok = d.get("ok")
            if not isinstance(ok, bool):
                raise ValueError("no boolean ok")
            problems = [str(p).strip()[:200] for p in (d.get("problems") or []) if str(p).strip()][:3]
        except Exception as e:                                                  # no key, rate limit, bad JSON
            self.last_error = f"{type(e).__name__}: {str(e)[:150]}"
            return None
        if not ok and not problems:
            problems = ["the meaning differs from the English"]
        res = dict(ok=ok, problems=[] if ok else problems, provider=provider)
        self._cache[key] = res
        return res


def make_translation_checker(llm: Optional[EvidenceAgent] = None) -> Optional[TranslationChecker]:
    if os.environ.get("CRAG_TRANSCHECK") != "1":
        return None
    llm = llm or make_llm_chain()
    return TranslationChecker(llm) if llm is not None else None

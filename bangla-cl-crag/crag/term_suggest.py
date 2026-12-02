"""Term suggestions for a translation: a background LLM names the standard Bangla term of the technical English words that the term list (kb/terms_expected.tsv) does not cover.

The glossary only helps for the terms on its list (held-out sentences with other terms: 2 of 7). This step asks the backend model once per sentence which technical words are not
covered and for the standard formal Bangla (textbook) term of each. It never translates the sentence. The suggestions are MACHINE-SUGGESTED, not reviewed: they go into the writer's
hint like glossary terms, the pipeline flags the answer `termsuggest` and the page can show them. Validation in code: the English word must occur in the sentence, the Bangla term is at most
4 words of Bangla letters only, at most 4 suggestions, none for a word the glossary already has.
Off unless CRAG_TERMSUGGEST=1 and a provider key exists (CRAG_DISABLE=termsuggest or the page's backend "off" switches it off). Every failure returns [] and changes nothing.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .evidence import EvidenceAgent, make_llm_chain

_BN_ONLY = re.compile(r"^[ঀ-৿‌‍ ]+$")
MAX_TERMS = 4
SYSTEM = (
    "You help translate an English technical sentence into formal Bangla (textbook style). You receive the ENGLISH sentence and a list of KNOWN terms that are already handled. "
    "You do not translate the sentence. Find the technical or scientific terms in the sentence that are NOT in KNOWN and that a Bangla textbook has a standard term for "
    "(skip ordinary words, names and numbers; skip a term that textbooks write only in English or transliterate, such as 'internet' or 'software' only if they are normally transliterated). "
    "Return ONLY JSON: {\"terms\": [{\"en\": \"<the English words exactly as in the sentence>\", \"bn\": \"<the standard Bangla term, 1 to 3 words>\"}]} with at most 4 terms. "
    "If you are not sure of the standard term, leave it out. An empty list is fine."
)


def parse_terms(raw, english: str, known: Sequence[str]) -> List[Tuple[str, str, List[str]]]:
    items = raw.get("terms") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []
    low, kn = (english or "").lower(), {k.lower() for k in known}
    out: List[Tuple[str, str, List[str]]] = []
    for it in items[:MAX_TERMS * 2]:
        try:
            en, bn = re.sub(r"\s+", " ", str(it["en"])).strip(), re.sub(r"\s+", " ", str(it["bn"])).strip()
        except (KeyError, TypeError, AttributeError):
            continue
        if (en and en.lower() in low and en.lower() not in kn and _BN_ONLY.match(bn) and 0 < len(bn.split()) <= 4
                and en.lower() not in [t[0].lower() for t in out]):
            out.append((en, bn, []))
        if len(out) >= MAX_TERMS:
            break
    return out


class TermSuggester:
    def __init__(self, llm: EvidenceAgent):
        self.llm, self.last_error = llm, ""
        self._cache: Dict[tuple, List[Tuple[str, str, List[str]]]] = {}

    def suggest(self, english: str, known: Sequence[str] = ()) -> List[Tuple[str, str, List[str]]]:
        key = (english.strip(), tuple(sorted(known)))
        if key in self._cache:
            return self._cache[key]
        self.last_error = ""
        try:
            text, _ = self.llm.ask_json(SYSTEM, f"ENGLISH: {english.strip()}\nKNOWN: {', '.join(known) or '(none)'}")
            res = parse_terms(json.loads(text[text.index("{"): text.rindex("}") + 1]), english, known)
        except Exception as e:                                                  # no key, rate limit, bad JSON: nothing changes
            self.last_error = f"{type(e).__name__}: {str(e)[:150]}"
            return []
        self._cache[key] = res
        return res


def make_term_suggester(llm: Optional[EvidenceAgent] = None) -> Optional[TermSuggester]:
    if os.environ.get("CRAG_TERMSUGGEST") != "1":
        return None
    llm = llm or make_llm_chain()
    return TermSuggester(llm) if llm is not None else None

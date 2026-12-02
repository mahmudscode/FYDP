"""Search help: when retrieval finds too little, a background LLM names other terms to SEARCH for (docs/PIPELINE.md).

Example: "ডিএনএ-র পূর্ণরূপ কী?" finds no passage that gives the long name. The helper answers with names a search could use:
["ডিঅক্সিরাইবোনিউক্লিক অ্যাসিড", "Deoxyribonucleic acid", "DNA"]. The pipeline retrieves with each term and grades the passages it gets again, against the ORIGINAL question.
The helper never answers the question and never supplies a fact: its output is only a few short search strings (Bangla or English names, article titles), validated here.
Off unless CRAG_SEARCH_HELP=1 and a provider key exists (same providers as crag/evidence.py). Any failure returns an empty list and the pipeline goes on as before.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .evidence import EvidenceAgent, make_llm_chain

MAX_TERMS = 3
SYSTEM = (
    "You help the search of a Bangla encyclopedia and textbook index. A user asked a question and the search found too little. "
    "Return ONLY JSON: {\"terms\": [\"...\", \"...\"]}: up to 3 other search terms for the thing the question is about: its other Bangla names, its English name, "
    "the full name behind an abbreviation, or the likely title of the Bangla or English Wikipedia article. Rules: each term is a NAME or a short phrase of at most 5 words; "
    "never a sentence; never the answer to the question; never a date, number or claim. Put the most likely Bangla term first, then English terms. "
    "Example: question 'ডিএনএ-র পূর্ণরূপ কী?' -> {\"terms\": [\"ডিঅক্সিরাইবোনিউক্লিক অ্যাসিড\", \"Deoxyribonucleic acid\", \"ডিএনএ\"]}"
)


PREMISE_SYSTEM = (
    "A user asked a question about a Bangla encyclopedia topic. If the question ASSUMES that something exists or has a certain count or rank "
    "(for example 'the 70th district of Bangladesh' assumes there are at least 70 districts), return ONE Bangla search question that would check that assumption "
    "(for example 'বাংলাদেশে মোট কয়টি জেলা আছে?'). Return ONLY JSON {\"check\": \"<question>\"}; use an empty string when the question assumes nothing like that. "
    "Never answer the question, never state a fact, a number or a date."
)


def clean_terms(raw: Any, query: str) -> List[str]:
    """The valid terms from the model's JSON, in order, without repeats; at most MAX_TERMS."""
    terms = raw.get("terms") if isinstance(raw, dict) else None
    out: List[str] = []
    qn = query.strip(" .।?\"'")
    for t in terms if isinstance(terms, list) else []:
        t = re.sub(r"\s+", " ", str(t)).strip(" .।?\"'")
        if not 2 <= len(t) <= 60 or len(t.split()) > 5 or re.fullmatch(r"[\d০-৯\W]+", t) or "?" in t or t == qn:
            continue
        if t.lower() not in [o.lower() for o in out]:
            out.append(t)
    return out[:MAX_TERMS]


class SearchHelper:
    def __init__(self, llm: EvidenceAgent):
        self.llm, self.last_error = llm, ""
        self._cache: Dict[str, Any] = {}

    def premise_question(self, query: str) -> str:
        """One Bangla search question that checks what the question assumes (the number of districts for "the 70th district"), or "" when it assumes nothing or the call failed."""
        key = "premise:" + query.strip()
        if key in self._cache:
            return self._cache[key]
        try:
            text, _ = self.llm.ask_json(PREMISE_SYSTEM, f"QUESTION: {query.strip()}")
            q = _premise_question(json.loads(text[text.index("{"): text.rindex("}") + 1]), query)
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {str(e)[:150]}"
            return ""
        self._cache[key] = q
        return q

    def suggest(self, query: str) -> List[str]:
        q = query.strip()
        if q in self._cache:
            return self._cache[q]
        self.last_error = ""
        try:
            text, _ = self.llm.ask_json(SYSTEM, f"QUESTION: {q}")
            terms = clean_terms(json.loads(text[text.index("{"): text.rindex("}") + 1]), q)
        except Exception as e:                                                  # no key, rate limit, bad JSON: no help, the pipeline goes on
            self.last_error = f"{type(e).__name__}: {str(e)[:150]}"
            return []
        self._cache[q] = terms
        return terms


def _premise_question(raw: Any, query: str) -> str:
    q = re.sub(r"\s+", " ", str(raw.get("check", "") if isinstance(raw, dict) else "")).strip()
    return q if 6 <= len(q) <= 120 and re.search(r"[ঀ-৿]", q) and q != query.strip() else ""


def make_search_helper(llm: Optional[EvidenceAgent] = None) -> Optional[SearchHelper]:
    if os.environ.get("CRAG_SEARCH_HELP") != "1":
        return None
    llm = llm or make_llm_chain()
    return SearchHelper(llm) if llm is not None else None

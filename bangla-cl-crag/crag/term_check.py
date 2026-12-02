"""Glossary check for the document route (translate / rewrite).

fix_terms:       repairs known wrong words (kb/term_fixes.tsv, same format as the web translator's Glossary: a fix can depend on the English source).
expected_terms:  the English technical terms found in the user's text, with their preferred formal Bangla term (kb/terms_expected.tsv).
hint:            those terms as a line for the writer's instruction ("পরিভাষা: hypotenuse = অতিভুজ; ...").
missing_of:      which of them the translation does not use (the preferred term or an accepted alternative).
missing_terms:   the preferred Bangla terms that are missing (kept for the older callers).

kb/terms_expected.tsv:  english-regex <TAB> preferred Bangla term <TAB> accepted alternatives separated by | (optional).
"""
from __future__ import annotations

import os
import re
from typing import List, Tuple

from .normalize import match_form
from .translator import Glossary

_KB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kb")
_FIXES = _EXPECTED = None
Term = Tuple[str, str, List[str]]                      # (the English words as written in the text, preferred Bangla, accepted alternatives)


def _glossary() -> Glossary:
    global _FIXES
    if _FIXES is None:
        _FIXES = Glossary(os.path.join(_KB, "term_fixes.tsv"))
    return _FIXES


def _expected() -> List[Tuple[re.Pattern, str, List[str]]]:
    global _EXPECTED
    if _EXPECTED is None:
        _EXPECTED = []
        path = os.path.join(_KB, "terms_expected.tsv")
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                cols = line.rstrip("\n").split("\t")
                if line.strip() and not line.lstrip().startswith("#") and len(cols) >= 2:
                    alts = [a.strip() for a in cols[2].split("|") if a.strip()] if len(cols) > 2 else []
                    _EXPECTED.append((re.compile(cols[0].strip(), re.I), cols[1].strip(), alts))
    return _EXPECTED


def fix_terms(bangla: str, english: str) -> str:
    return _glossary().apply(bangla, english)


def expected_terms(english: str) -> List[Term]:
    """Every expected term in `english`, in the order of the text; where two terms overlap the longer one wins ("relational database" beats "database")."""
    found = []
    for pat, bn, alts in _expected():
        for m in pat.finditer(english or ""):
            found.append((m.start(), m.end(), m.group(0).lower(), bn, alts))
    found.sort(key=lambda f: (-(f[1] - f[0]), f[0]))
    taken, out = [], []
    for s, e, en, bn, alts in found:
        if all(e <= ts or s >= te for ts, te in taken):
            taken.append((s, e)); out.append((s, en, bn, alts))
    out.sort()
    seen, result = set(), []
    for _, en, bn, alts in out:
        if bn not in seen:                                  # one entry per Bangla term, even if the English word occurs twice
            seen.add(bn); result.append((en, bn, alts))
    return result


def hint(terms: List[Term]) -> str:
    return ("পরিভাষা: " + "; ".join(f"{en} = {bn}" for en, bn, _ in terms) + "।") if terms else ""


def missing_of(terms: List[Term], bangla: str) -> List[Term]:
    text = match_form(bangla or "")
    return [t for t in terms if not any(match_form(form) in text for form in [t[1]] + t[2])]


def missing_terms(bangla: str, english: str) -> List[str]:
    """The preferred terms that are missing, in the order of kb/terms_expected.tsv (the order older callers and tests rely on)."""
    miss = {bn for _, bn, _ in missing_of(expected_terms(english), bangla)}
    out = []
    for _, bn, _ in _expected():
        if bn in miss and bn not in out:
            out.append(bn)
    return out

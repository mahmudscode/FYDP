"""Post-generation verification (docs/VERIFICATION.md). Every sentence must pass:
  V1 format   valid [n] citation, no Latin words that the source does not contain, no repeated sentence
  V2 facts    numbers and enough of the content words also appear in the cited strip(s)
  V3 meaning  NLI: the cited strip (the ENGLISH original if the source was translated) must entail the sentence
Failing sentences are dropped. A reranker is NOT used here: it measures relevance, so a contradicting sentence would pass.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

from .config import CFG, Config
from .grader import TIME_QUESTION, YEAR
from .normalize import clean, content_terms, formula_tokens, latin_tokens, numbers_in, split_sentences, to_bn_digits, to_en_digits
from .types import Strip

_CITE = re.compile(r"\[([0-9০-৯]+)\]")
NOTE_RE = re.compile(r"সম্পর্কে প্রদত্ত উৎসগুলোতে তথ্য পাওয়া যায়নি।?\s*$")        # the fixed note for the part of a question the sources do not cover


class NLI(Protocol):
    def probs(self, premise: str, hypothesis: str) -> Dict[str, float]:
        """{'entail': p, 'neutral': p, 'contradict': p}"""


@dataclass
class VerifyResult:
    text: str                                   # the sentences that passed, joined
    kept: List[str] = field(default_factory=list)
    dropped: List[Tuple[str, List[str]]] = field(default_factory=list)     # (sentence, reasons)
    mode: str = "lexical"                       # 'nli' when the NLI layer was used
    ok: bool = False                            # at least one sentence passed

    @property
    def n_total(self) -> int:
        return len(self.kept) + len(self.dropped)


def parse_sentence(sentence: str) -> Tuple[str, List[int]]:
    ids = [int(to_en_digits(m)) for m in _CITE.findall(sentence)]
    plain = clean(_CITE.sub("", sentence))
    return re.sub(r"^[০-৯0-9]+\s*[।.)]\s*", "", plain), ids          # a list number such as "১।" is not a fact of the sentence


def check_format(plain: str, ids: List[int], n_sources: int, source_text: str) -> List[str]:
    reasons = []
    if not ids:
        reasons.append("no citation")
    elif any(i < 1 or i > n_sources for i in ids):
        reasons.append("citation number does not exist")
    src_lower = source_text.lower()
    leaked = [t for t in latin_tokens(plain) if not (t.isupper() and len(t) <= 6) and t.lower() not in src_lower]
    if leaked:
        reasons.append("English words not in the source: " + ", ".join(leaked[:3]))
    return reasons


def check_facts(plain: str, source_text: str, cfg: Config, lead_in: bool = False) -> List[str]:
    reasons = []
    missing = sorted(numbers_in(plain) - numbers_in(source_text))
    if missing:
        reasons.append("numbers not in the source: " + ", ".join(missing))
    absent = sorted(formula_tokens(plain) - formula_tokens(source_text))
    if absent:
        reasons.append("formula symbols not in the source: " + " ".join(absent))
    terms = content_terms(plain)
    if terms and not lead_in:                                   # a line that introduces a list ("... নিম্নরূপ:") makes no claim of its own
        have = set(content_terms(source_text))
        support = sum(t in have for t in terms) / len(terms)
        if support < cfg.min_term_support:
            reasons.append(f"only {support:.0%} of the words are in the source")
    return reasons


def verify_answer(answer: str, strips: Sequence[Strip], nli: Optional[NLI] = None, cfg: Config = CFG) -> VerifyResult:
    res = VerifyResult("", mode="nli" if nli is not None else "lexical")
    seen = set()
    for sent in split_sentences(answer):
        plain, ids = parse_sentence(sent)
        if not plain:
            continue
        if NOTE_RE.search(plain):                          # honest "no information" note: kept as it is
            res.kept.append(sent)
            continue
        cited = [strips[i - 1] for i in ids if 1 <= i <= len(strips)]
        pool = cited or list(strips)
        source_text = " ".join(s.text + " " + s.text_en for s in pool)
        reasons = check_format(plain, ids, len(strips), source_text)
        if plain in seen:
            reasons.append("repeated sentence")
        seen.add(plain)
        reasons += check_facts(plain, source_text, cfg, lead_in=sent.rstrip().endswith(":"))      # always: the pipeline tells "wrong form" from "not in the sources" by these reasons
        if not reasons and nli is not None and cited:
            premise = " ".join(s.text_en or s.text for s in cited)       # English original when the source was translated
            p = nli.probs(premise, plain)
            if p.get("entail", 0.0) < cfg.nli_entail or p.get("contradict", 0.0) >= cfg.nli_contra:
                reasons.append(f"meaning not supported (entail {p.get('entail', 0):.2f}, contradict {p.get('contradict', 0):.2f})")
        if reasons:
            res.dropped.append((sent, reasons))
        else:
            res.kept.append(sent)
    res.text = " ".join(res.kept)
    res.ok = bool(res.kept)
    return res


def extractive_answer(query: str, strips: Sequence[Strip]) -> Optional[str]:
    """The source sentence that shares most content words with the question, quoted with its citation. None if nothing overlaps."""
    q = set(content_terms(query, drop_question_words=True))
    best, best_score = None, 0.0
    for i, s in enumerate(strips, 1):
        for sent in split_sentences(s.text):
            t = set(content_terms(sent))
            score = len(q & t) / len(q) if q else 0.0
            if score and TIME_QUESTION.search(query) and YEAR.search(sent):
                score += 0.5                                  # a "when" question is answered by a sentence with a year
            if score > best_score:
                best, best_score = f"{sent} [{to_bn_digits(str(i))}]", score
    return best

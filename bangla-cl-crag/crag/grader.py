"""The retrieval grader: CORRECT / AMBIGUOUS / INCORRECT (docs/PIPELINE.md section 3).

Signals: best reranker probability p, word coverage c (share of the question's content words found in the best passage),
and for "X কী?" questions a definition check (does a retrieved sentence actually define X?).

Rule (starting values, calibrated in Phase 3):
  INCORRECT  p < p_min,  or  c < cov_floor and p < p_strong
  CORRECT    definition ok and ((p >= p_strong and c >= cov_floor) or (p >= p_min and c >= cov_min))
             a verified-KB passage with p >= verified_p and c >= verified_cov is CORRECT at once
  AMBIGUOUS  everything else (evidence exists but fails a test, e.g. a look-alike word: p high, c low)
"""
from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Callable, List, Optional, Protocol, Sequence

from .config import CFG, TIER_WEIGHTS, Config
from .normalize import QUESTION_WORDS, content_terms, split_sentences, stem, words
from .types import AMBIGUOUS, CORRECT, INCORRECT, Grade, Passage


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        """Probability in [0, 1] that each text answers the query."""


class LexicalReranker:
    """Degraded mode / tests: coverage-based probability, capped below p_strong so it can never claim certainty."""
    cap = 0.79

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        q = set(content_terms(query, drop_question_words=True))
        out = []
        for t in texts:
            ts = set(content_terms(t))
            out.append(min(self.cap, 0.8 * len(q & ts) / len(q)) if q else 0.0)
        return out


_DEF_Q = re.compile(r"(কী|কি)\s*[?।]?\s*$|কাকে বলে|বলতে কী বোঝায়|কী বোঝায়")
_DEF_PATTERN = re.compile(r"(হলো|হল|হচ্ছে|বলা হয়|বোঝায়|অর্থ)")


def is_definition_question(query: str) -> bool:
    return bool(_DEF_Q.search(query)) and "পার্থক্য" not in query


def asked_terms(query: str) -> List[str]:
    return [stem(w) for w in words(query) if w not in QUESTION_WORDS and len(w) >= 2 and not w.isdigit()]


def question_coverage(query: str, text: str) -> float:
    q = set(content_terms(query, drop_question_words=True))
    if not q:
        return 0.0
    return len(q & set(content_terms(text))) / len(q)


def title_names_the_topic(query: str, passages: Sequence[Passage], max_extra: int = 1) -> bool:
    """True if a passage comes from an article (or entry) whose TITLE is the asked topic: every asked word is in the title and the title adds at most
    `max_extra` words. Event and period articles ("পলাশীর যুদ্ধ", "বঙ্গভঙ্গ (১৯০৫)") never start with an "X হলো ..." sentence, so for them the title identity
    replaces the defining-sentence test; a look-alike title ("ডিএনএস" for "ডিএনএ") still fails it."""
    terms = set(asked_terms(query))
    if not terms:
        return False
    for p in passages:
        title = re.sub(r"\([^)]*\)\s*$", "", p.title or "")
        have = {stem(w) for w in words(title)}
        if have and terms <= have and len(have - terms) <= max_extra:
            return True
    return False


def defining_sentence(query: str, passages: Sequence[Passage]) -> Optional[str]:
    """First sentence that mentions every asked term near its start and has a defining verb, else None."""
    terms = asked_terms(query)
    if not terms:
        return None
    for p in passages:
        for s in split_sentences(p.text):
            head = {stem(w) for w in words(s)[:14]}
            if all(t in head for t in terms) and _DEF_PATTERN.search(s):
                return s
    return None


IdfFn = Callable[[str], Optional[float]]


def missing_key_terms(query: str, text: str, idf: Optional[IdfFn], cfg: Config = CFG) -> List[str]:
    """Rare question words absent from `text`. A word is rare ('key') if its idf in the index is >= cfg.key_idf or the index has never seen it.
    This stops a near-miss: 'কোয়ান্টাম এনট্যাঙ্গলমেন্ট ...' must not be answered from a passage that only shares 'কোয়ান্টাম'."""
    if idf is None:
        return []
    have = set(content_terms(text))
    out = []
    for t in dict.fromkeys(content_terms(query, drop_question_words=True)):
        v = idf(t)
        if (v is None or v >= cfg.key_idf) and t not in have:
            out.append(t)
    return out


TIME_QUESTION = re.compile(r"(কবে|কখন|কত সালে|কত সাল\b|কোন সালে|কোন সনে|কোন বছর|কত খ্রিস্টাব্দে)")
YEAR = re.compile(r"(?<![০-৯0-9])(?:[১২][০-৯]{3}|[12][0-9]{3})(?![০-৯0-9])")


def order_bonus(query: str, p: Passage) -> float:
    """A multiplier that only changes the ORDER of passages (the thresholds use the reranker's own p): a passage from an article whose title is the asked topic
    x1.25; the lead passage of such an article for a definition question x1.2; a passage with a year for a "when" question x1.15. General rules, not tied to any topic."""
    b = 1.0
    if title_names_the_topic(query, [p]):
        b *= 1.25
    if p.lead and is_definition_question(query):
        b *= 1.2
    if TIME_QUESTION.search(query) and YEAR.search(p.text):
        b *= 1.15
    return b


def grade(query: str, candidates: Sequence[Passage], reranker: Reranker, cfg: Config = CFG, idf: Optional[IdfFn] = None) -> Grade:
    if not candidates:
        return Grade(INCORRECT, reason="no candidates")                    # nothing retrieved at all
    texts = [c.text for c in candidates]
    logits = reranker.score_raw(query, texts) if hasattr(reranker, "score_raw") else None
    raw = [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x)))) for x in logits] if logits is not None else reranker.score(query, texts)
    if logits is not None:       # a real cross-encoder: order by the logit (it does not saturate) plus the log of the trust weight and the order bonuses, which are only tie-breakers here
        scored = [replace(c, score=x + math.log(TIER_WEIGHTS.get(c.tier, 1.0)) + math.log(order_bonus(query, c))) for c, x in zip(candidates, logits)]
    else:
        scored = [replace(c, score=p * TIER_WEIGHTS.get(c.tier, 1.0) * order_bonus(query, c)) for c, p in zip(candidates, raw)]
    pairs = sorted(zip(scored, raw), key=lambda x: -x[0].score)[: cfg.fused_k]
    ranked = [c for c, _ in pairs]
    best, p_top = pairs[0]
    cov = question_coverage(query, best.text)
    missing = missing_key_terms(query, best.text, idf, cfg)

    strong = [c for c, p in pairs if c.tier == "verified" and p >= cfg.verified_p and question_coverage(query, c.text) >= cfg.verified_cov
              and not missing_key_terms(query, c.text, idf, cfg)][: cfg.max_verified_sources]
    if strong:
        return Grade(CORRECT, p_top=p_top, coverage=cov, verified_hit=True, strong=strong, ranked=ranked, reason="verified KB passage matches strongly")

    def_ok: Optional[bool] = None
    if is_definition_question(query):
        def_ok = defining_sentence(query, ranked[:5]) is not None or title_names_the_topic(query, ranked[:5])

    if p_top < cfg.p_min or (cov < cfg.cov_floor and p_top < cfg.p_strong):
        return Grade(INCORRECT, p_top=p_top, coverage=cov, definition_ok=def_ok, key_missing=missing, ranked=ranked,
                     reason=f"p={p_top:.2f}, coverage={cov:.2f}: the evidence does not match the question")
    # A strong cross-encoder score (>= p_strong) overrides the two lexical vetoes below (a rare question word that the passage lacks, no "X হলো ..." sentence): they were
    # written for the word-overlap stand-in, which is capped below p_strong, so its behaviour does not change. The cross-encoder reads meaning, so "pH" for "পিএইচ",
    # "উনসত্তর" for "ঊনসত্তর" or a passage that answers without the exact word do not veto it. The coverage floor still applies.
    strong = p_top >= cfg.p_strong and cov >= cfg.cov_min
    if missing and not strong:
        return Grade(AMBIGUOUS, p_top=p_top, coverage=cov, definition_ok=def_ok, key_missing=missing, ranked=ranked,
                     reason="the evidence lacks key word(s) of the question: " + ", ".join(missing))
    if (def_ok is not False or strong) and ((p_top >= cfg.p_strong and cov >= cfg.cov_floor) or (p_top >= cfg.p_min and cov >= cfg.cov_min)):
        return Grade(CORRECT, p_top=p_top, coverage=cov, definition_ok=def_ok, key_missing=missing, ranked=ranked, reason="evidence matches" + (" (strong reranker score; question words not in the top passage: " + ", ".join(missing) + ")" if missing else ""))
    why = "no retrieved sentence defines the asked term" if def_ok is False else f"p={p_top:.2f}, coverage={cov:.2f}: partial match"
    return Grade(AMBIGUOUS, p_top=p_top, coverage=cov, definition_ok=def_ok, ranked=ranked, reason=why)

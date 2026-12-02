"""Knowledge refinement: keep only the best sentences of the best passages (docs/PIPELINE.md section 4a).

Why: textbook passages are long and OCR-noisy, and Bangla costs about 6.5 tokens per word on Qwen3 in a 4096-token window.
Output is a list of Strip, one per source (at most 3), sentences in their original order, ready for the prompt builder.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

from .config import CFG, Config
from .grader import Reranker, defining_sentence, is_definition_question
from .normalize import content_terms, split_sentences, words
from .types import Passage, Strip


def refine(query: str, ranked: Sequence[Passage], reranker: Reranker, cfg: Config = CFG) -> List[Strip]:
    if not ranked:
        return []
    sources = list(ranked[: cfg.max_sources])          # the caller passes Grade.strong when a verified passage matched strongly

    items: List[Tuple[int, int, str]] = []                     # (source index, sentence index, text)
    for pi, p in enumerate(sources):
        for si, s in enumerate(split_sentences(p.text)):
            items.append((pi, si, s))
    if not items:
        return []
    scorer = reranker.score_raw if hasattr(reranker, "score_raw") else reranker.score        # the logit does not saturate at 1.00 like the probability
    scores = scorer(query, [t for _, _, t in items])
    chosen = set()
    for pi in range(len(sources)):                              # every source keeps its best sentence
        own = [(sc, k) for k, ((i, _, _), sc) in enumerate(zip(items, scores)) if i == pi]
        if own:
            chosen.add(max(own)[1])
    if is_definition_question(query):                           # and the defining sentence is never lost
        d = defining_sentence(query, sources)
        if d is not None:
            chosen.update(k for k, (_, _, t) in enumerate(items) if t == d)
    for _, k in sorted(((sc, k) for k, sc in enumerate(scores)), reverse=True):
        if len(chosen) >= cfg.max_strips:
            break
        chosen.add(k)

    strips: List[Strip] = []
    for pi, p in enumerate(sources):
        ks = sorted((k for k in chosen if items[k][0] == pi), key=lambda k: items[k][1])
        if not ks:
            continue
        strips.append(Strip(p.id, " ".join(items[k][2] for k in ks), p.tier, p.title, p.url, p.text_en, max(scores[k] for k in ks)))
    return strips


PRONOUNS = {"তিনি", "তিনিই", "তাঁর", "তার", "তাকে", "তাঁকে", "এটি", "এটা", "সে", "তাঁরা", "তারা"}


def drop_dangling(query: str, strips: List[Strip]) -> List[Strip]:
    """Drop the sentences that say "he / it ..." without naming the question's subject, when they come from a passage about something else.

    "রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?" retrieved a passage about C. V. Raman, whose sentence "অবশেষে তিনি ১৯৩০ সালে পদার্থবিজ্ঞানে নোবেল পুরস্কার লাভ করেন"
    was read as being about Tagore. A passage is "about something else" when it has a title that does not contain the question's subject and its first sentence does not name it either.
    A biography of the right person (the subject is in its title or first sentence) keeps its "he" sentences. Nothing is dropped when it would leave no strips."""
    q = content_terms(query, drop_question_words=True)
    if not q:
        return strips
    subject = q[0]                                                               # the question's leading word is its subject ("রবীন্দ্রনাথ", "পানির")
    kept: List[Strip] = []
    for s in strips:
        sents = split_sentences(s.text)
        other = bool(s.title) and subject not in content_terms(s.title) and bool(sents) and subject not in content_terms(sents[0])
        if other:
            sents = [x for x in sents if subject in content_terms(x) or not (PRONOUNS & set(words(x)))]
        if sents:
            kept.append(s if len(sents) == len(split_sentences(s.text)) else replace(s, text=" ".join(sents)))
    return kept or strips

"""Outline step for long essays: a background LLM reads the retrieved passages about the topic and plans the sections the evidence can support.

It replaces the fixed list of aspects (সংজ্ঞা, কার্যপদ্ধতি, প্রকারভেদ, ...) by headings that fit the topic. It returns, for each section, a heading and a Bangla SEARCH question; it
never writes text and never supplies a fact. Each section is then written by the normal pipeline (crag/orchestrator.write_long -> pipeline._answer), so every section gets its own
retrieval, its own quote selection (the evidence agent, quotes checked in code), its own writer pass and its own verifier. A planned section whose question finds no evidence is skipped,
exactly as before. Validation here: 2 to 6 sections, a Bangla heading of at most 5 words, a Bangla question of at most 160 characters that names the topic, and at least one real source number.
Off unless CRAG_OUTLINE=1 and a provider key exists. Any failure returns None and write_long uses the fixed aspects.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .evidence import EvidenceAgent, make_llm_chain
from .types import Passage

_BN = re.compile(r"[ঀ-৿]")
MAX_SECTIONS = 8
PASSAGE_CHARS = 500
SYSTEM = (
    "You plan the sections of a formal Bangla academic text. You receive a TOPIC, a target length and numbered SOURCE passages (Bangla) found for the topic. "
    "You do not write the text and you state no fact. Return ONLY JSON: {\"sections\": [{\"heading\": \"<Bangla heading, 1 to 4 words>\", "
    "\"question\": \"<one Bangla question that a search for this section would use>\", \"sources\": [<numbers of the passages that support this section>]}]}.\n"
    "Rules:\n"
    "1. Plan enough distinct, non-overlapping sections to reach the target length (each grounded section averages about 50 Bangla words, so a 300-word essay needs 6 to 7 sections; never fewer than 3). The first section defines or introduces the topic.\n"
    "2. Propose a section ONLY if at least one SOURCE passage supports it. Do not propose sections the sources cannot support. Every section must be an aspect of the TOPIC itself (what it is, its parts, types, history, causes, mechanism, effects, uses, limitations). "
    "Do NOT propose a section about a different subject that is merely related or mentions the topic (for example a separate technology, person or event), and no generic headings that do not fit the topic.\n"
    "3. Each question names the topic and the aspect, for example 'ব্লকচেইনের প্রকারভেদ কী কী?'. Copy the topic exactly as given.\n"
    "4. Headings and questions are in Bangla. No facts, dates or numbers in them."
)


def parse_outline(raw: Any, topic: str, n_sources: int) -> Optional[List[Tuple[str, str]]]:
    secs = raw.get("sections") if isinstance(raw, dict) else None
    if not isinstance(secs, list):
        return None
    out: List[Tuple[str, str]] = []
    head = topic.split()[0] if topic.split() else topic
    for s in secs[:MAX_SECTIONS]:
        try:
            heading, q = re.sub(r"\s+", " ", str(s["heading"])).strip(), re.sub(r"\s+", " ", str(s["question"])).strip()
            srcs = [int(x) for x in s.get("sources", [])]
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if (_BN.search(heading) and 0 < len(heading.split()) <= 5 and _BN.search(q) and len(q) <= 160 and head in q
                and any(1 <= x <= n_sources for x in srcs) and heading not in [h for h, _ in out]):
            out.append((heading, q))
    return out if len(out) >= 2 else None


class OutlineAgent:
    def __init__(self, llm: EvidenceAgent):
        self.llm, self.last_error = llm, ""

    def plan(self, topic: str, words: int, passages: Sequence[Passage]) -> Optional[List[Tuple[str, str]]]:
        self.last_error = ""
        if not passages:
            return None
        sources = "\n".join(f"[{i + 1}] {p.text[:PASSAGE_CHARS]}" for i, p in enumerate(passages))
        want_secs = min(MAX_SECTIONS, max(3, round(words / 50)))
        try:
            text, _ = self.llm.ask_json(SYSTEM, f"TOPIC: {topic}\nTARGET LENGTH: about {words} words (aim for {want_secs} distinct sections)\n\nSOURCES:\n{sources}")
            return parse_outline(json.loads(text[text.index("{"): text.rindex("}") + 1]), topic, len(passages))
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {str(e)[:150]}"
            return None


def make_outline_agent(llm: Optional[EvidenceAgent] = None) -> Optional[OutlineAgent]:
    if os.environ.get("CRAG_OUTLINE") != "1":
        return None
    llm = llm or make_llm_chain()
    return OutlineAgent(llm) if llm is not None else None

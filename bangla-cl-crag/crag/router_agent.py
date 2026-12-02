"""The router agent: a background LLM that is GIVEN the router's rules and classifies a request the same way the rules do (docs/PIPELINE.md section 1).

CRAG_ROUTER_AGENT = off (default) | shadow | fallback
  shadow    runs on every short request, records what it would choose next to the rule's choice and changes nothing (to measure how often the two agree)
  fallback  acts only when no rule matched (router `default=True`); a rule that matched is never overridden
It chooses only among qa | long | write | chat (the kinds that need no text splitting) and says `document` when it thinks the request hands over a text; `document` is
recorded, never acted on (the rules do the splitting of instruction and text). Every answer is validated in code (crag/planner.parse_plan: for `long` a topic that is
really in the request and a length 150..1200); anything else is ignored and the strict `qa` route stays. Requests longer than MAX_CHARS are never sent (pasted documents stay local).
It never writes an answer and never supplies a fact. Same providers and keys as crag/evidence.py.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from .evidence import EvidenceAgent
from .planner import parse_plan

MAX_CHARS = 400
LABELS = ("qa", "long", "write", "chat", "document")

SYSTEM = (
    "You classify one request to a Bangla academic-writing assistant. Follow the routing rules below exactly; they are the rules of the existing rule-based router. "
    "Do not answer the request and do not state any fact.\n"
    "Return ONLY JSON: {\"kind\": \"qa|long|write|chat|document\", \"topic\": \"<topic copied from the request, or empty>\", \"words\": <number or 0>}.\n"
    "RULES\n"
    "- chat: only a greeting, thanks or small talk (হ্যালো, সালাম, ধন্যবাদ, শুভ সকাল, কেমন আছেন).\n"
    "- long: the user asks to WRITE a text about a topic and states a length of 150 words or more (৩০০ শব্দের প্রবন্ধ, চারশ শব্দে লিখুন, 500 words). "
    "topic = the subject copied EXACTLY from the request, without the length or the verb. words = the stated number. A length below 150 is not long.\n"
    "- write: the user asks to WRITE a short everyday piece (one paragraph, a letter, an application, a story, a dialogue, a short essay) with no stated length of 150 or more.\n"
    "- document: the request itself CONTAINS a passage that the user wants translated, rewritten in formal Bangla, corrected or summarised (an instruction plus a pasted text, or a bare English paragraph). topic empty.\n"
    "- qa: everything else: a question, or a request to explain, define, describe or compare something. This is the safe default when unsure.\n"
    "Words such as সারসংক্ষেপ, অনুবাদ, পুনর্লিখন, শুদ্ধ করুন point to document only when a passage to work on is present in the request.\n"
    "EXAMPLES (request -> answer)\n"
    "ফোটোসিনথেসিস কী? -> {\"kind\": \"qa\", \"topic\": \"\", \"words\": 0}\n"
    "তাপগতিবিদ্যার প্রথম সূত্র বুঝিয়ে বলুন -> {\"kind\": \"qa\", \"topic\": \"\", \"words\": 0}\n"
    "সৌরশক্তি নিয়ে ৩৫০ শব্দের প্রবন্ধ লিখুন -> {\"kind\": \"long\", \"topic\": \"সৌরশক্তি\", \"words\": 350}\n"
    "বৃষ্টির দিন নিয়ে একটি অনুচ্ছেদ লিখুন -> {\"kind\": \"write\", \"topic\": \"\", \"words\": 0}\n"
    "ছুটির জন্য প্রধান শিক্ষককে একটি আবেদনপত্র লিখুন -> {\"kind\": \"write\", \"topic\": \"\", \"words\": 0}\n"
    "শুভ সকাল -> {\"kind\": \"chat\", \"topic\": \"\", \"words\": 0}\n"
    "প্রমিত বাংলায় রূপান্তর করুন: আমি কাল ভার্সিটি যাবো কিন্তু ক্লাস নাও হতে পারে -> {\"kind\": \"document\", \"topic\": \"\", \"words\": 0}"
)


class RouterAgent:
    def __init__(self, mode: str = "shadow", llm: Optional[EvidenceAgent] = None):
        self.mode, self.llm = mode, llm or EvidenceAgent()
        self.last_error = ""

    def classify(self, query: str) -> Optional[Dict[str, Any]]:
        """{'kind': ..., 'provider': ...} (plus topic and words for long) or None when it was not asked (too long) or gave no valid answer."""
        self.last_error = ""
        q = query.strip()
        if not q or len(q) > MAX_CHARS:
            return None
        try:
            text, provider = self.llm.ask_json(SYSTEM, q)
            d = json.loads(text[text.index("{"): text.rindex("}") + 1])
        except Exception as e:                                                  # no key, network, bad JSON
            self.last_error = f"{type(e).__name__}: {str(e)[:150]}"
            return None
        kind = d.get("kind")
        if kind == "document":
            return dict(kind="document", provider=provider)
        plan = parse_plan(json.dumps(d, ensure_ascii=False), q) if kind in ("qa", "long", "write", "chat") else None
        return dict(plan, provider=provider) if plan else None


def make_router_agent(llm: Optional[EvidenceAgent] = None) -> Optional[RouterAgent]:
    mode = os.environ.get("CRAG_ROUTER_AGENT", "off")
    if mode not in ("shadow", "fallback"):
        return None
    llm = llm or (EvidenceAgent() if any(os.environ.get(k) for k in ("GEMINI_API_KEY", "GROQ_API_KEY")) else None)
    return RouterAgent(mode, llm) if llm is not None else None

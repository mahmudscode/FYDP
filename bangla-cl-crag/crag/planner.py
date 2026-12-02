"""The planner: lets the writer model read a request the rules did not recognise and say what kind of task it is.

Off by default (`CRAG_PLANNER=1` turns it on). It runs ONLY when no rule matched (router `default=True`), never overrides a rule, and can pick only
from a small safe set: question, long text (topic + length), everyday writing, or chat. Anything else, a malformed answer, a model error or a topic
that does not appear in the request all fall back to `qa`, the strictest route (retrieval, grading, verification, refusal). The plan never contains
facts and never decides what an answer says: it only chooses the route. The 06q model was trained to write, not to classify, so this is expected to
be unreliable until a small planner stage is trained (data from the v6 family labels); `tests/` and `data/eval/router_paraphrases.tsv` measure it.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from .config import CFG, Config
from .generator import LLM, LLMError, render_chatml
from .normalize import to_en_digits

KINDS = ("qa", "long", "write", "chat")
INSTRUCTION = ("নিচের অনুরোধটি পড়ে শুধু একটি JSON লিখুন, অন্য কিছু নয়। ফরম্যাট: {\"kind\": \"qa|long|write|chat\", \"topic\": \"বিষয়\", \"words\": সংখ্যা}। "
               "qa = প্রশ্ন বা কোনো বিষয় ব্যাখ্যা; long = কোনো বিষয়ে নির্দিষ্ট শব্দসংখ্যার দীর্ঘ লেখা; write = সাধারণ বিষয়ে ছোট অনুচ্ছেদ বা চিঠি; chat = শুভেচ্ছা বা ধন্যবাদ। "
               "বিষয় অনুরোধের শব্দ থেকেই নিন। অনুরোধ: ")


def parse_plan(text: str, query: str) -> Optional[Dict[str, Any]]:
    """The model's answer as a validated plan, or None. Checks: valid JSON, a known kind, and for `long` a topic that is really in the request and a length 150..1200."""
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    kind = d.get("kind")
    if kind not in KINDS:
        return None
    if kind == "long":
        topic = str(d.get("topic", "")).strip()
        try:
            words = int(to_en_digits(str(d.get("words", ""))))
        except ValueError:
            return None
        if not topic or topic not in query or not 150 <= words <= 1200:
            return None
        return dict(kind="long", topic=topic, words=words)
    return dict(kind=kind)


def plan_request(query: str, llm: LLM, cfg: Config = CFG) -> Optional[Dict[str, Any]]:
    try:
        raw = llm.generate(render_chatml(INSTRUCTION + query.strip()), 0.0, 80, cfg.repeat_penalty)
    except LLMError:
        return None
    return parse_plan(raw, query)


def apply_plan(task: Dict[str, str], plan: Optional[Dict[str, Any]], query: str) -> Dict[str, Any]:
    """Turn a valid plan into a task. `write` and `chat` must still look like it (a short request; the canned replies need a greeting)."""
    if not plan or plan["kind"] == "qa":
        return task
    if plan["kind"] == "long":
        return dict(kind="long", instruction=query, input="", topic=plan["topic"], words=plan["words"])
    if plan["kind"] == "write":
        return dict(kind="write", instruction=query, input="")
    return task                                                      # chat needs a rule-recognised greeting (canned reply): never invent one

"""The query agent: a background LLM (Groq or Claude API) that reads an English or mixed-language request and says what it is and how to search for it.

Why: the index and the KB are Bangla. An English request ("What is DNA?") finds nothing, and a long English sentence can be mistaken for a document to
translate. The agent turns the request into (intent, Bangla topic, Bangla search question, style note). It NEVER supplies facts and never writes the
answer: retrieval, the grader, the writer and the verifier work exactly as before, on the Bangla question it returns.

Job 1, the vocabulary: the agent is given the topic NAMES of kb/topics.tsv (no facts) and must choose the matching name (momentum -> ভরবেগ, force -> বল), so the
search uses the words the index really contains instead of a transliteration or a near word (momentum -> মোমেন্টাম, force -> শক্তি). It writes its own
term only when nothing in the list fits, and the plan says which case it was (`matched`).
Job 4, a plan that can be checked: JSON-schema output where the model supports it, a fallback to plain JSON mode, one retry, and a validation of every field.

Privacy: only the text of the user's request is sent (plus the fixed topic-name list). No source passage, KB row or answer is. Off unless CRAG_AGENT=1 and a key is available.
Safety: every failure (no key, network, timeout, refusal, invalid JSON, a plan that does not validate) returns None and the pipeline keeps its old behaviour.

    CRAG_AGENT=1                          switch on
    CRAG_AGENT_PROVIDER=groq|anthropic    default groq
    GROQ_API_KEY=...                      (groq)       never stored in code
    ANTHROPIC_API_KEY=...                 (anthropic)  or `ant auth login`
    CRAG_AGENT_MODEL=...                  default llama-3.3-70b-versatile (groq) / claude-opus-5-5 (anthropic); if the key cannot use it, the first usable model of PREFERRED
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple

INTENTS = ("explain", "write", "long", "translate_text", "summarise_text", "chat")
_BN = re.compile(r"[ঀ-৿]")
_LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
DEFAULT_TOPICS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kb", "topics.tsv")


def load_vocab(path: str = DEFAULT_TOPICS) -> Tuple[Dict[str, List[str]], Set[str]]:
    """({domain: [topic names]}, the set of every name and alias) from kb/topics.tsv. Names only: the file holds no facts. Empty when the file is missing."""
    by_domain: Dict[str, List[str]] = {}
    allowed: Set[str] = set()
    if path and os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t") + ["", ""]
            domain, name, aliases = cols[0], cols[1].strip(), cols[2]
            if name:
                by_domain.setdefault(domain, []).append(name)
                allowed.add(name)
                allowed.update(a.strip() for a in aliases.split("|") if a.strip())
    return by_domain, allowed


def vocab_block(by_domain: Dict[str, List[str]]) -> str:
    if not by_domain:
        return ""
    lines = [f"{d}: " + ", ".join(names) for d, names in by_domain.items()]
    return ("\nKNOWN TOPIC NAMES (the Bangla names used by the search index, by subject):\n" + "\n".join(lines) + "\n")


SYSTEM = (
    "You read a user's request to a Bangla academic-writing assistant and return a JSON routing plan. You do NOT answer the request and you do not state facts.\n"
    "Fields:\n"
    "- intent: explain (a question or a request to explain / define / describe a topic), write (a short paragraph or essay about a topic), "
    "long (a text of a stated length of 150 or more words about a topic), translate_text (the request CONTAINS a passage that must be translated or rewritten), "
    "summarise_text (the request CONTAINS a passage to shorten), chat (greeting or thanks).\n"
    "- matched_topic: if the subject of the request is in the KNOWN TOPIC NAMES list, copy that name EXACTLY, choosing the MOST SPECIFIC name that fits and choosing by meaning (a request about the atomic number of oxygen is about the element, not the general topic 'পরমাণু'; for example 'momentum' is ভরবেগ, 'force' is বল, "
    "'energy' is শক্তি; never choose a name that only shares a word). If no name fits, an empty string.\n"
    "- topic_bn: the subject in standard Bangla as written in Bangla textbooks and Wikipedia. When matched_topic is set, topic_bn is the same name. "
    "Never transliterate an English term letter by letter when a Bangla textbook term exists. Empty for chat, translate_text and summarise_text.\n"
    "- query_bn: one short Bangla question to search Bangla Wikipedia and textbooks, using topic_bn and KEEPING the specific thing the user asked about "
    "(a unit, a formula, a definition, a law, a full form, a time complexity, an atomic number): 'What is the unit of force?' -> 'বলের একক কী?', "
    "'What is the atomic number of oxygen?' -> 'অক্সিজেনের পারমাণবিক সংখ্যা কত?', 'What is momentum?' -> 'ভরবেগ কী?'. Never reduce a specific question to a bare '<topic> কী?'. "
    "Empty for chat, translate_text and summarise_text.\n"
    "- aliases: other Bangla or English names of the topic that a search could also use (at most 4).\n"
    "- words: the requested length in words for intent long, otherwise 0.\n"
    "- style: the requested register or audience, as a short English phrase ('formal academic', 'for an undergraduate student'), or an empty string.\n"
    "Use only the words of the request for the topic. Never add a fact, a date or a number."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": list(INTENTS)},
        "matched_topic": {"type": "string"},
        "topic_bn": {"type": "string"},
        "query_bn": {"type": "string"},
        "aliases": {"type": "array", "items": {"type": "string"}},
        "words": {"type": "integer"},
        "style": {"type": "string"},
    },
    "required": ["intent", "matched_topic", "topic_bn", "query_bn", "aliases", "words", "style"],
    "additionalProperties": False,
}

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_FORMAT = ("\nReturn ONLY a JSON object with exactly these keys: intent, matched_topic, topic_bn, query_bn, aliases, words, style. "
               "Example: {\"intent\": \"explain\", \"matched_topic\": \"ভরবেগ\", \"topic_bn\": \"ভরবেগ\", \"query_bn\": \"ভরবেগ কী?\", \"aliases\": [\"momentum\"], \"words\": 0, \"style\": \"formal academic\"}")


def needs_agent(query: str) -> bool:
    """Only requests that are mostly English (3 or more English words) are sent: a Bangla request, even with one term like "TCP/IP কী?", is handled by the rules, with no network call."""
    return len(_LATIN_WORD.findall(query)) >= 3


def effective_request(plan: Dict[str, Any]) -> Optional[str]:
    """The Bangla request the pipeline should answer instead of the English one, or None to keep the user's text (a text to translate or shorten, a greeting)."""
    if plan["intent"] in ("explain", "write"):
        return plan["query_bn"]
    if plan["intent"] == "long":
        return f"{plan['topic_bn']} সম্পর্কে {plan['words']} শব্দের প্রবন্ধ লিখুন।"
    return None


def validate(plan: Any, query: str, allowed: Optional[Set[str]] = None) -> Optional[Dict[str, Any]]:
    """The agent's plan as a safe plan, or None. A plan that needs a search question must give a Bangla one; `long` needs a length in range.
    `allowed`: the topic names and aliases of the vocabulary. A matched_topic that is not exactly one of them is dropped (the model made it up); one that is
    becomes the topic, and the search question is made to contain it."""
    if not isinstance(plan, dict) or plan.get("intent") not in INTENTS:
        return None
    intent = plan["intent"]
    out: Dict[str, Any] = dict(intent=intent, style=str(plan.get("style", ""))[:80])
    if intent in ("explain", "write", "long"):
        topic, q = str(plan.get("topic_bn", "")).strip(), str(plan.get("query_bn", "")).strip()
        matched = str(plan.get("matched_topic", "")).strip()
        if allowed and matched and matched in allowed:
            if matched not in q:
                q = f"{q} ({matched})" if q else f"{matched} কী?"
            topic = matched
        else:
            matched = ""
        if not (_BN.search(topic) and _BN.search(q)) or len(topic.split()) > 8 or len(q) > 160:
            return None
        out.update(matched=bool(matched), topic_bn=topic, query_bn=q, aliases=[str(a)[:60] for a in (plan.get("aliases") or [])][:4])
        if intent == "long":
            try:
                words = int(plan.get("words", 0))
            except (TypeError, ValueError):
                return None
            if not 150 <= words <= 1200:
                return None
            out["words"] = words
    return out


class QueryAgent:
    # models that take response_format json_schema on Groq; the others (and any 400 from it) use plain JSON mode
    SCHEMA_MODELS = ("openai/gpt-oss", "meta-llama/llama-4")
    PREFERRED = ("llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant", "qwen/qwen3-32b", "meta-llama/llama-4-scout-17b-16e-instruct")

    def __init__(self, client=None, model: Optional[str] = None, timeout: float = 20.0, provider: Optional[str] = None, transport=None, topics_path: Optional[str] = DEFAULT_TOPICS):
        self.provider = provider or os.environ.get("CRAG_AGENT_PROVIDER", "groq")
        default = "llama-3.3-70b-versatile" if self.provider == "groq" else "claude-opus-5-5"
        self.model = model or os.environ.get("CRAG_AGENT_MODEL", default)
        self.timeout = timeout
        self._client = client
        self.last_error = ""
        self._transport = transport                                                      # tests: callable(url, headers, body) -> dict
        self._model_checked = False
        by_domain, self.allowed = load_vocab(topics_path or "")
        self.system = SYSTEM + vocab_block(by_domain)

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(timeout=self.timeout, max_retries=1)     # key from ANTHROPIC_API_KEY or an `ant auth login` profile
        return self._client

    def plan(self, query: str) -> Optional[Dict[str, Any]]:
        self.last_error = ""
        try:
            return _cached(self, query.strip())
        except Exception as e:                                                         # no key, network, timeout, refusal, bad JSON: the pipeline goes on without the agent
            self.last_error = f"{type(e).__name__}: {str(e)[:160]}"                   # shown in the result so a failing agent is not silent; never contains the key
            return None

    def _call(self, query: str) -> Optional[Dict[str, Any]]:
        last = ""
        for attempt in range(2):                                                       # Job 4: one retry when the reply is not a valid plan; the retry uses the other JSON mode
            text = self._groq(query, attempt) if self.provider == "groq" else self._anthropic(query)
            try:
                plan = validate(json.loads(text), query, self.allowed) if text else None
            except ValueError:
                plan = None
            if plan is not None:
                return plan
            last = (text or "")[:120]
        raise ValueError("the plan was refused or did not pass validation: " + " ".join(last.split()))

    def _post(self, url: str, body: Optional[Dict[str, Any]], key: str) -> Dict[str, Any]:
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "bangla-cl-crag/0.1"}
        if self._transport is not None:
            return self._transport(url, headers, body)
        req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode("utf-8"), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:                                           # keep Groq's own explanation ("model not found", "invalid key", ...); it never contains the key
            detail = ""
            try:
                detail = json.loads(e.read().decode("utf-8")).get("error", {}).get("message", "")
            except Exception:
                pass
            raise RuntimeError(f"HTTP {e.code} {detail}"[:200]) from e

    def _pick_model(self, key: str) -> None:
        """The configured model, if the key can use it; else the first of PREFERRED that it can; else the first chat model it lists."""
        if self._model_checked:
            return
        self._model_checked = True
        ids = [m.get("id", "") for m in self._post(GROQ_URL.replace("/chat/completions", "/models"), None, key).get("data", [])]
        if self.model in ids or not ids:
            return
        chat = [i for i in ids if not any(x in i for x in ("whisper", "tts", "guard", "playai", "distil-whisper", "embed"))]
        self.model = next((m for m in self.PREFERRED if m in chat), chat[0] if chat else self.model)

    def _groq_body(self, query: str, mode: str) -> Dict[str, Any]:
        body: Dict[str, Any] = dict(model=self.model, temperature=0, max_tokens=400,
                                    messages=[{"role": "system", "content": self.system + GROQ_FORMAT}, {"role": "user", "content": query}])
        if "gpt-oss" in self.model:                                                     # a reasoning model: its thinking counts against max_tokens, so keep it short and leave room for the JSON
            body.update(reasoning_effort="low", max_tokens=1500)
        body["response_format"] = ({"type": "json_schema", "json_schema": {"name": "plan", "strict": True, "schema": SCHEMA}} if mode == "schema" else {"type": "json_object"})
        return body

    def _groq(self, query: str, attempt: int = 0) -> str:
        key = os.environ.get("GROQ_API_KEY", "")
        if not key and self._transport is None:
            raise RuntimeError("GROQ_API_KEY is not set")
        if self._transport is None:
            self._pick_model(key)
        modes = ["json", "schema"] if self.model.startswith(self.SCHEMA_MODELS) else ["json"]
        modes = modes[attempt:] + modes[:attempt] if attempt < len(modes) else modes     # the retry starts with the other mode
        err: Optional[Exception] = None
        for mode in modes:                                                              # a 400 from one mode falls back to the other
            for wait in (0, 6):                                                         # a 429 (tokens per minute) waits a few seconds, once
                try:
                    if wait:
                        time.sleep(wait)
                    return self._post(GROQ_URL, self._groq_body(query, mode), key)["choices"][0]["message"]["content"]
                except RuntimeError as e:
                    err = e
                    if "HTTP 429" in str(e) and not wait:
                        continue
                    if "HTTP 400" not in str(e):
                        raise
                    break
        raise err  # type: ignore[misc]

    def _anthropic(self, query: str) -> str:
        resp = self.client.messages.create(
            model=self.model, max_tokens=1024, system=self.system,
            messages=[{"role": "user", "content": query}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        )
        if resp.stop_reason == "refusal":
            return ""
        return next((b.text for b in resp.content if b.type == "text"), "")


@lru_cache(maxsize=256)
def _cached(agent: QueryAgent, query: str) -> Optional[Dict[str, Any]]:
    return agent._call(query)


def make_agent() -> Optional[QueryAgent]:
    return QueryAgent() if os.environ.get("CRAG_AGENT") == "1" else None

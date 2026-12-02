"""The evidence agent: a background LLM (free-tier API) that reads the retrieved passages and picks the sentences that answer the question.

It sits between `refine` and the writer. It does not answer and it must not use its own knowledge: it returns QUOTES. Every quote is checked in code
against the passage it names (word for word, after joiner and vowel-length normalisation); a quote that is not really in the passage is dropped. The writer
then sees only the verified quotes as its `উৎস:` block, so the prompt format the model was trained on is unchanged.

What it adds over the rule-based pipeline: it can see that a passage is about another person or thing (`insufficient`) and that the question assumes
something the sources do not support (`false_premise`, e.g. a "science Nobel" for a literature laureate).

Providers (OpenAI-compatible chat endpoints, tried in order; a rate limit, a server error or a bad reply falls through to the next one):
    GEMINI_API_KEY   Google AI Studio free tier, models CRAG_EVIDENCE_MODELS (comma list, see GEMINI_MODELS below)
    GROQ_API_KEY     Groq free tier, models CRAG_EVIDENCE_GROQ_MODELS (default openai/gpt-oss-120b, then openai/gpt-oss-20b)
Keys are read from the environment only (the git-ignored `.env` is loaded by app.py / crag.config) and never logged or stored.
Privacy: only the question and the retrieved public passages are sent. Uploaded documents never are (`docs_only` mode skips this stage).
Off unless CRAG_EVIDENCE=1. Every failure returns None and the pipeline goes on exactly as before.
"""
from __future__ import annotations

import contextvars
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .normalize import match_form, numbers_in, stem, words
from .types import Strip

BACKENDS = ("auto", "gemini", "gpt-oss", "off")
BACKEND: contextvars.ContextVar = contextvars.ContextVar("crag_backend", default="auto")      # chosen per request (the page's toggle); auto = every provider in order


def current_backend() -> str:
    return BACKEND.get()


VERDICTS = ("answerable", "false_premise", "insufficient")
MAX_FACTS = 4
MAX_FACTS_PARAGRAPH = 6
PARAGRAPH_HINT = ("\nThe user wants a PARAGRAPH, not a one-line answer. Give 4 to 6 quotes (rule 3's limit of 4 is raised to 6) that cover different aspects: what it is, "
                  "how it works, what it is used for. Most important first.")
MAX_PASSAGE_CHARS = 900

SYSTEM = (
    "You are the evidence checker of a Bangla academic writing assistant. You receive a QUESTION and numbered SOURCE passages (Bangla). "
    "You do NOT answer the question and you never use your own knowledge: you only select what the sources say.\n"
    "Return ONLY a JSON object: {\"verdict\": \"answerable|false_premise|insufficient\", \"facts\": [{\"source\": <number>, \"quote\": \"<text>\"}], \"correction\": \"<Bangla, only for false_premise>\", \"rejected\": [{\"source\": <number>, \"reason\": \"<short English reason>\"}], \"note\": \"<one short English sentence>\"}.\n"
    "Rules:\n"
    "1. A quote is copied EXACTLY, character for character, from ONE source: one or two whole sentences. Never edit, translate, shorten inside a sentence, or join two sources.\n"
    "2. Use a source only if its main subject is the very person, thing or event the question asks about. A passage about something else that merely mentions it does not count as a whole, but it may still contain ONE SENTENCE that is about the question's subject: quote that sentence (and only that one), not the rest of the passage.\n"
    "3. verdict answerable: the quotes answer the question. Give 2 to 4 quotes, the most direct first. Always include the sentence that contains the specific thing asked for (the date, number, name, unit, full form or definition). "
    "If a source also has a sentence that names the topic and gives its context, include it too, so that the reader sees the answer in its setting.\n"
    "4. verdict false_premise: the question assumes something that the sources contradict (for example it asks when a person won a prize in a field in which the sources say they did not). "
    "Give the quotes that show the real situation; one of them must state the real field, date or fact that corrects the question. "
    "Also when the question asks for the N-th item of something (the 70th district) and the sources say that fewer than N exist (64 districts), the verdict is false_premise and one quote must state the real count.\n"
    "5. verdict insufficient: no source answers the question, or only passages about other subjects were retrieved. facts is an empty list.\n"
    "6. rejected: list every source you did NOT use because it is about a different person, thing or event than the question asks about, or because it does not answer the question, with a short reason such as 'about C. V. Raman, not Tagore'. Do not list a source you used.\n"
    "7. correction (only when the verdict is false_premise, otherwise an empty string): one or two sentences of formal Bangla that first say what the question wrongly assumes and then say what the sources really say, for example 'রবীন্দ্রনাথ ঠাকুর বিজ্ঞানে নোবেল পুরস্কার পাননি; তিনি ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার পেয়েছিলেন।'. "
    "Use ONLY the words and numbers of the question and of your quotes, plus negation words (না, নি, নয়) and linking words. No new fact, name or number.\n"
    "8. If a source states the answer in a damaged way (broken symbols), still quote it exactly as written; do not repair it."
)

Transport = Callable[[str, Dict[str, str], Dict[str, Any]], Dict[str, Any]]


@dataclass
class Provider:
    name: str
    url: str
    key_env: str
    model: str
    extra: Dict[str, Any] = field(default_factory=dict)


GROQ_MODELS = "openai/gpt-oss-120b,openai/gpt-oss-20b"                                  # GPT-OSS on Groq (its own quota, separate from Google's)
GEMINI_MODELS = "gemini-3.6-flash,gemini-3.5-flash,gemini-3-flash-preview,gemini-3.5-flash-lite,gemini-3.1-flash-lite"      # tried in this order; checked on 2026-11-25 (gemini-2.5-flash is closed to new accounts, the newest flash models were overloaded)


def default_providers() -> List[Provider]:
    gemini = [Provider("gemini:" + m.strip(), "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY", m.strip(), dict(reasoning_effort="low"))
              for m in os.environ.get("CRAG_EVIDENCE_MODELS", GEMINI_MODELS).split(",") if m.strip()]
    groq = [Provider("groq:" + m.strip(), "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", m.strip(), dict(reasoning_effort="low"))
            for m in os.environ.get("CRAG_EVIDENCE_GROQ_MODELS", GROQ_MODELS).split(",") if m.strip()]
    return gemini + groq


@dataclass
class Evidence:
    verdict: str
    strips: List[Strip]
    note: str = ""
    provider: str = ""
    kept: int = 0
    dropped: List[str] = field(default_factory=list)       # quotes that were not found in their passage
    correction: str = ""                                  # the agent's Bangla correction of a false premise (checked by `correction_ok` before it is used)
    rejected: List[Dict[str, Any]] = field(default_factory=list)      # sources the agent did not use, with its reason: [{"source": n, "reason": "..."}]

    def summary(self) -> Dict[str, Any]:
        return dict(verdict=self.verdict, note=self.note[:200], provider=self.provider, kept=self.kept, dropped=len(self.dropped))


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", match_form(text))


def quote_in(quote: str, passage: str) -> bool:
    """The quote occurs in the passage, ignoring spaces, joiners and long/short vowel spelling. Too short a quote (under 12 characters) never counts."""
    q = _compact(quote)
    return len(q) >= 12 and q in _compact(passage)


def build_user(query: str, strips: Sequence[Strip], hint: str = "") -> str:
    sources = "\n".join(f"[{i + 1}] {s.text[:MAX_PASSAGE_CHARS]}" for i, s in enumerate(strips))
    return f"QUESTION: {query.strip()}{hint}\n\nSOURCES:\n{sources}"


def parse_reply(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(d, dict) or d.get("verdict") not in VERDICTS or not isinstance(d.get("facts", []), list):
        return None
    return d


LINKING = {stem(w) for w in ("প্রশ্ন প্রশ্নটি ধরে নেয় উৎস উৎসে উৎসগুলো উৎসগুলোতে সূত্র সূত্রগুলোতে দেখা যায় মেলে কিন্তু বরং তবে আসলে বলা হয়েছে "
                                    "পেয়েছেন পেয়েছিলেন পান পায় লাভ করেন করেছেন তিনি তিনিই নেই আছে মোট তাই এবং অথচ ভুল ধারণা ধারণাটি সঠিক অনুযায়ী অনুসারে তথ্য বিষয়টি").split()}      # linking and meta words: they carry no fact


def correction_ok(correction: str, quotes: str, question: str) -> bool:
    """A correction may be shown only if it adds nothing: every number is in the quotes or the question, and at most a quarter of its words (negations and short linking words aside) are new."""
    c = re.sub(r"\s+", " ", correction or "").strip()
    if not 10 <= len(c) <= 400 or not re.search(r"[ঀ-৿]", c):
        return False
    if numbers_in(c) - numbers_in(quotes + " " + question):
        return False
    pool = {stem(w) for w in words(quotes + " " + question)}
    new = [w for w in words(c) if stem(w) not in pool and stem(w) not in LINKING and len(w) > 2 and not w.endswith(("নি", "না", "নয়"))]
    return len(new) <= max(2, 0.25 * len(words(c)))


def clean_rejected(raw: Any, n_sources: int) -> List[Dict[str, Any]]:
    """The agent's rejected sources as [{source, reason}], only real source numbers, one entry each, a short reason."""
    out: Dict[int, str] = {}
    for r in raw if isinstance(raw, list) else []:
        try:
            n, reason = int(r["source"]), re.sub(r"\s+", " ", str(r.get("reason", ""))).strip()[:140]
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if 1 <= n <= n_sources and n not in out:
            out[n] = reason
    return [dict(source=n, reason=r) for n, r in sorted(out.items())]


def verified_strips(facts: Sequence[Any], strips: Sequence[Strip], max_facts: int = MAX_FACTS) -> Tuple[List[Strip], List[str]]:
    """The strips rebuilt from the quotes that really are in their passages, in the order of first use; and the quotes that were not."""
    by_src: Dict[int, List[str]] = {}
    bad: List[str] = []
    for f in list(facts)[:max_facts]:
        try:
            n, quote = int(f["source"]), str(f["quote"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if 1 <= n <= len(strips) and quote_in(quote, strips[n - 1].text):
            if quote not in by_src.setdefault(n, []):
                by_src[n].append(quote)
        else:
            bad.append(quote[:80])
    out = []
    for n, quotes in by_src.items():
        s = strips[n - 1]
        out.append(Strip(passage_id=s.passage_id, text=" ".join(quotes), tier=s.tier, title=s.title, url=s.url, text_en=s.text_en, score=s.score))
    return out, bad


def retry_seconds(msg: str) -> Optional[float]:
    """How long a rate-limit message says to wait: Gemini "retry in 12.3s", Groq "try again in 1m23.4s" / "6.5s" / "250ms", or a Retry-After header. None when it says nothing."""
    m = re.search(r"retry-after=([0-9.]+)", msg)
    if m:
        return float(m.group(1))
    m = re.search(r"(?:retry|try again) in (?:(\d+)m)?\s*([0-9.]+)(ms|s)?", msg)
    if not m:
        return None
    secs = float(m.group(2)) / (1000.0 if m.group(3) == "ms" else 1.0)
    return secs + (60.0 * int(m.group(1)) if m.group(1) else 0.0)


class EvidenceAgent:
    def __init__(self, providers: Optional[Sequence[Provider]] = None, transport: Optional[Transport] = None, timeout: float = 12.0):
        self.providers = list(providers) if providers is not None else default_providers()
        self._transport, self.timeout = transport, timeout
        self.last_error = ""
        self._cache: Dict[Tuple[str, str, Tuple[str, ...]], Optional[Evidence]] = {}
        self._cool: Dict[str, float] = {}                              # provider name -> time until which it is skipped (after a rate limit)
        self.stats: Dict[str, int] = {}                                # "<provider>: <reason>" -> how many times (why a backend step failed; shown by health())

    def _active(self) -> List[Provider]:
        """The providers for this request: all of them (auto), only Gemini, only GPT-OSS on Groq."""
        b = current_backend()
        if b == "gemini":
            return [p for p in self.providers if p.name.startswith("gemini")]
        if b == "gpt-oss":
            return [p for p in self.providers if p.name.startswith("groq")]
        return self.providers

    # -- transport ----------------------------------------------------------------------------------------------------
    def _post(self, p: Provider, body: Dict[str, Any], key: str) -> Dict[str, Any]:
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "bangla-cl-crag/0.1"}
        if self._transport is not None:
            return self._transport(p.url, headers, body)
        req = urllib.request.Request(p.url, data=json.dumps(body).encode("utf-8"), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = str(json.loads(e.read().decode("utf-8")).get("error", {}).get("message", ""))
            except Exception:
                pass
            ra = e.headers.get("retry-after") if getattr(e, "headers", None) else None
            raise RuntimeError(f"HTTP {e.code} {detail}"[:190] + (f" [retry-after={ra}]" if ra else "")) from e

    MAX_WAIT = 20.0                                                   # a rate limit that clears within this many seconds is waited out (once) instead of failing the step

    def _count(self, p: Provider, reason: str) -> None:
        k = f"{p.name}: {reason}"
        self.stats[k] = self.stats.get(k, 0) + 1

    def _post_waiting(self, p: Provider, body: Dict[str, Any], key: str) -> Dict[str, Any]:
        """One request; on a rate limit (HTTP 429) that says it clears within MAX_WAIT seconds, wait that long and ask once more. The Groq free tier allows 8000 tokens a minute, so a burst of
        evidence calls hits it for a few seconds; before, that put the model in a 60 s cooldown and every step in that minute failed."""
        try:
            return self._post(p, body, key)
        except RuntimeError as e:
            wait = retry_seconds(str(e)) if "HTTP 429" in str(e) else None
            if wait is None or wait > self.MAX_WAIT:
                raise
            self._count(p, f"429 waited {wait:.0f}s")
            time.sleep(wait + 0.5)
            return self._post(p, body, key)

    def health(self) -> Dict[str, Any]:
        """Failure counts per provider and reason since the start, and the providers that are in cooldown now."""
        now = time.time()
        return dict(failures=dict(self.stats), cooling={k: round(v - now) for k, v in self._cool.items() if v > now})

    def _ask(self, p: Provider, user: str, system: str = SYSTEM) -> str:
        key = os.environ.get(p.key_env, "")
        if not key and self._transport is None:
            raise RuntimeError(f"{p.key_env} is not set")
        if time.time() < self._cool.get(p.name, 0.0):
            raise RuntimeError("skipped: rate-limited a moment ago")
        body: Dict[str, Any] = dict(model=p.model, temperature=0, max_tokens=1800, response_format={"type": "json_object"},
                                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **p.extra)
        try:
            resp = self._post_waiting(p, body, key)
        except TimeoutError:                                          # no answer in time: skip this model for a while
            self._cool[p.name] = time.time() + 45.0
            self._count(p, "timeout")
            raise
        except RuntimeError as e:
            if "HTTP 400" in str(e) and p.extra:                      # the provider rejects an optional parameter: ask again without it
                body = {k: v for k, v in body.items() if k not in p.extra}
                resp = self._post(p, body, key)
            else:
                if "HTTP 503" in str(e):                              # overloaded: skip it for a short while
                    self._cool[p.name] = time.time() + 30.0
                if "HTTP 429" in str(e):                              # still limited after the short wait: skip this model for as long as it says (at most 90 s)
                    self._cool[p.name] = time.time() + min(90.0, (retry_seconds(str(e)) or 60.0) + 1)
                m = str(e)
                self._count(p, ("429 daily token limit" if "per day" in m else "429 per-minute limit" if "per minute" in m else "429 rate limit") if "HTTP 429" in m else (m[:12].strip() or "error"))
                raise
        used = (resp.get("usage") or {}).get("total_tokens")
        if isinstance(used, int):                                     # the free tiers limit tokens per day (Groq: 200000 per model), so count them
            self.stats[f"{p.name}: tokens used"] = self.stats.get(f"{p.name}: tokens used", 0) + used
            self.stats[f"{p.name}: calls ok"] = self.stats.get(f"{p.name}: calls ok", 0) + 1
        return resp["choices"][0]["message"]["content"] or ""

    def ask_json(self, system: str, user: str) -> Tuple[str, str]:
        """(reply text, provider name) from the first provider that answers; raises RuntimeError with every provider's error when none does. Used by the router agent."""
        errors = []
        for p in self._active():
            try:
                return self._ask(p, user, system), p.name
            except Exception as e:
                errors.append(f"{p.name}: {type(e).__name__}: {str(e)[:100]}")
        raise RuntimeError("; ".join(errors))

    # -- the stage ----------------------------------------------------------------------------------------------------
    def select(self, query: str, strips: Sequence[Strip], tag: str = "", paragraph: bool = False, target_words: Optional[int] = None) -> Optional[Evidence]:
        """None when no provider gave a valid reply (the pipeline then goes on without the agent)."""
        key = (current_backend() + tag + (f"|para:{target_words or ''}" if paragraph else ""), query.strip(), tuple(s.text for s in strips))
        if key in self._cache:
            return self._cache[key]
        self.last_error = ""
        hint = PARAGRAPH_HINT if paragraph else ""
        if paragraph and target_words:
            hint += f" The target length is about {target_words} words, so select enough complete sentences (at least {int(target_words * 1.4)} words in total) to support that length without inventing facts."
        user, errors = build_user(query, strips, hint), []
        result: Optional[Evidence] = None
        for p in self._active():
            try:
                d = parse_reply(self._ask(p, user))
                if d is None:
                    errors.append(f"{p.name}: not a valid reply")
                    continue
                kept, bad = verified_strips(d.get("facts", []), strips, MAX_FACTS_PARAGRAPH if paragraph else MAX_FACTS)
                result = Evidence(d["verdict"], kept, str(d.get("note", "")), p.name, sum(len(s.text) > 0 for s in kept), bad, rejected=clean_rejected(d.get("rejected"), len(strips)), correction=str(d.get("correction") or "")[:500])
                break
            except Exception as e:                                       # no key, network, rate limit, server error: try the next provider
                errors.append(f"{p.name}: {type(e).__name__}: {str(e)[:120]}")
        if result is None:
            self.last_error = "; ".join(errors)
        if result is not None:                                           # a failure (rate limit, overload) is not remembered: the next call may succeed
            self._cache[key] = result
        return result


def make_llm_chain() -> Optional[EvidenceAgent]:
    """The shared provider chain (one rate-limit memory for the evidence, search-help and outline steps), or None when no key is set."""
    return EvidenceAgent() if any(os.environ.get(p.key_env) for p in default_providers()) else None


def make_evidence_agent(llm: Optional[EvidenceAgent] = None) -> Optional[EvidenceAgent]:
    return (llm or make_llm_chain()) if os.environ.get("CRAG_EVIDENCE") == "1" else None

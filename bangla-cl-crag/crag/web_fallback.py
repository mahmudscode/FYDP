"""The web corrector, key-free: Bangla Wikipedia first, then English Wikipedia + translation (docs/PIPELINE.md section 4b).

Only the typed topic words leave the machine, never the whole question. Offline or on any failure the corrector returns a status;
it never raises into the pipeline. Fetched text is NOT stored here: the pipeline puts it into the quarantine store.
`http_get(host, params) -> dict` is injectable, so the logic is tested without a network.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .config import CFG, WIKI_QUALIFIERS, Config
from .grader import asked_terms, defining_sentence, is_definition_question
from .normalize import QUESTION_WORDS, content_terms, split_sentences, stem, words
from .translator import Translator, split_english
from .types import Passage


class OfflineError(RuntimeError): ...
class RateLimited(RuntimeError):
    def __init__(self, msg: str = "", retry_after: float = 0.0):
        super().__init__(msg)
        self.retry_after = retry_after           # seconds the server asked us to wait (Retry-After header), 0 if not given
class ServiceError(RuntimeError): ...


@dataclass
class WebResult:
    status: str                                  # found | offline | not-found | unavailable | disabled
    passage: Optional[Passage] = None
    detail: str = ""
    checks: Dict[str, Any] = field(default_factory=dict)


def topic_words(query: str) -> List[str]:
    """The asked topic as typed (question words removed): this is the only text sent to the web."""
    return [w for w in words(query) if w not in QUESTION_WORDS and len(w) >= 2 and not w.isdigit()]


def bn_title_matches(topic: List[str], title: str, max_extra: int = 2) -> bool:
    """Title identity: every asked word is in the title and the title adds at most `max_extra` other words (rejects look-alike pages)."""
    m = re.search(r"\(([^)]*)\)\s*$", title)
    if m:
        q = m.group(1).strip()
        if q not in WIKI_QUALIFIERS and not re.fullmatch(r"[০-৯0-9]{3,4}", q):
            return False                                  # another sense of the word (a film, a disambiguation page, ...); a bare year names a historical event ("বঙ্গভঙ্গ (১৯০৫)")
        title = title[: m.start()]
    want = {stem(w) for w in topic}
    have = {stem(w) for w in words(title)}
    return bool(want) and want <= have and len(have - want) <= max_extra


def en_title_matches(wanted: str, title: str) -> bool:
    """Strict: the same set of English words, and no qualifier such as '(music)'."""
    if "(" in title:
        return False
    norm = lambda s: {w.lower() for w in re.findall(r"[A-Za-z0-9]+", s)}
    return bool(norm(wanted)) and norm(wanted) == norm(title)


def mediawiki_get(host: str, params: Dict[str, str], user_agent: str, timeout: float = 8.0) -> Dict[str, Any]:
    q = urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(f"https://{host}/w/api.php?{q}", headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 429:
            try:
                wait = float(e.headers.get("Retry-After", 0))
            except (TypeError, ValueError):
                wait = 0.0
            raise RateLimited(str(e), wait)
        raise ServiceError(str(e))
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise OfflineError(str(e) or type(e).__name__)


class WebCorrector:
    def __init__(self, translator: Optional[Translator] = None, http_get: Optional[Callable[[str, Dict[str, str]], Dict[str, Any]]] = None,
                 cfg: Config = CFG, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.translator, self.cfg, self._sleep, self._clock = translator, cfg, sleep, clock
        self._get = http_get or (lambda host, params: mediawiki_get(host, params, cfg.web_user_agent))
        self._last = -1e9
        self._blocked_until = -1e9

    # ---- low level -------------------------------------------------------------------------------------------------
    def _call(self, host: str, params: Dict[str, str]) -> Dict[str, Any]:
        now = self._clock()
        if now < self._blocked_until:
            raise RateLimited("cooling down after HTTP 429")
        wait = self.cfg.web_min_interval - (now - self._last)
        if wait > 0:
            self._sleep(wait)
        self._last = self._clock()
        try:
            return self._get(host, params)
        except RateLimited as e:
            self._blocked_until = self._clock() + max(self.cfg.web_cooldown, e.retry_after)     # obey Retry-After when it is longer than our own cooldown
            raise

    def _search_titles(self, host: str, text: str) -> List[str]:
        data = self._call(host, {"action": "query", "list": "search", "srsearch": text, "srlimit": "5"})
        return [h["title"] for h in data.get("query", {}).get("search", [])]

    def _intro(self, host: str, title: str) -> str:
        data = self._call(host, {"action": "query", "prop": "extracts", "exintro": "1", "explaintext": "1", "redirects": "1", "titles": title})
        pages = data.get("query", {}).get("pages", {})
        return next((p.get("extract", "") for p in pages.values()), "")

    @staticmethod
    def _url(host: str, title: str) -> str:
        return f"https://{host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"

    # ---- Bangla Wikipedia ------------------------------------------------------------------------------------------
    def _lookup_bn(self, query: str, topic: List[str], require_definition: bool = True) -> Optional[WebResult]:
        host = "bn.wikipedia.org"
        for title in self._search_titles(host, " ".join(topic)):
            if not bn_title_matches(topic, title, self.cfg.web_title_extra):
                continue
            sents = split_sentences(self._intro(host, title))[: self.cfg.web_max_sentences]
            if not sents:
                continue
            p = Passage("web-" + hashlib.sha1(self._url(host, title).encode()).hexdigest()[:10], " ".join(sents), title, "wikipedia-bn", "web_pending", self._url(host, title))
            if require_definition and is_definition_question(query) and defining_sentence(query, [p]) is None:
                continue
            return WebResult("found", p, f"bn.wikipedia.org: {title}", {"route": "bn"})
        return None

    # ---- English Wikipedia + translation -----------------------------------------------------------------------------
    def _lookup_en(self, query: str, topic: List[str]) -> Optional[WebResult]:
        if not (self.cfg.web_english and self.translator and is_definition_question(query)):
            return None
        if any(w.isdigit() for w in words(query)):
            return None                                   # numbers must not pass through machine translation
        host = "en.wikipedia.org"
        for cand in self.translator.bn_to_en(" ".join(topic), n_best=4):
            for title in self._search_titles(host, cand):
                if not en_title_matches(cand, title):
                    continue
                en = " ".join(split_english(self._intro(host, title))[: self.cfg.web_max_sentences])
                if not en:
                    continue
                bn = self.translator.en_to_bn(en)
                overlap = self._back_overlap(en, bn)
                if overlap < self.cfg.back_translation_min_overlap:
                    continue                              # the translation changed the content: do not keep it
                p = Passage("web-" + hashlib.sha1(self._url(host, title).encode()).hexdigest()[:10], bn, title, "wikipedia-en", "web_pending", self._url(host, title), text_en=en)
                return WebResult("found", p, f"en.wikipedia.org: {title}", {"route": "en", "back_translation_overlap": round(overlap, 2)})
        return None

    def _back_overlap(self, english: str, bangla: str) -> float:
        back = self.translator.bn_to_en(bangla, n_best=1)
        if not back:
            return 0.0
        a = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", english)}
        b = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", back[0])}
        return len(a & b) / len(a) if a else 0.0

    # ---- public ------------------------------------------------------------------------------------------------------
    def lookup(self, query: str, require_definition: bool = True) -> WebResult:
        """`require_definition=False` (history events and periods, whose first sentence is not an 'X হলো ...' definition): the exact title still has to match."""
        if not self.cfg.web_enabled:
            return WebResult("disabled")
        topic = topic_words(query)
        if not topic:
            return WebResult("not-found", detail="no topic words")
        try:
            return self._lookup_bn(query, topic, require_definition) or self._lookup_en(query, topic) or WebResult("not-found", detail="no page with the same title")
        except OfflineError as e:
            return WebResult("offline", detail=str(e))
        except (RateLimited, ServiceError) as e:
            return WebResult("unavailable", detail=str(e))

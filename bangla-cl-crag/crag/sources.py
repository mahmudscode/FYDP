"""The allowlist of sites the researcher may read (kb/sources.tsv) and the polite page reader for the `html` sites.

Rules: a URL is read only if its host is on the list for the topic's domain; robots.txt is obeyed (a site that blocks us is skipped, never worked around);
at most one request per `min_interval` seconds per host; pages over 2 MB are ignored. Only the visible paragraphs are kept. Nothing here stores anything.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass
from html.parser import HTMLParser
from xml.etree import ElementTree as ET
from typing import Callable, Dict, List, Optional, Tuple

from .config import CFG, Config
from .normalize import clean

SOURCES_TSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kb", "sources.tsv")
MAX_BYTES = 2_000_000
MAX_SITEMAP_BYTES = 25_000_000      # a sitemap lists tens of thousands of pages
DOMAINS = ("cs", "physics", "chemistry", "math", "history")


@dataclass(frozen=True)
class Source:
    key: str
    domains: Tuple[str, ...]
    host: str
    kind: str
    licence: str
    status: str
    bases: Tuple[Tuple[str, str], ...] = ()

    def base(self, domain: str) -> str:
        return dict(self.bases).get(domain, "https://" + self.host)

    def covers(self, domain: str) -> bool:
        return "all" in self.domains or domain in self.domains

    def owns(self, url: str) -> bool:
        h = (urllib.parse.urlsplit(url).hostname or "").lower()
        return h == self.host or h.endswith("." + self.host)


def load_sources(path: str = SOURCES_TSV) -> List[Source]:
    out = []
    for line in open(path, encoding="utf-8"):
        if not line.strip() or line.startswith("#"):
            continue
        c = (line.rstrip("\n").split("\t") + [""] * 7)[:7]
        bases = tuple(tuple(b.split("=", 1)) for b in c[6].split(",") if "=" in b)
        out.append(Source(c[0], tuple(x.strip() for x in c[1].split(",")), c[2], c[3], c[4], c[5], bases))
    return out


def sources_for(domain: str, kind: Optional[str] = None, sources: Optional[List[Source]] = None) -> List[Source]:
    return [s for s in (sources or load_sources()) if s.covers(domain) and s.status == "ready" and (kind is None or s.kind == kind)]


def source_of(url: str, domain: str, sources: Optional[List[Source]] = None) -> Optional[Source]:
    """The allowlisted source that owns `url` for this domain, or None (then the URL must not be read)."""
    return next((s for s in (sources or load_sources()) if s.status == "ready" and s.kind == "html" and s.covers(domain) and s.owns(url)), None)


class _Text(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg", "button"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip, self.in_p, self.cur, self.paras, self.title, self._in_title = 0, False, [], [], "", False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "p" and not self.skip:
            self.in_p, self.cur = True, []
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag == "p" and self.in_p:
            t = clean(" ".join("".join(self.cur).split()))
            if len(t.split()) >= 6:
                self.paras.append(t)
            self.in_p = False
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif self.in_p and not self.skip:
            self.cur.append(data)


def extract_paragraphs(html: str) -> Tuple[str, List[str]]:
    p = _Text()
    p.feed(html)
    return clean(p.title), p.paras


HttpGet = Callable[[str, str], Tuple[int, str, str]]     # (url, user_agent) -> (status, content_type, body)


def _urllib_get(url: str, ua: str, limit: int = MAX_BYTES) -> Tuple[int, str, str]:
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": "text/html"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            body = r.read(limit + 1)
            if len(body) > limit:
                return 413, "", ""
            enc = r.headers.get_content_charset() or "utf-8"
            return r.status, r.headers.get("Content-Type", ""), body.decode(enc, errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, "", ""
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ConnectionError(str(e)) from e


class PageFetcher:
    def __init__(self, cfg: Config = CFG, http: Optional[HttpGet] = None, http_big: Optional[HttpGet] = None, min_interval: float = 3.0, sleep=time.sleep, clock=time.monotonic,
                 sources: Optional[List[Source]] = None):
        self._get_big = http_big or (http if http else (lambda u, ua: _urllib_get(u, ua, MAX_SITEMAP_BYTES)))
        self.cfg, self._get, self.min_interval, self._sleep, self._clock = cfg, http or _urllib_get, min_interval, sleep, clock
        self.sources = sources or load_sources()
        self._last: Dict[str, float] = {}
        self._robots: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}

    def _wait(self, host: str) -> None:
        wait = self.min_interval - (self._clock() - self._last.get(host, -1e9))
        if wait > 0:
            self._sleep(wait)
        self._last[host] = self._clock()

    def _allowed_by_robots(self, url: str) -> bool:
        sp = urllib.parse.urlsplit(url)
        base = f"{sp.scheme}://{sp.netloc}"
        if base not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            self._wait(sp.netloc)
            try:
                status, _ct, body = self._get(base + "/robots.txt", self.cfg.web_user_agent)
                if status in (401, 403):
                    rp.disallow_all = True                      # the site refuses automated access
                elif status == 200:
                    rp.parse(body.splitlines())
                else:
                    rp.allow_all = True                         # no robots.txt: nothing is forbidden
            except ConnectionError:
                self._robots[base] = None
                return False
            self._robots[base] = rp
        rp = self._robots[base]
        return rp is not None and rp.can_fetch(self.cfg.web_user_agent, url)

    def robots_ok(self, url: str) -> bool:
        return self._allowed_by_robots(url)

    def sitemap_urls(self, base: str) -> List[str]:
        """The `Sitemap:` lines of the site's robots.txt (read once, with the permission check)."""
        self._allowed_by_robots(base + "/")
        rp = self._robots.get(base)
        return list(rp.site_maps() or []) if rp is not None else []

    def fetch_xml(self, url: str, source: Source) -> Dict[str, object]:
        """One sitemap file. Only on the source's own host, only if robots.txt allows it, and bigger files are allowed than for a page."""
        if not source.owns(url):
            return dict(status="not-allowed", url=url)
        if not self._allowed_by_robots(url):
            return dict(status="blocked", url=url)
        self._wait(urllib.parse.urlsplit(url).netloc)
        try:
            status, ctype, body = self._get_big(url, self.cfg.web_user_agent)
        except ConnectionError as e:
            return dict(status="error", url=url, detail=str(e))
        if status != 200:
            return dict(status="error", url=url, detail=f"HTTP {status}")
        return dict(status="found", url=url, body=body)

    def fetch(self, url: str, domain: str) -> Dict[str, object]:
        """{status: found|blocked|not-allowed|error, title, paragraphs, source, licence, url}. Never raises for a network or site problem."""
        src = source_of(url, domain, self.sources)
        if src is None:
            return dict(status="not-allowed", url=url)
        if not self._allowed_by_robots(url):
            return dict(status="blocked", url=url, source=src.key)
        self._wait(urllib.parse.urlsplit(url).netloc)
        try:
            status, ctype, body = self._get(url, self.cfg.web_user_agent)
        except ConnectionError as e:
            return dict(status="error", url=url, source=src.key, detail=str(e))
        if status != 200 or "html" not in ctype.lower():
            return dict(status="error", url=url, source=src.key, detail=f"HTTP {status} {ctype}")
        title, paras = extract_paragraphs(body)
        if not paras:
            return dict(status="error", url=url, source=src.key, detail="no paragraphs found")
        return dict(status="found", url=url, source=src.key, licence=src.licence, title=title, paragraphs=paras)


# ---- finding the page for a topic without the site's search: the site's own sitemap (listed in robots.txt) ---------------------------------------------
_STOP = {"a", "an", "the", "of", "in", "on", "and", "or", "to", "is", "are", "what", "why", "how", "with", "for", "vs", "difference", "between", "types",
         "introduction", "basics", "basic", "tutorial", "tutorials", "explained", "overview", "definition"}


def slug_tokens(text: str) -> List[str]:
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t and t not in _STOP]


_FILE = re.compile(r"\.(png|jpe?g|gif|webp|svg|pdf|zip|css|js|xml|mp4)$", re.I)


def match_urls(queries: List[str], urls: List[str], limit: int = 2, max_extra: int = 3) -> List[str]:
    """Article pages whose URL name holds EVERY word of one of the English `queries` and at most `max_extra` other words (strict, to avoid a near-miss
    page such as "types-of-server-virtualization-in-computer-network" for "computer network"); images, files and media hosts are ignored; shortest names first."""
    scored = []
    for u in urls:
        sp = urllib.parse.urlsplit(u)
        slug = sp.path.rstrip("/").rsplit("/", 1)[-1]
        if _FILE.search(slug) or (sp.hostname or "").startswith("media."):
            continue
        toks = slug_tokens(slug)
        if not toks:
            continue
        for q in queries:
            qt = slug_tokens(q)
            if qt and all(t in toks for t in qt) and len(toks) - len(qt) <= max_extra:
                scored.append((len(toks) - len(qt), len(u), u))
                break
    return [u for _e, _l, u in sorted(scored)[:limit]]


class SitemapReader:
    """Reads a site's sitemap(s) through the polite PageFetcher (robots.txt, rate limit) and caches the page list on disk for `ttl_days`."""

    def __init__(self, fetcher: "PageFetcher", cache_dir: str, ttl_days: float = 30.0, max_sitemaps: int = 40):
        self.f, self.cache_dir, self.ttl, self.max_sitemaps = fetcher, cache_dir, ttl_days * 86400, max_sitemaps

    def _cache(self, base: str) -> str:
        return os.path.join(self.cache_dir, urllib.parse.urlsplit(base).netloc + ".json")

    def urls(self, source: Source, domain: str) -> Tuple[List[str], str]:
        """(page urls, status). status: ok | cached | blocked | no-sitemap | error"""
        base = source.base(domain)
        path = self._cache(base)
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < self.ttl:
            return json.load(open(path, encoding="utf-8")), "cached"
        if not self.f.robots_ok(base + "/"):
            return [], "blocked"
        queue = self.f.sitemap_urls(base) or [base + "/sitemap.xml"]
        pages: List[str] = []
        seen, status = set(), "no-sitemap"
        while queue and len(seen) < self.max_sitemaps:
            sm = queue.pop(0)
            if sm in seen:
                continue
            seen.add(sm)
            r = self.f.fetch_xml(sm, source)
            if r["status"] != "found":
                status = r["status"] if status == "no-sitemap" and r["status"] in ("blocked", "error") else status
                continue
            try:
                root = ET.fromstring(r["body"])
            except ET.ParseError:
                status = "error"; continue
            locs = [e.text.strip() for e in root.iter() if e.tag.endswith("}loc") or e.tag == "loc" if e.text]
            if root.tag.endswith("sitemapindex"):
                queue += locs
            else:
                pages += locs
            status = "ok"
        if pages:
            os.makedirs(self.cache_dir, exist_ok=True)
            json.dump(pages, open(path, "w", encoding="utf-8"))
        return pages, status if pages else (status if status != "ok" else "no-sitemap")

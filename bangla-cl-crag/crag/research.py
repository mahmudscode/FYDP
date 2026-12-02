"""The researcher (background job): find the topic in the allowed sources, translate it to Bangla, check it, put what is NEW in the local store.

    python -m crag.research --queue data/research_queue.jsonl --topics kb/topics.tsv --urls kb/urls.tsv [--domain cs] [--english] [--limit N]

For each topic: (1) Wikipedia (bn, and en with translation if --english) through the same title and definition checks as the live fallback,
(2) every curated page for the topic in kb/urls.tsv from an allowlisted site (kb/sources.tsv; robots.txt obeyed, one request per 3 s per host).
An English page is translated; the result is kept ONLY if (a) it has the same numbers as the English original (the translation may not add, drop or
change a figure, date or year) and (b) its back-translation shares enough words with the original. Kept text goes to the quarantine store
`web_pending` through `PendingStore.add_new` (only sentences not already known; nothing at all if there is nothing new), with the site, licence and
domain recorded, so a site's records can be removed at any time (`PendingStore.remove_site`). The LLM never decides what the answer says: this job only
fills the store, and the writer later reads the store through the normal grading and verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from .config import CFG, Config
from .kb_extract import Topic, load_topics
from .memory_updater import PendingStore
from .normalize import numbers_in, split_sentences, stem, words
from .sources import PageFetcher, SitemapReader, match_urls, sources_for
from .translator import Translator, split_english
from .types import Passage
from .web_fallback import WebCorrector

LATIN, BANGLA = re.compile(r"[A-Za-z]{3,}"), re.compile(r"[ঀ-৿]{2,}")
MAX_SENTENCES = 8


class ResearchQueue:
    """Topics the system could not answer; the online pipeline appends here, this job reads it. One line per topic, no duplicates."""

    def __init__(self, path: str):
        self.path = path

    def items(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        return [json.loads(l) for l in open(self.path, encoding="utf-8") if l.strip()]

    def add(self, topic: str, query: str = "") -> bool:
        key = " ".join(topic.split())
        if not key or any(i["topic"] == key for i in self.items()):
            return False
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(topic=key, query=query, at=time.strftime("%Y-%m-%dT%H:%M:%S")), ensure_ascii=False) + "\n")
        return True

    def remove(self, topic: str) -> None:
        keep = [i for i in self.items() if i["topic"] != topic]
        with open(self.path, "w", encoding="utf-8") as f:
            for i in keep:
                f.write(json.dumps(i, ensure_ascii=False) + "\n")


def load_urls(path: str) -> Dict[Tuple[str, str], List[str]]:
    out: Dict[Tuple[str, str], List[str]] = {}
    if path and os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                d, t, u = (line.rstrip("\n").split("\t") + ["", ""])[:3]
                out.setdefault((d, t), []).append(u.strip())
    return out


def back_overlap(translator: Translator, english: str, bangla: str) -> float:
    back = translator.bn_to_en(bangla, n_best=1)
    a = {w.lower() for w in LATIN.findall(english)}
    b = {w.lower() for w in LATIN.findall(back[0])} if back else set()
    return len(a & b) / len(a) if a else 0.0


def _is_english(text: str) -> bool:
    return len(LATIN.findall(text)) > 1.5 * max(1, len(BANGLA.findall(text)))


def _from_page(topic: Topic, page: Dict[str, Any], translator: Optional[Translator], cfg: Config) -> Tuple[Optional[Passage], Dict[str, Any], str]:
    """(passage, checks, reason). passage is None when the page is rejected; reason says why."""
    sents: List[str] = []
    for para in page["paragraphs"]:
        sents += split_english(para) if _is_english(para) else split_sentences(para)
        if len(sents) >= MAX_SENTENCES:
            break
    text = " ".join(sents[:MAX_SENTENCES])
    title = str(page.get("title", ""))
    pid = "web-" + hashlib.sha1(str(page["url"]).encode()).hexdigest()[:10]
    checks: Dict[str, Any] = dict(site=page["source"], licence=page.get("licence", ""), domain=topic.domain, topic=topic.name)
    if not _is_english(text):
        if not any(all(stem(w) in {stem(x) for x in words(title + " " + text[:400])} for w in words(a)) for a in topic.alias_text):
            return None, checks, "the page does not mention the topic"
        return Passage(pid, text, title, page["source"], "web_pending", str(page["url"])), checks, ""
    if translator is None:
        return None, checks, "an English page needs the translator (--english)"
    cands = translator.bn_to_en(" ".join(topic.alias_text[:1]), n_best=4)
    if not any(c.lower() in (title + " " + text[:400]).lower() for c in cands):
        return None, checks, "the page does not mention the topic"
    bn = translator.en_to_bn(text)
    if numbers_in(bn) != numbers_in(text):
        return None, dict(checks, numbers_en=sorted(numbers_in(text)), numbers_bn=sorted(numbers_in(bn))), "numbers changed in translation"
    ov = back_overlap(translator, text, bn)
    if ov < cfg.back_translation_min_overlap:
        return None, dict(checks, back_translation_overlap=round(ov, 2)), "back-translation does not match the original"
    return Passage(pid, bn, title, page["source"], "web_pending", str(page["url"]), text_en=text), dict(checks, back_translation_overlap=round(ov, 2), machine_translated=True), ""


def research_topic(topic: Topic, store: PendingStore, web: WebCorrector, fetcher: Optional[PageFetcher], urls: Dict[Tuple[str, str], List[str]],
                   translator: Optional[Translator] = None, cfg: Config = CFG, known: List[Passage] = (), sitemaps: Optional[SitemapReader] = None,
                   max_sources: int = 2) -> List[Dict[str, Any]]:
    """One line of outcome per source tried: {source, url, status, ...}. status: added | extended | duplicate | rejected | blocked | not-allowed | error |
    not-found | no-sitemap | offline. Sources are tried in turn (Wikipedia, the curated pages, then every allowed site of the domain found through its
    sitemap) until `max_sources` of them gave a usable page: a site that blocks us or has no matching page is simply skipped and the next one is used."""
    out: List[Dict[str, Any]] = []
    done = 0

    def process(url: str) -> bool:
        page = fetcher.fetch(url, topic.domain)
        if page["status"] != "found":
            out.append(dict(source=page.get("source", ""), url=url, status=page["status"], detail=page.get("detail", "")))
            return False
        p, checks, why = _from_page(topic, page, translator, cfg)
        if p is None:
            out.append(dict(source=page["source"], url=url, status="rejected", detail=why))
            return False
        r = store.add_new(p, checks, known=known, near=cfg.dup_overlap)
        out.append(dict(source=page["source"], url=url, **r))
        return True

    for name in dict.fromkeys([topic.name] + topic.alias_text):                       # 1. Wikipedia
        res = web.lookup(f"{name} কী?", require_definition=topic.domain != "history")
        if res.status == "found" and res.passage is not None:
            r = store.add_new(res.passage, dict(res.checks, domain=topic.domain, topic=topic.name, site=res.passage.source), known=known, near=cfg.dup_overlap)
            out.append(dict(source=res.passage.source, url=res.passage.url, **r))
            done += 1
            break
        if res.status in ("offline", "unavailable"):
            out.append(dict(source="wikipedia", status=res.status, detail=res.detail))
            return out
    else:
        out.append(dict(source="wikipedia", status="not-found"))
    if fetcher is None:
        return out
    for url in urls.get((topic.domain, topic.name), []):                                # 2. curated pages from allowlisted sites
        if done < max_sources and process(url):
            done += 1
    if sitemaps is not None and translator is not None and done < max_sources:           # 3. the allowed sites, found through their sitemaps
        queries = translator.bn_to_en(topic.alias_text[0], n_best=4)
        for src in sources_for(topic.domain, "html", fetcher.sources):
            if done >= max_sources:
                break
            pages, st = sitemaps.urls(src, topic.domain)
            if not pages:
                out.append(dict(source=src.key, status="blocked" if st == "blocked" else "no-sitemap", detail=st))
                continue
            found = match_urls(queries, pages, limit=2)
            if not found:
                out.append(dict(source=src.key, status="not-found", detail="no page name matches the topic"))
                continue
            if any([process(u) for u in found]):
                done += 1
    return out


def run(topics: List[Topic], store: PendingStore, web: WebCorrector, fetcher: Optional[PageFetcher], urls, translator=None, cfg: Config = CFG, progress=print,
        sitemaps: Optional[SitemapReader] = None, max_sources: int = 2) -> Dict[str, int]:
    stat: Dict[str, int] = {}
    for t in topics:
        for o in research_topic(t, store, web, fetcher, urls, translator, cfg, sitemaps=sitemaps, max_sources=max_sources):
            stat[o["status"]] = stat.get(o["status"], 0) + 1
            progress(f"{o['status']:10} {t.domain}/{t.name}  {o['source']}  {o.get('detail', '')}".rstrip())
            if o["status"] in ("offline", "unavailable"):
                return stat
    return stat


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", default=os.path.join(root, "data", "research_queue.jsonl"))
    ap.add_argument("--topics", default=os.path.join(root, "kb", "topics.tsv"))
    ap.add_argument("--urls", default=os.path.join(root, "kb", "urls.tsv"))
    ap.add_argument("--pending", default=os.path.join(root, "data", "web_pending.jsonl"))
    ap.add_argument("--domain", default="", help="only this domain (cs, physics, chemistry, math, history)")
    ap.add_argument("--english", action="store_true", help="translate English pages and Wikipedia-en with NLLB (needs the NLLB download)")
    ap.add_argument("--queue-only", action="store_true", help="only the topics the system could not answer")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-sources", type=int, default=2, help="stop after this many sources gave a usable page for a topic")
    ap.add_argument("--no-sitemaps", action="store_true", help="do not look pages up in the sites' sitemaps (curated pages only)")
    a = ap.parse_args()
    topics = [Topic("all", i["topic"], [()], [i["topic"]]) for i in ResearchQueue(a.queue).items()]
    if not a.queue_only:
        topics += [t for t in load_topics(a.topics) if not a.domain or t.domain == a.domain]
    if a.domain:
        topics = [t for t in topics if t.domain in (a.domain, "all")]
    if a.limit:
        topics = topics[: a.limit]
    translator = None
    if a.english:
        from .translator import NLLBTranslator
        translator = NLLBTranslator(CFG)
    cfg = Config(web_enabled=True, web_english=bool(a.english), web_title_extra=0, web_min_interval=3.0)
    fetcher = PageFetcher(cfg)
    sm = None if a.no_sitemaps else SitemapReader(fetcher, os.path.join(root, "data", "sitemap_cache"))
    stat = run(topics, PendingStore(a.pending), WebCorrector(translator, cfg=cfg), fetcher, load_urls(a.urls), translator, cfg, sitemaps=sm, max_sources=a.max_sources)
    print(f"{len(topics)} topics -> {stat}")


if __name__ == "__main__":
    main()

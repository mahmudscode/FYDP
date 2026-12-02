"""Fill the topics that have no local candidate from the live web (docs/PIPELINE.md section 4b), before the demo.

    python -m crag.kb_web --topics kb/topics.tsv --have kb/candidates.csv --out kb/web_candidates.csv

For every topic that has NO candidate in the local review sheet, ask Bangla Wikipedia (and English Wikipedia + NLLB if --english) for its
article. The page must carry the topic's own title (title identity), the lead must define it. Results go to
  * a review sheet (same columns as candidates.csv, status `draft`, source `wikipedia-bn` / `wikipedia-en`, the URL, and for translated text the
    English original in `original`), and
  * the quarantine store web_pending (so the topic also works offline later).
Nothing here is verified: a person reviews the sheet and only `ok` rows can join the KB (kb/build_kb.py).
Only the topic words are sent to Wikipedia; one request per 2 seconds.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from typing import Dict, List, Set

from .config import CFG, Config
import re

from .kb_extract import COLUMNS, Topic, load_topics, strip_english_brackets
from .memory_updater import PendingStore
from .web_fallback import WebCorrector

csv.field_size_limit(10 ** 9)


def topics_without_candidates(topics: List[Topic], sheet: str) -> List[Topic]:
    have: Set[tuple] = set()
    if sheet and os.path.exists(sheet):
        have = {(r["domain"], r["topic"]) for r in csv.DictReader(open(sheet, encoding="utf-8-sig"))}
    return [t for t in topics if (t.domain, t.name) not in have]


def fetch_topic(web: WebCorrector, t: Topic):
    """Try the topic name, then each alias, as a definition question; first page that passes the title and definition checks wins."""
    for name in dict.fromkeys([t.name] + t.alias_text):
        res = web.lookup(f"{name} কী?")
        if res.status == "found":
            return res
        if res.status in ("offline", "unavailable"):
            return res                                   # stop early: no point asking again
    return res


def run(topics: List[Topic], web: WebCorrector, store: PendingStore, out: str, progress=print, sleep=time.sleep, max_waits: int = 3) -> Dict[str, int]:
    """Resumable: topics already in `out` are skipped, and every found page is appended to `out` at once, so a stop loses nothing.
    On HTTP 429 it waits (the cooldown, or the server's Retry-After if longer) and retries the same topic up to `max_waits` times."""
    stat = {"found": 0, "not-found": 0, "offline": 0, "unavailable": 0, "skipped": 0}
    done = set()
    if os.path.exists(out):
        done = {(r["domain"], r["topic"]) for r in csv.DictReader(open(out, encoding="utf-8-sig"))}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    new_file = not os.path.exists(out)
    for t in topics:
        if (t.domain, t.name) in done:
            stat["skipped"] += 1
            continue
        for attempt in range(max_waits + 1):
            res = fetch_topic(web, t)
            if res.status != "unavailable" or attempt == max_waits:
                break
            wait = web.cfg.web_cooldown
            progress(f"rate limited ({res.detail}); waiting {wait:.0f} s, then retrying {t.domain}/{t.name}")
            sleep(wait)
        stat[res.status] = stat.get(res.status, 0) + 1
        progress(f"{res.status:11} {t.domain}/{t.name}  {res.detail}")
        if res.status in ("offline", "unavailable"):
            break
        if res.status == "found" and res.passage is not None:
            p = res.passage
            store.add(p, res.checks)
            text = strip_english_brackets(p.text)
            flags = ["web_unreviewed"] + (["machine_translated"] if p.text_en else [])
            if re.search(r"[A-Za-z]", text):
                flags.append("formula_or_latin")          # Wikipedia plain text flattens formulas ('e^x' -> 'ex', 'p/q' -> 'pq'): check them
            if text != p.text:
                flags.append("english_bracket_removed")
            with open(out, "a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(COLUMNS); new_file = False
                w.writerow([f"KB-{t.domain[:3].upper()}-{t.index:03d}-W", t.domain, t.name, t.name, text, p.text_en or p.text, p.source, p.title, p.url, p.id,
                            "", ";".join(flags), "draft", ""])
    if new_file:                                                  # nothing found: still leave a sheet with the header
        with open(out, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(COLUMNS)
    return stat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", required=True)
    ap.add_argument("--have", default="kb/candidates.csv", help="local review sheet: topics already in it are skipped")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pending", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "web_pending.jsonl"))
    ap.add_argument("--english", action="store_true", help="also try English Wikipedia + NLLB translation (needs the NLLB download)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N missing topics (a quick live test)")
    a = ap.parse_args()
    topics = topics_without_candidates(load_topics(a.topics), a.have)
    if a.limit:
        topics = topics[: a.limit]
    translator = None
    if a.english:
        from .translator import NLLBTranslator
        translator = NLLBTranslator(CFG)
    cfg = Config(web_enabled=True, web_english=bool(a.english), web_title_extra=0, web_min_interval=3.0)     # exact title only, slower than the default: be polite to Wikipedia
    stat = run(topics, WebCorrector(translator, cfg=cfg), PendingStore(a.pending), a.out)
    print(f"{len(topics)} topics asked -> {stat}; review sheet: {a.out}")


if __name__ == "__main__":
    main()

"""Disk index over the RAG corpus (rag_corpus/passages/*.jsonl): SQLite FTS5 with BM25, no extra package.

    python -m crag.corpus_index build [--sets wikipedia,wikibooks,textbooks] [--limit N]     # writes rag_corpus/index/corpus.db
    python -m crag.corpus_index query "পলাশীর যুদ্ধ কেন গুরুত্বপূর্ণ?"                       # quick look at what a question finds

How it works: every passage is stemmed with the SAME `content_terms` the rest of the system uses (title + text), and the stems are indexed in a contentless
FTS5 table; the database keeps only metadata and the byte offset of the passage in its .jsonl file (the text is read from there when a result is needed), so
the index stays small. FTS5's default tokenizer would cut Bangla words at the vowel signs, so those marks are declared word characters. Ranking is BM25.
`CorpusIndex` has the same `search(query, k)` and `idf(term)` as the in-memory index, so the HybridRetriever and the grader use it unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .normalize import QUESTION_WORDS, content_terms, stem, words
from .types import Passage

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSAGES = os.path.join(HERE, "rag_corpus", "passages")
DEFAULT_DB = os.path.join(HERE, "rag_corpus", "index", "corpus.db")
MARKS = "".join(chr(c) for c in list(range(0x0981, 0x0984)) + [0x09BC] + list(range(0x09BE, 0x09CE)) + [0x09D7, 0x200C, 0x200D])
TOKENIZER = f"unicode61 tokenchars '{MARKS}'"
TIER_OF_KIND = {"textbook": "textbook", "journal": "journal", "wikipedia": "wikipedia", "wikibooks": "curated", "wikisource": "wikisource", "news": "news"}
MIN_OCR = 0.8
LEAD_KINDS = ("wikipedia", "wikibooks")

Rule = Callable[[str, dict], bool]
SETS: Dict[str, Rule] = {
    "wikipedia": lambda f, r: (f == "batc_v5.jsonl" and r.get("kind") == "wikipedia") or f == "bnwiki_fresh.jsonl",
    "wikibooks": lambda f, r: (f == "batc_v5.jsonl" and r.get("kind") == "wikibooks") or f == "bnwikibooks_fresh.jsonl",
    "textbooks": lambda f, r: (f == "batc_v5.jsonl" and r.get("kind") in ("textbook", "journal")) or f == "nctb_tigerllm.jsonl"
                              or (f == "nctb_archive.jsonl" and r.get("ocr_quality", 1.0) >= MIN_OCR),
    "news": lambda f, r: f == "batc_v5.jsonl" and r.get("kind") == "news",
    "wikisource": lambda f, r: f == "bnwikisource_fresh.jsonl" and r.get("ocr_quality", 1.0) >= MIN_OCR,
}                                                    # never indexed: batc_v5 "web" and "web_translated" (noisy, machine-translated), bnwikisource_unproofread
DEFAULT_SETS = ("wikipedia", "wikibooks", "textbooks")


def norm_title(title: str) -> str:
    """A title as matching stems: no "(qualifier)", suffixes cut, long/short vowels and Latin abbreviations unified (the same forms the passages are indexed with)."""
    import re
    return " ".join(stem(w) for w in words(re.sub(r"\([^)]*\)\s*$", "", title or "")) if len(w) >= 1)


def _wanted(sets: Iterable[str]) -> Callable[[str, dict], bool]:
    rules = [SETS[s] for s in sets]
    return lambda f, r: any(rule(f, r) for rule in rules)


def build(db_path: str = DEFAULT_DB, sets: Iterable[str] = DEFAULT_SETS, passages_dir: str = PASSAGES, limit: int = 0, progress=print) -> Dict[str, int]:
    """Build the index into `db_path` (written to a temporary file first, then renamed, so an interrupted build never leaves a half index)."""
    sets = tuple(sets)
    want = _wanted(sets)
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    tmp = db_path + ".building"
    for p in (tmp, tmp + "-journal"):
        if os.path.exists(p):
            os.remove(p)
    c = sqlite3.connect(tmp)
    c.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA temp_store=MEMORY;")
    c.execute("CREATE TABLE files(id INTEGER PRIMARY KEY, name TEXT)")
    c.execute("CREATE TABLE passages(id INTEGER PRIMARY KEY, file INTEGER, off INTEGER, pid TEXT, title TEXT, url TEXT, kind TEXT, lead INTEGER DEFAULT 0, ntitle TEXT DEFAULT '')")
    c.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
    c.execute(f"CREATE VIRTUAL TABLE fts USING fts5(stems, content='', tokenize=\"{TOKENIZER}\")")
    stats: Dict[str, int] = {}
    t0, n, batch_p, batch_f = time.time(), 0, [], []
    prev = (None, None)                                   # (file id, title) of the previous indexed passage: a change of title in an encyclopedia file = the lead of a new article
    names = sorted(x for x in os.listdir(passages_dir) if x.endswith(".jsonl"))
    for fid, name in enumerate(names, 1):
        c.execute("INSERT INTO files VALUES(?,?)", (fid, name))
        kept = 0
        with open(os.path.join(passages_dir, name), "rb") as f:
            while True:
                off = f.tell()
                line = f.readline()
                if not line:
                    break
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not want(name, r):
                    continue
                stems = " ".join(content_terms((r.get("title") or "") + " " + r["text"]))
                if not stems:
                    continue
                n += 1; kept += 1
                lead = int(r.get("kind") in LEAD_KINDS and prev != (fid, r.get("title", "")))
                prev = (fid, r.get("title", ""))
                batch_p.append((n, fid, off, r["id"], r.get("title", ""), r.get("url", ""), r.get("kind", ""), lead, norm_title(r.get("title", "")) if lead else ""))
                batch_f.append((n, stems))
                if len(batch_p) >= 20000:
                    c.executemany("INSERT INTO passages VALUES(?,?,?,?,?,?,?,?,?)", batch_p)
                    c.executemany("INSERT INTO fts(rowid, stems) VALUES(?,?)", batch_f)
                    batch_p, batch_f = [], []
                    progress(f"  {n:>9,} passages  ({n / (time.time() - t0):,.0f}/s)  {name}")
                if limit and n >= limit:
                    break
        stats[name] = kept
        if limit and n >= limit:
            break
    c.executemany("INSERT INTO passages VALUES(?,?,?,?,?,?,?,?,?)", batch_p)
    c.executemany("INSERT INTO fts(rowid, stems) VALUES(?,?)", batch_f)
    c.execute("CREATE INDEX passages_pid ON passages(pid)")
    c.execute("CREATE INDEX passages_ntitle ON passages(ntitle)")
    progress("  merging the index ...")
    c.execute("INSERT INTO fts(fts) VALUES('optimize')")
    c.execute("CREATE VIRTUAL TABLE vocab USING fts5vocab(fts, 'row')")
    c.executemany("INSERT INTO meta VALUES(?,?)", [("n", str(n)), ("sets", ",".join(sets)), ("built_at", time.strftime("%Y-%m-%dT%H:%M:%S")), ("passages_dir", passages_dir)])
    c.commit(); c.close()
    os.replace(tmp, db_path)
    progress(f"done: {n:,} passages in {time.time() - t0:.0f} s -> {db_path} ({os.path.getsize(db_path) / 1e6:,.0f} MB)")
    return stats


def migrate_lead(db_path: str = DEFAULT_DB, progress=print) -> int:
    """Add the `lead` flag to an index built before it existed (no rebuild): a passage is a lead when the previous row (ids follow the file order) is from
    another file or another title. Only encyclopedia kinds count. Returns the number of leads."""
    c = sqlite3.connect(db_path)
    cols = [r[1] for r in c.execute("PRAGMA table_info(passages)")]
    if "lead" not in cols:
        c.execute("ALTER TABLE passages ADD COLUMN lead INTEGER DEFAULT 0")
    if "ntitle" not in cols:
        c.execute("ALTER TABLE passages ADD COLUMN ntitle TEXT DEFAULT ''")
    kinds = ",".join("'%s'" % k for k in LEAD_KINDS)
    c.execute("UPDATE passages SET lead = 0")
    c.execute(f"""UPDATE passages SET lead = 1 WHERE kind IN ({kinds}) AND id IN (
                    SELECT id FROM (SELECT id, title AS t, file AS f, LAG(title) OVER (ORDER BY id) AS pt, LAG(file) OVER (ORDER BY id) AS pf FROM passages)
                    WHERE pt IS NOT t OR pf IS NOT f)""")
    n = c.execute("SELECT count(*) FROM passages WHERE lead = 1").fetchone()[0]
    c.commit(); c.close()
    progress(f"lead flag set on {n:,} passages")
    return n


class CorpusIndex:
    """Read-only search over the built index. Thread-safe (one lock; queries are short)."""

    def __init__(self, db_path: str = DEFAULT_DB, max_df_share: float = 0.30):
        if not os.path.exists(db_path):
            raise FileNotFoundError(f"corpus index not built: {db_path} (python -m crag.corpus_index build)")
        self.db = sqlite3.connect(Path(os.path.abspath(db_path)).as_uri() + "?mode=ro", uri=True, check_same_thread=False)      # file:///C:/... works on Windows, a path with spaces too
        self.lock = threading.RLock()
        meta = dict(self.db.execute("SELECT key, value FROM meta"))
        self.n, self.sets = int(meta["n"]), meta.get("sets", "")
        self.files = {i: nm for i, nm in self.db.execute("SELECT id, name FROM files")}
        # The text files: the `passages` folder next to the `index` folder when it holds any of the indexed files (so the project can be copied to another disk or another
        # operating system), else the absolute folder that was stored when the index was built.
        near = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(db_path)), "..", "passages"))
        self.passages_dir = near if any(os.path.exists(os.path.join(near, nm)) for nm in self.files.values()) else meta.get("passages_dir", PASSAGES)
        self._handles: Dict[int, object] = {}
        self._cols = [r[1] for r in self.db.execute("PRAGMA table_info(passages)")]
        self.has_lead = "lead" in self._cols
        self.max_df = max(1, int(self.n * max_df_share))
        self._df_cache: Dict[str, int] = {}

    def __len__(self) -> int:
        return self.n

    def _df(self, term: str) -> int:
        if term not in self._df_cache:
            row = self.db.execute("SELECT doc FROM vocab WHERE term=?", (term,)).fetchone()
            self._df_cache[term] = row[0] if row else 0
        return self._df_cache[term]

    def idf(self, term: str) -> Optional[float]:
        """idf of a stemmed term, or None if no passage contains it (same contract as InMemoryBM25.idf)."""
        with self.lock:
            df = self._df(term)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5)) if df else None

    def _text(self, fid: int, off: int) -> str:
        f = self._handles.get(fid)
        if f is None:
            f = self._handles[fid] = open(os.path.join(self.passages_dir, self.files[fid]), "rb")
        f.seek(off)
        return json.loads(f.readline())["text"]

    def title_leads(self, query: str, limit: int = 3) -> List[Tuple[Passage, float]]:
        """The lead passage of every article whose TITLE is a run of words of the question ("ডিএনএ-র পূর্ণরূপ কী?" -> the article "ডিএনএ"): an article about the asked thing
        is a candidate even when word counting ranks it low (a popular topic has thousands of passages that repeat its name). Longer matching titles first."""
        toks = [stem(w) for w in words(query) if w not in QUESTION_WORDS and len(w) >= 2 and not w.isdigit()]
        grams = {}
        for n in (4, 3, 2, 1):
            for i in range(len(toks) - n + 1):
                grams.setdefault(" ".join(toks[i:i + n]), n)
        if not grams or "ntitle" not in self._cols:
            return []
        with self.lock:
            marks = ",".join("?" * len(grams))
            rows = self.db.execute(f"SELECT file, off, pid, title, url, kind, ntitle FROM passages WHERE lead = 1 AND ntitle IN ({marks}) AND title NOT LIKE '%দ্ব্যর্থতা নিরসন%'", list(grams)).fetchall()
            rows.sort(key=lambda r: -grams[r[6]])
            return [(Passage(pid, self._text(fid, off), title, os.path.splitext(self.files[fid])[0], TIER_OF_KIND.get(kind, "bulk"), url, lead=True), 1000.0 + grams[nt])
                    for fid, off, pid, title, url, kind, nt in rows[:limit]]

    def search(self, query: str, k: int = 10) -> List[Tuple[Passage, float]]:
        leads = self.title_leads(query)
        found = self._bm25(query, k)
        seen = {p.id for p, _ in leads}
        return (leads + [h for h in found if h[0].id not in seen])[:k]

    def _bm25(self, query: str, k: int) -> List[Tuple[Passage, float]]:
        terms = list(dict.fromkeys(content_terms(query, drop_question_words=True)))
        if not terms:
            return []
        with self.lock:
            dfs = {t: self._df(t) for t in terms}
            known = [t for t in terms if dfs[t] > 0]
            rare = [t for t in known if dfs[t] <= self.max_df]
            use = rare or known                                   # very common words ("বাংলাদেশ") only rank when nothing rarer is asked
            if not use:
                return []
            match = " OR ".join('"%s"' % t.replace('"', "") for t in use)
            rows = self.db.execute(
                "SELECT p.file, p.off, p.pid, p.title, p.url, p.kind, bm25(fts), " + ("p.lead" if self.has_lead else "0") + " FROM fts JOIN passages p ON p.id = fts.rowid WHERE fts MATCH ? AND p.title NOT LIKE '%দ্ব্যর্থতা নিরসন%' ORDER BY bm25(fts) LIMIT ?",
                (match, k)).fetchall()                      # a disambiguation page ("X (দ্ব্যর্থতা নিরসন)") only lists other pages
            out = []
            for fid, off, pid, title, url, kind, score, lead in rows:
                out.append((Passage(pid, self._text(fid, off), title, os.path.splitext(self.files[fid])[0], TIER_OF_KIND.get(kind, "bulk"), url, lead=bool(lead)), -score))
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--sets", default=",".join(DEFAULT_SETS), help="comma list of: " + ", ".join(SETS))
    b.add_argument("--out", default=DEFAULT_DB)
    b.add_argument("--limit", type=int, default=0, help="stop after N passages (a quick test)")
    m = sub.add_parser("migrate", help="add the lead-passage flag to an index built before it existed")
    m.add_argument("--db", default=DEFAULT_DB)
    q = sub.add_parser("query")
    q.add_argument("text")
    q.add_argument("--db", default=DEFAULT_DB)
    q.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "build":
        bad = [s for s in a.sets.split(",") if s not in SETS]
        if bad:
            ap.error(f"unknown set(s): {bad}")
        stats = build(a.out, a.sets.split(","), limit=a.limit)
        print({k: v for k, v in stats.items() if v})
    elif a.cmd == "migrate":
        migrate_lead(a.db)
    else:
        t0 = time.time()
        idx = CorpusIndex(a.db)
        hits = idx.search(a.text, a.k)
        print(f"{len(idx):,} passages indexed; {len(hits)} hits in {time.time() - t0:.2f} s")
        for p, s in hits:
            print(f"\n[{s:.2f}] {p.title} | {p.source} | {p.tier}\n  {p.text[:200]}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Turn the REVIEWED sheet into the knowledge-base file the system loads.

    python kb/build_kb.py --sheet kb/candidates.csv --sheet kb/web_candidates.csv --out data/kb.jsonl

Only rows whose `status` is `ok` are written. `ok` means a person who reads Bangla compared the text with its source (the `url` /
`book_or_article` and `passage_id` columns) and confirmed it is correct and self-contained. draft / check / bad rows are never written.
Several `ok` rows for one topic are all kept (more phrasings of the same fact help retrieval); mark the weaker ones `bad`.
"""
import argparse
import collections
import csv
import json
import os

csv.field_size_limit(10 ** 9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", action="append", help="a reviewed sheet; repeat for several (default kb/candidates.csv)")
    ap.add_argument("--out", default="data/kb.jsonl")
    ap.add_argument("--include-unreviewed", action="store_true", help="DEVELOPMENT ONLY: also write draft / check rows with their real status (never `ok`); load them with CRAG_KB_ACCEPT=ok,draft,check")
    a = ap.parse_args()
    rows = [r for sheet in (a.sheet or ["kb/candidates.csv"]) for r in csv.DictReader(open(sheet, encoding="utf-8-sig"))]
    status = collections.Counter(r["status"].strip().lower() for r in rows)
    keep = ("ok", "draft", "check") if a.include_unreviewed else ("ok",)
    ok = [r for r in rows if r["status"].strip().lower() in keep]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in ok:
            f.write(json.dumps(dict(id=r["id"], title=r["title"], text=r["text"], source=r["source"], url=r["url"], domain=r["domain"],
                                    book_or_article=r["book_or_article"], passage_id=r["passage_id"], status=r["status"].strip().lower()), ensure_ascii=False) + "\n")
    print("sheet status:", dict(status))
    print("written (status %s):" % "/".join(keep), len(ok), dict(collections.Counter(r["domain"] for r in ok)), "->", a.out)
    if not ok:
        print("nothing is `ok` yet: review kb/candidates.csv (set status to ok or bad), then run this again")


if __name__ == "__main__":
    main()

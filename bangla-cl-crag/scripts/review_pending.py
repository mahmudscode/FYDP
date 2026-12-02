#!/usr/bin/env python3
"""List the quarantined web passages and promote or reject them. Only a person promotes (docs/DATA.md).

    python scripts/review_pending.py list
    python scripts/review_pending.py promote WEB_ID --to data/kb.jsonl     # after checking the text against its URL
    python scripts/review_pending.py reject WEB_ID
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crag.factory import DEFAULT_PENDING          # noqa: E402
from crag.memory_updater import PendingStore      # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "promote", "reject"])
    ap.add_argument("id", nargs="?")
    ap.add_argument("--store", default=DEFAULT_PENDING)
    ap.add_argument("--to", help="verified KB jsonl to append to (promote)")
    a = ap.parse_args()
    store = PendingStore(a.store)
    if a.action == "list":
        for r in store.records("pending"):
            print(f"{r['id']}  {r.get('source')}  {r.get('title')}\n   {r.get('url')}\n   BN: {r['text'][:140]}\n   EN: {r.get('text_en', '')[:140]}\n")
        print(len(store.records("pending")), "pending")
        return
    rec = next((r for r in store.records() if r["id"] == a.id), None)
    if rec is None:
        sys.exit(f"no record {a.id}")
    if a.action == "promote":
        if not a.to:
            sys.exit("--to is required")
        with open(a.to, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(id=rec["id"], title=rec.get("title", ""), text=rec["text"], source=rec.get("source", ""), url=rec.get("url", ""), status="ok"), ensure_ascii=False) + "\n")
        store.set_status(a.id, "promoted")
    else:
        store.set_status(a.id, "rejected")
    print(a.action, a.id, "done")


if __name__ == "__main__":
    main()

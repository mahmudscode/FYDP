#!/usr/bin/env python3
"""Before a demo, with internet on: run every demo question through the web route so the results sit in the quarantine store and
work offline later. Questions the local KB already answers are skipped by the pipeline itself.

    KB=data/kb.jsonl python scripts/prewarm.py topics.txt        # one question per line
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crag.factory import build_lite       # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    pipe = build_lite(os.environ.get("KB", "data/kb.jsonl"))
    for q in (l.strip() for l in open(sys.argv[1], encoding="utf-8")):
        if not q:
            continue
        r = pipe.answer(q, web=True)
        print(f"{r['route']:10} {r['grade']['outcome'] if r['grade'] else '-':10} {(r['web'] or {}).get('status', '-'):10} {q}")


if __name__ == "__main__":
    main()

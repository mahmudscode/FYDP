"""Check the question bank before using it:  python evaluation/check_questions.py

Reports the counts per category and domain, duplicate ids and questions, empty references, and regex keys that do not compile.
It also tests every key against its own reference as a smoke test where that is possible (a key that does not match the reference text of a fact row is probably wrong).
Exit code 1 when something is wrong.
"""
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CATEGORIES, QUESTIONS, ensure_utf8_stdout, load_questions  # noqa: E402


def to_en(text):
    return text.translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))


def main():
    ensure_utf8_stdout()
    qs = load_questions(QUESTIONS)
    if not qs:
        raise SystemExit("no questions: run  python evaluation/data/build_questions.py  first")
    problems = []
    print(f"{len(qs)} questions")
    print("by category:", dict(Counter(q["category"] for q in qs)))
    print("by domain:  ", dict(Counter(q["domain"] for q in qs)))
    ids = Counter(q["id"] for q in qs)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    texts = Counter(q["question"] for q in qs)
    problems += [f"duplicate question: {t[:50]}" for t, n in texts.items() if n > 1]
    for q in qs:
        if q["category"] not in CATEGORIES:
            problems.append(f"{q['id']}: unknown category {q['category']}")
        if not q.get("ref"):
            problems.append(f"{q['id']}: empty reference")
        for field in ("expect", "forbid"):
            if q.get(field):
                try:
                    re.compile(q[field])
                except re.error as e:
                    problems.append(f"{q['id']}: {field} does not compile: {e}")
        if q["category"] in ("fact", "false_premise") and not q.get("expect"):
            problems.append(f"{q['id']}: no expect regex")
        if q["category"] == "fact" and q.get("expect"):
            ref = to_en(q["ref"])
            if not re.search(q["expect"], ref, re.I | re.S):
                print(f"  note: {q['id']} key does not match its own reference text (fine if the reference is worded differently): {q['expect'][:50]} vs {q['ref'][:40]}")
    fp = sum(q["category"] == "false_premise" for q in qs)
    print(f"false-premise questions: {fp} (a report needs at least 20 to say anything about them)")
    if problems:
        print("\nPROBLEMS:")
        print("\n".join("  " + p for p in problems))
        sys.exit(1)
    print("question bank OK")


if __name__ == "__main__":
    main()

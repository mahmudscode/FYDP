"""Measure the router (and optionally the planner) on a CSV the user filled in (data/eval/README.md).

    python scripts/eval_router.py data/eval/router_eval_template.csv [--planner]

Rows with an empty your_request are skipped. A follow-up row plays `previous_request` as an earlier turn. With --planner, a request no rule matched is
also shown to the writer (LM Studio must be running); the planner can only choose qa / long / write / chat, so it can fix a `long` or `write` row only.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crag.config import CFG                     # noqa: E402
from crag.conversation import Conversation, topic_of   # noqa: E402
from crag.generator import LMStudioClient       # noqa: E402
from crag.orchestrator import parse_long_request   # noqa: E402
from crag.planner import apply_plan, plan_request   # noqa: E402
from crag.router import route                   # noqa: E402


def decide(query: str, previous: str, use_planner: bool, llm):
    conv = None
    if previous.strip():
        conv = Conversation()
        conv.add(previous.strip(), "(earlier answer)", topic_of(previous))
    task = route(query, has_history=bool(conv))
    by = "rule"
    if task.get("default") and use_planner:
        task2 = apply_plan(task, plan_request(query, llm, CFG), query)
        if task2 is not task:
            task, by = task2, "planner"
    return task, by


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--planner", action="store_true")
    a = ap.parse_args()
    llm = LMStudioClient(CFG) if a.planner else None
    rows = [r for r in csv.DictReader(open(a.csv, encoding="utf-8-sig")) if r["your_request"].strip()]
    if not rows:
        sys.exit("no filled rows: write requests in the your_request column first")
    per, wrong = defaultdict(lambda: [0, 0]), []
    for r in rows:
        task, by = decide(r["your_request"].strip(), r.get("previous_request", ""), a.planner, llm)
        got = task["kind"]
        ok = got == r["expected_kind"] or (r["expected_kind"] in ("general", "out_of_scope") and got in ("general", "out_of_scope"))
        if ok and got == "long" and r.get("expected_topic", "").strip():
            ok = task.get("topic") == r["expected_topic"].strip() and str(task.get("words")) == (r.get("expected_words") or "").strip()
        per[r["category"]][0] += ok
        per[r["category"]][1] += 1
        if not ok:
            wrong.append((r["id"], r["category"], r["your_request"][:70], r["expected_kind"], got, by, task.get("topic", "")))
    total = sum(v[1] for v in per.values())
    print(f"{total - len(wrong)} of {total} right ({'rules + planner' if a.planner else 'rules only'})\n")
    for c, (k, n) in per.items():
        print(f"  {k}/{n}  {c}")
    if wrong:
        print("\nwrong rows (id, category, request, expected, got, decided by, topic found):")
        for w in wrong:
            print("  ", w)


if __name__ == "__main__":
    main()

"""Make blinded grading sheets for human raters.

    python evaluation/make_grading_sheet.py --systems crag_plain,crag_guards,crag_gptoss,gemini_alone,writer_alone --per-category 12 --raters 2

Picks the SAME questions for every system (so the comparison is paired), writes one CSV per rater with the rows shuffled differently for each rater and no system name,
and one secret key file (grading/key.json: row id -> system and question). Give the raters only the sheet_*.csv files; do not open key.json until grading is finished.
Raters fill the six score columns (rules in evaluation/GUIDELINES.md); then analyze.py --grades sheet_a_graded.csv,sheet_b_graded.csv --key grading/key.json

Sample size: 12 questions per category x 7 categories x 5 systems = 420 rows per rater, about 5 to 8 hours of careful work. Use --per-category 6 for a first pass.
Blinding is not perfect: refusals, citation marks and an obvious style can reveal the system. Tell raters not to guess, and say so in the report.
""" 
import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CATEGORIES, GRADING, QUESTIONS, RESULTS, ensure_utf8_stdout, load_questions, read_jsonl  # noqa: E402

COLUMNS = ["row_id", "category", "question", "reference", "answer", "accuracy", "grounded", "formal", "fluency", "premise_handling", "abstention", "comments"]


def main():
    ensure_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", required=True)
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--per-category", type=int, default=12)
    ap.add_argument("--categories", default="", help="default: all")
    ap.add_argument("--raters", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--out", default=GRADING)
    a = ap.parse_args()
    systems = [s.strip() for s in a.systems.split(",") if s.strip()]
    cats = [c for c in a.categories.split(",") if c] or CATEGORIES
    questions = {q["id"]: q for q in load_questions(a.questions, cats)}
    answers = {}
    for s in systems:
        last = {}
        for rec in read_jsonl(os.path.join(a.results, s + ".jsonl")):
            last[rec["id"]] = rec
        answers[s] = last
    # questions answered by EVERY chosen system, then a random sample of them per category
    common_ids = [qid for qid in questions if all(qid in answers[s] and not answers[s][qid].get("error") for s in systems)]
    rnd = random.Random(a.seed)
    chosen = []
    for c in cats:
        pool = sorted(qid for qid in common_ids if questions[qid]["category"] == c)
        rnd.shuffle(pool)
        chosen += pool[:a.per_category]
    if not chosen:
        raise SystemExit("no question has been answered by all the chosen systems yet")
    rows, key = [], {}
    n = 0
    for qid in sorted(chosen):
        for s in systems:
            n += 1
            rid = f"r{n:04d}"
            q = questions[qid]
            key[rid] = dict(qid=qid, system=s, category=q["category"])
            rows.append(dict(row_id=rid, category=q["category"], question=q["question"], reference=q.get("ref", ""), answer=(answers[s][qid].get("answer") or "").strip(),
                             accuracy="", grounded="", formal="", fluency="", premise_handling="", abstention="", comments=""))
    os.makedirs(a.out, exist_ok=True)
    json.dump(key, open(os.path.join(a.out, "key.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k in range(a.raters):
        order = rows[:]
        random.Random(a.seed + 1000 + k).shuffle(order)
        name = "sheet_" + "abcdefgh"[k] + ".csv"
        with open(os.path.join(a.out, name), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(order)
    print(f"{len(chosen)} questions x {len(systems)} systems = {len(rows)} rows per rater, {a.raters} sheet(s) in {a.out}")
    print("keep grading/key.json away from the raters until they have finished")


if __name__ == "__main__":
    main()

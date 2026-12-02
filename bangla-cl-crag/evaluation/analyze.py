"""Turn the stored answers (and, if you have them, the human grades) into the tables for the report.

    python evaluation/analyze.py                                  # everything found in evaluation/results/
    python evaluation/analyze.py --results evaluation/results/pilot
    python evaluation/analyze.py --grades evaluation/grading/graded_a.csv,evaluation/grading/graded_b.csv --key evaluation/grading/key.json

Writes (next to the results):  summary.md   summary.json   per_question.csv
Tables 
  1. automatic primary score, system x category (mean, n)
  2. health: refusals, fake citations, foreign letters, junk, backend failures, words, seconds
  3. paired comparisons with 95% bootstrap intervals and an exact McNemar test (the pairs are listed in PAIRS)
  4. ablations: the full system minus one guard, on the categories where the guard can matter
  5. style-rule pass rates (crag/style_score.py)
  6. human grades per system (mean and 95% interval over questions) and inter-rater kappa, when --grades is given
Read the paired tables, not the raw means: a difference whose interval contains 0 is not a finding. Several comparisons are made, so treat a single p < 0.05 with care.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CATEGORIES, QUESTIONS, RESULTS, ensure_utf8_stdout, load_questions, read_jsonl, system_files  # noqa: E402
import metrics as M  # noqa: E402
import systems as S  # noqa: E402

PAIRS = [("writer_alone", "plain_rag"), ("plain_rag", "rag_rerank"), ("rag_rerank", "crag_plain"), ("plain_rag", "crag_plain"), ("crag_plain", "crag_guards"), ("crag_guards", "crag_gptoss"), ("crag_guards", "crag_gemini"),
         ("crag_gptoss", "crag_gemini"), ("gemini_alone", "crag_gemini"), ("gptoss_alone", "crag_gptoss"), ("writer_alone", "crag_gptoss")]
BINARY_CATS = ("fact", "false_premise", "unanswerable", "translation")


def load_results(results_dir, questions):
    qmap = {q["id"]: q for q in questions}
    table = {}
    for fname in sorted(os.listdir(results_dir)) if os.path.isdir(results_dir) else []:
        if not fname.endswith(".jsonl"):
            continue
        name, last = fname[:-6], {}
        for rec in read_jsonl(os.path.join(results_dir, fname)):
            last[rec["id"]] = rec                              # the LAST line per question wins (a retried error is replaced)
        rows = {}
        for qid, rec in last.items():
            q = qmap.get(qid)
            if not q:
                continue
            score, det = M.auto_score(q, rec)
            rows[qid] = dict(q=q, rec=rec, score=score, det=det, common=M.common_metrics(q, rec))
        table[name] = rows
    return table


def fmt(x, nd=2):
    return "–" if x is None or x != x else f"{x:.{nd}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def table_main(res):
    rows = []
    for name, d in res.items():
        cells = []
        for c in CATEGORIES:
            sc = [r["score"] for r in d.values() if r["q"]["category"] == c and r["score"] is not None]
            cells.append(f"{fmt(M.mean(sc))} ({len(sc)})" if sc else "–")
        rows.append([name] + cells)
    return md_table(["system"] + CATEGORIES, rows)


def table_health(res):
    rows = []
    for name, d in res.items():
        rs = list(d.values())
        facts = [r for r in rs if r["q"]["category"] == "fact"]
        unans = [r for r in rs if r["q"]["category"] == "unanswerable"]
        n = len(rs) or 1
        rows.append([name, len(rs),
                     fmt(M.mean([float(r["det"].get("refused", False)) for r in facts])),
                     fmt(M.mean([float(r["det"].get("abstained", False)) for r in unans])),
                     fmt(sum(r["common"]["fake_cites"] for r in rs) / n), fmt(sum(r["common"]["foreign_letters"] > 0 for r in rs) / n),
                     fmt(sum(r["common"]["junk"] for r in rs) / n), fmt(sum(r["common"]["evidence_failed"] for r in rs) / n),
                     fmt(M.mean([r["det"].get("n_words") for r in rs]), 0), fmt(M.mean([r["common"]["seconds"] for r in rs]), 1),
                     sum(bool(r["rec"].get("error")) for r in rs)])
    return md_table(["system", "answers", "fact refusal rate", "unanswerable abstained", "fake-citation rate", "foreign-letter rate", "junk rate",
                     "backend failed", "mean words", "mean seconds", "harness errors"], rows)


def scores_of(d, cats=None):
    return {qid: r["score"] for qid, r in d.items() if r["score"] is not None and (cats is None or r["q"]["category"] in cats)}


def table_pairs(res, pairs):
    rows = []
    for a, b in pairs:
        if a not in res or b not in res:
            continue
        for label, cats in [("all", None)] + [(c, [c]) for c in CATEGORIES]:
            sa, sb = scores_of(res[a], cats), scores_of(res[b], cats)
            pd = M.paired_diff(sb, sa)                           # b minus a: positive = b is better
            if pd["n"] < 5:
                continue
            ba = {k: float(v >= 1) for k, v in sa.items()}
            bb = {k: float(v >= 1) for k, v in sb.items()}
            oa, ob, p = M.mcnemar_exact(bb, ba)
            rows.append([f"{b} − {a}", label, pd["n"], fmt(pd["diff"], 3), f"[{fmt(pd['lo'], 3)}, {fmt(pd['hi'], 3)}]", f"{ob}/{oa}", fmt(p, 3),
                         "yes" if (pd["lo"] > 0 or pd["hi"] < 0) else "no"])
    return md_table(["comparison (second − first)", "category", "n", "mean diff", "95% CI", "only-first-right / only-second-right", "McNemar p", "CI excludes 0"], rows)


def table_ablation(res, ablation_backend):
    base = S.full_system_for("abl_no_dangling", ablation_backend)
    rows = []
    for g in S.GUARDS:
        name = f"abl_no_{g}"
        if name not in res or base not in res:
            continue
        cats = S.ABLATION_CATEGORIES[g]
        sa, sb = scores_of(res[name], cats), scores_of(res[base], cats)
        pd = M.paired_diff(sa, sb)                               # ablated minus full: negative = the guard helps
        ba, bb = {k: float(v >= 1) for k, v in sa.items()}, {k: float(v >= 1) for k, v in sb.items()}
        o_abl, o_full, p = M.mcnemar_exact(ba, bb)
        rows.append([g, ", ".join(cats), pd["n"], fmt(pd["diff"], 3), f"[{fmt(pd['lo'], 3)}, {fmt(pd['hi'], 3)}]", f"{o_full}/{o_abl}", fmt(p, 3)])
    head = ["guard switched off", "categories", "n", f"score without it − full ({base})", "95% CI", "only-full-right / only-ablated-right", "McNemar p"]
    return md_table(head, rows) if rows else "(no ablation results yet)"


def table_style(res):
    rows = []
    for name, d in res.items():
        passes = [r["common"]["style_pass"] for r in d.values() if r["common"]["style_pass"] is not None]
        fails = defaultdict(int)
        for r in d.values():
            for rule in r["common"]["style_failed"]:
                fails[rule] += 1
        top = ", ".join(f"{k} ×{v}" for k, v in sorted(fails.items(), key=lambda kv: -kv[1])[:4])
        rows.append([name, len(passes), fmt(M.mean([float(p) for p in passes])), top])
    return md_table(["system", "scored", "all style rules pass", "most failed rules"], rows)


def human_tables(grade_files, key_path, res):
    key = json.load(open(key_path, encoding="utf-8"))
    crit = ["accuracy", "grounded", "formal", "fluency", "premise_handling", "abstention"]
    graded = defaultdict(list)                                    # rater -> rows
    for gi, path in enumerate(grade_files):
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                graded[gi].append(r)
    by_sys = defaultdict(lambda: defaultdict(list))               # system -> criterion -> [(qid, value averaged over raters)]
    per_item = defaultdict(lambda: defaultdict(list))
    for gi, rows in graded.items():
        for r in rows:
            k = key.get(r["row_id"])
            if not k:
                continue
            for c in crit:
                v = (r.get(c) or "").strip()
                if v != "":
                    try:
                        per_item[(k["system"], k["qid"], c)][gi] = float(v)
                    except (TypeError, ValueError):
                        pass
    for (system, qid, c), by_rater in per_item.items():
        vals = list(by_rater.values()) if isinstance(by_rater, dict) else by_rater
        by_sys[system][c].append(sum(vals) / len(vals))
    rows = []
    for system, cd in sorted(by_sys.items()):
        cells = []
        for c in crit:
            v = cd.get(c, [])
            lo, hi = M.bootstrap_ci(v) if v else (float("nan"), float("nan"))
            cells.append(f"{fmt(M.mean(v))} [{fmt(lo)}, {fmt(hi)}] (n={len(v)})" if v else "–")
        rows.append([system] + cells)
    text = "accuracy 0/1/2, grounded 0/1, formal 1-5, fluency 1-5, premise_handling 0/1/2 (false-premise rows), abstention 0/1 (unanswerable rows)\n\n"
    text += md_table(["system"] + crit, rows)
    if len(graded) >= 2:
        ks = []
        for c in crit:
            a = {r["row_id"]: (r.get(c) or "").strip() for r in graded[0]}
            b = {r["row_id"]: (r.get(c) or "").strip() for r in graded[1]}
            ids = [i for i in a if i in b]
            ks.append([c, len([i for i in ids if a[i] != "" and b[i] != ""]), fmt(M.cohen_kappa([a[i] for i in ids], [b[i] for i in ids]), 2)])
        text += "\n\nInter-rater agreement (raters 1 and 2), Cohen's kappa (above 0.6 is usually called substantial):\n\n" + md_table(["criterion", "items rated by both", "kappa"], ks)
    return text


def write_per_question(res, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "id", "category", "score", "refused", "seconds", "foreign_letters", "fake_cites", "style_pass", "flags", "answer"])
        for name, d in res.items():
            for qid, r in sorted(d.items()):
                w.writerow([name, qid, r["q"]["category"], r["score"], r["det"].get("refused"), r["common"]["seconds"], r["common"]["foreign_letters"],
                            r["common"]["fake_cites"], r["common"]["style_pass"], " ".join(r["rec"].get("flags") or []), (r["rec"].get("answer") or "").replace("\n", " ⏎ ")])


def main():
    ensure_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--ablation-backend", default="gpt-oss", choices=["gpt-oss", "gemini", "auto", "off"])
    ap.add_argument("--grades", default="", help="comma list of graded sheet CSVs (one per rater)")
    ap.add_argument("--key", default=os.path.join(os.path.dirname(RESULTS), "grading", "key.json"))
    ap.add_argument("--pairs", default="", help="extra comparisons as a:b,c:d")
    a = ap.parse_args()
    questions = load_questions(a.questions)
    res = load_results(a.results, questions)
    if not res:
        raise SystemExit(f"no results in {a.results}")
    pairs = PAIRS + [tuple(p.split(":")) for p in a.pairs.split(",") if ":" in p]
    parts = ["# Evaluation summary", f"Questions: {len(questions)} ({', '.join(f'{c} {sum(q['category'] == c for q in questions)}' for c in CATEGORIES)}). Systems: {', '.join(res)}.",
             "Automatic scores are a screen (regex keys written by Claude, not yet human-checked); the paragraph categories need the human grades below.",
             "## 1. Automatic primary score (mean, number of answers)", table_main(res),
             "## 2. Health", table_health(res),
             "## 3. Paired comparisons (second system minus first; positive = the second is better)", table_pairs(res, pairs),
             f"## 4. Ablations (the full system with backend '{a.ablation_backend}' minus one guard; negative = the guard helps)", table_ablation(res, a.ablation_backend),
             "## 5. Style rules (crag/style_score.py, docs/STYLE_RUBRIC.md)", table_style(res)]
    if a.grades:
        if not os.path.exists(a.key):
            raise SystemExit(f"grading key not found: {a.key}")
        parts += ["## 6. Human grades", human_tables([g for g in a.grades.split(",") if g], a.key, res)]
    text = "\n\n".join(parts) + "\n"
    out = a.results
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write(text)
    json.dump({name: {qid: dict(score=r["score"], det=r["det"], common=r["common"]) for qid, r in d.items()} for name, d in res.items()},
              open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    write_per_question(res, os.path.join(out, "per_question.csv"))
    print(text)
    print(f"\nwritten: {out}/summary.md, summary.json, per_question.csv")


if __name__ == "__main__":
    main()

"""Run systems on the question bank and store every answer.

    python evaluation/run_eval.py --list                               # systems, what each needs, what is available now
    python evaluation/run_eval.py --systems preset:main --pilot        # 5 questions per category: a quick check that everything works
    python evaluation/run_eval.py --systems preset:main                # the full main comparison
    python evaluation/run_eval.py --systems preset:ablation            # one guard switched off at a time (each on the categories where it can matter)
    python evaluation/run_eval.py --systems crag_gptoss,crag_gemini --categories false_premise,fact

Results go to evaluation/results/<system>.jsonl, ONE LINE PER ANSWER, written and flushed after each answer.
After a power cut or a crash just run the same command again: finished (system, question) pairs are skipped.
Prerequisites are checked per system; a system whose prerequisite is missing (LM Studio not loaded, no key) is skipped with a message and can be run later.
Start LM Studio first for every system except gemini_alone / gptoss_alone:  lms server start --port 1234 ; lms load fydp-stage2-qwen3 --identifier fydp-stage2-qwen3 --context-length 4096 --gpu max -y
""" 
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CATEGORIES, QUESTIONS, RESULTS, append_jsonl, ensure_utf8_stdout, load_questions, read_jsonl  # noqa: E402
import systems as S  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", default="preset:main", help="comma list of system names or preset:main|ablation|all")
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--categories", default="", help="comma list, default all")
    ap.add_argument("--ids", default="", help="comma list of question ids")
    ap.add_argument("--per-category", type=int, default=0, help="only the first N questions of each category")
    ap.add_argument("--pilot", action="store_true", help="same as --per-category 5, written to results/pilot/ so the real results stay clean")
    ap.add_argument("--kb", default="data/kb_dev.jsonl", help="the knowledge base file, relative to bangla-cl-crag/")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = repeatable answers (recommended for evaluation)")
    ap.add_argument("--web", action="store_true", help="allow the web lookup (off by default: web results change over time and make runs unrepeatable)")
    ap.add_argument("--ablation-backend", default="gpt-oss", choices=["gpt-oss", "gemini", "auto", "off"], help="backend of the full system that the abl_no_* systems are cut from")
    ap.add_argument("--reranker", default="", help="path of the bge reranker folder (default: ../models/bge-reranker-v2-m3)")
    ap.add_argument("--out-dir", default="", help="results folder (relative to evaluation/results/, or absolute): keep an experiment apart from the main results")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and a rough time estimate, run nothing")
    return ap.parse_args()


def resolve(spec):
    names = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        names += S.PRESETS[part[7:]] if part.startswith("preset:") else [part]
    return list(dict.fromkeys(names))


def main():
    ensure_utf8_stdout()
    a = parse()
    names = resolve(a.systems)
    known = set(S.PRESETS["all"])
    bad = [n for n in names if n not in known]
    if bad:
        raise SystemExit(f"unknown systems: {bad}\nknown: {sorted(known)}")
    ctx = S.Context(a.kb, a.temperature, a.web, a.ablation_backend, a.reranker or None)
    have = ctx.available()
    if a.list:
        print("available now:", sorted(have - {"pipeline"}))
        for n in S.PRESETS["all"]:
            need = S.needs(n, a.ablation_backend)
            needs_txt = ", ".join(sorted(need - {"pipeline"})) or "-"
            print(f"  {n:22s} needs {needs_txt:28s} {'OK' if need <= have else 'MISSING ' + str(sorted(need - have))}")
        return
    cats = [c for c in a.categories.split(",") if c] or None
    ids = {i for i in a.ids.split(",") if i} or None
    per = 5 if a.pilot else a.per_category
    out_dir = (a.out_dir if os.path.isabs(a.out_dir) else os.path.join(RESULTS, a.out_dir)) if a.out_dir else (os.path.join(RESULTS, "pilot") if a.pilot else RESULTS)
    plan = []
    for n in names:
        use = cats
        if n.startswith("abl_no_"):
            allowed = S.ABLATION_CATEGORIES[n[7:]]
            use = [c for c in (cats or CATEGORIES) if c in allowed]
        qs = load_questions(a.questions, use, ids, per)
        done = {r["id"] for r in read_jsonl(os.path.join(out_dir, n + ".jsonl")) if not r.get("error")}
        plan.append((n, [q for q in qs if q["id"] not in done], len(qs)))
    print(f"temperature {a.temperature} | web {'on' if a.web else 'off'} | results in {out_dir}")
    total = 0
    for n, todo, total_q in plan:
        miss = S.needs(n, a.ablation_backend) - have
        est = len(todo) * (6 if n.endswith("_alone") else 25) / 60
        print(f"  {n:22s} {total_q - len(todo):4d}/{total_q} done, {len(todo):4d} to run, about {est:5.0f} min" + (f"   SKIPPED: missing {sorted(miss)}" if miss else ""))
        total += 0 if miss else est
    print(f"rough total: {total:.0f} min ({total / 60:.1f} h); essays and search-help questions are slower than average")
    if a.dry_run:
        return
    for n, todo, total_q in plan:
        miss = S.needs(n, a.ablation_backend) - have
        if miss:
            print(f"\n[{n}] skipped: missing {sorted(miss)}")
            continue
        if not todo:
            continue
        print(f"\n[{n}] {len(todo)} questions")
        path = os.path.join(out_dir, n + ".jsonl")
        t0, errors = time.time(), 0
        for i, q in enumerate(todo, 1):
            rec = ctx.run(n, q)
            append_jsonl(path, rec)
            errors += bool(rec.get("error"))
            elapsed = time.time() - t0
            eta = elapsed / i * (len(todo) - i)
            flag = " ERROR " + rec["error"][:70] if rec.get("error") else ""
            print(f"  {i:4d}/{len(todo)} {q['id']} {q['category']:14s} {rec['seconds']:6.1f}s  eta {eta / 60:5.1f} min{flag}", flush=True)
        print(f"[{n}] finished, {errors} errors (errors are retried on the next run)")


if __name__ == "__main__":
    main()

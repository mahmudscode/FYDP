"""Gate between the pilot and the long run:  python evaluation/pilot_gate.py [results/pilot]

Reads the pilot answers and stops the long run (exit code 1) if a system that ran produced no answer, or if more than half of its answers are errors.
A broken setup (LM Studio not answering, a wrong path, a dead API key) then costs minutes, not a night.
Systems skipped for a missing prerequisite have no file and are not counted. Exit 0: go on. Exit 1: some system failed.
The names of the failing systems are written to <folder>/FAILED_SYSTEMS (one line, comma separated) so that run_all.sh can drop an API system (for example when the Gemini
daily quota is used up) and still go on, but stop when a local system is broken. A backend system (crag_gptoss, crag_gemini, crag_auto) also fails when the backend model
did not answer for more than half of the questions that use it: it would then just repeat crag_guards.
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ensure_utf8_stdout, read_jsonl  # noqa: E402


def main():
    ensure_utf8_stdout()
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS, "pilot")
    files = sorted(f for f in os.listdir(folder) if f.endswith(".jsonl")) if os.path.isdir(folder) else []
    if not files:
        print(f"pilot gate: no pilot results in {folder}")
        sys.exit(1)
    bad, failed_names = False, []
    for f in files:
        last = {}
        for rec in read_jsonl(os.path.join(folder, f)):
            last[rec["id"]] = rec
        n, errs = len(last), [r for r in last.values() if r.get("error")]
        empty = [r for r in last.values() if not r.get("error") and not (r.get("answer") or "").strip()]
        status = "ok"
        if n == 0 or len(errs) > n / 2:
            status, bad = "FAIL (more than half are errors)", True
        elif empty and len(empty) > n / 2:
            status, bad = "FAIL (more than half are empty answers)", True
        name = f[:-6]
        if status == "ok" and name in ("crag_gptoss", "crag_gemini", "crag_auto"):
            used = [r for r in last.values() if r.get("category") in ("fact", "false_premise", "tech_paragraph") and not r.get("error")]
            dead = [r for r in used if "evidence_failed" in (r.get("flags") or [])]
            if used and len(dead) > len(used) / 2:
                status, bad = f"FAIL (the backend model did not answer for {len(dead)} of {len(used)} questions)", True
        if status != "ok":
            failed_names.append(name)
        print(f"  {name:22s} {n:3d} answers, {len(errs)} errors, {len(empty)} empty  -> {status}")
        for msg, c in Counter(r["error"][:110] for r in errs).most_common(3):
            print(f"      {c}x {msg}")
    with open(os.path.join(folder, "FAILED_SYSTEMS"), "w", encoding="utf-8") as fh:
        fh.write(",".join(failed_names))
    print("pilot gate:", "some systems failed (listed above)" if bad else "passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

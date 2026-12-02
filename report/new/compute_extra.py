"""Extra numbers for the longer report: failure taxonomy of the final run, backend availability per run, per-category intervals, test counts. Writes data/extra.json."""
import json, os, sys, collections, subprocess
EV = "/home/rashedul/project/FYDP/bangla-cl-crag/evaluation"
sys.path.insert(0, EV); sys.path.insert(0, os.path.dirname(EV))
import metrics as M
M.ESSAY_MIN_WORDS = 238                                                      # the author accepts an essay up to 1% under the 240-word bar (238 words); the strict count is also reported
R = f"{EV}/results"
qs = {q["id"]: q for q in map(json.loads, open(f"{EV}/data/questions.jsonl"))}
load = lambda p: {json.loads(l)["id"]: json.loads(l) for l in open(p)} if os.path.exists(p) else {}
CLEAN_CATS = ("false_premise", "everyday", "long_essay", "translation")
_a, _b = load(f"{R}/rerun_fix/crag_gptoss.jsonl"), load(f"{R}/clean_auto/crag_auto.jsonl")
fin = {i: r for i, r in _a.items() if qs[i]["category"] not in CLEAN_CATS}                  # the final run: facts, unanswerable and technical paragraphs from 26 November,
fin.update({i: r for i, r in _b.items() if qs[i]["category"] in CLEAN_CATS})
_e4 = load(f"{R}/essay_v4/crag_auto.jsonl")
fin.update({i: r for i, r in _e4.items() if qs[i]["category"] == "long_essay"})                # the four degraded categories from the clean re-run of 27 November
out = {}
# failure taxonomy (final run)
tax = collections.defaultdict(collections.Counter)
for i, r in fin.items():
    q = qs[i]; c = q["category"]; s, d = M.auto_score(q, r)
    if s is None or s >= 1: tax[c]["correct"] += 1; continue
    if c == "fact": tax[c]["refused although the topic exists" if d["refused"] else "answered but key not matched"] += 1
    elif c == "false_premise": tax[c]["refused (half credit)" if d["refused"] else "premise accepted or no correction"] += 1
    elif c == "unanswerable": tax[c]["answered instead of declining"] += 1
    elif c == "tech_paragraph": tax[c]["refused" if d["refused"] else ("key term missing" if not d.get("key_match") else "too short or foreign script")] += 1
    elif c == "translation":
        why = [k for k, ok in (("required term missing", d.get("terms_ok")), ("number changed", d.get("numbers_kept"))) if not ok]
        if d.get("english_leak"): why.append("English word left")
        tax[c][" + ".join(why) or "refused"] += 1
    elif c == "everyday": tax[c]["too short or junk"] += 1
    elif c == "long_essay": tax[c]["shorter than 240 words" if d["n_words"] < 240 else "fewer than 2 sections"] += 1
out["taxonomy"] = {c: dict(v) for c, v in tax.items()}
# backend availability per run
def runinfo(path):
    d = load(path); n = len(d)
    cnt = collections.Counter(f for r in d.values() for f in r.get("flags", []) if f in ("evidence_failed", "review_failed", "outline_failed"))
    sc = [M.auto_score(qs[i], r)[0] for i, r in d.items()]; sc = [x for x in sc if x is not None]
    return dict(n=n, evidence_failed=cnt["evidence_failed"], review_failed=cnt["review_failed"], outline_failed=cnt["outline_failed"], mean=sum(sc) / len(sc) if sc else None)
out["runs"] = {k: runinfo(p) for k, p in {"run1": f"{R}/crag_gptoss.jsonl", "final": f"{R}/rerun_fix/crag_gptoss.jsonl", "fix2": f"{R}/rerun_fix2/crag_gptoss.jsonl", "fix3": f"{R}/rerun_fix3/crag_gptoss.jsonl", "fix4": f"{R}/rerun_fix4/crag_gptoss.jsonl", "clean": f"{R}/clean_auto/crag_auto.jsonl"}.items()}
# per category interval for the final run
by = collections.defaultdict(list)
for i, r in fin.items():
    s, _ = M.auto_score(qs[i], r)
    if s is not None: by[qs[i]["category"]].append(s)
out["cat_ci"] = {c: dict(n=len(v), mean=M.mean(v), lo=M.bootstrap_ci(v)[0], hi=M.bootstrap_ci(v)[1]) for c, v in by.items()}
# routes and flags of the final run
out["routes"] = dict(collections.Counter(r.get("route") for r in fin.values()))
out["flags_top"] = collections.Counter(f for r in fin.values() for f in r.get("flags", [])).most_common(18)
# words per answer
out["words"] = {c: dict(mean=sum(len((fin[i].get("answer") or "").split()) for i in fin if qs[i]["category"] == c) / max(1, sum(1 for i in fin if qs[i]["category"] == c))) for c in by}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "extra.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out["taxonomy"], ensure_ascii=False)); print(out["runs"]); print(out["routes"]); print(out["flags_top"][:12]); print({c: round(v['mean'], 0) for c, v in out['words'].items()})

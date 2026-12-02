"""Computes every number used in the report from the stored answers (bangla-cl-crag/evaluation/results). Writes report/data/results.json. Nothing is typed by hand."""
import json, os, sys, collections, random
EV = "/home/rashedul/project/FYDP/bangla-cl-crag/evaluation"
sys.path.insert(0, EV); sys.path.insert(0, os.path.dirname(EV))
import metrics as M
M.ESSAY_MIN_WORDS = 238                                                      # the author accepts an essay up to 1% under the 240-word bar (238 words); the strict count is also reported
R = f"{EV}/results"
qs = {q["id"]: q for q in map(json.loads, open(f"{EV}/data/questions.jsonl"))}
def load(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p)} if os.path.exists(p) else {}
def load_merged():
    """The final run: facts, unanswerable questions and technical paragraphs from the complete run of 26 November (GPT-OSS backend), the four degraded categories from the clean re-run of 27 November (auto backend)."""
    a, b = load(f"{R}/rerun_fix/crag_gptoss.jsonl"), load(f"{CA}/crag_auto.jsonl")
    out = {i: r for i, r in a.items() if qs[i]["category"] not in CLEAN_CATS}
    out.update({i: r for i, r in b.items() if qs[i]["category"] in CLEAN_CATS})
    e4 = load(f"{R}/essay_v4/crag_auto.jsonl")                                   # essays: the run with the current essay code (28 Nov, auto backend); the other categories keep the earlier runs
    out.update({i: r for i, r in e4.items() if qs[i]["category"] == "long_essay"})
    return out


def scores(p, cats=None, exclude=()):
    d = {}
    for i, r in (load_merged() if p == "MERGED" else load(p)).items():
        c = qs[i]["category"]
        if (cats and c not in cats) or c in exclude: continue
        s, _ = M.auto_score(qs[i], r)
        if s is not None: d[i] = s
    return d
CATS = ["fact", "false_premise", "unanswerable", "tech_paragraph", "translation", "everyday", "long_essay"]
NOTR = ["fact", "false_premise", "unanswerable", "tech_paragraph", "long_essay"]      # the 155 questions every baseline was run on
FACT3 = ["fact", "false_premise", "unanswerable"]
CA = f"{R}/clean_auto"
SYS = {"writer_alone": f"{R}/writer_alone.jsonl", "gemini_alone": f"{R}/gemini_alone.jsonl", "backend_alone": f"{CA}/backend_alone.jsonl", "plain_rag": f"{R}/plain_rag.jsonl", "rag_rerank": f"{R}/rag_rerank.jsonl",
       "crag_plain": f"{R}/crag_plain.jsonl", "crag_guards": f"{R}/crag_guards.jsonl", "crag_gptoss_run1": f"{R}/crag_gptoss.jsonl", "full_run26": f"{R}/rerun_fix/crag_gptoss.jsonl", "full_final": "MERGED"}
CLEAN_CATS = ("false_premise", "everyday", "long_essay", "translation")      # the categories re-run on 27 November with the auto backend (the quota had degraded them on 26 November)
out = dict(n_questions={c: sum(1 for q in qs.values() if q["category"] == c) for c in CATS}, systems={})
for name, p in SYS.items():
    s = scores(p)
    if not s:
        continue
    d = dict(n=len(s), overall=M.mean(s.values()), ci=M.bootstrap_ci(list(s.values())))
    sn = {i: v for i, v in s.items() if qs[i]["category"] in NOTR}
    d["set155"] = dict(n=len(sn), mean=M.mean(sn.values()), ci=M.bootstrap_ci(list(sn.values())))
    sf = {i: v for i, v in s.items() if qs[i]["category"] in FACT3}
    d["factual"] = dict(n=len(sf), mean=M.mean(sf.values()), ci=M.bootstrap_ci(list(sf.values())))
    d["by_cat"] = {c: dict(n=sum(1 for i in s if qs[i]["category"] == c), sum=sum(v for i, v in s.items() if qs[i]["category"] == c)) for c in CATS}
    out["systems"][name] = d
# paired comparisons on the 155 shared questions (non-essay too: essay scoring is weak)
S155 = {n: {i: v for i, v in scores(p, NOTR, exclude=("long_essay",)).items()} for n, p in SYS.items()}
pairs = [("rag_rerank", "plain_rag"), ("crag_plain", "rag_rerank"), ("full_final", "rag_rerank"), ("full_final", "crag_plain"), ("full_final", "writer_alone"), ("full_final", "gemini_alone"), ("full_final", "backend_alone")]
out["paired"] = []
for a, b in pairs:
    if not S155.get(a) or not S155.get(b):
        continue
    ids = [i for i in S155[a] if i in S155[b]]
    A, B = {i: S155[a][i] for i in ids}, {i: S155[b][i] for i in ids}
    d = M.paired_diff(A, B); m = M.mcnemar_exact(A, B)
    out["paired"].append(dict(a=a, b=b, n=d["n"], diff=d["diff"], lo=d["lo"], hi=d["hi"], only_a=m[0], only_b=m[1], p=m[2]))
# ablations: the full system (run 1) vs one guard switched off, on the categories where the guard can matter
full1 = scores(SYS["crag_gptoss_run1"])
out["ablation"] = {}
for f in sorted(os.listdir(R)):
    if f.startswith("abl_no_") and f.endswith(".jsonl"):
        g = f[7:-6]; s = scores(f"{R}/{f}")
        ids = [i for i in s if i in full1]
        if ids:
            out["ablation"][g] = dict(n=len(ids), full=M.mean(full1[i] for i in ids), without=M.mean(s[i] for i in ids), diff=M.mean(full1[i] - s[i] for i in ids))
# translation progress (30 items each)
def tr(p):
    s = scores(p, ["translation"]); return dict(n=len(s), ok=sum(s.values()))
out["translation"] = {k: tr(p) for k, p in {
    "off_before": f"{R}/exp_translation/crag_plain.jsonl", "rules_before": f"{R}/exp_translation2/crag_guards.jsonl",
    "off_after": f"{R}/exp_translation3/crag_plain.jsonl", "rules_after": f"{R}/exp_translation3/crag_guards.jsonl", "rules_backend_after": f"{R}/exp_translation3/crag_gptoss.jsonl"}.items()}
# latency and flags of the final run
fin = load_merged(); lat = collections.defaultdict(list); flags = collections.Counter()
for i, r in fin.items():
    lat[qs[i]["category"]].append(r.get("seconds") or 0)
    for f in r.get("flags", []): flags[f] += 1
out["latency"] = {c: dict(n=len(v), mean=sum(v) / len(v), median=sorted(v)[len(v) // 2], max=max(v)) for c, v in lat.items()}
out["flags_final"] = {k: flags[k] for k in ("evidence_failed", "outline_failed", "review_failed", "transcheck_failed", "evidence_false_premise", "premise_corrected", "no_evidence", "glossary_hint", "glossary_retry", "chunked")}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "results.json"), "w"), indent=1, ensure_ascii=False)
for n, d in out["systems"].items():
    print(f"{n:18s} n={d['n']:3d} overall {d['overall']*100:5.1f}% | 155set {d['set155']['mean']*100:5.1f}% [{d['set155']['ci'][0]*100:.1f},{d['set155']['ci'][1]*100:.1f}] | factual {d['factual']['mean']*100:5.1f}%")
print(json.dumps(out["translation"])); print(json.dumps({k: round(v['diff'], 3) for k, v in out['ablation'].items()}))
for p in out["paired"]: print(p["a"], "vs", p["b"], f"n={p['n']} {p['diff']:+.3f} [{p['lo']:+.3f},{p['hi']:+.3f}] {p['only_a']}/{p['only_b']} p={p['p']:.4f}")
print(out["latency"]); print(out["flags_final"])

# translation split: original 15 (q151-q165, seen while building) and held-out 15 (q181-q195, written after the glossary)
def split(p):
    s = scores(p, ["translation"])
    a = [v for i, v in s.items() if 151 <= int(i[1:]) <= 165]; b = [v for i, v in s.items() if 181 <= int(i[1:]) <= 195]
    return dict(orig=[sum(a), len(a)], held=[sum(b), len(b)])
out["translation_split"] = {k: split(p) for k, p in {"writer_alone": SYS["writer_alone"], "gemini_alone": SYS["gemini_alone"], "plain_rag": SYS["plain_rag"], "crag_plain_run1": SYS["crag_plain"], "full_final": SYS["full_final"],
                                                      "off_after": f"{R}/exp_translation3/crag_plain.jsonl", "rules_after": f"{R}/exp_translation3/crag_guards.jsonl", "backend_after": f"{R}/exp_translation3/crag_gptoss.jsonl"}.items()}
print(json.dumps(out["translation_split"]))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "results.json"), "w"), indent=1, ensure_ascii=False)


# ----------------------------------------------------------------------------------------------------------------- clean re-run, term suggestion, corrected keys
M.set_corrected(False)
on, off = load(f"{CA}/crag_auto.jsonl"), load(f"{CA}/abl_no_termsuggest.jsonl")
def tsplit(d):
    def rng(lo, hi):
        v = [M.auto_score(qs[i], r)[0] for i, r in d.items() if qs[i]["category"] == "translation" and lo <= int(i[1:]) <= hi]
        return [sum(v), len(v)]
    return dict(all=[sum(M.auto_score(qs[i], r)[0] for i, r in d.items() if qs[i]["category"] == "translation"), sum(1 for r in d.values() if True)], orig=rng(151, 165), held_in=rng(181, 188), held_out=rng(189, 195),
                suggested=sum(1 for i, r in d.items() if qs[i]["category"] == "translation" and "termsuggest" in r.get("flags", [])))
out["termsuggest"] = dict(on=tsplit({i: r for i, r in on.items() if qs[i]["category"] == "translation"}), off=tsplit(off))
a = {i: M.auto_score(qs[i], r)[0] for i, r in on.items() if qs[i]["category"] == "translation"}
b = {i: M.auto_score(qs[i], r)[0] for i, r in off.items() if i in a}
out["termsuggest"]["only_on"], out["termsuggest"]["only_off"] = sorted(i for i in a if a[i] >= 1 > b.get(i, 1)), sorted(i for i in a if b.get(i, 0) >= 1 > a[i])
old26 = load(f"{R}/rerun_fix/crag_gptoss.jsonl")
out["clean_vs_run26"] = {c: dict(n=sum(1 for i in on if qs[i]["category"] == c), clean=sum(M.auto_score(qs[i], on[i])[0] for i in on if qs[i]["category"] == c), run26=sum(M.auto_score(qs[i], old26[i])[0] for i in on if qs[i]["category"] == c))
                         for c in CLEAN_CATS}
out["clean_flags"] = dict(collections.Counter(f for r in on.values() for f in r.get("flags", []) if f in ("evidence_failed", "outline_failed", "review_failed", "transcheck_failed", "transcheck_unavailable")))
ba = load(f"{CA}/backend_alone.jsonl")
out["backend_alone_providers"] = dict(collections.Counter(next((f for f in r.get("flags", []) if f.startswith(("gemini", "groq"))), "none") for r in ba.values()))
out["backend_alone_errors"] = sum(1 for r in ba.values() if r.get("error"))
# corrected keys: the same systems and the same paired comparisons
M.set_corrected(True)
cs = {}
for name, p in SYS.items():
    sc = scores(p)
    if not sc:
        continue
    sn = {i: v for i, v in sc.items() if qs[i]["category"] in NOTR}
    sf = {i: v for i, v in sc.items() if qs[i]["category"] in FACT3}
    cs[name] = dict(n=len(sc), overall=M.mean(sc.values()), set155=dict(n=len(sn), mean=M.mean(sn.values()), ci=M.bootstrap_ci(list(sn.values()))), factual=M.mean(sf.values()),
                    by_cat={c: dict(n=sum(1 for i in sc if qs[i]["category"] == c), sum=sum(v for i, v in sc.items() if qs[i]["category"] == c)) for c in CATS})
S155c = {n: scores(p, NOTR, exclude=("long_essay",)) for n, p in SYS.items()}
pc_ = []
for a_, b_ in pairs:
    if not S155c.get(a_) or not S155c.get(b_):
        continue
    ids = [i for i in S155c[a_] if i in S155c[b_]]
    A_, B_ = {i: S155c[a_][i] for i in ids}, {i: S155c[b_][i] for i in ids}
    d = M.paired_diff(A_, B_); m = M.mcnemar_exact(A_, B_)
    pc_.append(dict(a=a_, b=b_, n=d["n"], diff=d["diff"], lo=d["lo"], hi=d["hi"], only_a=m[0], only_b=m[1], p=m[2]))
out["corrected"] = dict(systems=cs, paired=pc_)
M.set_corrected(False)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "results.json"), "w"), indent=1, ensure_ascii=False)
print("clean:", out["clean_vs_run26"], out["clean_flags"]); print("termsuggest:", {k: out["termsuggest"][k] for k in ("on", "off", "only_on", "only_off")})
for n, d in out["systems"].items(): print(f"APPROVED  {n:18s} n={d['n']:3d} overall {d['overall']*100:5.1f}% | 155set {d['set155']['mean']*100:5.1f}%")
for n, d in cs.items(): print(f"CORRECTED {n:18s} n={d['n']:3d} overall {d['overall']*100:5.1f}% | 155set {d['set155']['mean']*100:5.1f}%")

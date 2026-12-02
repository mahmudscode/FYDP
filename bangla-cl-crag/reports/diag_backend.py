"""Run a few degraded questions with the new pacing code and print why backend steps fail (backend_health)."""
import json, os, sys, time
sys.path.insert(0, "evaluation")
import systems as S
ids = sys.argv[1].split(",")
qs = {q["id"]: q for q in map(json.loads, open("evaluation/data/questions.jsonl"))}
ctx = S.Context("data/kb_dev.jsonl", 0.25, False, "gpt-oss")
ev = ctx.pipeline.c.evidence
for i in ids:
    t = time.time(); r = ctx.run("crag_gptoss", qs[i])
    print(i, round(time.time() - t), [f for f in r.get("flags", []) if "fail" in f or "evidence" in f or "outline" in f or "review" in f], flush=True)
    print("   health:", json.dumps(ev.health(), ensure_ascii=False), flush=True)

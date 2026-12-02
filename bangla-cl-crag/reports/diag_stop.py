"""Why do some translations stop early?  Compare the writer's raw output with the current stop strings and without the U+FFFD stop string."""
import json, sys, urllib.request
sys.path.insert(0, "evaluation"); sys.path.insert(0, ".")
from common import load_questions, split_task
from crag.config import CFG, STOP_SEQUENCES
from crag.generator import build_direct_prompt, cut_junk, cut_at_stop
qs = [q for q in load_questions() if q["category"] == "translation"]
def call(prompt, stops):
    body = dict(model=CFG.llm_model, prompt=prompt, temperature=0, max_tokens=500, repeat_penalty=1.12, stop=stops)
    r = json.load(urllib.request.urlopen(urllib.request.Request(CFG.llm_url.rstrip("/") + "/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=300))
    return r["choices"][0]["text"], r["choices"][0].get("finish_reason"), r["usage"]["completion_tokens"]
no_ffd = [s for s in STOP_SEQUENCES if s != "�"]
out = []
for q in qs[:30]:
    instr, text = split_task(q["question"])
    p = build_direct_prompt(instr, text)
    a, fa, ta = call(p, STOP_SEQUENCES)
    b, fb, tb = call(p, no_ffd)
    out.append(dict(id=q["id"], with_ffd=a, tokens_a=ta, finish_a=fa, without_ffd=b, tokens_b=tb, finish_b=fb))
    print(q["id"], "with:", len(a), "chars", ta, "tok", fa, "| without:", len(b), "chars", tb, "tok", fb, "| U+FFFD in 'without' at", b.find("�"), flush=True)
json.dump(out, open("reports/diag_stop.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("DONE")

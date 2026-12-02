"""End-to-end fact check through a running app: python scripts/eval_e2e.py http://127.0.0.1:5006 reports/e2e_agent.json
Runs data/eval/fact_set.tsv and fact_set_fresh.tsv (web off) and saves every answer, the route, the flags and the evidence-agent record."""
import json, re, sys, time, urllib.request

REF = "প্রদত্ত উৎসগুলোতে এই বিষয়ে"
base, outpath = sys.argv[1], sys.argv[2]
import os
out = json.load(open(outpath, encoding="utf-8")) if os.path.exists(outpath) else []      # resume after a crash: finished questions are skipped
done = {(x["set"], x["q"]) for x in out}
for name in ("fact_set", "fact_set_fresh"):
    rows = [l.rstrip("\n").split("\t") for l in open(f"data/eval/{name}.tsv", encoding="utf-8") if l.strip() and not l.startswith("#")]
    for i, (q, rx, kind) in enumerate(rows):
        if (name, q) in done:
            continue
        t = time.time()
        body = json.dumps(dict(query=q, web=False, session=f"{outpath}{name}{i}")).encode()
        r = json.loads(urllib.request.urlopen(urllib.request.Request(base + "/api/answer", data=body, headers={"Content-Type": "application/json"}), timeout=300).read())
        a = r["answer"]
        out.append(dict(set=name, q=q, kind=kind, route=r["route"], ans=a, flags=r["flags"], ev=r.get("evidence"), ok=bool(re.search(rx, a)),
                        refused=a.startswith(REF) or r["route"] == "refused", s=round(time.time() - t, 1)))
        print(name, i, out[-1]["route"], "OK" if out[-1]["ok"] else "--", out[-1]["s"], flush=True)
        json.dump(out, open(outpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)      # saved after every question

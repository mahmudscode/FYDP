import json, time, urllib.request
for i in range(40):
    try:
        if b"reachable" in urllib.request.urlopen("http://127.0.0.1:5001/api/health", timeout=3).read(): break
    except Exception: time.sleep(5)
out = []
for q, b in (("কৃত্রিম বুদ্ধিমত্তা কী, তা প্রমিত একাডেমিক বাংলায় একটি অনুচ্ছেদে লিখুন।", "gpt-oss"), ("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন", "gpt-oss")):
    r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:5001/api/answer", data=json.dumps(dict(query=q, web=False, session="ai"+b+q[:3], backend=b)).encode(), headers={"Content-Type": "application/json"}), timeout=250).read())
    out.append(dict(q=q, route=r["route"], flags=r["flags"], answer=r["answer"], sources=[(s.get("title") or s.get("source") or "")[:40] for s in r["sources"]], ev=(r.get("evidence") or {}).get("verdict")))
json.dump(out, open("reports/ai_result.json", "w", encoding="utf-8"), ensure_ascii=False)
open("reports/ai_done.txt", "w").write("done")

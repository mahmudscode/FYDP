import json, time, urllib.request
for i in range(40):
    try:
        if b"reachable" in urllib.request.urlopen("http://127.0.0.1:5001/api/health", timeout=3).read(): break
    except Exception: time.sleep(5)
out = []
for q, b in (("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন", "gpt-oss"), ("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন", "off"), ("আমার বন্ধুকে ছুটির আনন্দ নিয়ে একটি চিঠি লিখুন", "gpt-oss")):
    r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:5001/api/answer", data=json.dumps(dict(query=q, web=False, session="rv"+b+q[:5], backend=b)).encode(), headers={"Content-Type": "application/json"}), timeout=250).read())
    out.append(dict(q=q, b=b, flags=r["flags"], answer=r["answer"], review=r.get("review")))
json.dump(out, open("reports/review_result.json", "w", encoding="utf-8"), ensure_ascii=False)
open("reports/review_done.txt", "w").write("done")

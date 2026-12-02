import json, time, urllib.request
for i in range(40):
    try:
        if b"reachable" in urllib.request.urlopen("http://127.0.0.1:5001/api/health", timeout=3).read(): break
    except Exception: time.sleep(5)
q = "প্রদত্ত ইংরেজি অনুচ্ছেদটি প্রমিত একাডেমিক বাংলায় অনুবাদ করুন। কোনো ইংরেজি শব্দ রাখবেন না এবং মূল অর্থ অক্ষুণ্ণ রাখুন।\n\nNewton's second law states that the acceleration of an object is directly proportional to the net force acting on it and inversely proportional to its mass. When the net force is zero, the object either remains at rest or moves with constant velocity."
r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:5001/api/answer", data=json.dumps(dict(query=q, web=False, session="nw1")).encode(), headers={"Content-Type": "application/json"}), timeout=200).read())
json.dump(r, open("reports/newton_result.json", "w", encoding="utf-8"), ensure_ascii=False)
open("reports/newton_done.txt", "w").write("done")

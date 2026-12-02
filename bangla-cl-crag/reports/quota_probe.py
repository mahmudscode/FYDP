"""Groq daily-token usage per model. The free tier allows 200000 tokens per model in a SLIDING 24 hours (about 139 tokens come back every minute).
The probe sends a prompt of about 4500 tokens with a tiny answer: when fewer than that are free Groq refuses it and says how many are used (costs nothing); when it is accepted,
it costs about 4500 tokens and the model has at least that many free. (Do NOT probe with a big max_tokens: Groq does not count it in this check, which fooled an earlier version of this script.)"""
import json, os, re, sys, urllib.request, urllib.error
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from crag import config  # noqa: F401  (loads the keys from .env)
from crag.evidence import default_providers
TEXT = "data " * 4500
for p in default_providers():
    if not p.name.startswith("groq"):
        continue
    body = dict(model=p.model, max_tokens=5, messages=[{"role": "user", "content": TEXT + " Say hi."}])
    req = urllib.request.Request(p.url, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + os.environ.get(p.key_env, ""), "Content-Type": "application/json", "User-Agent": "bangla-cl-crag-probe/0.1"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=60).read())
        print(p.name, "OK: at least", d["usage"]["total_tokens"], "tokens were free (the probe used them)")
    except urllib.error.HTTPError as e:
        m = re.search(r"Used (\d+)", e.read().decode("utf-8", "ignore"))
        print(p.name, "used", m.group(1) if m else f"HTTP {e.code}", "of 200000")

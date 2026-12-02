"""Rules vs rules + router agent (fallback mode) on data/eval/router_paraphrases.tsv:  python scripts/eval_router_agent.py
The agent can only choose qa | long | write | chat | document; `followup` and `transform` rows are decided by the rules in both columns."""
import json, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crag import config                                   # loads the API keys from .env
from crag.normalize import QUESTION_WORDS, words
from crag.planner import apply_plan
from crag.router import route
from crag.router_agent import RouterAgent

ra, rows, out = RouterAgent("fallback"), [], []
for line in open("data/eval/router_paraphrases.tsv", encoding="utf-8"):
    if line.strip() and not line.startswith("#"):
        q, exp, hist = line.rstrip("\n").split("\t")[:3]
        rows.append((q, exp, hist == "1"))
for q, exp, hist in rows:
    t = route(q, has_history=hist)
    asked = bool(t.get("default")) and "?" not in q and not (set(words(q)) & QUESTION_WORDS)
    a = ra.classify(q) if asked else None
    t2 = apply_plan(t, a, q) if a else t
    out.append(dict(q=q, expected=exp, rule=t["kind"], with_agent=t2["kind"], asked=asked, agent=(a or {}).get("kind"), error=ra.last_error if asked and a is None else ""))
    print(("ok " if t["kind"] == exp else "XX ") + ("ok " if t2["kind"] == exp else "XX "), exp, "|", t["kind"], "->", t2["kind"], "| asked" if asked else "", "|", q[:45], flush=True)
n = len(out)
print(f"\nrules alone: {sum(o['rule']==o['expected'] for o in out)}/{n} | rules + agent: {sum(o['with_agent']==o['expected'] for o in out)}/{n} | asked the agent on {sum(o['asked'] for o in out)} rows | agent failures {sum(bool(o['error']) for o in out)}")
json.dump(out, open("reports/router_agent_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

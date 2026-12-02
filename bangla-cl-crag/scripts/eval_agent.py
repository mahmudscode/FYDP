"""Does the query agent help on English prompts?  Same prompts, same pipeline, agent ON vs OFF (local sources only, no web).

    python scripts/eval_agent.py [--out reports/agent_eval.json]

Needs LM Studio (the writer) and, for the ON arm, the agent configured in .env (CRAG_AGENT=1 + a key). Scoring as in eval_ablation.py:
C = key found in a Bangla answer, W = answered without it (or answered an abstain question), R = refused, E = the English-blocker replaced an English answer.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))


def load_env(path):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.strip().strip('"').strip("'")
                if v:
                    os.environ.setdefault(k.strip(), v)


load_env(os.path.join(HERE, ".env"))

from crag.config import REFUSAL                      # noqa: E402
from crag.factory import build_lite                  # noqa: E402
from crag.normalize import mostly_latin              # noqa: E402
from eval_ablation import hit                        # noqa: E402


def score(kind, key, r):
    ans = r["answer"].strip()
    if "english_blocked" in r["flags"] or mostly_latin(ans):
        return "E"
    if ans == REFUSAL or r["route"] in ("refused", "error"):
        return "C" if kind == "abstain" else "R"
    if kind == "abstain":
        return "W"
    return "C" if hit(key, ans) else "W"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "reports", "agent_eval.json"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", default="agent_off,agent_on", help="agent_on only re-runs the arm that changed")
    a = ap.parse_args()
    p = build_lite(os.path.join(HERE, "data", "kb.jsonl"))
    agent = p.c.agent
    if agent is None:
        sys.exit("the agent is off: set CRAG_AGENT=1 and GROQ_API_KEY in .env")
    p.c.web, p.c.queue = None, None                  # local sources only
    rows, t0 = [], time.time()
    items = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "data", "eval", "english_prompts.tsv"), encoding="utf-8") if l.strip() and not l.startswith("#")]
    for i, (q, key, kind) in enumerate(items[: a.limit or None], 1):
        row = dict(q=q, key=key, kind=kind)
        for arm in a.arms.split(","):
            p.c.agent = agent if arm == "agent_on" else None
            r = p.answer(q, web=False)
            row[arm] = dict(grade=score(kind, key, r), answer=r["answer"], flags=r["flags"], agent=r.get("agent"))
        rows.append(row)
        print(f"[{i}/{len(items)}] {kind:<7} " + " ".join(f"{k}={row[k]['grade']}" for k in a.arms.split(",")) + f"  {q[:50]}", flush=True)
    summary = {}
    for arm in a.arms.split(","):
        for kind in ("fact", "abstain"):
            sel = [r for r in rows if r["kind"] == kind]
            c = Counter(r[arm]["grade"] for r in sel)
            summary.setdefault(arm, {})[kind] = dict(n=len(sel), C=c["C"], W=c["W"], R=c["R"], E=c["E"])
    failed = sum(1 for r in rows if "agent_on" in r and "agent_failed" in r["agent_on"]["flags"])
    json.dump(dict(seconds=round(time.time() - t0), agent_model=getattr(agent, "model", ""), agent_failed=failed, summary=summary, rows=rows),
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1), "\nagent_failed:", failed)


if __name__ == "__main__":
    main()

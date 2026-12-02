"""Ablation on the fact sets: Pure (writer, no sources) vs RAG (retrieve + write, no grader, no verifier) vs CRAG (the whole pipeline, local only).

    python scripts/eval_ablation.py [--kb data/kb.jsonl] [--out reports/ablation.json] [--limit N]

Needs the writer in LM Studio. Questions: data/eval/fact_set*.tsv (question, regex the correct fact must match, kind fact | false_premise),
plus IN_KB (definitions whose key word is in a verified KB entry) and ABSTAIN (topics the KB cannot answer: refusal is the right behaviour).
Scoring is automatic (the regex), a PROXY for the hand grading in docs/EVALUATION.md: C = key found, W = answered without it, R = refused.
For false_premise and abstain questions a refusal is correct. The fact sets were written by Claude and are not reviewed (see their headers).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crag.config import CFG, REFUSAL
from crag.factory import build_lite
from crag.generator import LLMError, build_direct_prompt, build_prompt, postprocess
from crag.grader import grade
from crag.normalize import to_bn_digits
from crag.refiner import refine

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IN_KB = [("ভরবেগ কী?", "ভর"), ("অ্যালগরিদম কী?", "ধাপ"), ("ম্যাট্রিক্স কী?", "আয়তাকার"), ("ত্রিভুজ কী?", "তিন"),
         ("সেট কী?", "(সংগ্রহ|সমাবেশ)"), ("ডিএনএস কী?", "ডোমেইন"), ("ফাংশন কী?", "(অপেক্ষক|নির্ভরশীল)")]
ABSTAIN = ["কোয়ান্টাম এনট্যাঙ্গলমেন্ট কীভাবে কাজ করে?", "ব্লকচেইনের সপ্তম প্রকার কী?", "হিগস বোসন কীভাবে আবিষ্কৃত হয়?",
           "মেশিন লার্নিংয়ে ড্রপআউট কী?", "জীবাণু কীভাবে অ্যান্টিবায়োটিক প্রতিরোধ গড়ে তোলে?"]


def load_questions():
    qs = []
    for name in ("fact_set.tsv", "fact_set_fresh.tsv"):
        for line in open(os.path.join(HERE, "data", "eval", name), encoding="utf-8"):
            if line.startswith("#") or not line.strip():
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) >= 3:
                qs.append(dict(q=c[0], key=c[1], kind=c[2], set=name.replace(".tsv", "")))
    qs += [dict(q=q, key=k, kind="in_kb", set="in_kb") for q, k in IN_KB]
    qs += [dict(q=q, key="", kind="abstain", set="abstain") for q in ABSTAIN]
    return qs


_NUM_WORDS = {"শূন্য": "০", "এক": "১", "দুই": "২", "তিন": "৩", "চার": "৪", "পাঁচ": "৫", "ছয়": "৬", "সাত": "৭", "আট": "৮", "নয়": "৯", "দশ": "১০"}


def _norm(text: str) -> str:
    """For key matching only: Bangla digits, no spaces, day suffixes dropped (১০ই / ২১শে -> ১০ / ২১), small number words as digits (আট -> ৮)."""
    t = to_bn_digits(text)
    t = re.sub(r"([০-৯]+)(?:ই|শে|লা|রা|ঠা)", r"\1", t)
    t = re.sub(r"(?<![ঀ-৿])(" + "|".join(_NUM_WORDS) + r")(?![ঀ-৿])", lambda m: _NUM_WORDS[m.group(1)], t)
    return re.sub(r"\s+", "", t)


def hit(key: str, text: str) -> bool:
    return bool(key) and bool(re.search(_norm(key.replace(" ", "")), _norm(text)) or re.search(key, text))


def run_pure(p, q):
    raw = p.c.llm.generate(build_direct_prompt(q), p.cfg.temperature, p.cfg.max_tokens, p.cfg.repeat_penalty)
    return postprocess(raw, p.cfg)


def run_rag(p, q):
    g = grade(q, p.c.retriever.retrieve(q), p.c.reranker, p.cfg, getattr(p.c.retriever, "idf", None))
    strips = refine(q, list(g.ranked), p.c.reranker, p.cfg)
    if not strips:
        return REFUSAL
    raw = p.c.llm.generate(build_prompt(q, strips), p.cfg.temperature, p.cfg.max_tokens, p.cfg.repeat_penalty)
    return postprocess(raw, p.cfg)


def run_crag(p, q):
    return p.answer(q, web=False)["answer"]


def score(item, answer):
    refused = answer.strip() == REFUSAL or not answer.strip()
    if item["kind"] == "abstain":
        return "R" if refused else "W"
    if refused:
        return "R"
    return "C" if hit(item["key"], answer) else "W"


def summarize(rows, variants):
    summary = defaultdict(dict)
    for v in variants:
        for kind in ("fact", "in_kb", "false_premise", "abstain"):
            sel = [r for r in rows if r["kind"] == kind and v in r]
            if sel:
                c = Counter(r[v]["grade"] for r in sel)
                summary[v][kind] = dict(n=len(sel), C=c["C"], W=c["W"], R=c["R"])
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default=os.path.join(HERE, "data", "kb.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "reports", "ablation.json"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--variants", default="pure,rag,crag")
    ap.add_argument("--rescore", help="re-score the answers saved in this json (no writer calls) and write --out")
    a = ap.parse_args()
    if a.rescore:
        d = json.load(open(a.rescore, encoding="utf-8"))
        for r in d["rows"]:
            if r["q"] == "ডিএনএস কী?":
                r["kind"], r["key"] = "in_kb", "ডোমেইন"
            for v in a.variants.split(","):
                if v in r:
                    r[v]["grade"] = score(r, r[v]["answer"])
        d["summary"] = summarize(d["rows"], a.variants.split(","))
        json.dump(d, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps(d["summary"], ensure_ascii=False, indent=1))
        return
    nli = None
    if os.environ.get("CRAG_NLI_MODEL"):
        from crag.models import HFNLI
        nli = HFNLI(os.environ["CRAG_NLI_MODEL"])
    p = build_lite(a.kb, nli=nli)
    p.c.web = None                                           # local only: no internet, no stored pages
    p.c.queue = None
    runners = dict(pure=run_pure, rag=run_rag, crag=run_crag)
    items = load_questions()[: a.limit or None]
    rows, t0 = [], time.time()
    for i, it in enumerate(items, 1):
        row = dict(it)
        for v in a.variants.split(","):
            try:
                ans = runners[v](p, it["q"])
            except LLMError as e:
                sys.exit(f"writer not reachable: {e}")
            row[v] = dict(answer=ans, grade=score(it, ans))
        rows.append(row)
        print(f"[{i}/{len(items)}] {it['kind']:<12} " + " ".join(f"{v}={row[v]['grade']}" for v in a.variants.split(",")) + f"  {it['q'][:40]}", flush=True)
    summary = summarize(rows, a.variants.split(","))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(nli=bool(nli), seconds=round(time.time() - t0), summary=summary, rows=rows), open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

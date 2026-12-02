"""Evidence for each term in kb/terms_expected.tsv: how often the preferred Bangla form and each accepted form occur in the corpus (Wikipedia, Wikibooks, NCTB textbooks)."""
import json, os, re, sys, collections
sys.path.insert(0, ".")
from crag.normalize import match_form
rows = []
for line in open("kb/terms_expected.tsv", encoding="utf-8"):
    c = line.rstrip("\n").split("\t")
    if line.strip() and not line.startswith("#") and len(c) >= 2:
        rows.append((c[0], c[1], [a for a in (c[2].split("|") if len(c) > 2 else []) if a]))
forms = {}
for pat, pref, alts in rows:
    for f in [pref] + alts:
        forms[f] = match_form(f)
counts = collections.Counter(); nctb = collections.Counter()
P = "rag_corpus/passages"
for name in ["nctb_archive.jsonl", "nctb_tigerllm.jsonl", "bnwikibooks_fresh.jsonl", "bnwiki_fresh.jsonl", "batc_v5.jsonl"]:
    with open(os.path.join(P, name), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % 4 and name == "batc_v5.jsonl":          # a quarter of the big file is enough for counts
                continue
            try: t = json.loads(line).get("text", "")
            except Exception: continue
            m = match_form(t)
            for f, mf in forms.items():
                n = m.count(mf)
                if n:
                    counts[f] += n
                    if name.startswith("nctb"): nctb[f] += n
json.dump(dict(rows=rows, counts=counts, nctb=nctb), open("reports/review_terms.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("DONE")

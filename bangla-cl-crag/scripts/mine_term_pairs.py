"""Mine English <-> Bangla term pairs from the corpus (read-only; nothing in the corpus is changed):

    python scripts/mine_term_pairs.py [--files a.jsonl,b.jsonl] [--limit N]

Finds, in the text of every passage, an English term in parentheses right after a Bangla term:
    "সালোকসংশ্লেষণ বা ফটোসিনথেসিস (ইংরেজি: Photosynthesis) হলো ..."      labelled pair   (the word ইংরেজি / English before the term)
    "অতিভুজ (Hypotenuse) হলো ..."                                          bare pair       (needs a human look: it can be a name, an abbreviation, noise)
and, for the first 200 characters of an article, the article TITLE <-> the English term (the most reliable kind).
"A বা B (ইংরেজি: X)" gives both A and B for X.

Writes reports/term_pairs.tsv  (english, bangla, count, labelled_count, title_count)   sorted by count: for a human to review before any pair is used
        reports/term_pairs_summary.json  (counts per file and the coverage of a list of target terms)
Quality tags: title_count > 0 or labelled_count > 0 = likely good; bare only = check by hand.
"""
import argparse
import collections
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSAGES = os.path.join(ROOT, "rag_corpus", "passages")
REPORTS = os.path.join(ROOT, "reports")
FILES = ["bnwikibooks_fresh.jsonl", "nctb_archive.jsonl", "nctb_tigerllm.jsonl", "bnwiki_fresh.jsonl", "batc_v5.jsonl"]
BN_TOKEN = re.compile(r"^[ঀ-৿‌‍][ঀ-৿‌‍\-]*$")
PAREN = re.compile(r"\(\s*((?:ইংরেজি|ইংরেজিতে|ইংরেজিঃ|English)\s*[:ঃ]?\s*)?([A-Za-z][A-Za-z0-9 \-',.]{1,60}?)\s*(?:[;,)]|$)")
QUICK = re.compile(r"\(\s*(?:[^)]{0,12})?[A-Za-z]")
ABBR = re.compile(r"^[A-Z0-9]{2,6}$")
TARGETS = ["photosynthesis", "chlorophyll", "hypotenuse", "battle of plassey", "plassey", "queue", "stack", "foreign key", "primary key", "relational database", "database",
           "neural network", "probability", "acid", "base", "neutral", "ionic bond", "covalent bond", "resistance", "acceleration", "binary search", "state language",
           "language movement", "algorithm", "blockchain", "thermodynamics", "momentum", "velocity", "force", "electron", "proton", "atom", "molecule", "derivative", "integral",
           "triangle", "circle", "prime number", "operating system", "computer network", "machine learning", "artificial intelligence", "cryptography", "internet", "ph"]


def bangla_before(text, pos):
    """The Bangla term(s) just before position `pos`: a list of 1 or 2 alternatives ("A বা B")."""
    ctx = text[max(0, pos - 100):pos]
    clause = re.split(r"[।,;:!?\n()\[\]\"“”]", ctx)[-1]
    toks = clause.split()
    if "বা" in toks:
        i = max(j for j, t in enumerate(toks) if t == "বা")
        alts = [toks[:i], toks[i + 1:]]
    else:
        alts = [toks]
    out = []
    for a in alts:
        keep = []
        for t in reversed(a):
            if BN_TOKEN.match(t) and len(keep) < 4:
                keep.append(t)
            else:
                break
        term = " ".join(reversed(keep))
        if 2 <= len(term) <= 60:
            out.append(term)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default=",".join(FILES))
    ap.add_argument("--limit", type=int, default=0, help="lines per file, 0 = all")
    ap.add_argument("--tag", default="", help="suffix of the output files, e.g. nctb -> term_pairs_nctb.tsv")
    a = ap.parse_args()
    pairs = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0]))   # english -> bangla -> [count, labelled, title]
    per_file = {}
    t0 = time.time()
    for name in a.files.split(","):
        path = os.path.join(PASSAGES, name)
        n = hits = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                n += 1
                if a.limit and n > a.limit:
                    break
                if "(" not in line or not QUICK.search(line):
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                text, title = rec.get("text") or "", (rec.get("title") or "").strip()
                for m in PAREN.finditer(text):
                    en = " ".join(m.group(2).split()).strip(" .,'-").lower()
                    if not (3 <= len(en) <= 40) or len(en.split()) > 5 or not re.search(r"[aeiou]", en) and not ABBR.match(m.group(2).strip()):
                        continue
                    labelled = bool(m.group(1))
                    for bn in bangla_before(text, m.start()):
                        e = pairs[en][bn]; e[0] += 1; e[1] += labelled; hits += 1
                    if m.start() < 200 and title and re.search(r"[ঀ-৿]", title) and len(title.split()) <= 5:
                        e = pairs[en][title]; e[0] += 1; e[2] += 1                      # the article title is the Bangla name of this English term
                if n % 200000 == 0:
                    print(f"  {name}: {n:,} lines, {len(pairs):,} English terms so far, {time.time() - t0:.0f}s", flush=True)
        per_file[name] = dict(lines=n, pair_mentions=hits)
        print(f"{name}: {n:,} lines, {hits:,} pair mentions, {len(pairs):,} distinct English terms in total ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for en, d in pairs.items():
        for bn, (c, lab, ti) in d.items():
            rows.append((en, bn, c, lab, ti))
    rows.sort(key=lambda r: (-r[2], r[0]))
    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, f"term_pairs{'_' + a.tag if a.tag else ''}.tsv"), "w", encoding="utf-8") as f:
        f.write("english\tbangla\tcount\tlabelled\ttitle\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    good = {en for en, d in pairs.items() if any(v[1] or v[2] for v in d.values())}
    coverage = {}
    for t in TARGETS:
        exact = pairs.get(t)
        contain = [k for k in pairs if re.search(r"(?<![a-z])" + re.escape(t) + r"(?![a-z])", k) and k != t]
        coverage[t] = dict(exact=sorted(((bn, v[0], v[1], v[2]) for bn, v in exact.items()), key=lambda x: -x[1])[:3] if exact else None,
                           longer_terms=sorted(contain, key=lambda k: -sum(v[0] for v in pairs[k].values()))[:3])
    summary = dict(files=per_file, english_terms=len(pairs), pairs=len(rows), english_terms_with_labelled_or_title_pair=len(good), coverage=coverage)
    json.dump(summary, open(os.path.join(REPORTS, f"term_pairs_summary{'_' + a.tag if a.tag else ''}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nDISTINCT ENGLISH TERMS: {len(pairs):,} | pairs: {len(rows):,} | terms with a labelled or title pair (likely good): {len(good):,}")
    print("\nCOVERAGE OF THE TARGET TERMS (english: best Bangla [count, labelled, title])")
    for t, c in coverage.items():
        ex = c["exact"]
        print(f"  {t:22s} " + (", ".join(f"{bn} [{n},{lab},{ti}]" for bn, n, lab, ti in ex) if ex else "(not found)") + (f"   | longer: {c['longer_terms']}" if c["longer_terms"] and not ex else ""))
    print("\nDONE")


if __name__ == "__main__":
    main()

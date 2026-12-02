#!/usr/bin/env python3
"""Clean and tier the BATC corpus.  Never modifies the input file.

    python3 -I tools/prepare_batc.py batc_train.jsonl data/batc_v4 [--limit N]

Outputs (in the out dir): train.jsonl, val.jsonl, stats.json, rejects_sample.jsonl
Each output record: id, doc_id, chunk, text, source, original_source, title,
tier (core|general), domains, tech_score.
"""
import hashlib
import json
import multiprocessing as mp
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict

# ---------------------------------------------------------------- regexes
CONS = "ক-হড়ঢ়য়"  # ক-হ ড় ঢ় য়  (excludes ৎ)
MATRA = "া-ৌৗৄঁংঃ"
BN_CHAR = re.compile(r"[ঀ-৿]")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f�]")
INVISIBLE = re.compile(r"[﻿​­⁠‎‏]")
# ZWJ/ZWNJ are meaningful in Bangla only next to Bangla characters.
STRAY_ZW = re.compile(r"(?<![ঀ-৿])[‌‍]|[‌‍](?![ঀ-৿])")
URL = re.compile(r"https?://\S+|www\.\S+")
MULTI_NL = re.compile(r"\n{3,}")
MULTI_SP = re.compile(r"[ \t ]{2,}")

# Wikipedia residue
WIKI_CAT = re.compile(r"^\s*বিষয়শ্রেণী:(.+?)\s*$", re.M)
WIKI_JUNK_LINE = re.compile(r"^\s*(__\w+__|\{\{.*\}\}|\[\[(?:Category|File|Image|ফাইল|চিত্র):.*\]\])\s*$", re.M)
WIKI_TPL = re.compile(r"\{\{[^{}]*\}\}")
WIKI_LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
WIKI_REF = re.compile(r"<ref[^>]*?/>|<ref[^>]*>.*?</ref>", re.S)
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
DATE_LIST = re.compile(r"(জন্ম|মৃত্যু|ঘটনাবলী)\s*\n\s*\n\s*(জানুয়ারি|এপ্রিল|জুলাই|অক্টোবর)")
SEE_ALSO = re.compile(r"\n\s*(আরও দেখুন|তথ্যসূত্র|বহিঃসংযোগ|পাদটীকা|গ্রন্থপঞ্জি)\s*\n.*\Z", re.S)

# OCR fixes (journal / textbook)
# Reph (র্) can only precede a consonant.  If it is followed by anything else the
# PDF extractor put it after the cluster it belongs to: অথার্ৎ -> অর্থাৎ, পূবর্ -> পূর্ব
REPH_MISPLACED = re.compile(
    rf"((?:[{CONS}]্)*[{CONS}])([{MATRA}]*)র্(?![{CONS}‌‍])")
OCR_INVALID = re.compile(
    r"[\u09BE-\u09CC\u09D7]{2,}|\s[\u09BE-\u09CC\u09D7]|\u09CD\s|\u09CD$"
    r"|[^\u0995-\u09B9\u09DC\u09DD\u09DF\u09CE\u0981-\u0983\u09BC\u200c\u200d\u09BE-\u09CC\u09D7]\u09CD")
OCR_MAX_INVALID = 0.5   # invalid sequences per 100 chars
OCR_MAX_LATIN = 0.08
PAGE_NOISE = re.compile(
    r"^\s*(?:[০-৯0-9]{1,4}\s*)?(?:বাংলা একাডেমি পত্রিকা|বাংলা একাডেমী পত্রিকা|বিজ্ঞান|পৃষ্ঠা)?\s*(?:[০-৯0-9]{1,4})?\s*$",
    re.M)
WATERMARK = re.compile(r"^\s*২০২[৫-৯]\s*$", re.M)  # NCTB scans carry the year as a stray line

# ---------------------------------------------------------------- domains
WIKI_DOMAINS = {
    "cs_it": r"কম্পিউটার|সফটওয়্যার|হার্ডওয়্যার|প্রোগ্রামিং|ইন্টারনেট|তথ্যপ্রযুক্তি|অ্যালগরিদম|ডেটাবেস|নেটওয়ার্ক|কৃত্রিম বুদ্ধিমত্তা|ইলেকট্রনিক্স|ডিজিটাল|ওয়েব|অপারেটিং সিস্টেম",
    "math_stat": r"গণিত|বীজগণিত|জ্যামিতি|ত্রিকোণমিতি|পরিসংখ্যান|সম্ভাব্যতা|ক্যালকুলাস|সংখ্যাতত্ত্ব|সেট তত্ত্ব",
    "physics": r"পদার্থবিজ্ঞান|পদার্থবিদ্যা|কোয়ান্টাম|আপেক্ষিকতা|তড়িৎ|চুম্বক|বলবিদ্যা|তাপগতিবিদ্যা|আলোকবিজ্ঞান|পারমাণবিক|নিউক্লিয়",
    "chem": r"রসায়ন|রাসায়নিক|যৌগ|মৌলিক পদার্থ|পর্যায় সারণি|জৈব রসায়ন|অজৈব|অ্যাসিড",
    "bio_med": r"জীববিজ্ঞান|জীববিদ্যা|চিকিৎসা|রোগ|ভাইরাস|ব্যাকটেরিয়া|কোষ|জিন|জেনেটিক|উদ্ভিদ|প্রাণিবিদ্যা|স্বাস্থ্য|ঔষধ|শারীরবৃত্ত|অণুজীব|টিকা",
    "engineering": r"প্রকৌশল|যন্ত্রকৌশল|তড়িৎ প্রকৌশল|পুরকৌশল|যানবাহন প্রযুক্তি|শক্তি উৎপাদন|নবায়নযোগ্য",
    "earth_space": r"জ্যোতির্বিজ্ঞান|মহাকাশ|তারামণ্ডল|নক্ষত্র|গ্রহ|ভূতত্ত্ব|আবহাওয়া|জলবায়ু|পরিবেশবিজ্ঞান|ভূবিজ্ঞান|সৌরজগৎ|গ্যালাক্সি",
    "social_research": r"সমাজবিজ্ঞান|অর্থনীতি|মনোবিজ্ঞান|নৃবিজ্ঞান|ভাষাবিজ্ঞান|শিক্ষাতত্ত্ব|গবেষণা|সামাজিক বিজ্ঞান|রাষ্ট্রবিজ্ঞান",
}
WIKI_DOMAINS = {k: re.compile(r"(?<![\u0980-\u09FF])(?:" + v + ")") for k, v in WIKI_DOMAINS.items()}
PERSON_CAT = re.compile(r"জীবিত ব্যক্তি|জন্ম|মৃত্যু|অভিনেত|খেলোয়াড়|ক্রিকেটার|রাজনীতিবিদ|চলচ্চিত্র|গায়ক|পরিচালক|প্রাক্তন শিক্ষার্থী")

# Strict STEM lexicon for news.  Deliberately excludes generic words
# (বিশ্ববিদ্যালয়, প্রকল্প, আইন, ...) that let political/crime news through the old filter.
NEWS_LEX = [
    "কম্পিউটার", "সফটওয়্যার", "হার্ডওয়্যার", "অ্যালগরিদম", "প্রোগ্রামিং", "নেটওয়ার্ক", "ডেটাবেস", "সার্ভার",
    "কৃত্রিম বুদ্ধিমত্তা", "মেশিন লার্নিং", "সাইবার", "এনক্রিপশন", "ক্লাউড", "ব্লকচেইন", "রোবট", "প্রসেসর",
    "সেমিকন্ডাক্টর", "ইলেকট্রনিক", "অ্যাপ", "ইন্টারনেট", "ডিজিটাল", "প্রযুক্তি",
    "পদার্থবিজ্ঞান", "রসায়ন", "জীববিজ্ঞান", "গণিত", "পরমাণু", "অণু", "ইলেকট্রন", "প্রোটন", "নিউট্রন", "বিকিরণ",
    "তড়িৎ", "চুম্বক", "তরঙ্গ", "কোয়ান্টাম", "আপেক্ষিকতা", "ডিএনএ", "জিন", "কোষ", "প্রোটিন", "এনজাইম",
    "ভাইরাস", "ব্যাকটেরিয়া", "জীবাণু", "উপাত্ত", "সমীকরণ", "অ্যাসিড", "নবায়নযোগ্য", "সৌর", "জলবায়ু", "কার্বন",
    "গ্রিনহাউস", "উপগ্রহ", "মহাকাশ", "নক্ষত্র", "গ্যালাক্সি", "ক্যানসার", "ভ্যাকসিন", "টিকা", "বিজ্ঞানী",
    "প্রকৌশলী", "প্রকৌশল", "গবেষণাপত্র", "গবেষক", "গবেষণা", "পরীক্ষাগার", "ল্যাবরেটরি", "জরিপ", "পদ্ধতি",
    "সমাজবিজ্ঞান", "পরিসংখ্যান", "মডেল", "তত্ত্ব", "অর্থনৈতিক প্রবৃদ্ধি", "মুদ্রাস্ফীতি", "জিডিপি", "চিকিৎসা",
    "ওষুধ", "পুষ্টি", "বাস্তুতন্ত্র", "জীববৈচিত্র্য", "জ্বালানি", "বিদ্যুৎ", "সেন্সর", "বায়োটেকনোলজি", "ন্যানো",
]
NEWS_LEX_RE = re.compile("|".join(sorted(set(map(re.escape, NEWS_LEX)), key=len, reverse=True)))

# ---------------------------------------------------------------- knobs
MIN_CHARS = 300
MIN_BN_RATIO = 0.70
MAX_LATIN_RATIO = 0.15
OCR_MIN_BN_RATIO = 0.45   # math/science books are full of digits and symbols
NEWS_MIN_DISTINCT = 5       # distinct lexicon terms
NEWS_MIN_DENSITY = 2.0      # lexicon hits per 1000 chars
CHUNK_TARGET = 12000        # split docs longer than 1.5x this on paragraph boundaries
VAL_FRAC = 0.02
OCR_SOURCES = {"journal", "textbook"}


def normalize(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = t.replace(" ", "\n").replace(" ", "\n").replace("\r\n", "\n").replace("\r", "\n")
    t = INVISIBLE.sub("", t)
    t = CTRL.sub("", t)
    t = STRAY_ZW.sub("", t)
    return t


def tidy(t: str) -> str:
    t = MULTI_SP.sub(" ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = MULTI_NL.sub("\n\n", t)
    return t.strip()


def clean_wiki(t: str):
    cats = [c.strip() for c in WIKI_CAT.findall(t)]
    t = WIKI_CAT.sub("", t)
    t = WIKI_JUNK_LINE.sub("", t)
    for _ in range(3):
        t = WIKI_TPL.sub("", t)
    t = WIKI_REF.sub("", t)
    t = WIKI_LINK.sub(r"\1", t)
    t = HTML_TAG.sub("", t)
    t = SEE_ALSO.sub("", t)
    return tidy(t), cats


def fix_ocr(t: str, counts: Counter) -> str:
    t = re.sub(r"([.\-_=…·•*~])\1{3,}", r"\1\1\1", t)  # table-of-contents dot leaders etc.
    # danda rendered as a pipe
    n = len(re.findall(r"(?<=[ঀ-৿\)”\"'])\s?\|(?=\s|$)", t))
    t = re.sub(r"(?<=[ঀ-৿\)”\"'])\s?\|(?=\s|$)", "।", t)
    counts["ocr_pipe_to_danda"] += n
    t, n = REPH_MISPLACED.subn(lambda m: "র্" + m.group(1) + m.group(2), t)
    counts["ocr_reph_fixed"] += n
    # PDF-extraction artefact: 'ম্ন' where 'শ্ন' / 'ু' belonged, only after র-ফলা.
    n1 = t.count("প্রম্ন")
    t = t.replace("প্রম্ন", "প্রশ্ন")
    t, n2 = re.subn(r"্রম্ন", "্রু", t)
    counts["ocr_prosno_fixed"] += n1
    counts["ocr_ru_fixed"] += n2
    t, n3 = re.subn(r"(?<=\u09B0)\u09AE\u09CD\u09A8", "\u09C1", t)  # বিরম্নদ্ধে -> বিরুদ্ধে
    counts["ocr_ru2_fixed"] += n3
    t, n4 = re.subn(r"([\u09A8\u09B8])\u09CD\u09A4\u09CD\u09AE", lambda m: m.group(1) + "\u09CD\u09A4", t)  # পাকিস্ত্মান -> পাকিস্তান
    counts["ocr_stma_fixed"] += n4
    t = WATERMARK.sub("", t)
    t = PAGE_NOISE.sub("", t)
    # re-join hard line wraps (single newline inside a paragraph)
    t = re.sub(r"(?<![।?!:\n])\n(?!\n)", " ", t)
    # drop OCR garbage (invalid Bangla sequences / stray Latin), sentence by sentence
    def bad(x):
        return len(x) >= 25 and (100 * len(OCR_INVALID.findall(x)) / len(x) >= OCR_MAX_INVALID
                                 or len(re.findall(r"[A-Za-z]", x)) / len(x) > OCR_MAX_LATIN)
    keep = []
    for p in t.split("\n\n"):
        if not bad(p):
            keep.append(p)
            continue
        sents = re.split(r"(?<=[।?!])\s+", p)
        good = [x for x in sents if not bad(x)]
        counts["ocr_sentences_dropped"] += len(sents) - len(good)
        if good:
            keep.append(" ".join(good))
    return tidy("\n\n".join(keep))


def tech_score(t: str):
    hits = NEWS_LEX_RE.findall(t)
    return len(set(hits)), 1000.0 * len(hits) / max(1, len(t))


def wiki_domains(cats):
    doms, person = set(), False
    for c in cats:
        if PERSON_CAT.search(c):
            person = True
        for d, rx in WIKI_DOMAINS.items():
            if rx.search(c):
                doms.add(d)
    return sorted(doms), person


def chunks(text: str):
    if len(text) <= CHUNK_TARGET * 1.5:
        return [text]
    out, cur = [], []
    size = 0
    for para in text.split("\n\n"):
        if size + len(para) > CHUNK_TARGET and cur:
            out.append("\n\n".join(cur))
            cur, size = [], 0
        cur.append(para)
        size += len(para) + 2
    if cur:
        out.append("\n\n".join(cur))
    # merge a tiny tail into the previous chunk
    if len(out) > 1 and len(out[-1]) < CHUNK_TARGET // 4:
        out[-2] += "\n\n" + out.pop()
    return out


def process(line: bytes):
    """-> (record|None, reject_reason|None, Counter)"""
    c = Counter()
    d = json.loads(line.decode("utf-8"))
    ds, osrc = d.get("source_dataset"), d.get("original_source") or ""
    t = normalize(d.get("text") or "")
    title = d.get("title")
    doms, tier, score = [], "general", (0, 0.0)

    if ds == "data-1":
        t, cats = clean_wiki(t)
        if DATE_LIST.search(t):
            return None, "wiki_date_list_page", c
        doms, person = wiki_domains(cats)
        tier = "core" if doms and not person else "general"
    elif ds == "data-2":
        t = fix_ocr(t, c)
        tier = "core"
        doms = ["academic_ocr"]
    else:  # data-3 news
        t = URL.sub("", t)
        t = tidy(t)
        score = tech_score(t)
        if score[0] < NEWS_MIN_DISTINCT or score[1] < NEWS_MIN_DENSITY:
            return None, "news_not_technical", c
        tier = "core"
        doms = ["news_stem"]

    t = tidy(t)
    n = len(t)
    if n < MIN_CHARS:
        return None, "too_short", c
    ocr = ds == "data-2"
    if len(BN_CHAR.findall(t)) / n < (OCR_MIN_BN_RATIO if ocr else MIN_BN_RATIO):
        return None, "low_bangla_ratio", c
    if len(re.findall(r"[A-Za-z]", t)) / n > MAX_LATIN_RATIO:
        return None, "high_latin_ratio", c
    if not ocr and re.search(r"(.)\1{14,}", t):
        return None, "repeated_chars", c
    rec = dict(text=t, source=ds, original_source=osrc, title=title, tier=tier, domains=doms,
               tech_score=round(score[1], 2))
    return rec, None, c


def main():
    src, out = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    import os
    os.makedirs(out, exist_ok=True)

    def valid_lines():
        """Yield lines until the first corrupted one (file tail is binary garbage)."""
        for i, raw in enumerate(open(src, "rb")):
            if limit and i >= limit:
                return
            try:
                raw.decode("utf-8")
                json.loads(raw)
            except Exception:
                print(f"corrupted tail begins at line {i}; stopping", file=sys.stderr)
                return
            yield raw

    stats = Counter()
    rejects, seen_full, seen_head = [], set(), set()
    per_tier = Counter()
    ftrain = open(f"{out}/train.jsonl", "w", encoding="utf-8")
    fval = open(f"{out}/val.jsonl", "w", encoding="utf-8")
    rng = random.Random(0)
    with mp.Pool(max(1, mp.cpu_count() - 2)) as pool:
        for n_in, (rec, why, c) in enumerate(pool.imap(process, valid_lines(), chunksize=200), 1):
            stats.update(c)
            stats["in_docs"] = n_in
            if rec is None:
                stats["reject:" + why] += 1
                if len(rejects) < 200 and rng.random() < 0.01:
                    rejects.append({"why": why})
                continue
            full = hashlib.md5(re.sub(r"\s+", "", rec["text"]).encode()).hexdigest()
            head = hashlib.md5(re.sub(r"\s+", "", rec["text"])[:250].encode()).hexdigest()
            # head-hash is skipped for OCR books: distinct books share identical cover pages
            if full in seen_full or (head in seen_head and rec["original_source"] not in OCR_SOURCES):
                stats["reject:near_duplicate"] += 1
                continue
            seen_full.add(full)
            seen_head.add(head)
            doc_id = full[:16]
            is_val = int(doc_id, 16) % 10000 < VAL_FRAC * 10000
            if rec["original_source"] in OCR_SOURCES:  # tiny set: hold out ~5% by doc
                is_val = int(doc_id, 16) % 100 < 5
            parts = chunks(rec["text"])
            for k, p in enumerate(parts):
                o = dict(rec, id=f"{doc_id}-{k}", doc_id=doc_id, chunk=k, text=p)
                (fval if is_val else ftrain).write(json.dumps(o, ensure_ascii=False) + "\n")
                stats["out_chunks_val" if is_val else "out_chunks_train"] += 1
                per_tier[(rec["tier"], rec["source"] + "/" + rec["original_source"], is_val)] += len(p)
            stats["out_docs"] += 1
    ftrain.close(); fval.close()
    summary = dict(stats)
    summary["chars_by_tier_source_isval"] = {f"{a}|{b}|{'val' if v else 'train'}": n for (a, b, v), n in sorted(per_tier.items())}
    json.dump(summary, open(f"{out}/stats.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

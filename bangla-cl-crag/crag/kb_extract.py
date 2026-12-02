"""Extract-first knowledge-base builder (docs/DATA.md): finds REAL defining sentences for a topic list in the corpus.

    python -m crag.kb_extract --topics kb/topics.tsv --out kb/candidates.csv

Nothing here writes a fact. For every topic it looks for a sentence that defines it ("X হলো ...", "... তাকে X বলে") in
  * Bangla Wikipedia  the lead passage of the article whose title is the topic (CC BY-SA, URL kept)
  * Bangla Wikibooks  any passage
  * NCTB textbooks    any passage (the book title is kept; books of other subjects are penalised)
and writes the best 3 distinct candidates per topic to a review sheet with status `draft`. A person who reads Bangla changes
status to `ok` (or `bad`); only `ok` rows reach the knowledge base (kb/build_kb.py). Status flow: draft -> check -> ok | bad.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .config import WIKI_QUALIFIERS
from .normalize import clean, content_terms, overlap, signature, split_sentences, stem, word_count, words

CORPUS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rag_corpus", "passages")
# nctb_tigerllm is deliberately NOT a source: it looks partly model-written (markdown bold, vague or wrong statements such as a wrong
# definition of ল.সা.গু.), so it cannot back a "verified" entry. batc_v5 is used only for its Wikipedia articles (records with kind == "wikipedia").
SOURCES = [("bnwiki_fresh.jsonl", "wikipedia"), ("bnwikibooks_fresh.jsonl", "wikibooks"), ("nctb_archive.jsonl", "textbook"), ("batc_v5.jsonl", "batc")]
BATC_KINDS = {"wikipedia": "wikipedia", "wikibooks": "wikibooks"}      # every other batc_v5 kind is skipped: its origin cannot be traced

DEF_VERB = re.compile(r"(হলো|হল|হচ্ছে|বলা হয়|বলে|বোঝায়|বুঝায়|অর্থ|হয়)")
TAIL = re.compile(r"(তাকে|একে|এদেরকে|তাদেরকে|এদের)\s")
BAD = re.compile(r"(চিত্র|অনুশীলনী|অধ্যায়|পাঠ\s|প্রশ্ন|উদ্দীপক|কাজ\s*:|সূচিপত্র|পৃষ্ঠা|\?|http|www\.|©|ISBN|সংস্করণ|দেখো|দেখ\b|নিচের|নিম্নের|উপরের|শিক্ষার্থী|শিক্ষক|তোমরা|তুমি|তোমাদের|\*\*|হতে পারে|বুঝানো|পরীক্ষা কর|কর\s*।|কর\.|[0-9০-৯]{4,}\s*,|[0-9০-৯]{2,3}\s+(মাধ্যমিক|উচ্চ মাধ্যমিক|পদার্থ|রসায়ন|গণিত|তথ্য)|^\s*[-–•*_])")
START_BAD = re.compile(r"^\s*[\.…]*\s*(অর্থাৎ|সুতরাং|তাই|অতএব|উল্লেখ্য|আবার|তবে|কিন্তু|এছাড়া|এছাড়াও|যেমন|ফলে)")
LOCATIVE = {"গণিতে", "পদার্থবিজ্ঞানে", "রসায়নে", "পদার্থবিদ্যায়", "বীজগণিতে", "জ্যামিতিতে", "পরিসংখ্যানে", "ইলেকট্রনিক্সে", "প্রোগ্রামিংয়ে", "কম্পিউটারবিজ্ঞানে", "রাসায়নিক"}
MARKER = re.compile(r"^\s*[\(\[]?[কখগঘঙ১-৯0-9]+[\.\)\]]")
EN_BRACKET = re.compile(r"\s*[\(（](?=[^)）]*[A-Za-z]{2})[^)）]*[\)）]")
BOOK_RELEVANT = {"math": re.compile(r"গণিত|Math", re.I), "physics": re.compile(r"Physics|পদার্থ|বিজ্ঞান|Science", re.I),
                 "chemistry": re.compile(r"রসায়ন|Chemistry|বিজ্ঞান|Science", re.I), "cs": re.compile(r"তথ্য ও যোগাযোগ|ICT|Computer|কম্পিউটার", re.I)}
BOOK_OTHER = re.compile(r"ইসলাম|ধর্ম|ইতিহাস|সাহিত্য|ব্যাকরণ|ভূগোল|English|আরবি|সংস্কৃত|কৃষি|চারু|সমাজ|বাংলাদেশ ও বিশ্ব|Social|History|Islam|Religion|Literature|Grammar|Geography|Agricultur|Arabic|Sanskrit", re.I)


@dataclass
class Topic:
    domain: str
    name: str
    aliases: List[Tuple[str, ...]]            # each alias as a tuple of stems
    alias_text: List[str]
    index: int = 0


@dataclass
class Candidate:
    topic: Topic
    text: str                                  # extracted sentences, English brackets removed
    original: str                              # exactly as in the source
    kind: str
    title: str
    url: str
    passage_id: str
    score: float
    flags: List[str] = field(default_factory=list)


def load_topics(path: str) -> List[Topic]:
    topics, per_domain = [], defaultdict(int)
    for line in open(path, encoding="utf-8"):
        if not line.strip() or line.startswith("#"):
            continue
        domain, name, aliases = (line.rstrip("\n").split("\t") + [""])[:3]
        texts = list(dict.fromkeys([name] + [a.strip() for a in aliases.split("|") if a.strip()]))
        per_domain[domain] += 1
        topics.append(Topic(domain, name, [tuple(stem(w) for w in words(a)) for a in texts if words(a)], texts, per_domain[domain]))
    return topics


def sentence_ok(s: str) -> bool:
    w = word_count(s)
    if not (8 <= w <= 60) or not s.rstrip().endswith("।") or BAD.search(s) or MARKER.match(s) or START_BAD.match(s) or "|" in s:
        return False
    if s.count("(") != s.count(")"):
        return False
    chars = [c for c in s if not c.isspace()]
    digits = sum(c.isdigit() or c in "০১২৩৪৫৬৭৮৯" for c in chars)
    latin = sum(c.isascii() and c.isalpha() for c in chars)
    return digits / max(1, len(chars)) <= 0.12 and latin / max(1, len(chars)) <= 0.15


COPULA = {"হলো", "হল", "হচ্ছে"}
MEANS = {"বোঝায়", "বুঝায়"}


def defining_match(sentence: str, topic: Topic) -> Optional[str]:
    """'head': the topic is a WHOLE word at the very start (or right after a subject word such as 'গণিতে'), no case ending, so
    'বলের একক হলো' does not define 'বল' and 'স্টিয়ারিক এসিড হলো' does not define 'এসিড'; a defining verb follows within three words
    ('X হলো ...', 'X বলতে ... বোঝায়'). 'tail': '... তাকে X বলে' with the topic directly after 'তাকে' ('তাকে গুরু অনুপাত বলে' is not
    'অনুপাত'). Otherwise None. Text in brackets is ignored for the match."""
    plain = re.sub(r"\([^)]*\)", " ", sentence)
    ws = [w.lower() for w in words(plain)]
    for text in topic.alias_text:
        alias = tuple(w.lower() for w in words(text))
        n = len(alias)
        starts = [0] + ([1] if ws and ws[0] in LOCATIVE else [])
        for i in starts:
            if tuple(ws[i:i + n]) != alias:
                continue
            after = ws[i + n:i + n + 3]
            if COPULA & set(after):
                return "head"
            if after and after[0] == "বলতে" and MEANS & set(ws[i + n + 1:i + n + 15]):
                return "head"
        if re.search(r"(তাকে|একে|এদেরকে|তাদেরকে|এদের)\s+" + re.escape(text) + r"\s+(বলে|বলা হয়)(?![\u0980-\u09FF])", plain):
            return "tail"
    return None


class TopicIndex:
    """Topics indexed by the first word of each alias, plus one regex for the '... তাকে X বলে' pattern, so a sentence is compared with the few
    topics that could match instead of all of them (the corpus has millions of sentences)."""

    def __init__(self, topics: List[Topic]):
        self.head: Dict[str, List[Tuple[Topic, Tuple[str, ...]]]] = defaultdict(list)
        self.tail_map: Dict[str, List[Topic]] = defaultdict(list)
        for t in topics:
            for text in t.alias_text:
                alias = tuple(w.lower() for w in words(text))
                if alias:
                    self.head[alias[0]].append((t, alias))
                self.tail_map[text].append(t)
        alts = "|".join(re.escape(x) for x in sorted(self.tail_map, key=len, reverse=True))
        self.tail_re = re.compile(r"(?:তাকে|একে|এদেরকে|তাদেরকে|এদের)\s+(" + alts + r")\s+(?:বলে|বলা হয়)(?![\u0980-\u09FF])") if alts else None

    def match(self, sentence: str) -> List[Tuple[Topic, str]]:
        """Same rules as defining_match, for every topic at once."""
        plain = re.sub(r"\([^)]*\)", " ", sentence)
        ws = [w.lower() for w in words(plain)]
        found: Dict[int, Tuple[Topic, str]] = {}
        for i in [0] + ([1] if ws and ws[0] in LOCATIVE else []):
            if i >= len(ws):
                continue
            for t, alias in self.head.get(ws[i], ()):
                n = len(alias)
                if tuple(ws[i:i + n]) != alias:
                    continue
                after = ws[i + n:i + n + 3]
                if COPULA & set(after) or (after and after[0] == "বলতে" and MEANS & set(ws[i + n + 1:i + n + 15])):
                    found[id(t)] = (t, "head")
        if self.tail_re is not None and ("তাকে" in plain or "একে" in plain or "এদের" in plain or "তাদেরকে" in plain):
            for m in self.tail_re.finditer(plain):
                for t in self.tail_map.get(m.group(1), ()):
                    found.setdefault(id(t), (t, "tail"))
        return list(found.values())


def lead_match(sentence: str, topic: Topic) -> bool:
    """A Wikipedia lead sentence that opens with the article's subject defines it even without 'হলো' ('বীজগণিত (...) গণিতের একটি শাখা')."""
    plain = re.sub(r"\([^)]*\)", " ", sentence)
    ws = [w.lower() for w in words(plain)]
    return any(tuple(ws[: len(a)]) == a for a in (tuple(w.lower() for w in words(t)) for t in topic.alias_text))


def collapse_echo(text: str) -> str:
    """Scanned books print the heading and then the sentence: 'অ্যালগরিদম অ্যালগরিদম হলো ...' -> 'অ্যালগরিদম হলো ...'."""
    return re.sub(r"^(\S+)\s+\1(?=\s)", r"\1", text.strip())


def strip_english_brackets(text: str) -> str:
    return re.sub(r"\s{2,}", " ", EN_BRACKET.sub("", text)).strip()


def assemble(sents: List[str], i: int, max_words: int = 70) -> List[str]:
    """The defining sentence plus up to two following sentences that are clean and still about the same thing."""
    out, total = [sents[i]], word_count(sents[i])
    head_terms = set(content_terms(sents[i]))
    for s in sents[i + 1:i + 3]:
        about = re.match(r"\s*(এটি|এর|এই|এ |এদের|এগুলো|তাই|ফলে)", s) or (head_terms & set(content_terms(s)))
        if sentence_ok(s) and about and total + word_count(s) <= max_words:
            out.append(s); total += word_count(s)
        else:
            break
    return out


def score_candidate(kind: str, how: str, text: str, book: str, domain: str, ocr: Optional[float], source: str = "") -> Tuple[float, List[str]]:
    flags: List[str] = []
    score = {"wikipedia": 3.0, "wikibooks": 1.5, "textbook": 2.0, "corpus": 0.5}[kind]
    score += 1.0 if how in ("head", "lead") else 0.2
    if source == "nctb_tigerllm":
        score -= 0.8; flags.append("tigerllm_origin_unverified")       # looks partly rewritten (bold markers, vague or wrong statements): lower trust than the scanned books
    if source == "batc_v5":
        flags.append("batc_origin_unknown")
    w = word_count(text)
    score += 1.0 if 12 <= w <= 55 else 0.0
    if kind == "textbook":
        if ocr is not None:
            score += (ocr - 0.9) * 5
            if ocr < 0.9:
                flags.append("low_ocr")
        if BOOK_OTHER.search(book or ""):                      # checked first: "Social Science" would otherwise count as a physics book
            score -= 2.0; flags.append("other_subject_book")
        elif BOOK_RELEVANT[domain].search(book or ""):
            score += 1.0
    if re.search(r"[=+\-×÷/^]|[A-Za-z]", text):
        flags.append("formula_or_latin")
    if how == "tail":
        flags.append("tail_pattern")
    return score, flags


def wiki_title_ok(title: str) -> bool:
    """No qualifier, or a qualifier from the subject whitelist: rejects 'সীমা (১৯৫৫-এর চলচ্চিত্র)' and '(দ্ব্যর্থতা নিরসন)' pages."""
    m = re.search(r"\(([^)]*)\)\s*$", title)
    return m is None or m.group(1).strip() in WIKI_QUALIFIERS


def candidates_from_passage(d: Dict, kind: str, topics: List[Topic], title_index: Dict[tuple, List[Topic]], index: Optional[TopicIndex] = None) -> List[Candidate]:
    out: List[Candidate] = []
    title = d.get("title", "")
    sents = split_sentences(d.get("text", ""))
    clean_sents = [collapse_echo(strip_english_brackets(x)) for x in sents]

    def emit(t: Topic, how: str, i: int) -> None:
        kept = assemble(clean_sents, i)
        original = " ".join(sents[i:i + len(kept)])
        clean_text = " ".join(kept)
        score, flags = score_candidate(kind, how, clean_text, title, t.domain, d.get("ocr_quality"), d.get("source", ""))
        if "other_subject_book" in flags:
            return                                                 # a definition from a history / religion / language book is not about this subject
        if clean_text != original:
            flags.append("english_bracket_removed")
        out.append(Candidate(t, clean_text, original, kind, title, d.get("url", ""), d["id"], score, flags))

    if kind == "wikipedia":
        if not wiki_title_ok(title) or not sents or not sentence_ok(clean_sents[0]):
            return []
        for t in title_index.get(tuple(stem(w) for w in words(re.sub(r"\s*\(.*?\)", "", title))), []):
            how = defining_match(sents[0], t) or ("lead" if lead_match(sents[0], t) else None)
            if how:
                emit(t, how, 0)
        return out
    index = index or TopicIndex(topics)
    done = set()
    for i, s in enumerate(sents):
        for t, how in index.match(s):
            if id(t) not in done and sentence_ok(clean_sents[i]):
                done.add(id(t))                                    # one candidate per passage and topic
                emit(t, how, i)
    return out


def pick_best(cands: List[Candidate], per_topic: int = 3, dup: float = 0.6) -> List[Candidate]:
    chosen: List[Candidate] = []
    for c in sorted(cands, key=lambda c: -c.score):
        sig = signature(c.text)
        if any(overlap(sig, signature(o.text)) > dup for o in chosen):
            continue
        chosen.append(c)
        if len(chosen) >= per_topic:
            break
    return chosen


def scan(topics: List[Topic], corpus: str = CORPUS, keep: int = 25, progress=lambda *a: None) -> Dict[str, List[Candidate]]:
    all_re = re.compile("|".join(sorted({re.escape(a) for t in topics for a in t.alias_text}, key=len, reverse=True)))
    title_index: Dict[tuple, List[Topic]] = defaultdict(list)
    for t in topics:
        for a in t.aliases:
            title_index[a].append(t)
    best: Dict[str, List[Candidate]] = defaultdict(list)
    index = TopicIndex(topics)
    for fname, kind in SOURCES:
        path = os.path.join(corpus, fname)
        if not os.path.exists(path):
            progress(f"missing {path}"); continue
        seen_titles = set()
        n = hits = 0
        kinds = defaultdict(int)
        with open(path, encoding="utf-8") as f:
            for line in f:
                n += 1
                d = json.loads(line)
                k = BATC_KINDS.get(d.get("kind")) if kind == "batc" else kind
                kinds[d.get("kind")] += 1
                if k is None:
                    continue
                if k == "wikipedia":
                    key = (k, d.get("title"))
                    if key in seen_titles:                                 # only the LEAD passage of an article defines its subject
                        continue
                    seen_titles.add(key)
                    if not d.get("url") and d.get("title"):
                        d["url"] = "https://bn.wikipedia.org/wiki/" + d["title"].replace(" ", "_")
                elif not all_re.search(d.get("text", "")):
                    continue
                for c in candidates_from_passage(d, k, topics, title_index, index):
                    key = f"{c.topic.domain}/{c.topic.name}"
                    best[key].append(c); hits += 1
                    if len(best[key]) > keep * 2:
                        best[key] = sorted(best[key], key=lambda x: -x.score)[:keep]
        progress(f"{fname}: {n} passages scanned ({dict(kinds)}), {hits} candidate sentences")
    return best


COLUMNS = ["id", "domain", "topic", "title", "text", "original", "source", "book_or_article", "url", "passage_id", "score", "flags", "status", "reviewer_note"]


def write_sheet(best: Dict[str, List[Candidate]], topics: List[Topic], out: str) -> Tuple[int, List[str]]:
    rows, missing = [], []
    for t in topics:
        picks = pick_best(best.get(f"{t.domain}/{t.name}", []))
        if not picks:
            missing.append(f"{t.domain}/{t.name}")
        for k, c in enumerate(picks, 1):
            rows.append([f"KB-{t.domain[:3].upper()}-{t.index:03d}-{k}", t.domain, t.name, t.name, c.text, c.original, c.kind, c.title, c.url,
                         c.passage_id, round(c.score, 2), ";".join(c.flags), "draft", ""])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(COLUMNS); w.writerows(rows)
    return len(rows), missing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", default=CORPUS)
    a = ap.parse_args()
    topics = load_topics(a.topics)
    print(len(topics), "topics", dict(sorted({d: sum(t.domain == d for t in topics) for d in {t.domain for t in topics}}.items())), flush=True)
    best = scan(topics, a.corpus, progress=lambda m: print(m, flush=True))
    n, missing = write_sheet(best, topics, a.out)
    print(f"{n} candidate entries -> {a.out}; topics with NO candidate: {len(missing)}")
    for m in missing:
        print("   none:", m)


if __name__ == "__main__":
    main()

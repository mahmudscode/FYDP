"""Style scorer: how closely do answers follow the academic Bangla rubric (docs/STYLE_RUBRIC.md)?  No model, no GPU.

    python -m crag.style_score --input qwen=path/generations.json --input data=pairs.csv --md report.md --json report.json

Inputs (repeat --input NAME=PATH, kind auto-detected from the file):
  * Kaggle generations   {"items": [{"id", "instruction", "input", "output"}]}   (no sources given: citations are not scored)
  * pipeline results     [{"query", "answer", "sources": [...]}]                  (citations and support ARE scored against the sources)
  * pairs CSV / JSONL    instruction,input,output  (a RAG-format input "[১] ... [২] ..." is parsed into sources)

Every rule gives pass / fail / na for each answer; the report is the pass rate per rule, per task type, and the worst examples.
What it can NOT judge: whether the facts are true, whether the meaning is kept, correct terminology beyond a small list, or spelling beyond
known wrong variants. Those need the NLI verifier and human raters.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .config import NO_SOURCE_LABEL, REFUSAL
from .normalize import numbers_in, split_sentences, to_en_digits, word_count
from .pipeline import added_content
from .router import route
from .types import Strip
from .verifier import NOTE_RE, verify_answer

csv.field_size_limit(10 ** 9)
B, A = r"(?<![ঀ-৿])", r"(?![ঀ-৿])"

PERSON = re.compile(B + r"(আমি|আমরা|আমাকে|আমাদের|আমার|তুমি|তোমরা|তোমার|তোমাকে|তোমাদের|আপনি|আপনার|আপনাকে|আপনারা|আপনাদের)" + A)
SADHU = re.compile(r"(করিয়া|হইয়া|হইতে|যাহা|তাহা|যাহার|তাহার|করিতে|করিবে|হইবে|থাকিয়া|হইল|করিল|দেখিয়া|বলিয়া|ইতেছে|িতেছে|ইয়াছে|িয়াছে)")
COLLOQUIAL = re.compile(r"(?:পাইছি|করতেছ|বানাইছি|খুশিস|যাইতেছ|হইছে|না রে)|(?:করছি|বলছি|যাচ্ছি|দেখবি|করবি|যাবি)(?![ঀ-৿])|" + B + r"রে" + A)      # "যাচ্ছিল" is a formal past form, only "যাচ্ছি" alone is spoken
FILLER = re.compile(r"^\s*[\"“]?\s*(অবশ্যই|নিশ্চয়ই?|হ্যালো|হাই|ধন্যবাদ|নিচে|চলুন|ঠিক আছে|আপনার প্রশ্নের|আসুন|সুস্বাগতম)")
LATIN = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")
LATIN_OK = {"kHz", "MHz", "GHz", "kPa", "mol", "sin", "cos", "tan", "log", "exp", "lim", "det", "max", "min", "cot", "sec"}   # units and function names stay as written
GLOSS_LATIN = re.compile(r"[ঀ-৿]\s*\([^)]*[A-Za-z]{3,}[^)]*\)")      # an English gloss after a Bangla word; "O(log n)" after a Latin letter is a formula
ENGLISH_PERIOD = re.compile(r"[ঀ-৥ৰ-৿]\.(\s|$)")             # after a Bangla LETTER; "১. " is a list marker (R4 checks its style)
CITE = re.compile(r"\[[১-৯0-9]+\]")
NUM_ITEM = re.compile(r"(?m)^\s*[১-৯]+\s*।")                     # the rubric's numbered points: ১।  ২।  ৩।
LEAK = re.compile(r"(###|<\||(?m:^\s*(নির্দেশ|উত্তর|ইনপুট)\s*:))")
DEFINING = re.compile(r"(হলো|হল|হচ্ছে|বলা হয়|বোঝায়|বুঝায়|বলে|মানে|অর্থ)")
PREAMBLE = re.compile(r"^\s*(নিচে|পুনর্লিখিত|আনুষ্ঠানিক রূপ|রূপান্তরিত|এখানে|অবশ্যই)")
WRONG_SPELLING = {"তৈরী": "তৈরি", "শ্রেণী": "শ্রেণি", "নির্ধারন": "নির্ধারণ", "ধারনা": "ধারণা", "পরিমান": "পরিমাণ", "কারন": "কারণ", "বিশ্লেষন": "বিশ্লেষণ",
                  "ব্যাবহার": "ব্যবহার", "আবিস্কার": "আবিষ্কার", "পরিক্ষা": "পরীক্ষা", "ইত্যাদী": "ইত্যাদি", "কৃত্তিম": "কৃত্রিম", "উদ্ধেশ্য": "উদ্দেশ্য"}
PREFERRED = [("ডেটা স্ট্রাকচার", "উপাত্ত কাঠামো"), ("ডিফারেনশিয়েশন", "অন্তরীকরণ"), ("স্ট্র্যাটিফায়েড স্যাম্পলিং", "স্তরায়িত নমুনায়ন"), ("টর্ক", "বলের ভ্রামক"), ("ভেরিয়েবল", "চলক")]
STAGE2_PREFIX = "শুধু নিচে দেওয়া উৎস"
_TSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kb", "terms_discouraged.tsv")
DISCOURAGED = []                                                    # (informal / English-mixed term, preferred formal term), read from kb/terms_discouraged.tsv
if os.path.exists(_TSV):
    for _l in open(_TSV, encoding="utf-8"):
        if _l.strip() and not _l.startswith("#") and "\t" in _l:
            _a, _b = _l.rstrip("\n").split("\t")[:2]
            DISCOURAGED.append((_a.strip(), _b.strip()))


def discouraged_in(text: str):
    # the whole word, with a common case ending: "ডেট" (date) must not match inside "ডেটাবেস" (database)
    return [a for a, _ in DISCOURAGED if re.search(r"(?<![ঀ-৿])" + re.escape(a) + r"(?:ের|র|কে|তে|ে|য়|টি|টা|গুলো|রা)?(?![ঀ-৿])", text)]


def is_refusal(text: str) -> bool:
    """A refusal (or something that tries to be one): mentions that the sources had nothing, and is not the partial-evidence note."""
    return "পাওয়া যায়নি" in text and not NOTE_RE.search(text)


RULES = ["R0.clean_end", "R0.no_repeat", "R0.no_leak",
         "R1.person", "R1.sadhu", "R1.colloquial", "R1.danda", "R1.spelling",
         "R2.english_words", "R2.english_gloss",
         "R3.direct_open", "R3.cited", "R3.supported", "R3.refusal_exact",
         "R4.format"]


@dataclass
class Check:
    rule: str
    status: str                  # pass | fail | na | info
    detail: str = ""


@dataclass
class Sample:
    id: str
    instruction: str
    input: str
    output: str
    sources: Optional[List[Strip]] = None


@dataclass
class Scored:
    sample: Sample
    task: str
    checks: List[Check] = field(default_factory=list)

    def status(self, rule: str) -> str:
        return next((c.status for c in self.checks if c.rule == rule), "na")

    @property
    def failed(self) -> List[Check]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def applicable(self) -> int:
        return sum(c.status in ("pass", "fail") for c in self.checks)

    @property
    def all_pass(self) -> bool:
        return self.applicable > 0 and not self.failed


# ----------------------------------------------------------------------------------------------------------- task detection
def core_question(instruction: str) -> str:
    return re.split("প্রশ্ন:|অনুরোধ:", instruction)[-1].strip()


def task_type(instruction: str, input_text: str = "") -> str:
    q = core_question(instruction)
    if route(q)["kind"] == "chat":
        return "chat"
    if re.search(r"সংলাপ|কথোপকথন|আবেদনপত্র|চিঠি|গল্প", q):
        return "creative"
    if re.search(r"প্রায়\s*[০-৯0-9]+\s*শব্দ|[০-৯0-9]+\s*শব্দ(ের)?\s*(মধ্যে|কাছাকাছি)", q):
        return "wordcount"
    if re.search(r"পুনর্লিখন|রূপান্তর|নতুন করে লিখুন|শুদ্ধ করুন", q) or (input_text and re.search(r"আনুষ্ঠানিক", q)):
        return "rewrite"
    if re.search(r"অনুচ্ছেদ|রচনা", q):
        return "paragraph"
    if re.search(r"সংক্ষিপ্ত\s*(একটি\s*)?(বিবরণ|পরিচিতি|লেখা)|বাক্যে|কয়েকটি বাক্য|ছোট লেখা|সংক্ষেপে লিখুন", q):
        return "explain"
    if "পার্থক্য" in q:
        return "comparison"
    if re.search(r"ধাপ|কার্যপ্রণালি|পর্যায়ক্রম", q):
        return "process"
    if re.search(r"তালিকা|পয়েন্ট|উল্লেখ করুন|কাজগুলো", q):
        return "list"
    if re.search(r"বোঝান|বুঝিয়ে|সহজ ভাষায়|সহজ করে|ছোটদের|শিশু|কীভাবে|কেন|ব্যাখ্যা|উদাহরণ|বিস্তারিত|আলোচনা", q) and not re.search(r"অনুচ্ছেদ|রচনা", q):
        return "explain"
    if re.search(r"(কী|কি|কাকে বলে|বোঝায়|সংজ্ঞা)", q):
        return "definition"
    return "other"


def target_words(instruction: str) -> Optional[int]:
    m = re.search(r"([০-৯0-9]+)\s*শব্দ", instruction)
    return int(to_en_digits(m.group(1))) if m else None


# ----------------------------------------------------------------------------------------------------------------- the checks
def check_hygiene(text: str, sents: List[str]) -> List[Check]:
    last = text.rstrip().splitlines()[-1] if text.strip() else ""
    ok_end = bool(text.strip()) and (last.rstrip().endswith(("।", "?", "!", ":", ")", "]", "\"", "”")) or NUM_ITEM.match(last))
    seen, dup = set(), None
    for s in sents:
        key = re.sub(r"\s+", " ", s)
        if key in seen:
            dup = s; break
        seen.add(key)
    return [Check("R0.clean_end", "pass" if ok_end else "fail", "" if ok_end else "answer is empty or cut off (no closing ।)"),
            Check("R0.no_repeat", "fail" if dup else "pass", ("repeated sentence: " + dup[:60]) if dup else ""),
            Check("R0.no_leak", "fail" if LEAK.search(text) else "pass", "prompt template text leaked into the answer" if LEAK.search(text) else "")]


def check_register(text: str, task: str, input_text: str) -> List[Check]:
    out = []
    skip_person = task in ("chat", "creative") or (task == "rewrite" and PERSON.search(input_text))
    m = PERSON.search(text)
    out.append(Check("R1.person", "na" if skip_person else "fail" if m else "pass", f"first / second person: {m.group(0)}" if m and not skip_person else ""))
    m = SADHU.search(text)
    out.append(Check("R1.sadhu", "fail" if m else "pass", f"Sadhu form: {m.group(0)}" if m else ""))
    m = COLLOQUIAL.search(text)
    out.append(Check("R1.colloquial", "fail" if m else "pass", f"colloquial form: {m.group(0)}" if m else ""))
    out.append(Check("R1.danda", "fail" if ENGLISH_PERIOD.search(text) else "pass", "English full stop '.' instead of ।" if ENGLISH_PERIOD.search(text) else ""))
    bad = [f"{w}→{r}" for w, r in WRONG_SPELLING.items() if w in text]
    out.append(Check("R1.spelling", "fail" if bad else "pass", "known wrong spelling: " + ", ".join(bad) if bad else ""))
    return out


def check_terms(text: str, source_text: str) -> List[Check]:
    low = source_text.lower()
    words_ = [w for w in LATIN.findall(GLOSS_LATIN.sub(" ", text)) if not (w.isupper() and len(w) <= 6) and w not in LATIN_OK and w.lower() not in low]
    out = [Check("R2.english_words", "fail" if words_ else "pass", "English words mid-sentence: " + ", ".join(dict.fromkeys(words_[:6])) if words_ else "")]
    g = GLOSS_LATIN.search(text)
    out.append(Check("R2.english_gloss", "fail" if g else "pass", "English gloss in brackets (use the Bangla-script form): " + g.group(0)[:40] if g else ""))
    pref = [f"{a}→{b}" for a, b in PREFERRED if a in text]
    if pref:
        out.append(Check("R2.preferred_terms", "info", "NCTB term preferred: " + ", ".join(pref)))
    return out


def check_evidence(text: str, sents: List[str], task: str, sources: Optional[List[Strip]], question: str) -> List[Check]:
    out = [Check("R3.direct_open", "fail" if FILLER.search(text) else "pass", "opens with conversational filler" if FILLER.search(text) else "")]
    if is_refusal(text) or text.strip().startswith("প্রদত্ত উৎস"):
        exact = text.strip() == REFUSAL
        return out + [Check("R3.refusal_exact", "pass" if exact else "fail", "" if exact else "refusal is not the exact fixed sentence"),
                      Check("R3.cited", "na", "refusal"), Check("R3.supported", "na", "refusal")]
    out.append(Check("R3.refusal_exact", "na"))
    if task in ("chat", "creative", "rewrite") or not sources:
        why = "no sources given (answer from the model's own memory: cannot be checked)" if not sources and task not in ("chat", "creative", "rewrite") else task
        return out + [Check("R3.cited", "na", why), Check("R3.supported", "na", why)]
    miss = [s for s in sents if not CITE.search(s) and not NOTE_RE.search(s)]
    bad_id = [s for s in sents if any(int(to_en_digits(n)) > len(sources) or int(to_en_digits(n)) < 1 for n in re.findall(r"\[([১-৯0-9]+)\]", s))]
    out.append(Check("R3.cited", "fail" if (miss or bad_id) else "pass",
                     (f"{len(miss)} of {len(sents)} sentences have no [n] citation" if miss else "") + ("; citation number does not exist" if bad_id else "")))
    v = verify_answer(text, sources)
    why = "; ".join(sorted({r for _s, rs in v.dropped for r in rs}))[:160]
    out.append(Check("R3.supported", "pass" if not v.dropped else "fail", why))
    return out


def check_format(text: str, task: str, sents: List[str], instruction: str, input_text: str) -> Check:
    n_items = len(NUM_ITEM.findall(text))
    if task == "definition":
        ok = 1 <= len(sents) <= 2 and bool(DEFINING.search(sents[0] if sents else ""))
        return Check("R4.format", "pass" if ok else "fail", "" if ok else f"definition should be 1-2 sentences opening with a defining verb (got {len(sents)} sentences)")
    if task == "paragraph":
        ok = n_items == 0 and "\n\n" not in text.strip()
        return Check("R4.format", "pass" if ok else "fail", "" if ok else "a paragraph should be one block of prose, not a list or several blocks")
    if task == "explain":
        ok = 1 <= len(sents) <= 5 and n_items == 0
        return Check("R4.format", "pass" if ok else "fail", "" if ok else f"explanation should be 1-5 plain sentences (got {len(sents)}, {n_items} numbered points)")
    if task == "comparison":
        first = text.strip().splitlines()[0] if text.strip() else ""
        ok = n_items >= 2 and not NUM_ITEM.match(first)
        why = "no introductory sentence before the numbered points" if n_items >= 2 else f"needs 2+ numbered parallel points '১।  ২।' on separate lines (found {n_items})"
        return Check("R4.format", "pass" if ok else "fail", "" if ok else "comparison: " + why)
    if task in ("process", "list"):
        ok = n_items >= 3
        return Check("R4.format", "pass" if ok else "fail", "" if ok else f"needs a numbered list '১।  ২।  ৩।' on separate lines (found {n_items})")
    if task == "wordcount":
        n, tgt = word_count(CITE.sub("", text)), target_words(instruction)           # citation markers are not words
        ok = bool(tgt) and abs(n - tgt) <= 0.10 * tgt and "\n\n" not in text.strip()
        return Check("R4.format", "pass" if ok else "fail", "" if ok else f"{n} words for a target of {tgt} (allowed ±10%), one paragraph")
    if task == "rewrite":
        problems = []
        if PREAMBLE.search(text):
            problems.append("preamble before the rewritten text")
        if numbers_in(text) - numbers_in(input_text):
            problems.append("numbers not in the original")
        if added_content(text, input_text):
            problems.append("most words are not from the original (invented content)")
        left = discouraged_in(text)
        if left:
            problems.append("informal or English-mixed terms remain: " + ", ".join(left[:4]))
        return Check("R4.format", "fail" if problems else "pass", "; ".join(problems))
    return Check("R4.format", "na", task)


def score(sample: Sample) -> Scored:
    text = sample.output.strip()
    labelled = text.startswith(NO_SOURCE_LABEL)                       # an answer from general knowledge that the user asked for: label first, answer after
    if labelled:
        text = text[len(NO_SOURCE_LABEL):].strip()
    task = task_type(sample.instruction, sample.input)
    sents = split_sentences(text)
    src_text = " ".join((s.text + " " + s.text_en) for s in (sample.sources or []))
    res = Scored(sample, task)
    res.checks += check_hygiene(text, sents)
    if task == "chat":
        res.checks += [Check(r, "na", "chat") for r in ("R1.person", "R1.sadhu", "R1.colloquial", "R1.danda", "R1.spelling", "R2.english_words", "R2.english_gloss",
                                                         "R3.direct_open", "R3.cited", "R3.supported", "R3.refusal_exact", "R4.format")]
        return res
    res.checks += check_register(text, task, sample.input)
    res.checks += check_terms(text, src_text)
    res.checks += check_evidence(text, sents, task, None if labelled else sample.sources, core_question(sample.instruction))
    refused = is_refusal(text) or text.startswith("প্রদত্ত উৎস")
    res.checks.append(Check("R4.format", "na", "refusal") if refused else check_format(text, task, sents, sample.instruction, sample.input))
    return res


# ----------------------------------------------------------------------------------------------------------------- loading
def parse_sources(input_text: str) -> Optional[List[Strip]]:
    parts = re.split(r"(?m)^\s*\[([১-৯])\]\s*", input_text)
    if len(parts) < 3:
        return None
    return [Strip(f"s{i}", parts[k + 1].strip()) for i, k in enumerate(range(1, len(parts) - 1, 2), 1)]


def sample_from_messages(d: Dict, i: int) -> Sample:
    """A ChatML pair {id, messages: [...], meta?}: the LAST assistant turn is scored against its own user turn."""
    msgs = d["messages"]
    last = max(k for k, m in enumerate(msgs) if m["role"] == "assistant")
    user = next(m["content"] for m in reversed(msgs[:last]) if m["role"] == "user")
    meta = d.get("meta") or {}
    sources = None
    request, extra = user, ""
    if user.startswith("উৎস:") and ("অনুরোধ:" in user or "প্রশ্ন:" in user):
        block, request = re.split("\n\n(?:অনুরোধ|প্রশ্ন):", user, maxsplit=1)
        texts = [t.strip() for t in re.split(r"(?m)^\[[১-৯]\]\s*", block)[1:]]
        sources = [Strip(f"s{k}", t) for k, t in enumerate(texts, 1)] or None
        request = request.strip()
    if "instruction" in meta:
        request, extra = meta["instruction"], meta.get("input", "")
    if meta.get("sources"):                                  # a later turn of a conversation is checked against the sources given in the first turn
        sources = [Strip(f"s{k}", t) for k, t in enumerate(meta["sources"], 1)]
    return Sample(str(d.get("id", i)), request, extra, msgs[last]["content"], sources)


def load_samples(path: str) -> List[Sample]:
    if path.endswith(".csv"):
        rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        return [Sample(r.get("id", str(i)), r.get("instruction", ""), r.get("input", ""), r.get("output", ""),
                       parse_sources(r.get("input", "")) if r.get("instruction", "").startswith(STAGE2_PREFIX) else None) for i, r in enumerate(rows)]
    raw = open(path, encoding="utf-8").read()
    data = [json.loads(l) for l in raw.splitlines() if l.strip()] if path.endswith(".jsonl") else json.loads(raw)
    if isinstance(data, dict):
        data = data.get("items", [])
    out = []
    for i, d in enumerate(data):
        if "messages" in d:
            out.append(sample_from_messages(d, i))
        elif "answer" in d:                                            # a pipeline result record
            src = [Strip(s.get("passage_id", ""), s.get("text", ""), s.get("tier", ""), text_en=s.get("text_en", "")) for s in d.get("sources", [])]
            out.append(Sample(str(d.get("id", i)), d.get("query", d.get("instruction", "")), d.get("input", ""), d["answer"], src or None))
        else:
            out.append(Sample(str(d.get("id", i)), d.get("instruction", ""), d.get("input", ""), d.get("output", ""), parse_sources(d.get("input", "")) if d.get("instruction", "").startswith(STAGE2_PREFIX) else None))
    return out


# ------------------------------------------------------------------------------------------------------------------ summary
def summarize(results: List[Scored]) -> Dict:
    per_rule: Dict[str, Counter] = defaultdict(Counter)
    per_task: Dict[str, Counter] = defaultdict(Counter)
    worst: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    for r in results:
        for c in r.checks:
            per_rule[c.rule][c.status] += 1
            if c.status == "fail" and len(worst[c.rule]) < 3:
                worst[c.rule].append((r.sample.id, r.sample.output.strip().replace("\n", " ")[:90], c.detail))
        per_task[r.task]["n"] += 1
        per_task[r.task]["all_pass"] += r.all_pass
    rules = {}
    for rule, cnt in per_rule.items():
        app = cnt["pass"] + cnt["fail"]
        rules[rule] = dict(pass_=cnt["pass"], fail=cnt["fail"], na=cnt["na"], info=cnt["info"], rate=(cnt["pass"] / app) if app else None)
    return dict(n=len(results), all_pass=sum(r.all_pass for r in results), rules=rules, tasks={t: dict(c) for t, c in per_task.items()},
                worst={k: v for k, v in worst.items()})


def fmt_rate(s: Dict, rule: str) -> str:
    r = s["rules"].get(rule)
    if not r or r["rate"] is None:
        return "   n/a"
    return f"{r['rate'] * 100:4.0f}% ({r['pass_']}/{r['pass_'] + r['fail']})"


def report_text(named: Dict[str, Dict]) -> str:
    names = list(named)
    w = max(24, max(len(n) for n in names) + 2)
    lines = ["Style score (pass rate over the answers where the rule applies)", ""]
    lines.append(f"{'rule':22}" + "".join(f"{n:>{w}}" for n in names))
    lines.append(f"{'answers':22}" + "".join(f"{named[n]['n']:>{w}}" for n in names))
    lines.append(f"{'ALL rules pass':22}" + "".join(f"{named[n]['all_pass'] / max(1, named[n]['n']) * 100:>{w - 7}.0f}% ({named[n]['all_pass']})".rjust(w) for n in names))
    for rule in RULES:
        lines.append(f"{rule:22}" + "".join(f"{fmt_rate(named[n], rule):>{w}}" for n in names))
    lines += ["", "By task type (answers / all rules pass):"]
    for t in sorted({t for n in names for t in named[n]["tasks"]}):
        lines.append(f"  {t:12}" + "".join(f"{(str(named[n]['tasks'].get(t, {}).get('n', 0)) + ' / ' + str(named[n]['tasks'].get(t, {}).get('all_pass', 0))):>{w}}" for n in names))
    for n in names:
        lines += ["", f"Worst examples: {n}"]
        for rule, items in named[n]["worst"].items():
            for sid, out, detail in items[:2]:
                lines.append(f"  {rule:18} [{sid}] {detail}\n{'':22}{out}")
    return "\n".join(lines)


def report_md(named: Dict[str, Dict]) -> str:
    names = list(named)
    md = ["# Style score", "", "Pass rate over the answers where each rule applies (`na` answers are not counted). Rubric: `docs/STYLE_RUBRIC.md`.", "",
          "| rule | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    md.append("| answers | " + " | ".join(str(named[n]["n"]) for n in names) + " |")
    md.append("| **all rules pass** | " + " | ".join(f"{named[n]['all_pass'] / max(1, named[n]['n']) * 100:.0f}% ({named[n]['all_pass']})" for n in names) + " |")
    for rule in RULES:
        md.append(f"| {rule} | " + " | ".join(fmt_rate(named[n], rule).strip() for n in names) + " |")
    md += ["", "## Worst examples", ""]
    for n in names:
        md.append(f"### {n}")
        for rule, items in named[n]["worst"].items():
            for sid, out, detail in items[:2]:
                md.append(f"- `{rule}` [{sid}] {detail}: {out}")
        md.append("")
    return "\n".join(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", action="append", required=True, help="NAME=PATH (repeat to compare several)")
    ap.add_argument("--group-by", help="for a CSV input: also score each value of this column separately (for example `task` to audit training pairs by origin)")
    ap.add_argument("--only", help="with --group-by: comma-separated values to show (default: all)")
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args()
    named: Dict[str, Dict] = {}
    for spec in a.input:
        name, _, path = spec.partition("=")
        scored = [score(s) for s in load_samples(path)]
        named[name] = summarize(scored)
        if a.group_by and path.endswith(".csv"):
            col = [r.get(a.group_by, "") for r in csv.DictReader(open(path, encoding="utf-8-sig"))]
            keep = set(a.only.split(",")) if a.only else None
            for value in dict.fromkeys(col):
                if keep is None or value in keep:
                    named[f"{name}:{value}"] = summarize([r for r, v in zip(scored, col) if v == value])
    print(report_text(named))
    if a.md:
        open(a.md, "w", encoding="utf-8").write(report_md(named))
    if a.json:
        json.dump(named, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

"""Rule-based routing (docs/PIPELINE.md section 1). Small and testable on purpose; an LLM layer can be added later with a fail-safe to `qa`.

kinds: followup (refers to the previous answer; only with a conversation) | qa (full pipeline) | long (a 150+ word text about a topic: section by section, crag/orchestrator.py) | document (the user gives a text to translate / rewrite faithfully in formal Bangla: no retrieval) | transform (summarise or shorten the user's own text) | write | general (code, English) | chat | out_of_scope
"""
from __future__ import annotations

import re
from typing import Dict

from .config import OUT_OF_SCOPE_WORDS

# the greeting must not be a prefix of another word (a bug found earlier: 'হাই' matched 'হাইজেনবার্গ')
GREETING = re.compile(r"^\s*(হ্যালো|হাই|আসসালামু আলাইকুম|সালাম|নমস্কার|ধন্যবাদ|শুভ সকাল|কেমন আছেন)(?![ঀ-৿])")
TRANSFORM_WORDS = ("সারসংক্ষেপ", "সংক্ষেপ করুন")
WRITE_WORDS = ("অনুচ্ছেদ", "রচনা", "প্রবন্ধ", "আবেদনপত্র", "চিঠি", "সংলাপ", "গল্প")
WRITE_VERB = re.compile(r"(লিখুন|লেখো|লেখ\b|রচনা করুন|লিখে দিন|লিখে দাও|লিখে দেন)")
CODE_WORDS = re.compile(r"(\bC\+\+\b|\bpython\b|\bjava\b|\bcode\b|প্রোগ্রাম লিখুন|কোড লিখুন)", re.I)
EN_START = re.compile(r"^\s*[A-Za-z]")

# ---- document route: the user supplies the text; the writer only translates / rewrites it (docs/PIPELINE.md, "document given")
DOC_LABEL = re.compile(r"(খসড়া পাঠ্য|ইংরেজি পাঠ্য|মূল পাঠ্য|পাঠ্য|অনুচ্ছেদ|লেখা|টেক্সট|text)\s*[:：]", re.I)
DOC_CUE = re.compile(
    r"(প্রমিত|আনুষ্ঠানিক|একাডেমিক|শুদ্ধ|চলিত)[^।\n]{0,40}(বাংলা|ভাষা|রীতি|রূপ)[^।\n]{0,30}(লিখুন|লেখো|লিখে দিন|লিখে দাও|রূপান্তর|অনুবাদ|পুনর্লিখন|প্রকাশ)"
    r"|বাংলায়\s*(অনুবাদ|রূপান্তর|লিখুন)|পুনর্লিখন|অনুবাদ করুন|নতুন করে লিখুন|শুদ্ধ করুন|আনুষ্ঠানিক ভাষায় প্রকাশ|রূপান্তর করুন"
    r"|\b(translate|rewrite)\b[^.\n]{0,40}\bbangla\b", re.I)
IMPERATIVE_END = re.compile(r"(রাখুন|করুন|লিখুন|দিন|বজায় রাখুন|ব্যবহার করুন)[।.!]?$")
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
BN_WORD = re.compile(r"[\u0980-\u09FF]+")
SENT_SPLIT = re.compile(r"(?<=[।?!.])\s+|\n+")
DEFAULT_INSTRUCTION = {
    "translate": "প্রদত্ত ইংরেজি অনুচ্ছেদটি প্রমিত একাডেমিক বাংলায় অনুবাদ ও রূপান্তর করুন। কোনো ইংরেজি শব্দ রাখবেন না এবং মূল অর্থ অক্ষুণ্ণ রাখুন।",
    "rewrite": "প্রদত্ত অনুচ্ছেদটি সম্পূর্ণ প্রমিত একাডেমিক বাংলায় রূপান্তর করুন। কোনো ইংরেজি শব্দ বা কথ্য ভঙ্গি রাখবেন না এবং মূল অর্থ অপরিবর্তিত রাখুন।",
}


def _mode(text: str) -> str:
    """translate when the text is mostly English, rewrite when it is Bangla (possibly with English words mixed in)."""
    return "translate" if len(LATIN_WORD.findall(text)) > 1.5 * max(1, len(BN_WORD.findall(text))) else "rewrite"


def _document(q: str):
    """Return (instruction, text) when `q` hands over a document to render in formal Bangla, else None. Four layouts:
    1 'label: text' after an instruction | 2 instruction first sentence/line, text after | 3 text first, instruction last | 4 bare English document."""
    m = DOC_LABEL.search(q)
    if m and q[m.end():].strip() and (DOC_CUE.search(q[:m.start()]) or m.start() == 0 or q[:m.start()].strip()):
        before, text = q[:m.start()].strip(), q[m.end():].strip()
        if DOC_CUE.search(before) or not before:                     # a bare label with no instruction is a document too
            return (before or DEFAULT_INSTRUCTION[_mode(text)]), text
    if ":" in q or "：" in q:                                                  # "instruction: text" on one line
        before, after = re.split(r"[:：]", q, maxsplit=1)
        if DOC_CUE.search(before) and len(before) < 160 and len(after.split()) >= 4 and not DOC_CUE.search(after):
            return before.strip(), after.strip()
    blank = re.split(r"\n\s*\n", q, maxsplit=1)                                        # the instruction (one or more sentences) ends at the first blank line
    if len(blank) == 2 and DOC_CUE.search(blank[0]) and len(blank[0]) < 300 and len(BN_WORD.findall(blank[0])) > len(LATIN_WORD.findall(blank[0])) and len(blank[1].split()) >= 4:
        return blank[0].strip(), blank[1].strip()
    parts = [p for p in SENT_SPLIT.split(q) if p.strip()]
    if len(parts) >= 2:
        first, last = parts[0], parts[-1]
        if DOC_CUE.search(first) and not DOC_CUE.search(" ".join(parts[1:])):
            i = 1                                                                      # further instruction sentences in Bangla ("মূল অর্থ অক্ষুণ্ণ রাখুন।") belong to the instruction, not to the text
            while i < len(parts) - 1 and not LATIN_WORD.search(parts[i]) and len(parts[i]) < 120 and IMPERATIVE_END.search(parts[i].strip()):
                i += 1
            instr = " ".join(parts[:i])
            return instr.strip(), q[q.find(parts[i - 1]) + len(parts[i - 1]):].strip(" \n:：")
        if DOC_CUE.search(last) and len(last) < 160 and not DOC_CUE.search(" ".join(parts[:-1])):
            return last.strip(), q[: q.rfind(last)].strip()
    if DOC_CUE.search(q) is None and not CODE_WORDS.search(q) and "?" not in q and "।" not in q[:0]:
        words = LATIN_WORD.findall(q)
        if len(words) >= 12 and len(parts) >= 1 and len(words) > 3 * len(BN_WORD.findall(q)):
            return DEFAULT_INSTRUCTION["translate"], q
    return None


FOLLOW_CUE = re.compile(r"(সংক্ষেপে|সংক্ষিপ্ত|ছোট করে|সহজ করে|সরল করে|আরও সহজ|আরো সহজ|আরও বিস্তারিত|আরো বিস্তারিত|বিস্তারিত করে|আবার লিখুন|আরেকবার|"
                        r"(এক|দুই|তিন|চার|পাঁচ)\s*বাক্যে|পয়েন্ট আকারে|তালিকা করে|উপরের|আগের|এই লেখা|এটি আবার|এটা আবার)")
FOLLOW_FILLER = {"লিখুন", "বলুন", "করুন", "দিন", "আবার", "আরও", "আরো", "এটি", "এটা", "এই", "লেখা", "লেখাটি", "উত্তর", "উত্তরটি", "পুনরায়", "একটু", "খুব", "বাক্যে", "অনুচ্ছেদে"}


def _followup(q: str) -> bool:
    """A short request that refers to the previous answer ("সংক্ষেপে দুই বাক্যে লিখুন।"), not a new topic."""
    from .normalize import content_terms, words
    if not FOLLOW_CUE.search(q) or len(words(q)) > 14:
        return False
    rest = [t for t in content_terms(FOLLOW_CUE.sub(" ", q), drop_question_words=True) if t not in FOLLOW_FILLER]
    return len(rest) <= 1


def route(query: str, has_history: bool = False) -> Dict[str, str]:
    q = query.strip()
    if GREETING.match(q):
        return dict(kind="chat", instruction=q, input="")
    if has_history and _followup(q):
        return dict(kind="followup", instruction=q, input="")
    doc = _document(q)
    if doc:
        return dict(kind="document", instruction=doc[0], input=doc[1], mode=_mode(doc[1]))
    for w in TRANSFORM_WORDS:
        if w in q:
            # the instruction is the first sentence that holds the trigger word; the rest is the user's own text
            parts = re.split(r"(?<=[।?!:])\s*", q, maxsplit=1)
            if w in parts[0] and len(parts) > 1 and parts[1].strip():
                return dict(kind="transform", instruction=parts[0].strip(), input=parts[1].strip())
    if WRITE_VERB.search(q):
        from .orchestrator import parse_long_request          # a long text about a topic: written section by section from sources
        lg = parse_long_request(q)
        if lg:
            return dict(kind="long", instruction=q, input="", topic=lg[0], words=lg[1])
    if any(w in q for w in WRITE_WORDS) and WRITE_VERB.search(q):
        return dict(kind="write", instruction=q, input="")
    if CODE_WORDS.search(q) or EN_START.match(q):
        return dict(kind="general", instruction=q, input="")
    if any(w in q for w in OUT_OF_SCOPE_WORDS):
        return dict(kind="out_of_scope", instruction=q, input="")
    return dict(kind="qa", instruction=q, input="", default=True)         # no rule matched: the planner (crag/planner.py) may look at it

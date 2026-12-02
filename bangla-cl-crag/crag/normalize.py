"""Text helpers shared by every module: Unicode clean-up, digits, sentence split, chunking, light stemming, numbers."""
from __future__ import annotations

import re
import unicodedata
from typing import List, Set

_BN, _EN = "০১২৩৪৫৬৭৮৯", "0123456789"
_TO_EN, _TO_BN = str.maketrans(_BN, _EN), str.maketrans(_EN, _BN)
_WS = re.compile(r"[ \t\r\f\v]+")
_SENT = re.compile(r"(?<=[।?!])\s+|\n+")
WORD = re.compile(r"[ঀ-৿A-Za-z0-9\u200c\u200d]+")        # the invisible joiners belong to the word ("র‍্যাম" must not be cut in two)
_NUMBER = re.compile(r"[0-9০-৯]+(?:[.,][0-9০-৯]+)*")
_LATIN = re.compile(r"[A-Za-z][A-Za-z\-]*")

STOPWORDS = set("""এবং ও বা এই এটি ওই সেই যে যা যার যেখানে করে করা হয় হয়ে হলো হল হচ্ছে থেকে জন্য সঙ্গে সাথে মধ্যে একটি এক না আর
তবে কিন্তু যেমন তার তাদের এর তা কোনো কোন অথবা ফলে তাই যখন তখন বলে হিসেবে দ্বারা ওপর উপর নিয়ে পর আছে থাকে থাকা হবে হতে""".split())
QUESTION_WORDS = set("""কবে হয় হয়েছিল হয়েছে ঘটেছিল সালে কয়টি কয়টা কতটি কতটা কখন কার কাদের কোনটি কী কি কাকে বলে বলতে বোঝায় কেন কীভাবে কোন কত কে কোথায় ব্যাখ্যা করুন লিখুন বলুন উল্লেখ সংক্ষেপে বিস্তারিত পার্থক্য
কাজ""".split())

_SUFFIXES = sorted(["টিতে", "টিকে", "টির", "টাকে", "টার", "গুলোকে", "গুলোর", "গুলো", "গুলি", "দের", "েরা", "ের", "কে", "রা", "টি", "টা", "তে", "য়ে", "ে", "র"], key=len, reverse=True)


def clean(text: str) -> str:
    """NFC, remove zero-width space / BOM (keeps ZWNJ, which matters in Bangla), collapse blanks."""
    t = unicodedata.normalize("NFC", text or "").replace("​", "").replace("﻿", "")
    t = t.replace("\u09f7", "।").replace("\u0965", "।")        # OCR writes the sentence end as U+09F7 (a currency sign) or the double danda: sentences must split on them
    return re.sub(r"\s+।", "।", _WS.sub(" ", t).strip())          # OCR leaves a space before the full stop


def to_bn_digits(text: str) -> str:
    return text.translate(_TO_BN)


def to_en_digits(text: str) -> str:
    return text.translate(_TO_EN)


_LEADING_CITE = re.compile(r"^((?:\[[০-৯0-9]+\]\s*)+)(.*)$", re.S)


def split_sentences(text: str) -> List[str]:
    """Split on । ? ! and line breaks. A citation written AFTER the full stop ('... সমষ্টি। [১]  পরের বাক্য।') stays with the sentence it follows:
    the model was trained to write it that way, and the rubric allows it before or after the stop."""
    out: List[str] = []
    for s in (x.strip() for x in _SENT.split(clean(text))):
        m = _LEADING_CITE.match(s)
        if m and out:                                   # the marker belongs to the previous sentence
            out[-1] = out[-1] + " " + m.group(1).strip()
            s = m.group(2).strip()
        if s:
            out.append(s)
    merged: List[str] = []
    carry = ""
    for s in out:                                       # "১। text": the marker belongs to the line it numbers, it is not a sentence of its own
        if re.fullmatch(r"[০-৯0-9]+\s*[।.)]", s):
            carry = s + " "
            continue
        merged.append(carry + s)
        carry = ""
    return merged


def words(text: str) -> List[str]:
    return WORD.findall(text)


def word_count(text: str) -> int:
    return len(words(text))


_JOINERS = dict.fromkeys(map(ord, "\u200c\u200d"))
_VOWELS = str.maketrans("ীূঈঊ", "িুইউ")          # long and short vowel signs are spelled both ways (ঊনসত্তর / উনসত্তর): matched as one
# Bangla spellings of Latin abbreviations -> the Latin form (lower case), so "পিএইচ" meets "pH" and "র‍্যাম" meets "RAM"
ALIASES = {"পিএইচ": "ph", "ডিএনএ": "dna", "আরএনএ": "rna", "র্যাম": "ram", "সিপিইউ": "cpu", "জিপিইউ": "gpu", "এসকিউএল": "sql", "ইউআরএল": "url", "আইপি": "ip",
           "এইচটিএমএল": "html", "এইচটিটিপি": "http", "ডিএনএস": "dns", "ইউএসবি": "usb", "এসএসডি": "ssd", "এআই": "ai", "আইওটি": "iot", "ওএস": "os"}


def match_form(word: str) -> str:
    """The form used for matching: no joiners, long vowel signs as short ones, lower case."""
    return word.lower().translate(_JOINERS).translate(_VOWELS)


def stem(word: str) -> str:
    w = match_form(word)
    for s in _SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 2:
            return ALIASES.get(w[: -len(s)], w[: -len(s)])
    return ALIASES.get(w, w)


def content_terms(text: str, drop_question_words: bool = False) -> List[str]:
    out = []
    for w in words(clean(text)):
        if w in STOPWORDS or (drop_question_words and w in QUESTION_WORDS) or w.isdigit() or len(w) < 2:
            continue
        if all(c in _BN + _EN for c in w):
            continue
        out.append(stem(w))
    return out


def numbers_in(text: str) -> Set[str]:
    """Numbers as ASCII digit strings: '১২৩' and '123' are the same number; thousands commas are removed."""
    return {to_en_digits(n).replace(",", "") for n in _NUMBER.findall(text)}


_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALE = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}


def number_words_in(text: str) -> Set[str]:
    """The numbers that English number words stand for, as ASCII digit strings: "twenty" -> 20, "one million" -> 1000000, "two hundred and five" -> 205, "two" -> 2.
    A translation may write such a number as digits; this tells the number check that those digits are not new."""
    out: Set[str] = set()
    total = cur = 0
    seen = False

    def flush():
        nonlocal total, cur, seen
        if seen:
            out.add(str(total + cur))
        total = cur = 0
        seen = False
    for tok in re.findall(r"[A-Za-z]+|[^A-Za-z]+", text.lower()):
        w = tok.strip()
        if w in _UNITS or w in _TENS:
            cur += _UNITS.get(w, _TENS.get(w, 0)); seen = True
        elif w in _SCALE:
            if w == "hundred":
                cur = (cur or 1) * 100
            else:
                total += (cur or 1) * _SCALE[w]; cur = 0
            seen = True
        elif w in ("and", "-", "") and seen:
            continue                                          # "two hundred and five", "twenty-one"
        elif re.fullmatch(r"[ -]+", tok) and seen:
            continue
        else:
            flush()
    flush()
    return out


_FORMULA = re.compile(r"[=×÷+−^√]|(?<![A-Za-z])[A-Za-z](?![A-Za-z])")


def formula_tokens(text: str) -> Set[str]:
    """Operators and single-letter variables of a formula ('=', '×', 'm', 'v'). Words alone cannot tell that 'ভরবেগ = m × v' is not in a source."""
    return set(_FORMULA.findall(text))


def latin_tokens(text: str) -> List[str]:
    return [t for t in _LATIN.findall(text) if len(t) >= 3]


def chunk(text: str, min_sentences: int = 2, max_sentences: int = 4, max_words: int = 120) -> List[str]:
    """Greedy chunks of 2 to 4 sentences (at most about max_words); a short last chunk is merged into the previous one."""
    sents = split_sentences(text)
    chunks, cur, n = [], [], 0
    for s in sents:
        w = word_count(s)
        if cur and (len(cur) >= max_sentences or n + w > max_words):
            chunks.append(cur); cur, n = [], 0
        cur.append(s); n += w
    if cur:
        if len(cur) < min_sentences and chunks:
            chunks[-1].extend(cur)
        else:
            chunks.append(cur)
    return [" ".join(c) for c in chunks]


def signature(text: str, n: int = 3, limit: int = 120) -> Set[tuple]:
    """Word n-gram set used to spot near-duplicate passages."""
    w = [x.lower() for x in words(text)][:limit]
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def overlap(a: Set[tuple], b: Set[tuple]) -> float:
    return len(a & b) / max(1, min(len(a), len(b)))


def mostly_latin(text: str) -> bool:
    """True when the letters of `text` are mainly Latin (an English answer), so it cannot be shown as a Bangla answer. Empty text is False."""
    bn = len(re.findall(r"[\u0980-\u09FF]", text))
    la = len(re.findall(r"[A-Za-z]", text))
    return la > 20 and la > 2 * bn

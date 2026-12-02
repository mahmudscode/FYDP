"""Technical or everyday? (long writing, crag/orchestrator.py)

A technical topic (cs, physics, chemistry, math, history, research methods) must be written from sources, and refused when there are none. An everyday topic
(বর্ষাকাল, সততা, গরু) is written from general knowledge, as the v6 training pairs teach, with no numbers and no claim of verification.
Decision: a topic is technical if it holds a topic name or alias from kb/topics.tsv, a domain stem below (at the start of a word), or Latin letters (TCP, RAM).
A topic that is neither is tried against the sources first; only when they have nothing on it is it written as everyday text.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Tuple

TOPICS_TSV = Path(__file__).resolve().parent.parent / "kb" / "topics.tsv"

# stems, matched as substrings: they cover inflected forms (নেটওয়ার্কের, অ্যালগরিদমের) and topics that are not in topics.tsv
DOMAIN_STEMS: Tuple[str, ...] = (
    "কম্পিউটার", "নেটওয়ার্ক", "প্রোগ্রাম", "অ্যালগরিদম", "ডেটা", "ডাটা", "তথ্যপ্রযুক্তি", "সফটওয়্যার", "হার্ডওয়্যার", "ইন্টারনেট", "ডিজিটাল", "সাইবার",
    "অপারেটিং", "ব্লকচেইন", "এনক্রিপশন", "ক্রিপ্টো", "মেশিন লার্নিং", "কৃত্রিম বুদ্ধিমত্তা", "নিউরাল", "সার্ভার", "ক্লাউড", "প্রযুক্তি", "সেমিকন্ডাক্টর", "ট্রানজিস্টর",
    "পদার্থ", "গতি", "তাপ", "তড়িৎ", "চুম্বক", "তরঙ্গ", "পরমাণু", "নিউক্লিয়", "কোয়ান্টাম", "বিকিরণ", "ত্বরণ",
    "রসায়ন", "অ্যাসিড", "ক্ষার", "ডিএনএ", "আরএনএ", "র‍্যাম", "অণু", "মৌল", "যৌগ", "বিক্রিয়া", "দ্রবণ", "জারণ", "পর্যায় সারণি", "অ্যালকোহল", "হাইড্রোকার্বন",
    "গণিত", "সমীকরণ", "ত্রিকোণমিতি", "জ্যামিতি", "ক্যালকুলাস", "অন্তরীকরণ", "যোগজীকরণ", "ম্যাট্রিক্স", "সম্ভাব্যতা", "পরিসংখ্যান", "বীজগণিত", 
    "ইতিহাস", "মুক্তিযুদ্ধ", "ভাষা আন্দোলন", "বঙ্গভঙ্গ", "পলাশী", "সিপাহি বিদ্রোহ", "মুজিবনগর", "সংবিধান", "মুঘল", "মোগল", "ব্রিটিশ", "উপনিবেশ", "সাম্রাজ্য", "ইস্ট ইন্ডিয়া", "প্রাচীন",
    "গবেষণা", "নমুনায়ন", "জরিপ", "প্রশ্নমালা", "তথ্য সংগ্রহ", "সাক্ষাৎকার", 
)


@lru_cache(maxsize=1)
def _kb_names() -> Tuple[str, ...]:
    """Topic names and aliases from kb/topics.tsv (names only, no facts); empty when the file is not there."""
    names = set()
    try:
        for line in TOPICS_TSV.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) >= 2:
                names.add(cols[1].strip())
                if len(cols) >= 3:
                    names.update(a.strip() for a in cols[2].split("|"))
    except OSError:
        pass
    return tuple(n for n in names if len(n) >= 4)        # very short names would match inside unrelated words


@lru_cache(maxsize=1)
def _stem_pattern():
    """A stem must start a word (so "গতি" matches গতিসূত্র but "অগতি" or "আলোচনা" are not caught by "আলো")."""
    return re.compile(r"(?<![\u0980-\u09FF])(?:" + "|".join(re.escape(s) for s in DOMAIN_STEMS) + ")")


def is_technical(topic: str) -> bool:
    if re.search(r"[A-Za-z]{2,}", topic):
        return True
    return bool(_stem_pattern().search(topic)) or any(re.search(r"(?<![\u0980-\u09FF])" + re.escape(n), topic) for n in _kb_names())

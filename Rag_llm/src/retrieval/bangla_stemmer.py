"""Bangla morphological suffix stripping / stemming for academic text retrieval."""

import re
from typing import List

# Common Bangla inflections, case markers, plural markers, and enclitics
# Ordered by length descending so longer compound suffixes are stripped first
BANGLA_SUFFIXES = [
    # 5+ characters
    "গুলোর", "গুলির", "গুলোতে", "গুলিতে", "গুলোকেও", "গুলিকেও",
    # 4 characters
    "গুলোর", "গুলির", "দিগকে", "দিগের",
    # 3 characters
    "গুলো", "গুলি", "দেরকে", "দেরর", "খানার", "খানির", "মানের", "গণের",
    # 2 characters
    "দের", "খানা", "খানি", "টিকে", "টির", "টাকে", "টার", "ভাবে", "কালে",
    "স্থলে", "রূপে", "সমূহ", "বর্গ", "গণ", "দ্বারা",
    # 1 character or enclitics
    "টি", "টা", "কে", "তে", "ের", "র", "য়", "ে", "ও", "ই"
]

_PUNCT_REGEX = re.compile(r"[\s,।?!;:\"'()\[\]{}–—\-\\\/]+")

def strip_bangla_suffix(word: str) -> str:
    """Strips common case markers, plurals, and enclitics from a Bangla word.
    
    Preserves words with length <= 2 to avoid destroying roots.
    """
    if len(word) <= 2:
        return word
        
    for suffix in BANGLA_SUFFIXES:
        if word.endswith(suffix):
            stem = word[:-len(suffix)]
            # Safeguard root integrity
            if len(stem) >= 2:
                return stem
    return word

def tokenize_and_stem(text: str) -> List[str]:
    """Splits text into tokens and applies suffix stripping."""
    tokens = [t for t in _PUNCT_REGEX.split(text) if t]
    stemmed = [strip_bangla_suffix(token) for token in tokens]
    return stemmed

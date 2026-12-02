"""Test doubles with the same small interfaces as the real heavy components."""
from typing import Dict, List, Sequence, Tuple, Union

from crag.generator import LLMError
from crag.types import Passage, Strip

KB1 = Passage("kb1", "স্তরায়িত নমুনায়ন হলো এমন পদ্ধতি, যেখানে জনসংখ্যাকে একাধিক স্তরে ভাগ করে প্রতিটি স্তর থেকে দৈবভাবে নমুনা নির্বাচন করা হয়। এতে প্রতিটি উপদলের প্রতিনিধিত্ব নিশ্চিত হয়।",
              "স্তরায়িত নমুনায়ন", "kb", "verified")
KB2 = Passage("kb2", "সরল দৈব নমুনায়ন হলো এমন পদ্ধতি, যেখানে জনসংখ্যার প্রতিটি এককের নির্বাচিত হওয়ার সম্ভাবনা সমান।", "সরল দৈব নমুনায়ন", "kb", "verified")
PHYS = Passage("p1", "নিউটনের গতির দ্বিতীয় সূত্র অনুযায়ী বস্তুর ত্বরণ তার ওপর প্রযুক্ত লব্ধি বলের সমানুপাতিক এবং ভরের ব্যস্তানুপাতিক। এ সূত্র থেকে F = ma পাওয়া যায়।", "নিউটনের দ্বিতীয় সূত্র", "kb", "verified")

GOOD_ANSWER = "স্তরায়িত নমুনায়ন হলো এমন পদ্ধতি, যেখানে জনসংখ্যাকে একাধিক স্তরে ভাগ করে প্রতিটি স্তর থেকে দৈবভাবে নমুনা নির্বাচন করা হয় [১]।"


class FakeReranker:
    """p for a text = the first matching rule (substring -> p), else `default`."""

    def __init__(self, rules: Sequence[Tuple[str, float]] = (), default: float = 0.1):
        self.rules, self.default = list(rules), default

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        return [next((p for sub, p in self.rules if sub in t), self.default) for t in texts]


class ScriptedLLM:
    def __init__(self, outputs: Sequence[Union[str, Exception]]):
        self.outputs, self.prompts = list(outputs), []

    def generate(self, prompt: str, temperature: float, max_tokens: int, repeat_penalty: float) -> str:
        self.prompts.append(prompt)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


class FakeNLI:
    """contradict when the hypothesis contains one of `contradict_words`, else entail."""

    def __init__(self, contradict_words: Sequence[str] = ()):
        self.words = list(contradict_words)

    def probs(self, premise: str, hypothesis: str) -> Dict[str, float]:
        if any(w in hypothesis for w in self.words):
            return dict(entail=0.05, neutral=0.05, contradict=0.9)
        return dict(entail=0.95, neutral=0.04, contradict=0.01)


class FakeTranslator:
    def __init__(self, topic_en: List[str], bn_text: str, back: str):
        self.topic_en, self.bn_text, self.back = topic_en, bn_text, back

    def en_to_bn(self, text: str) -> str:
        return self.bn_text

    def bn_to_en(self, words: str, n_best: int = 1) -> List[str]:
        return list(self.topic_en) if words != self.bn_text else [self.back]


def make_http(bn_pages: Dict[str, str] = None, en_pages: Dict[str, str] = None):
    """A fake MediaWiki: {title: intro text} per language; the search returns every title."""
    pages = {"bn": bn_pages or {}, "en": en_pages or {}}
    calls: List[Tuple[str, Dict[str, str]]] = []

    def http_get(host: str, params: Dict[str, str]):
        calls.append((host, params))
        lang = host.split(".")[0]
        if params.get("list") == "search":
            return {"query": {"search": [{"title": t} for t in pages[lang]]}}
        return {"query": {"pages": {"1": {"extract": pages[lang].get(params.get("titles"), "")}}}}

    http_get.calls = calls
    return http_get

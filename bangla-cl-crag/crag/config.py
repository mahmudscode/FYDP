"""One place for every threshold, weight, prompt text and flag.

All numbers are STARTING VALUES from the earlier prototype (docs/PIPELINE.md). They are calibrated on the dev set in
Phase 3 / 6 of the roadmap and then frozen here. Never tune them on the final question set.
Secrets (API keys) are never stored here: they are read from environment variables only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


def load_api_keys(path: Path = Path(__file__).resolve().parent.parent / ".env") -> List[str]:
    """Read ONLY the lines named `*_API_KEY` from the git-ignored `.env` next to app.py into the process environment (a variable that is already set wins).
    Other lines in `.env` are ignored on purpose: they would silently change how the app runs. Returns the names loaded; values are never printed or stored."""
    loaded: List[str] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().partition("=")
            name, value = name.strip(), value.strip().strip('"').strip("'")
            if sep and name.endswith("_API_KEY") and value and name not in os.environ:
                os.environ[name] = value
                loaded.append(name)
    except OSError:
        pass
    return loaded


load_api_keys()


GUARDS = ("dangling", "glitch", "techwrite", "yearcheck", "premise", "cites", "correction", "writer_refused", "paragraph", "searchhelp", "outline", "review", "glossary", "chunk", "termfix", "transcheck", "termsuggest")


def guard_off(name: str) -> bool:
    """True when the guard or step `name` is switched off for an ablation run: CRAG_DISABLE=dangling,glitch (or `all`). Read at call time, so a test harness can change it between runs.
    Everything is on by default. The backend model itself is switched off per request (crag.evidence.BACKEND = "off"), not here."""
    d = os.environ.get("CRAG_DISABLE", "")
    return bool(d) and (d.strip() == "all" or name in {x.strip() for x in d.split(",")})

# Fixed replies for greetings and thanks: a language model answers these in slang or invents things, so no model is called.
# (The wording is the reviewed hand-written behaviour set used in Stage 2 training.) First matching pattern wins.
CANNED = [
    (r"আসসালামু আলাইকুম|সালাম", "ওয়া আলাইকুম আসসালাম। বলুন, আপনাকে কীভাবে সাহায্য করতে পারি?"),
    (r"ধন্যবাদ", "আপনাকেও ধন্যবাদ। আর কোনো বিষয়ে সাহায্য প্রয়োজন হলে জানাতে পারেন।"),
    (r"কেমন আছেন", "আমি একটি ভাষা সহায়ক, তবে আপনার কাজে সাহায্য করতে প্রস্তুত আছি। কোন বিষয়ে প্রশ্ন বা লেখার কাজ আছে?"),
    (r"শুভ সকাল", "শুভ সকাল। আপনার প্রশ্ন বা লেখার কাজটি জানান, আমি সাহায্য করার চেষ্টা করব।"),
    (r".*", "হ্যালো। আপনার প্রশ্ন বা লেখার কাজটি জানান, আমি সাহায্য করার চেষ্টা করব।"),
]

# ---- ChatML behaviour (Stage 2 v5): one fixed system message, sources and question in the user turn ---------------------------------------------
SYSTEM_PROMPT = ("আপনি বাংলা একাডেমিক ও কারিগরি লেখার সহায়ক। উৎস দেওয়া থাকলে উৎসের তথ্য নিজের ভাষায় গুছিয়ে লিখুন, উৎসের বাইরের কোনো তথ্য যোগ করবেন না এবং প্রতিটি বাক্যের শেষে [১] এভাবে উৎস নম্বর লিখুন; "
                 "উৎসে বিষয়টি না থাকলে নির্দিষ্ট বাক্যে জানান। প্রমিত চলিত বাংলায় আনুষ্ঠানিক ভঙ্গিতে লিখুন।")
REQUEST_LABEL = "অনুরোধ:"                                      # the line before the request in a user turn that carries sources
NO_SOURCE_LABEL = "(এই উত্তর কোনো যাচাইকৃত উৎস থেকে নয়)"          # first line of an answer given from general knowledge because the user asked for it
PARTIAL_NOTE = "{part} সম্পর্কে প্রদত্ত উৎসগুলোতে তথ্য পাওয়া যায়নি।"
FREE_TRIGGERS = ("উৎস ছাড়াই", "উৎস ছাড়া", "নিজের জ্ঞান থেকে", "সাধারণ জ্ঞান থেকে")

REFUSAL = "প্রদত্ত উৎসগুলোতে এই বিষয়ে লেখার মতো তথ্য পাওয়া যায়নি।"
OUT_OF_SCOPE = "এই বিষয়টি আমার উৎসের (কম্পিউটার সায়েন্স, পদার্থবিজ্ঞান, রসায়ন, গণিত, ইতিহাস, গবেষণা পদ্ধতি) বাইরে।"

# The v6 training prompt is ChatML with SYSTEM_PROMPT and REQUEST_LABEL above (notebook 06q). Do not reword: the writer was trained on this text.
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
STOP_SEQUENCES = ["<|im_end|>", "<|im_start|>", "<|endoftext|>", "\ufffd", "\n\n\n", "\nuser\n", "\nassistant\n"]     # the last one: the 06q adapter writes a stray "\ufffd" instead of ending its turn (crag/generator.cut_junk is the safety net)

TIER_WEIGHTS: Dict[str, float] = {"user": 1.3, "verified": 1.3, "textbook": 1.2, "curated": 1.1, "journal": 1.15, "wikipedia": 1.0,
                                  "bulk": 0.95, "web_pending": 0.9, "wikisource": 0.9, "news": 0.85, "web": 0.7}

# Qualifiers allowed in a Wikipedia title "(...)" for our subjects. Others ("(চলচ্চিত্র)", "(দ্ব্যর্থতা নিরসন)", "(জৈন দর্শন)") are other senses of the word.
WIKI_QUALIFIERS = {"গণিত", "জ্যামিতি", "পদার্থবিজ্ঞান", "রসায়ন", "কম্পিউটিং", "কম্পিউটার বিজ্ঞান", "কম্পিউটার", "তথ্য কাঠামো", "প্রোগ্রামিং", "তড়িৎ", "একক",
                   "পরিসংখ্যান", "বীজগণিত", "তথ্যপ্রযুক্তি", "তথ্য প্রযুক্তি", "বীজগাণিতিক", "ডেটা কাঠামো"}

# Words that clearly belong to none of our subjects. Deliberately tiny: the grader (INCORRECT -> refuse) is the real scope check.
OUT_OF_SCOPE_WORDS: List[str] =["ক্রিকেট", "ফুটবল", "সিনেমা", "নাটকের", "রান্নার", "রাশিফল"]


def _flag(name: str, default: bool = True) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.strip() not in ("0", "false", "False", "")


@dataclass
class Config:
    # retrieval
    rrf_k: int = 60
    lexical_k: int = 50
    dense_k: int = 50
    extra_k: int = 10
    fused_k: int = 15
    dup_overlap: float = 0.8
    # grader
    p_strong: float = 0.8
    p_min: float = 0.2
    cov_min: float = 0.45
    cov_floor: float = 0.30
    verified_p: float = 0.85
    verified_cov: float = 0.6
    key_idf: float = 1.5              # a question word at least this rare in the index (or not in it at all) MUST be in the evidence
    # refiner
    max_sources: int = 3
    max_verified_sources: int = 2
    max_strips: int = 6
    # writer
    llm_url: str = field(default_factory=lambda: os.environ.get("CRAG_LLM_URL", "http://localhost:1234/v1"))
    llm_model: str = field(default_factory=lambda: os.environ.get("CRAG_LLM_MODEL", "fydp-stage2-qwen3"))
    temperature: float = field(default_factory=lambda: float(os.environ.get("CRAG_TEMPERATURE", "0.25")))      # 0 = repeatable answers (CRAG_TEMPERATURE=0)
    repeat_penalty: float = 1.12
    top_p: float = 0.9                # cut the sampling tail: the run-on junk comes from low-probability tokens
    min_p: float = 0.05
    max_tokens: int = 220
    max_answer_words: int = 90
    llm_timeout: float = 120.0
    # verifier
    min_term_support: float = 0.4          # the writer paraphrases, so a word-share test must be loose; meaning is checked by the NLI layer (docs/VERIFICATION.md)
    nli_entail: float = 0.7
    nli_contra: float = 0.3
    retry_once: bool = True
    # web corrector
    web_enabled: bool = field(default_factory=lambda: _flag("CRAG_WEB", True))
    web_english: bool = field(default_factory=lambda: _flag("CRAG_WEB_EN", True))
    web_min_interval: float = 2.0
    web_cooldown: float = 120.0
    web_user_agent: str = field(default_factory=lambda: os.environ.get("CRAG_WEB_UA", "bangla-cl-crag/0.1 (academic project)"))
    web_max_sentences: int = 3
    out_of_scope_refuse: bool = field(default_factory=lambda: _flag("CRAG_SCOPE_GATE", False))   # False: an off-topic request is searched on the web like any other
    planner: bool = field(default_factory=lambda: _flag("CRAG_PLANNER", False))                  # True: the writer model reads requests no rule recognised (crag/planner.py)
    web_always: bool = field(default_factory=lambda: _flag("CRAG_WEB_ALWAYS", False))             # True: search the web even when the local evidence is good, to grow the store
    web_title_extra: int = 2          # extra words a page title may have beyond the asked words (the KB builder uses 0: exact title)
    back_translation_min_overlap: float = 0.5
    # translator
    nllb_model: str = field(default_factory=lambda: os.environ.get("CRAG_NLLB_MODEL", "facebook/nllb-200-1.3B"))
    nllb_dtype: str = field(default_factory=lambda: os.environ.get("CRAG_NLLB_DTYPE", "bf16"))
    nllb_idle_seconds: int = 300
    # optional paid search (off unless the key is in the environment; never stored in files)
    tavily_key: str = field(default_factory=lambda: os.environ.get("CRAG_TAVILY_KEY", ""))


CFG = Config()

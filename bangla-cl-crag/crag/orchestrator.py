"""Long writing, section by section (e.g. "ব্লকচেইন সম্পর্কে ৪০০ শব্দের প্রবন্ধ লিখুন").

The 8B writer cannot hold 400 grounded words in one pass (it drifts and loops), so the request is split into sections. Each section is an
ordinary question about one aspect of the topic and goes through the whole CRAG pipeline (retrieve, grade, web, refine, write, verify),
so every section is grounded and checked on its own. A section the evidence cannot support is left out, never invented. The sections are
joined, citations are renumbered to ONE source list, repeated sentences are dropped, and the total is cut to the requested length.
Plain Python on purpose: the loop is small and the pipeline is already tested with fakes.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

from .config import CFG, REFUSAL
from .normalize import clean, content_terms, numbers_in, split_sentences, to_bn_digits, to_en_digits, word_count
from .topics import is_technical

MIN_WORDS, MAX_WORDS = 80, 1200             # 80+ word essays/articles go section by section; shorter requests stay one paragraph
WORDS_PER_SECTION = 90                      # what the writer does reliably in one pass

# (heading, question template). The first is always the definition: if the evidence cannot even define the topic, the whole request is refused.
ASPECTS: List[Tuple[str, str]] = [
    ("সংজ্ঞা", "{t} কী?"),
    ("কার্যপদ্ধতি", "{t} কীভাবে কাজ করে?"),
    ("প্রকারভেদ", "{t}-এর প্রকারভেদ কী কী?"),
    ("ব্যবহার", "{t} কোথায় ব্যবহৃত হয়?"),
    ("সুবিধা", "{t}-এর সুবিধা কী কী?"),
    ("সীমাবদ্ধতা", "{t}-এর সীমাবদ্ধতা কী?"),
]

_COUNT = re.compile(r"([০-৯0-9]+)\s*(?:টি\s*)?শব্দ(?:ের|ে|সীমার)?")
_WORD_NUM = {"এক": 1, "দুই": 2, "তিন": 3, "চার": 4, "পাঁচ": 5, "ছয়": 6, "সাত": 7, "আট": 8, "নয়": 9}
_WORD_COUNT = re.compile(r"(এক|দুই|তিন|চার|পাঁচ|ছয়|সাত|আট|নয়)\s*(?:শ|শো|শত)\s*(?:টি\s*)?শব্দ(?:ের|ে)?")
_EN_COUNT = re.compile(r"\b(\d+)[\s-]*words?\b", re.I)
_NOISE = re.compile(r"(একটি|একটা|কিছু|আমাকে|প্রায়|চাই|দরকার|প্রবন্ধ|রচনা|নিবন্ধ|অনুচ্ছেদ|লেখা|বিবরণ|সম্পর্কে|বিষয়ে|নিয়ে|ওপর|উপর|লিখে\s*দিন|লিখে\s*দাও|লিখুন|লেখো|লিখো|দিন|দাও|করুন|বর্ণনা)")
_CITE = re.compile(r"\[([০-৯]+)\]")
_NOISE2 = re.compile(r"(?<![ঀ-৿])(সংক্ষিপ্ত|ছোট|বিস্তারিত|প্রমিত|একাডেমিক|আনুষ্ঠানিক|বাংলায়|ভাষায়|তা|কী|কি|অনুচ্ছেদে|প্রবন্ধে|রচনায়|নিবন্ধে)(?![ঀ-৿])")      # whole words only
TOPIC_P_MIN = 0.05                                                                 # a section whose best source scores below this against the TOPIC question is about something else
_SIM = 0.6                                                                         # word overlap above which two sentences are the same statement


def extract_word_count(query: str) -> Optional[int]:
    """Return an explicit requested word count from `query` (e.g. '১০০ শব্দের', '100 words'), or None."""
    q = query.strip()
    m = _COUNT.search(q) or _EN_COUNT.search(q)
    wm = _WORD_COUNT.search(q)
    if wm and not m:
        return _WORD_NUM[wm.group(1)] * 100
    if m:
        return int(to_en_digits(m.group(1)))
    return None


def parse_long_request(query: str) -> Optional[Tuple[str, int]]:
    """(topic, target words) when the request asks for a long text about a topic; None otherwise."""
    q = query.strip()
    m = _COUNT.search(q) or _EN_COUNT.search(q)
    wm = _WORD_COUNT.search(q)
    if wm and not m:
        m, words = wm, _WORD_NUM[wm.group(1)] * 100
    elif not m:
        return None
    else:
        words = int(to_en_digits(m.group(1)))
    if words < MIN_WORDS or words > MAX_WORDS:
        return None
    rest = (q[:m.start()] + " " + q[m.end():])
    rest = re.sub(r"\b(write|an?|essay|article|paragraph|about|on|of)\b", " ", rest, flags=re.I)
    topic = _NOISE.sub(" ", _NOISE2.sub(" ", rest))
    topic = re.sub(r"(?<![ঀ-৿])(এর|র)(?![ঀ-৿])", " ", topic)
    topic = re.sub(r"[\s।?!,:;\"'()]+", " ", topic).strip()
    return (topic, words) if topic and word_count(topic) <= 8 else None


_STYLE = re.compile(r"(?<![ঀ-৿])(প্রমিত|একাডেমিক|আনুষ্ঠানিক|বাংলায়|প্রায়|সংক্ষিপ্ত|ছোট|বিস্তারিত|একটি|একটা|অনুচ্ছেদে|অনুচ্ছেদ|প্রবন্ধ|রচনা|নিবন্ধ|লিখুন|লেখো|লিখে\s*দিন|লিখে\s*দাও|নিয়ে|সম্পর্কে|বিষয়ে|তা)(?![ঀ-৿])")      # whole words only: 'তা' is also the end of 'বুদ্ধিমত্তা'


def technical_question(query: str) -> str:
    """The question behind a short \"write a paragraph about <technical topic>\" request: the style words and any word-count phrase are removed and the topic is asked about (\"কৃত্রিম বুদ্ধিমত্তা কী, তা প্রমিত একাডেমিক বাংলায় একটি অনুচ্ছেদে লিখুন।\" -> \"কৃত্রিম বুদ্ধিমত্তা কী?\").
    The request is then answered from sources like any question; a paragraph of general knowledge is never written for a technical topic."""
    q = _WORD_COUNT.sub(" ", _EN_COUNT.sub(" ", _COUNT.sub(" ", query)))
    t = re.sub(r"\s+", " ", re.sub(r"[,।.?!:;]", " ", _STYLE.sub(" ", q))).strip()
    if not re.search(r"(কী|কি|কেন|কীভাবে|কাকে)$", t):
        t += " কী"
    return t + "?"


def plan(topic: str, words: int) -> List[Tuple[str, str]]:
    """The sections to try: enough for the length, in a fixed order; the rest of ASPECTS are spares when a section has no evidence."""
    return [(h, t.format(t=topic)) for h, t in ASPECTS]


def _renumber(text: str, local_to_global: Dict[int, int]) -> str:
    def sub(m):
        g = local_to_global.get(int(to_en_digits(m.group(1))))
        return f"[{to_bn_digits(str(g))}]" if g else ""
    return _CITE.sub(sub, text)


def _is_near_duplicate(sent: str, seen_sets: List[set], threshold: float = 0.6) -> bool:
    """True when at least `threshold` of this sentence's stemmed content words already appeared in an earlier kept sentence."""
    terms = set(content_terms(_CITE.sub("", sent)))
    if len(terms) < 3:
        return False
    return any(len(terms & prev) / len(terms) >= threshold for prev in seen_sets)


def _topic_scores(pipeline, topic: str, texts: List[str]) -> List[float]:
    """How well each passage answers \"<topic> কী?\" (the reranker probability). A section whose best source scores very low is about another subject. [1.0, ...] when no score is available."""
    try:
        import math
        rr = pipeline.c.reranker
        q = f"{topic} কী?"
        if hasattr(rr, "score_raw"):
            return [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x)))) for x in rr.score_raw(q, texts)]
        return list(rr.score(q, texts))
    except Exception:
        return [1.0] * len(texts)


def _same_statement(a: str, b: str) -> bool:
    """Two sentences that say the same thing in other words: most of the shorter one's words occur in the other."""
    wa, wb = set(clean(_CITE.sub("", a)).split()), set(clean(_CITE.sub("", b)).split())
    if not wa or not wb:
        return False
    return len(wa & wb) / min(len(wa), len(wb)) >= _SIM


def write_long(pipeline, topic: str, words: int, query: str = "") -> Dict[str, Any]:
    """Run the sections through `pipeline.answer` and assemble one result in the pipeline's result format."""
    need = max(2, min(len(ASPECTS), round(words / WORDS_PER_SECTION)))
    budget = max(60, words // need)
    sub = type(pipeline)(
        pipeline.c,
        replace(
            pipeline.cfg,
            max_answer_words=budget,
            max_tokens=max(pipeline.cfg.max_tokens, budget * 7),
            max_sources=max(pipeline.cfg.max_sources, 6),
            max_strips=max(pipeline.cfg.max_strips, 14),
            max_verified_sources=max(pipeline.cfg.max_verified_sources, 4),
            fused_k=max(pipeline.cfg.fused_k, 25),
        ),
    )
    sub.docs_only = getattr(pipeline, "docs_only", False)
    sub._long_section = True
    if getattr(pipeline.c, "search_help", None) is not None:                     # one search-help call per section made a long essay very slow; the sections use the plain search
        sub.c = replace(pipeline.c, search_help=None)

    planned = plan(topic, words)
    outline = getattr(pipeline.c, "outline", None)
    outline_flag = []
    from .evidence import current_backend
    from .config import guard_off
    if words >= 150 and outline is not None and not getattr(pipeline, "docs_only", False) and not guard_off("outline") and current_backend() != "off":          # skip outline for short (<150 word) essays to save a backend round-trip
        seed = list(pipeline.c.retriever.retrieve(f"{topic} কী?")[:10])
        seen_seed = {p.id for p in seed}
        for p in pipeline.c.retriever.retrieve(f"{topic} ইতিহাস প্রকারভেদ ব্যবহার")[:6]:
            if p.id not in seen_seed:
                seen_seed.add(p.id); seed.append(p)
        if len(seed) < 6 and pipeline.cfg.web_enabled and pipeline.c.web is not None:
            try:
                wres = pipeline.c.web.lookup(f"{topic} কী?")
                if wres.status == "found" and wres.passage is not None and wres.passage.id not in seen_seed:
                    seed.append(wres.passage)
            except Exception:
                pass
        try:
            got = outline.plan(topic, words, seed[:14])
        except Exception:
            got = None
        if got is None and len(seed) > 6:
            try:
                got = outline.plan(topic, words, seed[:6])
            except Exception:
                got = None
        if got:
            names = [h for h, _ in got]
            planned = list(got)                    # the sections the sources support. The fixed aspects (কার্যপদ্ধতি, সুবিধা ...) are NOT added as spares any more: they fit some topics and are nonsense for others (the advantages of a war)
            outline_flag = ["outline_planned"]
        else:
            outline_flag = ["outline_failed"]
    sections: List[Dict[str, Any]] = []
    sources: List[Dict[str, Any]] = []
    gid: Dict[str, int] = {}                       # passage id -> global source number
    seen_sentences, seen_term_sets, flags, skipped = set(), [], [], []
    for i, (heading, question) in enumerate(planned):
        if sum(word_count(x["text"]) for x in sections) >= words * 0.9:      # the target is reached: stop. (It used to stop after `need` sections, however short they were)
            break
        r = sub._answer(question, web=None)
        refused = r["route"] in ("refused", "error") or r["answer"] == REFUSAL or r["kind"] != "qa" or not r["sources"]
        if refused:
            if i == 0:                             # no definition of the topic: nothing trustworthy to build the text on
                if getattr(pipeline, "docs_only", False) or is_technical(topic):   # documents-only mode and technical topics are never written from memory
                    return pipeline._result(query or topic, "refused", REFUSAL, flags=["long", "no_evidence"], kind="long")
                return write_everyday(pipeline, topic, words, query)
            skipped.append(heading); continue
        local: Dict[int, int] = {}
        for n, s in enumerate(r["sources"], 1):
            pid = s["passage_id"]
            if pid not in gid:
                gid[pid] = len(sources) + 1
                sources.append(s)
            local[n] = gid[pid]
        kept = []
        for sent in split_sentences(_renumber(r["answer"], local)):
            key = clean(_CITE.sub("", sent))
            if key and key not in seen_sentences and not _is_near_duplicate(sent, seen_term_sets):
                seen_sentences.add(key)
                terms = set(content_terms(_CITE.sub("", sent)))
                if len(terms) >= 3:
                    seen_term_sets.append(terms)
                kept.append(sent)
        if not kept:
            skipped.append(heading); continue
        sections.append(dict(heading=heading, text=" ".join(kept), route=r["route"], flags=r["flags"], verifier=r.get("verifier")))
        flags += [f"{heading}:{f}" for f in r["flags"] if f in ("extractive", "partial", "web_unreviewed", "retried")]

    used = {int(to_en_digits(c)) for sec in sections for c in _CITE.findall(sec["text"])}
    if sum(word_count(x["text"]) for x in sections) < words * 0.8:
        flags.append("long_short")                 # every aspect was tried and the text is still shorter than asked: the evidence ran out
    flags += outline_flag + [f"section_skipped:{h}" for h in skipped]
    body = "\n\n".join(f"{s['heading']}\n{s['text']}" for s in sections)
    total = sum(word_count(s["text"]) for s in sections)
    res = pipeline._result(query or topic, "local", body, flags=["long"] + flags, verifier=dict(outcome="sections", sections=len(sections), planned=need),
                           kind="long")
    res.update(sections=sections, words=total, target_words=words, sources=sources,
               unreviewed=any(s.get("tier") == "web_pending" for s in sources), grade=None)
    res["unused_sources"] = sorted(set(range(1, len(sources) + 1)) - used)
    res["turn"] = dict(user=query or topic, assistant=body[:2500])
    return res


# angles for an everyday topic: they only name a viewpoint, they bring no facts
EVERYDAY_ANGLES: List[str] = [
    "{t} সম্পর্কে একটি পরিচিতিমূলক অনুচ্ছেদ লিখুন।",
    "{t}-এর গুরুত্ব ও উপকারিতা সম্পর্কে একটি অনুচ্ছেদ লিখুন।",
    "{t} মানুষের জীবনে কীভাবে প্রভাব ফেলে, তা নিয়ে একটি অনুচ্ছেদ লিখুন।",
    "{t} সম্পর্কে একটি উপসংহারমূলক অনুচ্ছেদ লিখুন।",
]


def write_everyday(pipeline, topic: str, words: int, query: str = "") -> Dict[str, Any]:
    """An everyday topic with no sources: paragraph by paragraph from general knowledge, as the writer was trained to do (v6 everyday pairs).
    Nothing here is verified, so the result is flagged and a sentence with a number is dropped (the writer may not invent figures)."""
    need = max(2, min(len(EVERYDAY_ANGLES), round(words / WORDS_PER_SECTION)))
    paragraphs, seen = [], set()
    for angle in EVERYDAY_ANGLES[:need]:
        r = pipeline._direct(angle.format(t=topic), dict(kind="write", instruction=angle.format(t=topic), input=""))
        if r["route"] == "error":
            return pipeline._result(query or topic, "error", r["answer"], flags=["long", "writer_down"], kind="long")
        kept = []
        for sent in split_sentences(r["answer"]):
            key = clean(sent)
            if key and key not in seen and not numbers_in(sent):
                seen.add(key); kept.append(sent)
        if kept:
            paragraphs.append(" ".join(kept))
    if not paragraphs:
        return pipeline._result(query or topic, "refused", REFUSAL, flags=["long", "no_evidence"], kind="long")
    res = pipeline._result(query or topic, "direct", "\n\n".join(paragraphs), flags=["long", "everyday_no_sources", "unchecked"], kind="long")
    res.update(sections=[dict(heading="", text=p, route="direct", flags=[], verifier=None) for p in paragraphs],
               words=sum(word_count(p) for p in paragraphs), target_words=words)
    return res

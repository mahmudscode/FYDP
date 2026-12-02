import json

from crag.config import Config, REFUSAL
from crag.evidence import EvidenceAgent, Provider
from crag.orchestrator import write_long
from crag.outline import OutlineAgent, parse_outline
from crag.pipeline import Components, CRAGPipeline
from crag.retriever import HybridRetriever, InMemoryBM25
from crag.search_help import SearchHelper, clean_terms
from crag.types import Passage, Strip

from fakes import FakeReranker, ScriptedLLM

FAST = Config(web_enabled=False)


def chain(*replies):
    """A provider chain whose single provider returns the replies in turn (the last one repeats); an Exception is raised instead."""
    seq, calls = list(replies), []

    def transport(url, headers, body):
        calls.append(url)
        r = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(r, Exception):
            raise r
        return {"choices": [{"message": {"content": r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)}}]}
    a = EvidenceAgent([Provider("a", "u1", "K", "m1")], transport=transport)
    a.calls = calls
    return a


# ---- rate limits ------------------------------------------------------------------------------------------------------
def test_a_rate_limited_model_is_skipped_for_a_while_instead_of_asked_again():
    a = chain(RuntimeError("HTTP 429 Please retry in 30s"))
    for _ in range(2):
        try:
            a.ask_json("s", "u")
        except RuntimeError as e:
            last = str(e)
    assert len(a.calls) == 1 and "rate-limited" in last          # the second request never left the machine


# ---- search help ------------------------------------------------------------------------------------------------------
def test_search_terms_are_names_not_sentences_or_numbers():
    q = "ডিএনএ-র পূর্ণরূপ কী?"
    assert clean_terms(dict(terms=["ডিঅক্সিরাইবোনিউক্লিক অ্যাসিড", "Deoxyribonucleic acid", "ডিঅক্সিরাইবোনিউক্লিক অ্যাসিড", "১৯৫৩", "এটি একটি অণু যা জিনের তথ্য বহন করে এবং আরও অনেক কিছু করে", q]), q) == ["ডিঅক্সিরাইবোনিউক্লিক অ্যাসিড", "Deoxyribonucleic acid"]
    assert clean_terms("not a dict", q) == [] and clean_terms(dict(terms="x"), q) == []


NASA = Passage("n", "নাসা হলো যুক্তরাষ্ট্রের মহাকাশ গবেষণা সংস্থা। এর পুরো নাম ন্যাশনাল অ্যারোনটিকস অ্যান্ড স্পেস অ্যাডমিনিস্ট্রেশন।", "নাসা", "kb", "verified")


def test_search_help_finds_the_passage_that_the_questions_own_words_missed():
    q = "মার্কিন ওই প্রতিষ্ঠানটির পূর্ণরূপ কী?"
    retriever = HybridRetriever(extras=[InMemoryBM25([NASA])], cfg=FAST)
    assert not retriever.retrieve(q)                                                       # the question's own words find nothing
    helper = SearchHelper(chain(dict(terms=["নাসা"])))
    quote = "এর পুরো নাম ন্যাশনাল অ্যারোনটিকস অ্যান্ড স্পেস অ্যাডমিনিস্ট্রেশন"
    ev = chain(dict(verdict="answerable", facts=[dict(source=1, quote=quote)]))
    llm = ScriptedLLM(["এর পুরো নাম ন্যাশনাল অ্যারোনটিকস অ্যান্ড স্পেস অ্যাডমিনিস্ট্রেশন [১]।"] * 2)
    r = CRAGPipeline(Components(retriever, FakeReranker([("নাসা", 0.95)]), llm, evidence=ev, search_help=helper), FAST).answer(q)
    assert "search_help" in r["flags"] and r["route"] != "refused" and "ন্যাশনাল" in r["answer"]


def test_search_help_that_finds_nothing_changes_nothing():
    retriever = HybridRetriever(extras=[InMemoryBM25([NASA])], cfg=FAST)
    r = CRAGPipeline(Components(retriever, FakeReranker(), ScriptedLLM([]), search_help=SearchHelper(chain(RuntimeError("HTTP 503")))), FAST).answer("মার্কিন ওই প্রতিষ্ঠানটির পূর্ণরূপ কী?")
    assert r["answer"] == REFUSAL and "search_help_none" in r["flags"]


# ---- soft "insufficient" ---------------------------------------------------------------------------------------------
D = Passage("d", "ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয় এবং ব্লকগুলো শৃঙ্খলে যুক্ত থাকে।", "ব্লকচেইন", "kb", "verified")
H = Passage("h", "ব্লকচেইন কার্যপদ্ধতিতে প্রতিটি নতুন ব্লকে আগের ব্লকের হ্যাশ থাকে, ফলে তথ্য বদলালে শৃঙ্খল ভেঙে যায়।", "ব্লকচেইন কার্যপদ্ধতি", "kb", "verified")
A1 = "ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয় [১]।"


def test_insufficient_keeps_the_rule_based_sources_unless_strict(monkeypatch):
    monkeypatch.delenv("CRAG_EVIDENCE_STRICT", raising=False)
    retriever = HybridRetriever(extras=[InMemoryBM25([D])], cfg=FAST)
    pipe = lambda: CRAGPipeline(Components(retriever, FakeReranker([("ব্লকচেইন", 0.95)]), ScriptedLLM([A1] * 2), evidence=chain(dict(verdict="insufficient", facts=[]))), FAST)
    r = pipe().answer("ব্লকচেইন কী?")
    assert r["route"] == "local" and "evidence_soft" in r["flags"]
    monkeypatch.setenv("CRAG_EVIDENCE_STRICT", "1")
    r = pipe().answer("ব্লকচেইন কী?")
    assert r["answer"] == REFUSAL and "no_evidence" in r["flags"]


# ---- outline ------------------------------------------------------------------------------------------------------------
def test_outline_validation():
    ok = dict(sections=[dict(heading="সংজ্ঞা", question="ব্লকচেইন কী?", sources=[1]), dict(heading="কার্যপদ্ধতি", question="ব্লকচেইন কীভাবে কাজ করে?", sources=[2])])
    assert parse_outline(ok, "ব্লকচেইন", 2) == [("সংজ্ঞা", "ব্লকচেইন কী?"), ("কার্যপদ্ধতি", "ব্লকচেইন কীভাবে কাজ করে?")]
    bad_topic = dict(sections=[dict(heading="সংজ্ঞা", question="অন্য বিষয় কী?", sources=[1]), dict(heading="কার্যপদ্ধতি", question="অন্য বিষয় কীভাবে?", sources=[1])])
    assert parse_outline(bad_topic, "ব্লকচেইন", 2) is None                                    # the questions do not name the topic
    no_source = dict(sections=[dict(heading="সংজ্ঞা", question="ব্লকচেইন কী?", sources=[9]), dict(heading="ব্যবহার", question="ব্লকচেইন কোথায় ব্যবহৃত হয়?", sources=[])])
    assert parse_outline(no_source, "ব্লকচেইন", 2) is None                                    # no section is backed by a real source
    assert parse_outline(dict(sections=[ok["sections"][0]]), "ব্লকচেইন", 2) is None            # one section is not an outline


def test_long_essay_uses_the_planned_sections_and_falls_back_to_the_fixed_ones():
    outline = OutlineAgent(chain(dict(sections=[dict(heading="সংজ্ঞা", question="ব্লকচেইন কী?", sources=[1]), dict(heading="হ্যাশ ও শৃঙ্খল", question="ব্লকচেইনে হ্যাশ কীভাবে কাজ করে?", sources=[2])])))
    a2 = "প্রতিটি নতুন ব্লকে আগের ব্লকের হ্যাশ থাকে, ফলে তথ্য বদলালে শৃঙ্খল ভেঙে যায় [১][২]।"
    retriever = HybridRetriever(extras=[InMemoryBM25([D, H])], cfg=FAST)
    class ByRequest:                                                    # answers each section from the request line of the prompt
        def generate(self, prompt, temperature, max_tokens, repeat_penalty):
            return a2 if "হ্যাশ" in prompt.rsplit("অনুরোধ:", 1)[-1] else A1
    p = CRAGPipeline(Components(retriever, FakeReranker([("ব্লকচেইন", 0.95)]), ByRequest(), outline=outline), FAST)
    r = write_long(p, "ব্লকচেইন", 200)
    assert "outline_planned" in r["flags"] and [s["heading"] for s in r["sections"]][:2] == ["সংজ্ঞা", "হ্যাশ ও শৃঙ্খল"]
    p = CRAGPipeline(Components(retriever, FakeReranker([("ব্লকচেইন", 0.95)]), ScriptedLLM([A1] * 7), outline=OutlineAgent(chain(RuntimeError("HTTP 503")))), FAST)
    r = write_long(p, "ব্লকচেইন", 200)
    assert "outline_failed" in r["flags"] and r["sections"][0]["heading"] == "সংজ্ঞা"


def test_when_the_writer_only_refuses_but_the_agent_verified_a_quote_the_quote_is_shown():
    quote = "ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয়"
    ev = chain(dict(verdict="answerable", facts=[dict(source=1, quote=quote)]))
    retriever = HybridRetriever(extras=[InMemoryBM25([D])], cfg=FAST)
    r = CRAGPipeline(Components(retriever, FakeReranker([("ব্লকচেইন", 0.95)]), ScriptedLLM([REFUSAL] * 2), evidence=ev), FAST).answer("ব্লকচেইন কী?")
    assert "writer_refused" in r["flags"] and "extractive" in r["flags"] and "বিতরণকৃত খতিয়ান" in r["answer"] and r["route"] == "local"


def test_spare_aspects_that_a_planned_heading_already_covers_are_not_added():
    outline = OutlineAgent(chain(dict(sections=[dict(heading="ব্লকচেইনের প্রকারভেদ", question="ব্লকচেইনের প্রকারভেদ কী কী?", sources=[1]), dict(heading="ব্লকচেইন পরিচিতি", question="ব্লকচেইন কী?", sources=[1])])))
    retriever = HybridRetriever(extras=[InMemoryBM25([D, H])], cfg=FAST)
    p = CRAGPipeline(Components(retriever, FakeReranker([("ব্লকচেইন", 0.95)]), ScriptedLLM([A1] * 12), outline=outline), FAST)
    r = write_long(p, "ব্লকচেইন", 400)
    skipped = [f for f in r["flags"] if f.startswith("section_skipped:")]
    assert "section_skipped:প্রকারভেদ" not in skipped                # the spare "প্রকারভেদ" was never queued: the planned heading covers it


# ---- the backend toggle -----------------------------------------------------------------------------------------------
def test_the_backend_choice_picks_the_providers_for_one_request():
    from crag.evidence import BACKEND
    a = EvidenceAgent([Provider("gemini:m1", "u", "K", "m1"), Provider("gemini:m2", "u", "K", "m2"), Provider("groq:g1", "u", "K", "g1")], transport=lambda *x: None)
    names = lambda: [p.name for p in a._active()]
    assert names() == ["gemini:m1", "gemini:m2", "groq:g1"]                       # auto: all, in order
    for choice, want in (("gemini", ["gemini:m1", "gemini:m2"]), ("gpt-oss", ["groq:g1"])):
        tok = BACKEND.set(choice)
        try:
            assert names() == want
        finally:
            BACKEND.reset(tok)
    assert names() == ["gemini:m1", "gemini:m2", "groq:g1"]


def test_off_skips_every_background_step_and_a_choice_is_cached_separately():
    from crag.evidence import BACKEND
    ev = chain(dict(verdict="false_premise", facts=[], note="x"))
    retriever = HybridRetriever(extras=[InMemoryBM25([D])], cfg=FAST)
    pipe = lambda: CRAGPipeline(Components(retriever, FakeReranker([("ব্লকচেইন", 0.95)]), ScriptedLLM([A1] * 2), evidence=ev), FAST)
    tok = BACKEND.set("off")
    try:
        r = pipe().answer("ব্লকচেইন কী?")
    finally:
        BACKEND.reset(tok)
    assert r["backend"] == "off" and "evidence" not in r and not any(f.startswith("evidence") for f in r["flags"]) and ev.calls == []
    r = pipe().answer("ব্লকচেইন কী?")                                              # auto: the agent runs
    assert r["backend"] == "auto" and "evidence_false_premise" in r["flags"]


# ---- rejected sources ---------------------------------------------------------------------------------------------------
def test_the_agent_says_which_sources_it_rejected_and_why():
    from crag.evidence import clean_rejected
    assert clean_rejected([dict(source=2, reason="about Raman, not Tagore"), dict(source=2, reason="again"), dict(source=9, reason="no such source"), "junk"], 3) == [dict(source=2, reason="about Raman, not Tagore")]
    reply = dict(verdict="answerable", facts=[dict(source=1, quote="রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন")], rejected=[dict(source=2, reason="about another person")])
    retriever = HybridRetriever(extras=[InMemoryBM25([Passage("t", "রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন, যা তাকে আন্তর্জাতিক খ্যাতি এনে দেয়।", "রবীন্দ্রনাথ ঠাকুর", "kb", "verified"),
                                                          Passage("r", "অবশেষে তিনি ১৯৩০ সালে পদার্থবিজ্ঞানে নোবেল পুরস্কার লাভ করেন। তার আগে রবীন্দ্রনাথ ঠাকুর সাহিত্যে নোবেল পুরস্কার পেয়েছিলেন।", "রমন", "kb", "verified")])], cfg=FAST)
    llm = ScriptedLLM(["রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন [১]।"] * 2)
    r = CRAGPipeline(Components(retriever, FakeReranker([("নোবেল", 0.95)]), llm, evidence=chain(reply)), FAST).answer("রবীন্দ্রনাথ ঠাকুর কত সালে নোবেল পুরস্কার পান?")
    rej = r["evidence"]["rejected"]
    assert len(rej) == 1 and rej[0]["reason"] == "about another person" and rej[0]["title"] in ("রমন", "রবীন্দ্রনাথ ঠাকুর") and rej[0]["text"]


# ---- the correction of a false premise -----------------------------------------------------------------------------------
QUOTE = "রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন"


def test_a_correction_may_only_use_words_and_numbers_of_the_quotes_and_the_question():
    from crag.evidence import correction_ok
    q = "রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?"
    assert correction_ok("রবীন্দ্রনাথ ঠাকুর বিজ্ঞানে নোবেল পুরস্কার পাননি; তিনি ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন।", QUOTE, q)
    assert not correction_ok("রবীন্দ্রনাথ ঠাকুর বিজ্ঞানে নোবেল পুরস্কার পাননি; তিনি ১৯১৪ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন।", QUOTE, q)      # a number that is in neither
    assert not correction_ok("রবীন্দ্রনাথ ঠাকুর কবিতা লিখতেন এবং গান রচনা করতেন এবং ছবি আঁকতেন এবং নাটক লিখতেন।", QUOTE, q)                      # new facts
    assert not correction_ok("", QUOTE, q) and not correction_ok("English only.", QUOTE, q)


def test_a_false_premise_gets_the_verified_correction_with_citations_and_falls_back_when_it_does_not_check_out():
    q = "রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?"
    good = "রবীন্দ্রনাথ ঠাকুর বিজ্ঞানে নোবেল পুরস্কার পাননি; তিনি ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন।"
    retriever = HybridRetriever(extras=[InMemoryBM25([Passage("t", QUOTE + "।", "রবীন্দ্রনাথ ঠাকুর", "kb", "verified")])], cfg=FAST)
    run = lambda corr: CRAGPipeline(Components(retriever, FakeReranker([("নোবেল", 0.95)]), ScriptedLLM([]),
                                               evidence=chain(dict(verdict="false_premise", facts=[dict(source=1, quote=QUOTE)], correction=corr))), FAST).answer(q)
    r = run(good)
    assert r["answer"] == good + " [১]" and "premise_corrected" in r["flags"]
    r = run("রবীন্দ্রনাথ ঠাকুর ১৮৯০ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন।")           # a made-up year: not shown
    assert r["answer"].startswith("প্রশ্নের ধারণাটি প্রদত্ত উৎসের সঙ্গে মেলে না") and "premise_corrected" not in r["flags"]


# ---- a "he" sentence from a passage about someone else ---------------------------------------------------------------------
def test_a_he_sentence_from_a_passage_about_someone_else_is_dropped_but_a_biography_of_the_subject_is_kept():
    from crag.refiner import drop_dangling
    q = "রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?"
    raman = Strip("r", "অবশেষে তিনি ১৯৩০ সালে পদার্থবিজ্ঞানে নোবেল পুরস্কার লাভ করেন। তার আগে রবীন্দ্রনাথ ঠাকুর সাহিত্যে নোবেল পুরস্কার পেয়েছিলেন ১৯১৩ সালে।", title="চন্দ্রশেখর ভেঙ্কট রামন")
    textbook = Strip("t", "রবীন্দ্রনাথ ঠাকুর ১৯১৩ খ্রিষ্টাব্দে নোবেল পুরস্কার পান।")
    out = drop_dangling(q, [textbook, raman])
    assert "১৯৩০" not in " ".join(s.text for s in out) and "১৯১৩ সালে" in out[1].text                  # the Raman sentence is gone, the sentence that names Tagore stays
    bio = Strip("b", "রবীন্দ্রনাথ ঠাকুর ছিলেন একজন কবি। তিনি ১৯১৩ সালে নোবেল পুরস্কার পান।", title="রবীন্দ্রনাথ ঠাকুর")
    assert drop_dangling("রবীন্দ্রনাথ ঠাকুর কবে নোবেল পুরস্কার পান?", [bio])[0].text == bio.text           # a biography of the right person keeps its "he" sentences
    only = [Strip("r", "অবশেষে তিনি ১৯৩০ সালে পদার্থবিজ্ঞানে নোবেল পুরস্কার লাভ করেন।", title="রমন")]
    assert drop_dangling(q, only) == only                                                                 # never leave the writer with nothing


# ---- "the 70th district": no such thing -------------------------------------------------------------------------------------
def test_a_rank_that_does_not_exist_is_answered_with_the_real_count():
    count = "বাংলাদেশে মোট ৬৪টি জেলা আছে"
    corr = "বাংলাদেশে মোট ৬৪টি জেলা আছে, তাই ৭০তম জেলা বলে কিছু নেই।"
    helper = SearchHelper(chain({"terms": [], "check": "বাংলাদেশে মোট কয়টি জেলা আছে?"}))
    ev = chain(dict(verdict="insufficient", facts=[], note="nothing"),
               dict(verdict="false_premise", facts=[dict(source=1, quote=count)], correction=corr, note="only 64 exist"))
    retriever = HybridRetriever(extras=[InMemoryBM25([Passage("j", count + "।", "বাংলাদেশের জেলা", "kb", "verified")])], cfg=FAST)
    r = CRAGPipeline(Components(retriever, FakeReranker([("জেলা", 0.95)]), ScriptedLLM([]), evidence=ev, search_help=helper), FAST).answer("বাংলাদেশের ৭০তম জেলার নাম কী?")
    assert r["answer"] == corr + " [১]" and "premise_checked" in r["flags"] and "premise_corrected" in r["flags"]


def test_the_premise_step_runs_only_for_a_ranked_question_that_the_sources_could_not_answer():
    from crag.pipeline import ORDINAL
    assert ORDINAL.search("বাংলাদেশের ৭০তম জেলার নাম কী?") and ORDINAL.search("৯৫তম জেলা") and not ORDINAL.search("বাংলাদেশের রাজধানী কোথায়?")
    assert SearchHelper(chain({"check": ""})).premise_question("ব্লকচেইন কী?") == ""             # no assumption: nothing to check


# ---- a paragraph needs more than one line ---------------------------------------------------------------------------------
def test_a_paragraph_request_gets_more_quotes_and_a_paragraph_request_for_the_writer():
    from crag.evidence import MAX_FACTS, MAX_FACTS_PARAGRAPH, PARAGRAPH_HINT, build_user, verified_strips
    sents = [f"ব্লকচেইন প্রযুক্তির বৈশিষ্ট্য নম্বর {c} হলো লেনদেনের তথ্য নিরাপদে সংরক্ষণ করা" for c in "কখগঘঙচছ"]
    strips = [Strip("a", "। ".join(sents) + "।")]
    facts = [dict(source=1, quote=s) for s in sents]
    assert len(verified_strips(facts, strips)[0][0].text.split("।")) == 1                                   # all quotes of one source are joined: the count limit is on the quotes taken
    assert MAX_FACTS_PARAGRAPH > MAX_FACTS and "PARAGRAPH" in PARAGRAPH_HINT and PARAGRAPH_HINT in build_user("q", strips, PARAGRAPH_HINT)
    got = verified_strips(facts, strips, MAX_FACTS_PARAGRAPH)[0][0].text
    assert got.count("নম্বর") == MAX_FACTS_PARAGRAPH and verified_strips(facts, strips)[0][0].text.count("নম্বর") == MAX_FACTS
    ev = chain(dict(verdict="answerable", facts=[dict(source=1, quote="ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয়")]))
    llm = ScriptedLLM([A1] * 2)
    retriever = HybridRetriever(extras=[InMemoryBM25([D])], cfg=FAST)
    r = CRAGPipeline(Components(retriever, FakeReranker([("ব্লকচেইন", 0.95)]), llm, evidence=ev), FAST).answer("ব্লকচেইন নিয়ে একটি অনুচ্ছেদ লিখুন")
    assert "technical_write" in r["flags"] and "ব্লকচেইন সম্পর্কে উৎস অনুযায়ী একটি অনুচ্ছেদ লিখুন" in llm.prompts[0]       # the writer was asked for a paragraph


# ---- review of a paragraph written without sources ------------------------------------------------------------------------
PARA = "বর্ষাকাল আমাদের দেশের একটি প্রধান ঋতু। এই সময় আকাশে মেঘ জমে। মানুষের চারপাশ ঢেউয়ে আসতে পারে। নদী ও খালে পানি বাড়ে।"


def test_the_reviewer_drops_only_the_marked_sentences_and_keeps_the_writers_wording():
    from crag.reviewer import Reviewer
    rv = Reviewer(chain(dict(bad=[dict(sentence=3, reason="meaningless"), dict(sentence=9, reason="no such sentence"), dict(sentence=3, reason="again")])))
    out = rv.review(["ক", "খ", "গ", "ঘ"])
    assert out["bad"] == [dict(sentence=3, reason="meaningless")] and out["provider"] == "a"
    retriever = HybridRetriever(cfg=FAST)
    mk = lambda reply: CRAGPipeline(Components(retriever, FakeReranker(), ScriptedLLM([PARA] * 2), reviewer=Reviewer(chain(reply))), FAST)
    r = mk(dict(bad=[dict(sentence=3, reason="meaningless")])).answer("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন")
    assert "ঢেউয়ে" not in r["answer"] and r["answer"].startswith("বর্ষাকাল আমাদের") and "review_removed" in r["flags"] and r["review"]["removed"][0]["reason"] == "meaningless"
    r = mk(dict(bad=[dict(sentence=n, reason="x") for n in (1, 2, 3)])).answer("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন")
    assert r["answer"] == PARA and "review_low_quality" in r["flags"]                              # more than half marked: kept as written, but flagged
    r = mk(dict(bad=[])).answer("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন")
    assert r["answer"] == PARA and "review_ok" in r["flags"]


def test_a_failing_reviewer_and_the_off_switch_change_nothing():
    from crag.evidence import BACKEND
    from crag.reviewer import Reviewer, make_reviewer
    retriever = HybridRetriever(cfg=FAST)
    r = CRAGPipeline(Components(retriever, FakeReranker(), ScriptedLLM([PARA] * 2), reviewer=Reviewer(chain(RuntimeError("HTTP 503")))), FAST).answer("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন")
    assert r["answer"] == PARA and "review_failed" in r["flags"]
    tok = BACKEND.set("off")
    try:
        r = CRAGPipeline(Components(retriever, FakeReranker(), ScriptedLLM([PARA] * 2), reviewer=Reviewer(chain(dict(bad=[dict(sentence=1, reason="x")])))), FAST).answer("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন")
    finally:
        BACKEND.reset(tok)
    assert r["answer"] == PARA and not any(f.startswith("review") for f in r["flags"])

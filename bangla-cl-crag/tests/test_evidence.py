import json

from crag.config import Config, REFUSAL
from crag.evidence import EvidenceAgent, Provider, make_evidence_agent, parse_reply, quote_in, verified_strips
from crag.pipeline import PREMISE_NOTE, PREMISE_ONLY, Components, CRAGPipeline
from crag.retriever import HybridRetriever, InMemoryBM25
from crag.types import Passage, Strip

from fakes import FakeReranker, ScriptedLLM

FAST = Config(web_enabled=False)
RAMAN = "অবশেষে তিনি ১৯৩০ সালে পদার্থবিজ্ঞানে নোবেল পুরস্কার লাভ করেন। তার আগে রবীন্দ্রনাথ ঠাকুর সাহিত্যে নোবেল পুরস্কার পেয়েছিলেন ১৯১৩ সালে।"
TAGORE = "রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন, যা তাকে আন্তর্জাতিক খ্যাতি এনে দেয়।"
Q = "রবীন্দ্রনাথ ঠাকুর কত সালে নোবেল পুরস্কার পান?"


def agent_replying(*replies, providers=None):
    """An agent whose provider returns the given replies in turn (an Exception is raised instead)."""
    seq = list(replies)

    def transport(url, headers, body):
        r = seq.pop(0)
        if isinstance(r, Exception):
            raise r
        return {"choices": [{"message": {"content": r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)}}]}
    return EvidenceAgent(providers or [Provider("a", "u1", "K", "m1"), Provider("b", "u2", "K", "m2")], transport=transport)


def test_quote_check_ignores_spacing_and_joiners_but_not_other_words():
    assert quote_in("রবীন্দ্রনাথ  ঠাকুর ১৯১৩ সালে সাহিত্যে", TAGORE)
    assert not quote_in("রবীন্দ্রনাথ ঠাকুর ১৯৩০ সালে সাহিত্যে নোবেল", TAGORE)          # a changed number
    assert not quote_in("১৯১৩", TAGORE)                                                 # too short to count


def test_only_quotes_found_in_their_passage_are_kept_and_they_become_the_writers_sources():
    strips = [Strip("a", RAMAN, title="x"), Strip("b", TAGORE, tier="verified")]
    kept, bad = verified_strips([dict(source=2, quote="রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন"),
                                 dict(source=1, quote="এই বাক্যটি কোথাও নেই এবং বানানো হয়েছে"),
                                 dict(source=2, quote="রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন"),       # the same quote twice
                                 dict(source=9, quote="রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন")], strips)     # a source that does not exist
    assert [s.passage_id for s in kept] == ["b"] and kept[0].tier == "verified" and kept[0].text.count("১৯১৩") == 1
    assert len(bad) == 2


def test_reply_parsing_accepts_json_inside_text_and_rejects_bad_verdicts():
    assert parse_reply('```json\n{"verdict": "answerable", "facts": []}\n```')["verdict"] == "answerable"
    assert parse_reply('{"verdict": "maybe", "facts": []}') is None
    assert parse_reply("no json here") is None
    assert parse_reply('{"verdict": "answerable", "facts": "x"}') is None


def test_a_failing_or_invalid_provider_falls_through_to_the_next_and_all_failing_returns_none():
    good = dict(verdict="answerable", facts=[dict(source=1, quote="রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন")], note="")
    ag = agent_replying(RuntimeError("HTTP 503 busy"), good)
    ev = ag.select(Q, [Strip("b", TAGORE)])
    assert ev.provider == "b" and ev.verdict == "answerable" and ev.kept == 1
    ag = agent_replying("not json", RuntimeError("HTTP 429"))
    assert ag.select(Q, [Strip("b", TAGORE)]) is None and "a:" in ag.last_error and "b:" in ag.last_error


def test_same_question_and_passages_are_asked_only_once():
    ag = agent_replying(dict(verdict="insufficient", facts=[]))               # a second call would pop an empty list and fail
    s = [Strip("b", TAGORE)]
    assert ag.select(Q, s).verdict == "insufficient" and ag.select(Q, s).verdict == "insufficient"


def test_the_agent_is_off_unless_switched_on_and_a_key_exists(monkeypatch):
    monkeypatch.delenv("CRAG_EVIDENCE", raising=False)
    assert make_evidence_agent() is None
    monkeypatch.setenv("CRAG_EVIDENCE", "1")
    for k in ("GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert make_evidence_agent() is None
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert make_evidence_agent() is not None


# ---- in the pipeline --------------------------------------------------------------------------------------------------
def pipe(agent, llm):
    retriever = HybridRetriever(extras=[InMemoryBM25([Passage("r", RAMAN, "নোবেল", "kb", "verified"), Passage("t", TAGORE, "রবীন্দ্রনাথ ঠাকুর", "kb", "verified")])], cfg=FAST)
    return CRAGPipeline(Components(retriever, FakeReranker([("নোবেল", 0.95)]), llm, evidence=agent), FAST)


def test_a_false_premise_is_answered_with_the_note_and_the_verified_quote_and_the_writer_is_not_called():
    ag = agent_replying(dict(verdict="false_premise", facts=[dict(source=2, quote="রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন")], note="literature, not science"))
    llm = ScriptedLLM([])
    r = pipe(ag, llm).answer("রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?")
    assert r["answer"].startswith(PREMISE_NOTE) and "১৯১৩" in r["answer"] and r["answer"].endswith("[১]")
    assert "false_premise" in r["flags"] and r["evidence"]["verdict"] == "false_premise" and llm.prompts == []


def test_a_false_premise_without_a_verifiable_quote_is_not_answered_by_the_writer():
    ag = agent_replying(dict(verdict="false_premise", facts=[], note="literature, not science"))
    llm = ScriptedLLM([])
    r = pipe(ag, llm).answer("রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?")
    assert r["answer"] == PREMISE_ONLY and "false_premise" in r["flags"] and llm.prompts == []


def test_a_when_question_without_a_year_in_the_quotes_gets_the_rule_based_sentences_added():
    ag = agent_replying(dict(verdict="answerable", facts=[dict(source=1, quote="রবীন্দ্রনাথ ঠাকুর সাহিত্যে নোবেল পুরস্কার পেয়েছিলেন")]))
    llm = ScriptedLLM(["রবীন্দ্রনাথ ঠাকুর সাহিত্যে নোবেল পুরস্কার পেয়েছিলেন [১]।"] * 2)
    r = pipe(ag, llm).answer("রবীন্দ্রনাথ ঠাকুর কবে নোবেল পুরস্কার পান?")
    assert "evidence_widened" in r["flags"] and "১৯১৩" in llm.prompts[0]


def test_a_when_answer_without_a_year_is_replaced_by_the_source_sentence_with_one():
    ag = agent_replying(dict(verdict="answerable", facts=[dict(source=2, quote="রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন")]))
    llm = ScriptedLLM(["রবীন্দ্রনাথ ঠাকুর সাহিত্যে নোবেল পুরস্কার লাভ করেন [১]।"])
    r = pipe(ag, llm).answer("রবীন্দ্রনাথ ঠাকুর কবে নোবেল পুরস্কার পান?")
    assert "year_added" in r["flags"] and "১৯১৩" in r["answer"]


def test_insufficient_evidence_refuses_in_strict_mode(monkeypatch):
    monkeypatch.setenv("CRAG_EVIDENCE_STRICT", "1")
    r = pipe(agent_replying(dict(verdict="insufficient", facts=[], note="other subject")), ScriptedLLM([])).answer(Q)
    assert r["answer"] == REFUSAL and "no_evidence" in r["flags"]


def test_the_writer_sees_only_the_verified_quotes():
    ag = agent_replying(dict(verdict="answerable", facts=[dict(source=2, quote="রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন")]))
    llm = ScriptedLLM(["রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন [১]।"])
    r = pipe(ag, llm).answer(Q)
    assert r["route"] == "local" and "১৯১৩" in r["answer"] and "evidence_answerable" in r["flags"]
    assert "১৯৩০" not in llm.prompts[0] and "উৎস:\n[১] রবীন্দ্রনাথ ঠাকুর ১৯১৩" in llm.prompts[0]


def test_quotes_not_found_keep_the_rule_based_sources_and_a_dead_agent_changes_nothing():
    ag = agent_replying(dict(verdict="answerable", facts=[dict(source=1, quote="এই বাক্যটি কোথাও নেই এবং বানানো হয়েছে")]))
    r = pipe(ag, ScriptedLLM(["রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন [১]।"])).answer(Q)
    assert "evidence_unverified" in r["flags"] and r["route"] == "local"
    r = pipe(agent_replying("junk", "junk"), ScriptedLLM(["রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন [১]।"])).answer(Q)
    assert "evidence_failed" in r["flags"] and r["route"] == "local" and "error" in r["evidence"]


def test_a_short_rate_limit_is_waited_out_once_instead_of_failing_the_step(monkeypatch):
    import crag.evidence as ev
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    calls = []

    def transport(url, headers, body):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("HTTP 429 Rate limit reached. Please try again in 2.5s.")
        return {"choices": [{"message": {"content": "{\"ok\": true}"}}]}
    agent = EvidenceAgent([Provider("a", "u", "K", "m")], transport=transport)
    text, name = agent.ask_json("s", "u")
    assert name == "a" and len(calls) == 2 and "429 waited 2s" in " ".join(agent.stats)


def test_a_long_rate_limit_is_not_waited_for_and_the_provider_cools_down_and_is_counted(monkeypatch):
    import crag.evidence as ev
    monkeypatch.setattr(ev.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError("must not sleep")))

    def transport(url, headers, body):
        raise RuntimeError("HTTP 429 daily quota, retry in 40000s")
    agent = EvidenceAgent([Provider("a", "u", "K", "m")], transport=transport)
    try:
        agent.ask_json("s", "u")
        assert False
    except RuntimeError:
        pass
    h = agent.health()
    assert h["cooling"].get("a", 0) > 0 and any("429" in k for k in h["failures"])


def test_retry_seconds_reads_gemini_groq_and_header_forms():
    from crag.evidence import retry_seconds
    assert retry_seconds("try again in 1m23.4s") == 83.4 and retry_seconds("try again in 250ms") == 0.25
    assert retry_seconds("retry in 12.3s") == 12.3 and retry_seconds("x [retry-after=7]") == 7.0 and retry_seconds("quota") is None

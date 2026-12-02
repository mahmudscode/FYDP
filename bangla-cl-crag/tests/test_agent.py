import json
from types import SimpleNamespace

from crag.agent import QueryAgent, effective_request, needs_agent, validate
from crag.config import Config
from crag.pipeline import Components, CRAGPipeline
from crag.retriever import HybridRetriever, InMemoryBM25

from fakes import GOOD_ANSWER, KB1, FakeReranker
from test_web_memory_pipeline import FAST, ScriptedLLM


class FakeClient:
    """Stands in for anthropic.Anthropic: messages.create returns a JSON text block (or raises)."""

    def __init__(self, plan=None, error=None, stop_reason="end_turn"):
        self.calls, self.plan, self.error, self.stop = [], plan, error, stop_reason
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return SimpleNamespace(stop_reason=self.stop, content=[SimpleNamespace(type="text", text=json.dumps(self.plan))])


PLAN = dict(intent="explain", topic_bn="স্তরায়িত নমুনায়ন", query_bn="স্তরায়িত নমুনায়ন কী?", aliases=[], words=0, style="formal")


def pipeline(client, llm):
    retriever = HybridRetriever(extras=[InMemoryBM25([KB1])], cfg=FAST)
    comp = Components(retriever, FakeReranker((("স্তরায়িত", 0.95),)), llm, None, None, None, agent=QueryAgent(client=client, provider="anthropic"))
    return CRAGPipeline(comp, FAST)


def test_only_mostly_english_requests_go_to_the_agent():
    assert needs_agent("What is stratified sampling? Write it in formal Bangla") and not needs_agent("TCP/IP কী?") and not needs_agent("ভরবেগ কী?")


def test_validate_rejects_plans_that_cannot_be_searched():
    assert validate(PLAN, "") is not None
    assert validate(dict(PLAN, query_bn="What is it?"), "") is None                    # the search question must be Bangla
    assert validate(dict(PLAN, intent="nonsense"), "") is None
    assert validate(dict(PLAN, intent="long", words=50), "") is None                   # length out of range
    assert effective_request(validate(dict(PLAN, intent="long", words=400), "")) == "স্তরায়িত নমুনায়ন সম্পর্কে 400 শব্দের প্রবন্ধ লিখুন।"
    assert effective_request(validate(dict(intent="translate_text", topic_bn="", query_bn="", aliases=[], words=0, style=""), "")) is None


def test_an_english_request_is_answered_from_the_sources_through_the_bangla_question():
    client, llm = FakeClient(PLAN), ScriptedLLM([GOOD_ANSWER])
    r = pipeline(client, llm).answer("What is stratified sampling? Write it for an undergraduate student in formal Bangla.")
    assert r["route"] == "local" and "[১]" in r["answer"] and r["verifier"]["outcome"] == "verified"
    assert r["query"].startswith("What is") and r["agent"]["query_bn"] == "স্তরায়িত নমুনায়ন কী?" and "agent_rewrite" in r["flags"]
    assert "অনুরোধ: স্তরায়িত নমুনায়ন কী?" in llm.prompts[0]                              # the writer saw the Bangla question, with sources
    assert len(client.calls) == 1 and "স্তরায়িত" not in client.calls[0]["messages"][0]["content"] and "[১]" not in str(client.calls[0]["messages"])   # only the request text is sent


def test_every_agent_failure_keeps_the_old_behaviour():
    q = "What is stratified sampling? Write it in formal Bangla please."
    for client in (FakeClient(error=RuntimeError("no key")), FakeClient(PLAN, stop_reason="refusal"), FakeClient(dict(PLAN, query_bn="english only"))):
        r = pipeline(client, ScriptedLLM(["x"] * 3)).answer(q)
        assert "agent_rewrite" not in r["flags"] and "agent_failed" in r["flags"] and r["agent"]["error"]      # the failure is visible, the answer is the old one


def test_bangla_requests_never_call_the_agent():
    client = FakeClient(PLAN)
    pipeline(client, ScriptedLLM([GOOD_ANSWER])).answer("স্তরায়িত নমুনায়ন কী?")
    assert client.calls == []


def test_groq_backend_sends_only_the_request_and_returns_the_plan():
    sent = {}

    def transport(url, headers, body):
        sent.update(url=url, headers=headers, body=body)
        return {"choices": [{"message": {"content": json.dumps(PLAN)}}]}

    agent = QueryAgent(provider="groq", transport=transport)
    plan = agent.plan("What is stratified sampling? Write it in formal Bangla please.")
    assert plan["query_bn"] == "স্তরায়িত নমুনায়ন কী?" and sent["url"].endswith("/openai/v1/chat/completions")
    assert sent["body"]["response_format"] == {"type": "json_object"} and sent["body"]["messages"][1]["content"].startswith("What is stratified")
    assert agent.model == "llama-3.3-70b-versatile"


def test_groq_without_a_key_or_with_bad_json_falls_back(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert QueryAgent(provider="groq").plan("What is stratified sampling? Write it in formal Bangla please.") is None      # no key: no network call
    bad = QueryAgent(provider="groq", transport=lambda u, h, b: {"choices": [{"message": {"content": "not json"}}]})
    assert bad.plan("What is DNA? Explain it in formal Bangla please.") is None


def test_groq_model_is_replaced_by_one_the_key_can_use():
    calls = []

    def transport(url, headers, body):
        calls.append((url, body))
        if url.endswith("/models"):
            return {"data": [{"id": "whisper-large-v3"}, {"id": "openai/gpt-oss-20b"}, {"id": "llama-3.1-8b-instant"}]}
        return {"choices": [{"message": {"content": json.dumps(PLAN)}}]}

    agent = QueryAgent(provider="groq", transport=transport)
    agent._model_checked = False
    agent._pick_model("k")                                  # the transport path skips the check in _groq, so run it directly
    assert agent.model == "openai/gpt-oss-20b" and calls[0][0].endswith("/models")


def test_an_english_answer_is_never_shown():
    from crag.normalize import mostly_latin
    from crag.pipeline import ENGLISH_BLOCKED
    assert mostly_latin("DNA stands for Deoxyribonucleic Acid. It is like an instruction manual inside every living thing.")
    assert not mostly_latin("ডিএনএ হলো জীবের বংশগতির বাহক, DNA নামেও পরিচিত।") and not mostly_latin("")
    r = pipeline(FakeClient(error=RuntimeError("agent down")), ScriptedLLM(["DNA stands for Deoxyribonucleic Acid. It is like an instruction manual inside every living thing."])).answer("Tell me a story about a cat please now")
    assert r["answer"] == ENGLISH_BLOCKED and "english_blocked" in r["flags"]


# ---- Job 1: the vocabulary, Job 4: a plan that can be checked -------------------------------------------------------------------------------------------

def test_the_vocabulary_is_in_the_prompt_and_holds_names_only():
    from crag.agent import load_vocab, vocab_block
    by_domain, allowed = load_vocab()
    assert "ভরবেগ" in allowed and "বল" in allowed and "physics" in by_domain
    block = vocab_block(by_domain)
    assert "KNOWN TOPIC NAMES" in block and "ভরবেগ" in block and "।" not in block            # names, no sentences: no facts
    assert block in QueryAgent(provider="groq", transport=lambda *a: {}).system


def test_a_matched_topic_must_be_a_real_name_and_goes_into_the_search_question():
    _, allowed = __import__("crag.agent", fromlist=["load_vocab"]).load_vocab()
    p = validate(dict(PLAN, intent="explain", matched_topic="ভরবেগ", topic_bn="মোমেন্টাম", query_bn="মোমেন্টাম কী?"), "", allowed)
    assert p["matched"] and p["topic_bn"] == "ভরবেগ" and "ভরবেগ" in p["query_bn"]            # the transliteration is replaced by the index's own term
    q = validate(dict(PLAN, matched_topic="একটি বানানো নাম"), "", allowed)
    assert q is not None and q["matched"] is False and q["topic_bn"] == PLAN["topic_bn"]       # an invented name is dropped; the agent's own term is kept and flagged


def test_a_bad_reply_is_retried_once_and_a_strict_schema_400_falls_back_to_json_mode():
    replies, modes = iter(["not json", json.dumps(PLAN)]), []

    def transport(url, headers, body):
        modes.append(body["response_format"]["type"])
        return {"choices": [{"message": {"content": next(replies)}}]}

    a = QueryAgent(provider="groq", model="openai/gpt-oss-120b", transport=transport)
    assert a.plan("What is stratified sampling? Write it in formal Bangla please.")["query_bn"] == "স্তরায়িত নমুনায়ন কী?"
    assert modes == ["json_object", "json_schema"]                                           # first reply was not JSON: one retry, in the other mode
    seen = []

    def strict_fails(url, headers, body):
        seen.append((body["response_format"]["type"], body.get("reasoning_effort")))
        if body["response_format"]["type"] == "json_object":
            raise RuntimeError("HTTP 400 Failed to generate JSON")
        return {"choices": [{"message": {"content": json.dumps(PLAN)}}]}

    b = QueryAgent(provider="groq", model="openai/gpt-oss-20b", transport=strict_fails)
    assert b.plan("What is stratified sampling? Write it in formal Bangla please.") is not None
    assert seen == [("json_object", "low"), ("json_schema", "low")]                          # the reasoning model is told to think briefly; a 400 in one mode tries the other


def test_an_empty_plan_is_invalid_and_a_429_is_waited_out(monkeypatch):
    import crag.agent as ag
    monkeypatch.setattr(ag.time, "sleep", lambda s: None)
    empty = dict(PLAN, matched_topic="", topic_bn="", query_bn="")
    replies = iter([json.dumps(empty), json.dumps(PLAN)])
    modes = []

    def transport(url, headers, body):
        modes.append(body["response_format"]["type"])
        return {"choices": [{"message": {"content": next(replies)}}]}

    a = QueryAgent(provider="groq", model="openai/gpt-oss-120b", transport=transport)
    assert a.plan("What is stratified sampling? Write it in formal Bangla please.") is not None and modes == ["json_object", "json_schema"]
    calls = []

    def limited(url, headers, body):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("HTTP 429 Rate limit reached")
        return {"choices": [{"message": {"content": json.dumps(PLAN)}}]}

    assert QueryAgent(provider="groq", transport=limited).plan("What is stratified sampling? Write it in formal Bangla please.") is not None and len(calls) == 2

import json

from crag.evidence import EvidenceAgent, Provider
from crag.pipeline import Components, CRAGPipeline
from crag.config import Config
from crag.retriever import HybridRetriever
from crag.router_agent import MAX_CHARS, RouterAgent

from fakes import FakeReranker, ScriptedLLM

FAST = Config(web_enabled=False)


def agent(reply, mode="fallback"):
    seq = [reply] if not isinstance(reply, list) else list(reply)

    def transport(url, headers, body):
        r = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(r, Exception):
            raise r
        return {"choices": [{"message": {"content": r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)}}]}
    return RouterAgent(mode, EvidenceAgent([Provider("a", "u", "K", "m")], transport=transport))


def test_classification_is_validated_like_the_planner():
    q = "সৌরশক্তি নিয়ে ৩০০ শব্দে বিস্তারিত কিছু লিখে ফেলুন"
    assert agent(dict(kind="long", topic="সৌরশক্তি", words=300)).classify(q)["kind"] == "long"
    assert agent(dict(kind="long", topic="পারমাণবিক শক্তি", words=300)).classify(q) is None       # a topic that is not in the request
    assert agent(dict(kind="long", topic="সৌরশক্তি", words=50)).classify(q) is None               # too short to be long
    assert agent(dict(kind="weird")).classify(q) is None
    assert agent(dict(kind="document")).classify(q) == dict(kind="document", provider="a")


def test_a_long_request_is_never_sent():
    ra = agent(dict(kind="qa"))
    assert ra.classify("ক" * (MAX_CHARS + 1)) is None and ra.last_error == ""


def test_a_failing_model_gives_none_and_an_error_text():
    ra = agent(RuntimeError("HTTP 503"))
    assert ra.classify("কিছু একটা অনুরোধ") is None and "503" in ra.last_error


def pipe(ra, llm):
    return CRAGPipeline(Components(HybridRetriever(cfg=FAST), FakeReranker(), llm, router_agent=ra), FAST)


def test_fallback_acts_only_when_no_rule_matched_and_shadow_never_acts():
    q = "বর্ষা নিয়ে একটি ছোট্ট কিছু ভেবে ফেলুন"                  # no rule matches this: route() gives qa with default=True
    r = pipe(agent(dict(kind="write")), ScriptedLLM(["বর্ষাকাল আমার প্রিয় ঋতু। এই সময়ে আকাশে মেঘ জমে এবং নদীতে পানি বাড়ে।"] * 3)).answer(q)
    assert r["router_agent"]["rule"] == "qa" and r["router_agent"]["agent"] == "write" and r["router_agent"]["acted"] and r["kind"] == "write"
    r = pipe(agent(dict(kind="write"), mode="shadow"), ScriptedLLM([])).answer(q)
    assert r["router_agent"]["acted"] is False and r["kind"] == "qa"
    r = pipe(agent(dict(kind="write")), ScriptedLLM([])).answer("ভরবেগ কী?")                      # clearly a question: not sent to the agent at all
    assert r["kind"] == "qa" and r["router_agent"]["agent"] is None
    r = pipe(agent(dict(kind="write")), ScriptedLLM([])).answer("শুভ সকাল")                        # a rule matched (greeting): never overridden
    assert r["kind"] == "chat" and not r["router_agent"]["acted"]


def test_it_is_off_by_default(monkeypatch):
    from crag.router_agent import make_router_agent
    monkeypatch.delenv("CRAG_ROUTER_AGENT", raising=False)
    assert make_router_agent() is None
    monkeypatch.setenv("CRAG_ROUTER_AGENT", "fallback"); monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert make_router_agent().mode == "fallback"

from fastapi.testclient import TestClient

from app import describe, make_app
from crag.config import Config, REFUSAL
from crag.memory_updater import PendingStore
from crag.pipeline import Components, CRAGPipeline
from crag.retriever import HybridRetriever, InMemoryBM25
from crag.types import Passage

from fakes import GOOD_ANSWER, KB1, KB2, FakeReranker, ScriptedLLM

CFG = Config(web_enabled=False, web_min_interval=0.0)


def pipeline(llm, extra=(), store=None):
    retriever = HybridRetriever(extras=[InMemoryBM25([KB1, KB2, *extra])], cfg=CFG)
    return CRAGPipeline(Components(retriever, FakeReranker([("স্তরায়িত", 0.95)]), llm, store, None, None), CFG)


def test_page_health_examples_and_answer(tmp_path):
    client = TestClient(make_app(pipeline(ScriptedLLM([GOOD_ANSWER]), store=PendingStore(str(tmp_path / "p.jsonl")))))
    page = client.get("/")
    assert page.status_code == 200 and "Bangla CL-CRAG" in page.text and "innerHTML" not in page.text      # DOM built with textContent only: web text cannot inject HTML
    h = client.get("/api/health").json()
    assert h["kb"]["verified"] == 2 and h["kb"]["unreviewed"] == 0 and not h["dev_warning"] and h["writer"]["reachable"] is False       # fake writer has no /models
    assert len(client.get("/api/examples").json()) >= 8
    r = client.post("/api/answer", json={"query": "স্তরায়িত নমুনায়ন কী?"}).json()
    assert r["route"] == "local" and r["answer"] == GOOD_ANSWER and r["sources"] and r["grade"]["outcome"] == "correct"


def test_empty_question_is_rejected_and_refusals_come_back_as_data():
    client = TestClient(make_app(pipeline(ScriptedLLM([]))))
    assert client.post("/api/answer", json={"query": "   "}).status_code == 400
    r = client.post("/api/answer", json={"query": "কোয়ান্টাম এনট্যাঙ্গলমেন্ট কীভাবে কাজ করে?"}).json()
    assert r["route"] == "refused" and r["answer"] == REFUSAL


def test_health_warns_when_unreviewed_rows_are_loaded():
    draft = Passage("d1", "সেট হলো সুনির্ধারিত বস্তুর সংগ্রহ এবং আরও কিছু কথা আছে।", "সেট", "kb", "curated")
    h = describe(pipeline(ScriptedLLM([]), extra=[draft]))
    assert h["dev_warning"] and h["kb"]["unreviewed"] == 1 and h["kb"]["verified"] == 2


def test_page_is_a_chat_with_the_expected_parts():
    from fastapi.testclient import TestClient
    page = TestClient(make_app(pipeline(ScriptedLLM([])))).get("/").text
    for needle in ('id="thread"', 'id="messages"', 'id="composer"', 'id="send"', 'id="q"', "isComposing", "textContent"):
        assert needle in page, needle                       # chat thread, composer, and no Enter-to-send in the middle of a Bangla input method
    assert "innerHTML" not in page and "outerHTML" not in page and "document.write" not in page

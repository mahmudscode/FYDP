import base64
import io
import zipfile

import pytest

from crag.config import REFUSAL, Config
from crag.workspace import Workspace, WorkspaceError, extract_text

from fakes import ScriptedLLM

FAST = Config(web_enabled=False)
DOC = ("আমাদের গবেষণা দলের নাম নীলাঞ্জন। দলটি ঢাকা বিশ্ববিদ্যালয়ে কাজ করে। দলের প্রধান কাজ হলো নদীর পানির মান পরিমাপ করা। "
       "প্রতি মাসে দলটি পাঁচটি নদী থেকে নমুনা সংগ্রহ করে। সংগৃহীত নমুনা পরীক্ষাগারে বিশ্লেষণ করা হয়।")


def ws_with_doc():
    ws = Workspace(FAST)
    assert ws.add("report.txt", DOC) >= 1
    return ws


def test_answer_comes_from_the_uploaded_document_with_its_name_as_source():
    llm = ScriptedLLM(["গবেষণা দলটির প্রধান কাজ হলো নদীর পানির মান পরিমাপ করা [১]।"])
    r = ws_with_doc().pipeline(llm).answer("দলটির প্রধান কাজ কী?")
    assert r["route"] == "local" and "[১]" in r["answer"] and r["sources"][0]["tier"] == "user"
    assert r["sources"][0]["title"].startswith("report.txt") and "উৎস:\n[১]" in llm.prompts[0]


def test_topic_not_in_the_document_is_refused_and_the_web_is_never_used():
    r = ws_with_doc().pipeline(ScriptedLLM([])).answer("কোয়ান্টাম কম্পিউটিং কী?")
    assert r["answer"] == REFUSAL and r["web"]["status"] != "found"


def test_off_topic_words_do_not_block_in_documents_mode():
    llm = ScriptedLLM(["x"])
    r = ws_with_doc().pipeline(llm).answer("ক্রিকেট নিয়ে দলটি কী বলে?")
    assert r["route"] != "refused" or r["flags"] != ["out_of_scope"]


def test_long_request_in_documents_mode_refuses_instead_of_writing_from_memory():
    r = ws_with_doc().pipeline(ScriptedLLM([])).answer("ডলফিন সম্পর্কে ৪০০ শব্দের প্রবন্ধ লিখুন")
    assert r["answer"] == REFUSAL and "no_evidence" in r["flags"]


def test_extract_text_txt_docx_and_errors():
    assert extract_text("a.txt", "হ্যালো।".encode()) == "হ্যালো।"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>প্রথম অনুচ্ছেদ।</w:t></w:r></w:p><w:p><w:r><w:t>দ্বিতীয়।</w:t></w:r></w:p></w:body></w:document>')
    assert extract_text("a.docx", buf.getvalue()) == "প্রথম অনুচ্ছেদ।\nদ্বিতীয়।"
    for bad in (("a.docx", b"not a zip"), ("a.exe", b"x")):
        with pytest.raises(WorkspaceError):
            extract_text(*bad)
    with pytest.raises(WorkspaceError):
        Workspace().add("e.txt", "   ")


def test_documents_can_be_replaced_and_removed():
    ws = ws_with_doc()
    ws.add("report.txt", "নতুন পাঠ্য। দ্বিতীয় বাক্য।")
    assert len(ws.docs) == 1 and "নতুন" in ws.passages()[0].text
    assert ws.remove("report.txt") and not ws.remove("report.txt") and ws.passages() == []


def test_api_upload_then_answer_uses_the_documents():
    pytest.importorskip("fastapi"); pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    import app as appmod
    from crag.factory import build_lite
    from crag.retriever import HybridRetriever
    from crag.pipeline import Components, CRAGPipeline
    from crag.grader import LexicalReranker
    base = CRAGPipeline(Components(HybridRetriever(cfg=FAST), LexicalReranker(), ScriptedLLM(["গবেষণা দলটির প্রধান কাজ হলো নদীর পানির মান পরিমাপ করা [১]।"])), FAST)
    c = TestClient(appmod.make_app(base))
    r = c.post("/api/docs", json=dict(session="s1", name="r.txt", content_b64=base64.b64encode(DOC.encode()).decode()))
    assert r.status_code == 200 and r.json()["documents"][0]["name"] == "r.txt"
    a = c.post("/api/answer", json=dict(query="দলটির প্রধান কাজ কী?", session="s1")).json()
    assert a["scope"] == "documents" and a["sources"]
    assert c.post("/api/docs", json=dict(session="s1", name="x.exe", content_b64="eA==")).status_code == 400

from crag.config import Config
from crag.evidence import BACKEND
from crag.pipeline import Components, CRAGPipeline
from crag.retriever import HybridRetriever
from crag.translation_check import TranslationChecker

from fakes import FakeReranker, ScriptedLLM
from test_new_steps import chain

FAST = Config(web_enabled=False)
INSTR = "প্রদত্ত ইংরেজি অনুচ্ছেদটি প্রমিত একাডেমিক বাংলায় অনুবাদ করুন। কোনো ইংরেজি শব্দ রাখবেন না এবং মূল অর্থ অক্ষুণ্ণ রাখুন।"
EN = "The government declared a new rule for schools."
GOOD, BAD = "সরকার স্কুলের জন্য একটি নতুন নিয়ম ঘোষণা করেছে।", "সরকার হাসপাতালের জন্য একটি নতুন নিয়ম ঘোষণা করেছে।"
OK, NOT_OK = dict(ok=True, problems=[]), dict(ok=False, problems=["'schools' became 'hospitals'"])


def pipe(writer_outputs, *checker_replies):
    llm = ScriptedLLM(writer_outputs)
    checker = TranslationChecker(chain(*checker_replies))
    return CRAGPipeline(Components(HybridRetriever(cfg=FAST), FakeReranker(), llm, trans_check=checker), FAST), llm, checker


def test_a_translation_that_keeps_the_meaning_is_not_asked_again():
    p, llm, _ = pipe([GOOD], OK)
    r = p.answer(INSTR + "\n\n" + EN)
    assert r["answer"] == GOOD and len(llm.prompts) == 1 and "transcheck_ok" in r["flags"]


def test_a_changed_meaning_is_sent_back_once_with_the_problem_named_and_the_fixed_version_is_kept():
    p, llm, _ = pipe([BAD, GOOD], NOT_OK, OK)
    r = p.answer(INSTR + "\n\n" + EN)
    assert r["answer"] == GOOD and len(llm.prompts) == 2 and "'schools' became 'hospitals'" in llm.prompts[1] and "আগের অনুবাদে এই সমস্যা ছিল" in llm.prompts[1]
    assert "transcheck_fixed" in r["flags"] and "translation_problems" not in (r.get("verifier") or {})


def test_a_problem_that_stays_is_flagged_and_shown_not_hidden():
    p, llm, _ = pipe([BAD, BAD + " "], NOT_OK, dict(ok=False, problems=["still wrong", "and another", "and a third"]))
    r = p.answer(INSTR + "\n\n" + EN)
    assert "transcheck_failed" in r["flags"] and r["verifier"]["translation_problems"][0]["problems"] == ["'schools' became 'hospitals'"]
    assert r["answer"].startswith("সরকার হাসপাতালের")                                  # the first version is kept: the second had more problems


def test_an_unavailable_checker_or_the_off_switch_changes_nothing(monkeypatch):
    p, llm, _ = pipe([GOOD], RuntimeError("HTTP 503"))
    r = p.answer(INSTR + "\n\n" + EN)
    assert r["answer"] == GOOD and "transcheck_unavailable" in r["flags"] and len(llm.prompts) == 1
    p, llm, checker = pipe([GOOD], NOT_OK)
    tok = BACKEND.set("off")
    try:
        r = p.answer(INSTR + "\n\n" + EN)
    finally:
        BACKEND.reset(tok)
    assert r["answer"] == GOOD and not any(f.startswith("transcheck") for f in r["flags"])
    monkeypatch.setenv("CRAG_DISABLE", "transcheck")
    p, llm, checker = pipe([GOOD], NOT_OK)
    assert not any(f.startswith("transcheck") for f in p.answer(INSTR + "\n\n" + EN)["flags"])

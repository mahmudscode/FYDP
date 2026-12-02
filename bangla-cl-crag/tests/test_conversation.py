import csv
import os

from crag.config import Config, REFUSAL
from crag.conversation import Conversation, condense, topic_of
from crag.generator import build_direct_prompt, build_prompt, render_chatml
from crag.pipeline import Components, CRAGPipeline
from crag.planner import apply_plan, parse_plan, plan_request
from crag.retriever import HybridRetriever, InMemoryBM25
from crag.router import route
from crag.types import Passage, Strip

from fakes import FakeReranker, ScriptedLLM

FAST = Config(web_enabled=False)
BC = Passage("b", "ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয় এবং ব্লকগুলো শৃঙ্খলে যুক্ত থাকে। ব্লকচেইনের প্রকারভেদ হলো পাবলিক ও প্রাইভেট।", "ব্লকচেইন", "kb", "verified")
A1 = "ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয় [১]।"


def pipe(llm, cfg=FAST):
    return CRAGPipeline(Components(HybridRetriever(extras=[InMemoryBM25([BC])], cfg=cfg), FakeReranker([("ব্লকচেইন", 0.95)]), llm), cfg)


def test_prompt_with_history_matches_the_v6_multi_turn_layout():
    h = [dict(role="user", content="উৎস:\n[১] ক\n\nঅনুরোধ: খ কী?"), dict(role="assistant", content="ক বাক্য [১]।")]
    p = build_direct_prompt("সংক্ষেপে লিখুন।", "", h)
    assert p.endswith("<|im_start|>user\nউৎস:\n[১] ক\n\nঅনুরোধ: খ কী?<|im_end|>\n<|im_start|>assistant\nক বাক্য [১]।<|im_end|>\n<|im_start|>user\nসংক্ষেপে লিখুন।<|im_end|>\n<|im_start|>assistant\n")
    assert build_prompt("খ কী?", [Strip("a", "ক")]) == render_chatml("উৎস:\n[১] ক\n\nঅনুরোধ: খ কী?")


def test_follow_up_reuses_the_previous_turns_and_cannot_add_numbers_or_citations():
    conv = Conversation()
    llm = ScriptedLLM([A1, "ব্লকচেইন একটি বিতরণকৃত খতিয়ান [১]।", "ব্লকচেইন ১৯৯৯ সালের [১]।", "ব্লকচেইন একটি খতিয়ান [২]।"])
    p = pipe(llm)
    r1 = p.answer("ব্লকচেইন কী?", conv=conv)
    assert r1["route"] == "local" and len(conv.turns) == 1 and conv.last_topic == "ব্লকচেইন"
    r2 = p.answer("সংক্ষেপে এক বাক্যে লিখুন।", conv=conv)
    assert r2["kind"] == "followup" and r2["answer"].startswith("ব্লকচেইন একটি") and "উৎস:\n[১] ব্লকচেইন হলো" in llm.prompts[1]      # the first turn is in the prompt
    r3 = p.answer("আরও সহজ করে বলুন।", conv=conv)
    assert "blocked_new_numbers" in r3["flags"]                                                         # a year that is in neither the answer nor the request
    r4 = p.answer("তিন বাক্যে বলুন।", conv=conv)
    assert "blocked_new_citations" in r4["flags"]                                                       # [২] was never in the previous answer


def test_without_a_conversation_the_same_words_are_an_ordinary_request():
    assert route("সংক্ষেপে দুই বাক্যে লিখুন।")["kind"] != "followup"
    assert route("সংক্ষেপে দুই বাক্যে লিখুন।", has_history=True)["kind"] == "followup"
    assert route("নিউটনের সূত্র সংক্ষেপে লিখুন", has_history=True)["kind"] != "followup"                 # a new topic


def test_question_that_lost_its_topic_gets_it_back():
    conv = Conversation(); conv.add("u", "a", "ব্লকচেইন")
    assert condense("এর প্রকারভেদ কী?", conv) == "ব্লকচেইন এর প্রকারভেদ কী?"
    assert condense("অ্যালগরিদম কী?", conv) == "অ্যালগরিদম কী?" and condense("এর প্রকারভেদ কী?", None) == "এর প্রকারভেদ কী?"
    assert topic_of("ব্লকচেইনের প্রকারভেদ কী?") == "ব্লকচেইনের"
    llm = ScriptedLLM([A1, "ব্লকচেইনের প্রকারভেদ হলো পাবলিক ও প্রাইভেট [১]।"])
    p = pipe(llm); c = Conversation()
    p.answer("ব্লকচেইন কী?", conv=c)
    r = p.answer("এর প্রকারভেদ কী?", conv=c)
    assert r["route"] == "local" and "ব্লকচেইন এর প্রকারভেদ কী?" in llm.prompts[1]


def test_refusals_are_not_remembered_and_old_turns_are_dropped():
    c = Conversation(max_turns=2, max_chars=100000)
    r = pipe(ScriptedLLM([])).answer("কোয়ান্টাম গ্র্যাভিটি কী?", conv=c)
    assert r["answer"] == REFUSAL and c.turns == []
    for i in range(5):
        c.add(f"u{i}", f"a{i}", "t")
    assert [m["content"] for m in c.messages()] == ["u3", "a3", "u4", "a4"]
    tiny = Conversation(max_turns=3, max_chars=10); tiny.add("x" * 8, "y" * 8); tiny.add("p", "q")
    assert [m["content"] for m in tiny.messages()] == ["p", "q"]                                       # the oldest turn is dropped when too long


def test_planner_accepts_only_valid_plans_and_only_when_no_rule_matched():
    q = "পানিদূষণ সম্পর্কে প্রায় চারশ শব্দের বিবরণ দরকার"
    assert parse_plan('{"kind": "long", "topic": "পানিদূষণ", "words": 400}', q) == dict(kind="long", topic="পানিদূষণ", words=400)
    for bad in ('{"kind": "long", "topic": "ডলফিন", "words": 400}', '{"kind": "long", "topic": "পানিদূষণ", "words": 20}', '{"kind": "hack"}', "no json", '{"kind": "long"'):
        assert parse_plan(bad, q) is None
    task = route(q)
    assert task["default"]
    assert apply_plan(task, parse_plan('{"kind": "long", "topic": "পানিদূষণ", "words": 400}', q), q)["kind"] == "long"
    assert apply_plan(task, None, q) is task and apply_plan(task, dict(kind="chat"), q) is task
    assert plan_request(q, ScriptedLLM(['{"kind": "write"}'])) == dict(kind="write")
    from crag.generator import LLMError
    assert plan_request(q, ScriptedLLM([LLMError("down")])) is None


def test_pipeline_uses_the_planner_only_when_switched_on():
    q = "পানিদূষণ সম্পর্কে প্রায় চারশ শব্দের বিবরণ দরকার"
    on = Config(web_enabled=False, planner=True)
    r = pipe(ScriptedLLM(['{"kind": "long", "topic": "পানিদূষণ", "words": 400}'] + [""] * 8), on).answer(q)
    assert r["kind"] == "long"
    r = pipe(ScriptedLLM([]), FAST).answer(q)
    assert r["kind"] == "qa"


def test_router_on_paraphrased_requests_reports_its_accuracy():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "eval", "router_paraphrases.tsv")
    rows = [l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]
    wrong = [(q, want, route(q, h == "1")["kind"]) for q, want, h in rows if route(q, h == "1")["kind"] != want]
    print(f"\nrouter on {len(rows)} paraphrased requests: {len(rows) - len(wrong)} right")
    for w in wrong:
        print("  WRONG:", w)
    assert len(wrong) <= len(rows) // 2                                                                  # a floor, not a goal: the printed list is the finding

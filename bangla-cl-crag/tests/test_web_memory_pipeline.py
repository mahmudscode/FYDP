import json

import pytest

from crag.config import Config, OUT_OF_SCOPE, REFUSAL
from crag.factory import build_lite, load_kb
from crag.generator import LLMError
from crag.memory_updater import PendingStore
from crag.pipeline import Components, CRAGPipeline
from crag.retriever import HybridRetriever, InMemoryBM25
from crag.types import Passage
from crag.web_fallback import OfflineError, RateLimited, WebCorrector, bn_title_matches, en_title_matches

from fakes import GOOD_ANSWER, KB1, KB2, FakeNLI, FakeReranker, FakeTranslator, ScriptedLLM, make_http

BLOCKCHAIN_BN = "ব্লকচেইন হলো একটি বিতরণকৃত খাতা প্রযুক্তি, যেখানে লেনদেনের তথ্য ব্লকে সংরক্ষিত হয়। প্রতিটি ব্লক আগের ব্লকের সঙ্গে যুক্ত থাকে।"
BLOCKCHAIN_ANSWER = "ব্লকচেইন হলো একটি বিতরণকৃত খাতা প্রযুক্তি, যেখানে লেনদেনের তথ্য ব্লকে সংরক্ষিত হয় [১]।"
FAST = Config(web_enabled=True, web_min_interval=0.0)


# ---------------------------------------------------------------------------------------------------------------- web
def test_title_identity_rules():
    assert bn_title_matches(["স্তরায়িত", "নমুনায়ন"], "স্তরায়িত নমুনায়ন")
    assert not bn_title_matches(["নমুনায়ন"], "সরল দৈব বহুস্তর ক্লাস্টার নমুনায়ন পদ্ধতি")      # too many extra words
    assert not bn_title_matches(["ডিএনএ"], "ডিএনএস")                                      # look-alike
    assert bn_title_matches(["বঙ্গভঙ্গ"], "বঙ্গভঙ্গ (১৯০৫)", 0) and not bn_title_matches(["বঙ্গভঙ্গ"], "বঙ্গভঙ্গ (দ্ব্যর্থতা নিরসন)", 0)     # a bare year qualifier is an event, a disambiguation page is not
    assert en_title_matches("Blockchain", "Blockchain") and not en_title_matches("Blockchain", "Blockchain (disambiguation)")


def test_bangla_wikipedia_page_is_found_with_url_and_quarantine_tier():
    web = WebCorrector(http_get=make_http(bn_pages={"ব্লকচেইন": BLOCKCHAIN_BN}), cfg=FAST, sleep=lambda s: None)
    r = web.lookup("ব্লকচেইন কী?")
    assert r.status == "found" and r.passage.tier == "web_pending" and r.passage.url.startswith("https://bn.wikipedia.org/wiki/")


def test_offline_is_a_status_not_an_exception():
    def down(host, params):
        raise OfflineError("no network")
    assert WebCorrector(http_get=down, cfg=FAST, sleep=lambda s: None).lookup("ব্লকচেইন কী?").status == "offline"


def test_rate_limit_triggers_a_cooldown_without_further_calls():
    calls = []

    def limited(host, params):
        calls.append(1)
        raise RateLimited("429")

    now = [0.0]
    web = WebCorrector(http_get=limited, cfg=Config(web_min_interval=0.0, web_cooldown=120.0), sleep=lambda s: None, clock=lambda: now[0])
    assert web.lookup("ব্লকচেইন কী?").status == "unavailable"
    n = len(calls)
    assert web.lookup("ব্লকচেইন কী?").status == "unavailable" and len(calls) == n          # still cooling down
    now[0] = 500.0
    web.lookup("ব্লকচেইন কী?")
    assert len(calls) > n


def test_english_route_translates_and_keeps_the_original_only_if_the_back_translation_agrees():
    en = "A blockchain is a distributed ledger. Each block links to the previous block."
    http = make_http(en_pages={"Blockchain": en})
    good = FakeTranslator(["Blockchain"], BLOCKCHAIN_BN, "A blockchain is a distributed ledger. Each block links to the previous block.")
    r = WebCorrector(good, http, FAST, sleep=lambda s: None).lookup("ব্লকচেইন কী?")
    assert r.status == "found" and r.passage.text_en == en and r.passage.source == "wikipedia-en"
    bad = FakeTranslator(["Blockchain"], BLOCKCHAIN_BN, "Something completely unrelated appears here.")
    assert WebCorrector(bad, http, FAST, sleep=lambda s: None).lookup("ব্লকচেইন কী?").status == "not-found"


def test_english_route_is_skipped_for_questions_with_numbers():
    http = make_http(en_pages={"Blockchain": "A blockchain is a ledger."})
    web = WebCorrector(FakeTranslator(["Blockchain"], BLOCKCHAIN_BN, "A blockchain is a ledger."), http, FAST, sleep=lambda s: None)
    assert web.lookup("ব্লকচেইন ২০০৯ কী?").status == "not-found"


# ------------------------------------------------------------------------------------------------------------- memory
def test_pending_store_dedupes_persists_searches_and_hides_rejected(tmp_path):
    path = str(tmp_path / "pending.jsonl")
    s = PendingStore(path)
    p = Passage("web-1", BLOCKCHAIN_BN, "ব্লকচেইন", "wikipedia-bn", "web_pending", "https://bn.wikipedia.org/wiki/x")
    assert s.add(p) and not s.add(p) and len(s) == 1
    assert len(PendingStore(path)) == 1                                           # survives a restart
    assert s.search("ব্লকচেইন কী?")[0][0].tier == "web_pending"
    assert s.set_status("web-1", "rejected") and s.search("ব্লকচেইন কী?") == []


# ----------------------------------------------------------------------------------------------------------- pipeline
def make_pipeline(llm, store=None, web=None, nli=None, rules=(("স্তরায়িত", 0.95), ("ব্লকচেইন", 0.9)), cfg=FAST):
    retriever = HybridRetriever(extras=[InMemoryBM25([KB1, KB2])], cfg=cfg)
    return CRAGPipeline(Components(retriever, FakeReranker(rules), llm, store, web, nli), cfg)


def test_local_hit_is_answered_verified_and_cited():
    llm = ScriptedLLM([GOOD_ANSWER])
    r = make_pipeline(llm).answer("স্তরায়িত নমুনায়ন কী?")
    assert r["route"] == "local" and r["verifier"]["outcome"] == "verified" and "[১]" in r["answer"]
    assert len(llm.prompts) == 1 and "উৎস:\n[১] স্তরায়িত নমুনায়ন হলো" in llm.prompts[0] and "[২]" not in llm.prompts[0]
    assert r["grade"]["outcome"] == "correct" and not r["unreviewed"]


def test_answers_with_content_the_sources_lack_lead_to_one_retry_then_a_refusal():
    llm = ScriptedLLM(["উৎসে নেই এমন একটি বাক্য।", "আরেকটি অসমর্থিত বাক্য।"])
    r = make_pipeline(llm).answer("স্তরায়িত নমুনায়ন কী?")
    assert r["answer"] == REFUSAL and r["route"] == "refused" and "unsupported" in r["flags"] and "retried" in r["flags"]
    assert r["verifier"]["outcome"] == "unsupported" and len(llm.prompts) == 2 and "সমর্থিত ছিল না" in llm.prompts[1]


def test_answers_dropped_only_for_form_still_fall_back_to_the_quoted_source_sentence():
    no_cite = GOOD_ANSWER.replace(" [১]", "")                      # the right content, but no citation
    llm = ScriptedLLM([no_cite, no_cite])
    r = make_pipeline(llm).answer("স্তরায়িত নমুনায়ন কী?")
    assert r["verifier"]["outcome"] == "extractive" and "retried" in r["flags"] and r["answer"].endswith("[১]")


def test_partially_wrong_answer_keeps_only_the_good_sentence():
    r = make_pipeline(ScriptedLLM([GOOD_ANSWER + " এটি ১৯৯৯ সালে আবিষ্কৃত হয় [১]।"])).answer("স্তরায়িত নমুনায়ন কী?")
    assert r["answer"] == GOOD_ANSWER and "partial" in r["flags"]


def test_writer_down_falls_back_to_the_extractive_answer():
    r = make_pipeline(ScriptedLLM([LLMError("connection refused")])).answer("স্তরায়িত নমুনায়ন কী?")
    assert r["route"] == "local" and "writer_down" in r["flags"] and r["verifier"]["outcome"] == "extractive"


def test_missing_topic_offline_is_refused_and_the_writer_is_never_called():
    def down(host, params):
        raise OfflineError("no network")
    llm = ScriptedLLM([])
    r = make_pipeline(llm, web=WebCorrector(http_get=down, cfg=FAST, sleep=lambda s: None)).answer("কোয়ান্টাম এনট্যাঙ্গলমেন্ট কীভাবে কাজ করে?")
    assert r["route"] == "refused" and r["answer"] == REFUSAL and r["web"]["status"] == "offline" and llm.prompts == []


def test_missing_topic_found_on_the_web_is_answered_flagged_and_quarantined(tmp_path):
    store = PendingStore(str(tmp_path / "p.jsonl"))
    web = WebCorrector(http_get=make_http(bn_pages={"ব্লকচেইন": BLOCKCHAIN_BN}), cfg=FAST, sleep=lambda s: None)
    r = make_pipeline(ScriptedLLM([BLOCKCHAIN_ANSWER]), store, web).answer("ব্লকচেইন কী?")
    assert r["route"] == "web" and r["unreviewed"] and "web_unreviewed" in r["flags"] and len(store) == 1
    assert r["sources"][0]["url"].startswith("https://bn.wikipedia.org")


def test_web_page_that_does_not_match_the_question_is_rejected():
    web = WebCorrector(http_get=make_http(bn_pages={"ব্লকচেইন": BLOCKCHAIN_BN}), cfg=FAST, sleep=lambda s: None)
    r = make_pipeline(ScriptedLLM([]), None, web, rules=()).answer("ব্লকচেইন কী?")        # no rule: the reranker gives every text p = 0.1 < p_min = 0.2
    assert r["route"] == "refused" and r["web"]["status"] == "rejected"


def test_web_off_switch_per_request():
    called = []

    def http(host, params):
        called.append(1)
        return {}

    r = make_pipeline(ScriptedLLM([]), None, WebCorrector(http_get=http, cfg=FAST)).answer("ব্লকচেইন কী?", web=False)
    assert r["route"] == "refused" and called == []


def test_out_of_scope_is_refused_with_its_own_message():
    assert make_pipeline(ScriptedLLM([]), cfg=Config(web_enabled=False, out_of_scope_refuse=True)).answer("ক্রিকেট বিশ্বকাপ কবে হবে?")["answer"] == OUT_OF_SCOPE


def test_rewrite_that_adds_a_number_is_blocked_and_a_faithful_one_passes():
    q = "নিচের অনুচ্ছেদটি পুনর্লিখন করুন। আমরা ১০ জন গেছি।"
    assert make_pipeline(ScriptedLLM(["আমরা ২০ জন গিয়েছি।"])).answer(q)["flags"] == ["blocked_new_numbers"]
    ok = make_pipeline(ScriptedLLM(["আমরা ১০ জন গিয়েছি।"])).answer(q)
    assert ok["route"] == "direct" and ok["flags"] == ["numbers_only_checked"]


def test_nli_failure_drops_the_sentence_inside_the_pipeline():
    llm = ScriptedLLM([GOOD_ANSWER, GOOD_ANSWER])
    r = make_pipeline(llm, nli=FakeNLI(contradict_words=["দৈবভাবে"])).answer("স্তরায়িত নমুনায়ন কী?")
    assert r["verifier"]["outcome"] == "extractive" and r["verifier"]["mode"] == "nli"


def test_lite_factory_loads_only_ok_entries_and_runs_end_to_end(tmp_path):
    kb = tmp_path / "kb.jsonl"
    kb.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
        dict(id="a", title=KB1.title, text=KB1.text, status="ok"), dict(id="b", title="খসড়া", text="খসড়া লেখা।", status="draft")]), encoding="utf-8")
    assert [p.id for p in load_kb(str(kb))] == ["a"]
    dev = load_kb(str(kb), accept=("ok", "draft"))                                  # development switch: unreviewed rows load at the LOWER tier
    assert {p.id: p.tier for p in dev} == {"a": "verified", "b": "curated"}
    pipe = build_lite(str(kb), str(tmp_path / "p.jsonl"), Config(web_enabled=False), llm=ScriptedLLM([GOOD_ANSWER]))
    r = pipe.answer("স্তরায়িত নমুনায়ন কী?")
    assert r["route"] == "local" and r["verifier"]["mode"] == "lexical"


# ---- near-miss at pipeline level --------------------------------------------------------------------------------------------
PHOTO = Passage("ph", "আলোক তড়িৎ ক্রিয়া কোয়ান্টাম বলবিজ্ঞানের একটি প্রক্রিয়া, যেখানে আলো পড়লে ইলেকট্রন নির্গত হয়।", "আলোক তড়িৎ ক্রিয়া", "kb", "curated")
QUESTION = "কোয়ান্টাম এনট্যাঙ্গলমেন্ট কীভাবে কাজ করে?"


def near_miss_pipeline(llm, web=None, store=None):
    retriever = HybridRetriever(extras=[InMemoryBM25([PHOTO, KB1, KB2])], cfg=FAST)
    return CRAGPipeline(Components(retriever, FakeReranker(default=0.6), llm, store, web, None), FAST)


def test_near_miss_without_web_is_refused_not_answered_from_the_look_alike_passage():
    llm = ScriptedLLM([])
    r = near_miss_pipeline(llm).answer(QUESTION, web=False)
    assert r["route"] == "refused" and r["answer"] == REFUSAL and llm.prompts == []
    assert r["grade"]["outcome"] == "ambiguous" and r["grade"]["key_missing"]


def test_near_miss_with_a_web_page_uses_the_web_page_only():
    page = "কোয়ান্টাম এনট্যাঙ্গলমেন্ট হলো এমন একটি ঘটনা, যেখানে দুটি কণার অবস্থা পরস্পরের সঙ্গে জড়িয়ে থাকে। এটি কোয়ান্টাম বলবিজ্ঞানের একটি মৌলিক ধারণা।"
    web = WebCorrector(http_get=make_http(bn_pages={"কোয়ান্টাম এনট্যাঙ্গলমেন্ট": page}), cfg=FAST, sleep=lambda s: None)
    llm = ScriptedLLM(["কোয়ান্টাম এনট্যাঙ্গলমেন্ট হলো এমন একটি ঘটনা, যেখানে দুটি কণার অবস্থা পরস্পরের সঙ্গে জড়িয়ে থাকে [১]।"])
    r = near_miss_pipeline(llm, web).answer("কোয়ান্টাম এনট্যাঙ্গলমেন্ট কী?")
    assert r["route"] == "web" and len(r["sources"]) == 1 and "আলোক" not in llm.prompts[0]      # the photoelectric passage never reached the writer


def test_greetings_get_fixed_replies_and_never_call_the_model():
    llm = ScriptedLLM([])
    p = make_pipeline(llm)
    assert p.answer("হ্যালো")["answer"].startswith("হ্যালো।")
    assert p.answer("আসসালামু আলাইকুম")["answer"].startswith("ওয়া আলাইকুম আসসালাম")
    assert p.answer("ধন্যবাদ")["flags"] == ["canned"] and llm.prompts == []


def test_a_rewrite_that_invents_content_is_flagged_even_though_its_numbers_match():
    q = "নিচের অনুচ্ছেদটি পুনর্লিখন করুন। আমরা ১০ জন গিয়েছিলাম, সবাই খুব মজা পাইছি।"
    bad = "আমরা অংশগ্রহণকারী ১০ জনের একটি দল হিসেবে প্রয়োজনীয় উপকরণ ও অর্থায়নের মাধ্যমে এই অনুষ্ঠানে সভ্যতা বৃদ্ধির উদ্দেশ্যে গিয়েছিলাম।"
    good = "আমরা ১০ জন গিয়েছিলাম এবং সবাই অনেক আনন্দ পেয়েছি।"
    assert "added_content" in make_pipeline(ScriptedLLM([bad])).answer(q)["flags"]
    assert "added_content" not in make_pipeline(ScriptedLLM([good])).answer(q)["flags"]


# ------------------------------------------------------------------------ web results go into the store, only what is new
def test_store_add_new_duplicate_extended_added(tmp_path):
    s = PendingStore(str(tmp_path / "p.jsonl"))
    p = Passage("web-1", BLOCKCHAIN_BN, "ব্লকচেইন", "wikipedia-bn", "web_pending", "u")
    assert s.add_new(p)["status"] == "added"
    assert s.add_new(Passage("web-2", BLOCKCHAIN_BN, "ব্লকচেইন", "wikipedia-bn", "web_pending", "u2"))["status"] == "duplicate"      # same text from another url
    more = BLOCKCHAIN_BN + " এটি ক্রিপ্টোমুদ্রা বিটকয়েনের মূল প্রযুক্তি হিসেবে পরিচিত।"
    r = s.add_new(Passage("web-3", more, "ব্লকচেইন", "wikipedia-bn", "web_pending", "u"))
    assert r == dict(status="extended", new_sentences=1, total_sentences=3) and len(s) == 2
    assert s.records()[1]["text"] == "এটি ক্রিপ্টোমুদ্রা বিটকয়েনের মূল প্রযুক্তি হিসেবে পরিচিত।" and s.records()[1]["checks"]["extends"] == "web-3"
    assert s.add_new(Passage("web-4", more, "ব্লকচেইন", "wikipedia-bn", "web_pending", "u"))["status"] == "duplicate"
    assert s.add_new(Passage("web-5", "সম্পূর্ণ আলাদা একটি বাক্য এখানে আছে।", "অন্য", "wikipedia-bn", "web_pending", "u3"))["status"] == "added"


def test_store_does_not_repeat_what_the_knowledge_base_already_says(tmp_path):
    s = PendingStore(str(tmp_path / "p.jsonl"))
    assert s.add_new(Passage("w", KB1.text, "x", "wikipedia-bn", "web_pending", "u"), known=[KB1])["status"] == "duplicate" and len(s) == 0


def test_web_page_found_for_a_weak_question_is_stored_and_a_repeat_adds_nothing(tmp_path):
    store = PendingStore(str(tmp_path / "p.jsonl"))
    web = WebCorrector(http_get=make_http(bn_pages={"ব্লকচেইন": BLOCKCHAIN_BN}), cfg=FAST, sleep=lambda s: None)
    r = make_pipeline(ScriptedLLM([BLOCKCHAIN_ANSWER]), store, web).answer("ব্লকচেইন কী?")
    assert "web_added" in r["flags"] and r["web"]["store"]["status"] == "added" and len(store) == 1
    r2 = make_pipeline(ScriptedLLM([BLOCKCHAIN_ANSWER]), store, web).answer("ব্লকচেইন কী?")       # now a local hit from web_pending: no new write
    assert len(store) == 1


def test_off_topic_request_is_searched_on_the_web_instead_of_refused(tmp_path):
    store = PendingStore(str(tmp_path / "p.jsonl"))
    page = "ক্রিকেট একটি ব্যাট ও বলের খেলা। এটি দুটি দলের মধ্যে খেলা হয়।"
    web = WebCorrector(http_get=make_http(bn_pages={"ক্রিকেট": page}), cfg=FAST, sleep=lambda s: None)
    ans = "ক্রিকেট একটি ব্যাট ও বলের খেলা [১]।"
    r = make_pipeline(ScriptedLLM([ans]), store, web, rules=(("ক্রিকেট", 0.9),)).answer("ক্রিকেট কী?")
    assert r["route"] != "refused" or r["answer"] == REFUSAL                      # never the "out of scope" message
    r = make_pipeline(ScriptedLLM([]), store, web).answer("ক্রিকেট বিশ্বকাপ কবে হবে?")
    assert r["answer"] != OUT_OF_SCOPE


def test_web_always_grows_the_store_but_the_answer_stays_local(tmp_path):
    store = PendingStore(str(tmp_path / "p.jsonl"))
    web = WebCorrector(http_get=make_http(bn_pages={"স্তরায়িত নমুনায়ন": "স্তরায়িত নমুনায়ন হলো একটি নমুনা নির্বাচন পদ্ধতি। এটি জনসংখ্যাকে স্তরে ভাগ করে ব্যবহার করা হয়।"}), cfg=FAST, sleep=lambda s: None)
    cfg = Config(web_enabled=True, web_min_interval=0.0, web_always=True)
    r = make_pipeline(ScriptedLLM([GOOD_ANSWER]), store, web, cfg=cfg).answer("স্তরায়িত নমুনায়ন কী?")
    assert r["route"] == "local" and r["web"]["status"] == "stored only" and len(store) >= 1 and not r["unreviewed"]

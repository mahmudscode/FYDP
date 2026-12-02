from crag.config import REFUSAL, Config
from crag.orchestrator import parse_long_request, write_long
from crag.pipeline import Components, CRAGPipeline
from crag.retriever import HybridRetriever, InMemoryBM25
from crag.router import route
from crag.types import Passage

from fakes import FakeReranker, ScriptedLLM

FAST = Config(web_enabled=False)
D = Passage("d", "ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয় এবং ব্লকগুলো শৃঙ্খলে যুক্ত থাকে।", "ব্লকচেইন", "kb", "verified")
H = Passage("h", "ব্লকচেইন কার্যপদ্ধতিতে প্রতিটি নতুন ব্লকে আগের ব্লকের হ্যাশ থাকে, ফলে তথ্য বদলালে শৃঙ্খল ভেঙে যায়।", "ব্লকচেইন কার্যপদ্ধতি", "kb", "verified")


def pipe(llm, passages=(D, H)):
    r = HybridRetriever(extras=[InMemoryBM25(list(passages))], cfg=FAST)
    return CRAGPipeline(Components(r, FakeReranker([("ব্লকচেইন", 0.95)]), llm), FAST)


def test_request_parsing():
    assert parse_long_request("ব্লকচেইন সম্পর্কে ৪০০ শব্দের প্রবন্ধ লিখুন") == ("ব্লকচেইন", 400)
    assert parse_long_request("৫০০ শব্দে কম্পিউটার নেটওয়ার্ক বিষয়ে লিখুন") == ("কম্পিউটার নেটওয়ার্ক", 500)
    assert parse_long_request("ব্লকচেইন সম্পর্কে ১০০ শব্দের প্রবন্ধ লিখুন") == ("ব্লকচেইন", 100)   # 80+ words -> multi-section long route
    assert parse_long_request("ব্লকচেইন নিয়ে ৫০ শব্দে লিখুন") is None           # short: one paragraph
    assert parse_long_request("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন") is None       # no length given
    assert route("ব্লকচেইন সম্পর্কে ৪০০ শব্দের প্রবন্ধ লিখুন")["kind"] == "long"
    assert route("ব্লকচেইন সম্পর্কে ১০০ শব্দের প্রবন্ধ লিখুন")["kind"] == "long"
    assert route("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন")["kind"] == "write"


def test_sections_are_joined_with_one_source_list_and_renumbered_citations():
    a1 = "ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয় [১]।"
    llm = ScriptedLLM([a1] * 7)
    r = write_long(pipe(llm), "ব্লকচেইন", 200)
    assert r["kind"] == "long" and r["answer"].startswith("সংজ্ঞা\n")
    assert [s["heading"] for s in r["sections"]] == ["সংজ্ঞা"] and "long_short" in r["flags"]   # later sections only repeat it: dropped, text is shorter
    assert r["answer"].count("ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান") == 1
    assert len(r["sources"]) >= 1 and r["words"] > 0


def test_no_evidence_for_the_definition_refuses_the_whole_text():
    r = write_long(pipe(ScriptedLLM([])), "কোয়ান্টাম গ্র্যাভিটি", 400)
    assert r["answer"] == REFUSAL and "no_evidence" in r["flags"]


def test_pipeline_dispatches_long_requests():
    llm = ScriptedLLM(["ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয় [১]।"] * 6)
    r = pipe(llm).answer("ব্লকচেইন সম্পর্কে ২০০ শব্দের প্রবন্ধ লিখুন")
    assert r["kind"] == "long" and r["sections"]


def test_citations_are_renumbered_to_the_global_source_list():
    from crag.orchestrator import _renumber
    assert _renumber("ক [১]। খ [২][১]। গ [৩]।", {1: 4, 2: 5}) == "ক [৪]। খ [৫][৪]। গ ।"


def test_technical_or_everyday():
    from crag.topics import is_technical
    assert all(is_technical(t) for t in ("ব্লকচেইন", "কম্পিউটার নেটওয়ার্ক", "TCP", "নিউটনের গতিসূত্র", "স্তরায়িত নমুনায়ন"))
    assert not any(is_technical(t) for t in ("বর্ষাকাল", "সততা", "গরু", "আমাদের গ্রাম"))


def test_everyday_topic_without_sources_is_written_from_general_knowledge_without_numbers():
    outs = ["বর্ষাকাল বাংলাদেশের একটি প্রধান ঋতু। এ সময় প্রচুর বৃষ্টি হয়।", "বর্ষাকাল কৃষির জন্য গুরুত্বপূর্ণ। এই ঋতুতে ১০০ মিলিমিটার বৃষ্টি হয়।",
            "বর্ষায় মানুষের চলাচল কঠিন হয়ে ওঠে।", "সবশেষে বলা যায়, বর্ষাকাল আমাদের জীবনের অংশ।"]
    r = pipe(ScriptedLLM(outs), passages=(D,)).answer("বর্ষাকাল সম্পর্কে ৪০০ শব্দের প্রবন্ধ লিখুন")
    assert r["kind"] == "long" and "everyday_no_sources" in r["flags"] and len(r["sections"]) == 4
    assert "১০০" not in r["answer"] and "কৃষির জন্য গুরুত্বপূর্ণ" in r["answer"]


def test_a_technical_write_request_becomes_a_sourced_question_and_everyday_ones_do_not():
    from crag.orchestrator import technical_question
    assert technical_question("কৃত্রিম বুদ্ধিমত্তা কী, তা প্রমিত একাডেমিক বাংলায় একটি অনুচ্ছেদে লিখুন।") == "কৃত্রিম বুদ্ধিমত্তা কী?"
    assert technical_question("ব্লকচেইন নিয়ে একটি অনুচ্ছেদ লিখুন") == "ব্লকচেইন কী?"
    llm = ScriptedLLM(["ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয় [১]।"] * 2)
    r = pipe(llm).answer("ব্লকচেইন নিয়ে একটি অনুচ্ছেদ লিখুন")
    assert r["route"] == "local" and "technical_write" in r["flags"] and "from_model_memory" not in r["flags"] and "[১]" in r["answer"]       # answered from the source, citation kept
    r = pipe(ScriptedLLM(["বর্ষাকাল আমাদের দেশের একটি প্রিয় ঋতু। এই সময় আকাশে মেঘ জমে এবং ঘন ঘন বৃষ্টি হয়।"] * 2)).answer("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন")
    assert r["route"] == "direct" and "from_model_memory" in r["flags"] and "technical_write" not in r["flags"]                      # everyday: still from the model


def test_citation_marks_are_removed_from_an_answer_written_without_sources():
    r = pipe(ScriptedLLM(["বর্ষাকাল আমাদের দেশের একটি প্রিয় ঋতু [১]। এই সময় আকাশে মেঘ জমে [২]।"] * 2)).answer("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন")
    assert "[" not in r["answer"] and "citations_removed" in r["flags"]


def test_near_duplicate_paraphrases_across_sections_are_dropped():
    from crag.orchestrator import _is_near_duplicate
    from crag.normalize import content_terms
    s1 = "এর মাধ্যমে ব্যবহারকারীরা ফাইল, প্রিন্টার ও অন্যান্য সম্পদ ভাগাভাগি করে ব্যবহার করতে পারেন [১]।"
    s2 = "কম্পিউটার নেটওয়ার্কে ফাইল, প্রিন্টার ও অন্যান্য সম্পদ ভাগাভাগি করে ব্যবহার করা হয় [১]।"
    s3 = "কম্পিউটার নেটওয়ার্ক দৈনন্দিন কাজে ব্যবহৃত হয় [৩]।"
    seen = [set(content_terms(s1))]
    assert _is_near_duplicate(s2, seen) is True
    assert _is_near_duplicate(s3, seen) is False


def test_style_and_question_words_do_not_end_up_in_the_topic():
    q = "মেশিন লার্নিং কী, তা প্রমিত একাডেমিক বাংলায় প্রায় ১০০ শব্দের একটি অনুচ্ছেদে লিখুন।"
    assert parse_long_request(q) == ("মেশিন লার্নিং", 100)
    assert parse_long_request("বাংলাদেশের মুক্তিযুদ্ধ সম্পর্কে ১০০ শব্দের একটি সংক্ষিপ্ত প্রবন্ধ লিখুন।") == ("বাংলাদেশের মুক্তিযুদ্ধ", 100)
    from crag.orchestrator import technical_question
    assert technical_question(q) == "মেশিন লার্নিং কী?"


def test_the_same_statement_in_other_words_is_recognised_and_different_statements_are_not():
    from crag.orchestrator import _same_statement
    assert _same_statement("একজন ব্যবহারকারী অপরের কাছে বার্তা পাঠিয়ে জানাতে পারে [১]।", "একজন ব্যবহারকারী অপরের কাছে বার্তা পাঠিয়ে সংযোগ বজায় রাখতে পারেন [১]।")
    assert not _same_statement("কম্পিউটার নেটওয়ার্ক হলো একটি ব্যবস্থা [১]।", "LAN, MAN, WAN ও PAN হলো প্রকারভেদ [২]।")


def test_aspect_section_is_not_rejected_for_low_definition_score_and_keeps_distinct_corpus_passages():
    # Even when a verified KB entry matches strongly, a long-essay section keeps distinct corpus passages too
    # and does NOT skip aspect sections just because their passages don't look like a definition of "X কী?".
    p1 = Passage("kb1", "ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয়।", "ব্লকচেইন", "kb", "verified")
    p2 = Passage("corp1", "ব্লকচেইনের প্রকারভেদ হিসেবে পাবলিক, প্রাইভেট ও কনসোর্টিয়াম ব্লকচেইন ব্যবহৃত হয়।", "ব্লকচেইন প্রকারভেদ", "wikipedia", "wikipedia")
    llm = ScriptedLLM([
        "ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান, যেখানে লেনদেন ব্লকে সংরক্ষিত হয় [১]।",
        "ব্লকচেইনের প্রকারভেদ হিসেবে পাবলিক, প্রাইভেট ও কনসোর্টিয়াম ব্লকচেইন ব্যবহৃত হয় [২]।",
    ] * 6)
    r = write_long(pipe(llm, passages=(p1, p2)), "ব্লকচেইন", 200)
    assert len(r["sections"]) >= 2
    assert not any(f.startswith("off_topic:") for f in r["flags"])
    assert len(r["sources"]) == 2

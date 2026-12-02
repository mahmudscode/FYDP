import os

from crag.kb_extract import (Topic, assemble, candidates_from_passage, defining_match, load_topics, pick_best, score_candidate, sentence_ok,
                             strip_english_brackets, write_sheet)
from crag.normalize import split_sentences, stem, words


def topic(name, *aliases, domain="physics"):
    texts = [name] + list(aliases)
    return Topic(domain, name, [tuple(stem(w) for w in words(a)) for a in texts], texts, 1)


DEF = "বল হলো এমন একটি রাশি, যা কোনো বস্তুর গতির অবস্থা পরিবর্তন করে বা করতে চায়।"


def test_sentence_filter_rejects_exam_debris_and_fragments():
    assert sentence_ok(DEF)
    assert not sentence_ok("চিত্রে বল হলো এমন একটি রাশি, যা কোনো বস্তুর গতির অবস্থা পরিবর্তন করে।")
    assert not sentence_ok("ক. বল হলো এমন একটি রাশি, যা কোনো বস্তুর গতির অবস্থা পরিবর্তন করে।")
    assert not sentence_ok("বল হলো এমন একটি রাশি, যা কোনো বস্তুর গতির অবস্থা")           # cut off: no danda
    assert not sentence_ok("বল কী? এটি একটি রাশি, যা বস্তুর গতির অবস্থা পরিবর্তন করে।")
    assert not sentence_ok("বল হলো রাশি।")                                              # too short


def test_defining_match_head_and_tail_patterns():
    t = topic("বল")
    assert defining_match(DEF, t) == "head"
    assert defining_match("বলের একক হলো নিউটন এবং এটি একটি ভেক্টর রাশি হিসেবে পরিচিত।", t) is None     # defines the unit, not the force
    tail = "যে রাশি কোনো বস্তুর গতির অবস্থা পরিবর্তন করে তাকে বল বলে।"
    assert defining_match(tail, t) == "tail"
    assert defining_match("এই আলোচনায় বল প্রয়োগের কথা বলা হয়নি এবং অন্য বিষয় আছে।", t) is None
    assert defining_match("বল বলতে এমন একটি রাশিকে বোঝায়, যা বস্তুর গতির অবস্থা পরিবর্তন করে।", t) == "head"


def test_the_topic_must_start_the_sentence_not_just_appear():
    assert defining_match("নিউটনের তৃতীয় সূত্র অনুযায়ী প্রতিটি ক্রিয়ার একটি বল হলো সমান বিপরীত প্রতিক্রিয়া।", topic("বল")) is None


def test_english_brackets_are_removed_but_the_original_is_kept():
    o = "বল (ইংরেজি: Force) হলো এমন একটি রাশি, যা বস্তুর গতির অবস্থা পরিবর্তন করে।"
    assert strip_english_brackets(o) == "বল হলো এমন একটি রাশি, যা বস্তুর গতির অবস্থা পরিবর্তন করে।"


def test_assemble_adds_only_clean_related_followups():
    sents = [DEF, "এর একক হলো নিউটন এবং এটি একটি ভেক্টর রাশি হিসেবে পরিচিত।", "চিত্র ২.১ দেখো এবং কাজ করো।", "অন্য একটি বিষয়ে আলোচনা এখানে শুরু হয়েছে।"]
    assert assemble(sents, 0) == sents[:2]


def test_wikipedia_only_uses_the_article_whose_title_is_the_topic():
    t = topic("ভরবেগ")
    idx = {tuple(stem(w) for w in words("ভরবেগ")): [t]}
    d = {"id": "w1", "title": "ভরবেগ", "text": "ভরবেগ হলো কোনো বস্তুর ভর ও বেগের গুণফল, যা একটি ভেক্টর রাশি। এটি গতির পরিমাপ হিসেবে ব্যবহৃত হয়।", "url": "https://bn.wikipedia.org/wiki/x"}
    got = candidates_from_passage(d, "wikipedia", [t], idx)
    assert len(got) == 1 and got[0].url.endswith("/x") and got[0].score > 4
    assert candidates_from_passage({**d, "title": "অন্য নিবন্ধ"}, "wikipedia", [t], idx) == []


def test_textbook_of_another_subject_is_penalised_and_low_ocr_flagged():
    good, _ = score_candidate("textbook", "head", DEF, "SSC Physics 2010", "physics", 0.98)
    bad, flags = score_candidate("textbook", "head", DEF, "ইসলাম শিক্ষা", "physics", 0.85)
    assert good > bad and "other_subject_book" in flags and "low_ocr" in flags


def test_pick_best_returns_distinct_candidates_and_the_sheet_marks_missing_topics(tmp_path):
    t1, t2 = topic("বল"), topic("কাজ")
    idx = {}
    mk = lambda pid, text, score=5.0: candidates_from_passage({"id": pid, "title": "SSC Physics", "text": text, "ocr_quality": 0.99}, "textbook", [t1], idx)
    a = mk("p1", DEF)
    b = mk("p2", DEF)                                      # an exact duplicate in another passage
    assert len(pick_best(a + b)) == 1
    out = str(tmp_path / "c.csv")
    n, missing = write_sheet({"physics/বল": a + b}, [t1, t2], out)
    assert n == 1 and missing == ["physics/কাজ"]
    assert "draft" in open(out, encoding="utf-8-sig").read()


def test_topic_file_loads_and_covers_all_five_domains():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kb", "topics.tsv")
    topics = load_topics(path)
    assert {t.domain for t in topics} == {"math", "physics", "chemistry", "cs", "history"}
    assert len(topics) > 150 and all(t.aliases for t in topics)


# ---- regressions found by reading real candidates from the corpus --------------------------------------------------------------
def test_a_qualified_term_does_not_define_the_plain_term():
    acid = topic("অ্যাসিড", "এসিড", domain="chemistry")
    assert defining_match("স্টিয়ারিক এসিড হলো প্রাণীদেহের ফ্যাট থেকে প্রাপ্ত সম্পৃক্ত ফ্যাটি এসিড।", acid) is None      # stearic acid, not acid
    assert defining_match("এসিড হলো এমন যৌগ যা পানিতে হাইড্রোজেন আয়ন দেয়।", acid) == "head"
    ratio = topic("অনুপাত", domain="math")
    assert defining_match("অর্থাৎ, পূর্ব রাশি বড় হলে তাকে গুরু অনুপাত বলে।", ratio) is None                           # defines a sub-type
    assert defining_match("দুইটি রাশির তুলনাকে তাকে অনুপাত বলে।", ratio) == "tail"


def test_subject_word_before_the_term_is_allowed():
    assert defining_match("গণিতে চলক হলো এমন একটি রাশি যার মান পরিবর্তনশীল।", topic("চলক", domain="math")) == "head"


def test_debris_seen_in_the_corpus_is_rejected():
    for bad in ["34688,মেশিন লার্নিংকে মোটা দাগে তিন ভাগে ভাগ করা যায় এবং আরও কিছু আছে।",
                "২০২২ অধ্যায় ২: সেট ও ফাংশন সেট শব্দটি আমাদের সুপরিচিত এবং আরও আছে।",
                "**সংক্ষিপ্ত তথ্য:** প্রচুরক হলো উপাত্তের সেই মান যা সর্বাধিক ঘনত্ব প্রকাশ করে।",
                "ভরবেগ হলো বস্তুর ভর ও বেগের গুণফল 88 মাধ্যমিক পদার্থবিজ্ঞান এবং আরও কিছু।",
                "অর্থাৎ, কোনো সরল অনুপাতের পূর্ব রাশি উত্তর রাশি থেকে বড় হলে তাকে গুরু অনুপাত বলে।",
                "কাজ দ্বারা বুঝানো হতে পারে অনেক কিছু এবং আরও অনেক বিষয় এখানে আছে।"]:
        assert not sentence_ok(bad), bad


def test_wikipedia_wrong_sense_pages_are_skipped_and_subject_qualifiers_kept():
    from crag.kb_extract import wiki_title_ok
    assert wiki_title_ok("লবণ (রসায়ন)") and wiki_title_ok("ভরবেগ")
    assert not wiki_title_ok("সীমা (১৯৫৫-এর চলচ্চিত্র)") and not wiki_title_ok("ধাতু (দ্ব্যর্থতা নিরসন)") and not wiki_title_ok("পরমাণু (জৈন দর্শন)")


def test_wikipedia_lead_with_brackets_and_no_copula_is_accepted_as_a_definition():
    t = topic("বীজগণিত", domain="math")
    idx = {tuple(stem(w) for w in words("বীজগণিত")): [t]}
    d = {"id": "w", "title": "বীজগণিত", "url": "https://bn.wikipedia.org/wiki/x", "source": "bnwiki",
         "text": "বীজগণিত (নামটি এসেছে আল-জাবর থেকে, যার অর্থ ভাঙ্গা অংশসমূহের পুনর্মিলন) গণিতের সংখ্যাতত্ত্ব, জ্যামিতি এবং গাণিতিক বিশ্লেষণের একটি শাখা।"}
    got = candidates_from_passage(d, "wikipedia", [t], idx)
    assert len(got) == 1 and got[0].url.endswith("/x")


def test_books_of_other_subjects_are_dropped_and_tigerllm_ranks_below_scanned_books():
    t = topic("কাজ")
    d = {"id": "h", "title": "ইতিহাস ও সামাজিক বিজ্ঞান", "source": "nctb_archive", "ocr_quality": 0.99, "text": "কাজ হলো এমন একটি বিষয় যা আমরা প্রতিদিন করি এবং তা গুরুত্বপূর্ণ।"}
    assert candidates_from_passage(d, "textbook", [t], {}) == []
    a, _ = score_candidate("textbook", "head", DEF, "SSC Physics 2010", "physics", 0.99, "nctb_archive")
    b, flags = score_candidate("textbook", "head", DEF, "NCTB textbook (TigerLLM Bangla-TextBook)", "physics", 1.0, "nctb_tigerllm")
    assert a > b and "tigerllm_origin_unverified" in flags


def test_tigerllm_is_not_a_source_and_batc_is_limited_to_its_wikipedia_articles():
    from crag.kb_extract import BATC_KINDS, SOURCES
    assert "nctb_tigerllm.jsonl" not in [f for f, _ in SOURCES]
    assert set(BATC_KINDS) == {"wikipedia", "wikibooks"} and "textbook" not in BATC_KINDS


def test_fast_index_gives_the_same_matches_as_the_slow_rule():
    from crag.kb_extract import TopicIndex
    topics = [topic("বল"), topic("অ্যাসিড", "এসিড", domain="chemistry"), topic("অনুপাত", domain="math"), topic("চলক", domain="math")]
    ix = TopicIndex(topics)
    sentences = [DEF, "এসিড হলো এমন যৌগ যা পানিতে হাইড্রোজেন আয়ন দেয়।", "স্টিয়ারিক এসিড হলো প্রাণীদেহের ফ্যাট থেকে প্রাপ্ত সম্পৃক্ত ফ্যাটি এসিড।",
                 "দুইটি রাশির তুলনাকে তাকে অনুপাত বলে।", "অর্থাৎ, পূর্ব রাশি বড় হলে তাকে গুরু অনুপাত বলে।", "বলের একক হলো নিউটন এবং এটি একটি ভেক্টর রাশি।",
                 "গণিতে চলক হলো এমন একটি রাশি যার মান পরিবর্তনশীল।", "এই আলোচনায় বল প্রয়োগের কথা বলা হয়নি এবং অন্য বিষয় আছে।"]
    for s in sentences:
        slow = {t.name: defining_match(s, t) for t in topics if defining_match(s, t)}
        fast = {t.name: how for t, how in ix.match(s)}
        assert fast == slow, (s, fast, slow)


def test_scanned_heading_echo_is_collapsed():
    from crag.kb_extract import collapse_echo
    assert collapse_echo("অ্যালগরিদম অ্যালগরিদম হলো ধাপের সমষ্টি।") == "অ্যালগরিদম হলো ধাপের সমষ্টি।"
    assert collapse_echo("সেট হলো সংগ্রহ।") == "সেট হলো সংগ্রহ।"

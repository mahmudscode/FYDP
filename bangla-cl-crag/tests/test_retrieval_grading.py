from dataclasses import replace

from crag.normalize import split_sentences
from crag.config import Config
from crag.grader import LexicalReranker, defining_sentence, grade, is_definition_question
from crag.refiner import refine
from crag.retriever import HybridRetriever, InMemoryBM25
from crag.types import AMBIGUOUS, CORRECT, INCORRECT, Passage

from fakes import KB1, KB2, PHYS, FakeReranker


def test_bm25_ranks_the_matching_passage_first():
    ix = InMemoryBM25([KB1, KB2, PHYS])
    assert ix.search("স্তরায়িত নমুনায়ন কী?", 3)[0][0].id == "kb1"
    assert ix.search("নিউটনের দ্বিতীয় সূত্র", 3)[0][0].id == "p1"


def test_hybrid_removes_near_duplicates():
    dup = replace(KB1, id="kb1-copy")
    got = HybridRetriever(extras=[InMemoryBM25([KB1, dup, KB2])]).retrieve("স্তরায়িত নমুনায়ন কী?")
    assert [p.id for p in got].count("kb1") + [p.id for p in got].count("kb1-copy") == 1


def test_definition_question_detection():
    assert is_definition_question("নমুনায়ন কী?") and is_definition_question("নমুনা কাকে বলে?")
    assert not is_definition_question("নমুনা ও জনসংখ্যার পার্থক্য কী?")


def test_verified_passage_with_strong_match_is_correct_and_the_only_source():
    g = grade("স্তরায়িত নমুনায়ন কী?", [KB1, KB2], FakeReranker([("স্তরায়িত", 0.95)]))
    assert g.outcome == CORRECT and g.verified_hit and [p.id for p in g.strong] == ["kb1"]


def test_high_score_but_no_shared_words_is_ambiguous_not_correct():
    look_alike = Passage("x", "ডিএনএস হলো ইন্টারনেটে নাম থেকে ঠিকানা খোঁজার ব্যবস্থা।", tier="curated")
    g = grade("ডিএনএ কী?", [look_alike], FakeReranker(default=0.9))
    assert g.outcome == AMBIGUOUS and g.coverage == 0.0


def test_low_score_is_incorrect_and_empty_is_incorrect():
    assert grade("স্তরায়িত নমুনায়ন কী?", [KB2], FakeReranker(default=0.05)).outcome == INCORRECT
    assert grade("কিছু একটা কী?", [], FakeReranker()).outcome == INCORRECT


def test_passage_that_mentions_but_does_not_define_is_ambiguous():
    p = Passage("m", "নমুনায়ন নিয়ে অনেক আলোচনা আছে। গবেষক বিভিন্ন সময়ে এটি ব্যবহার করেন।", tier="curated")
    g = grade("নমুনায়ন কী?", [p], FakeReranker(default=0.5))
    assert g.outcome == AMBIGUOUS and g.definition_ok is False
    assert defining_sentence("নমুনায়ন কী?", [p]) is None


def test_lexical_reranker_never_claims_certainty():
    assert max(LexicalReranker().score("স্তরায়িত নমুনায়ন কী?", [KB1.text])) < 0.8


def test_refiner_keeps_defining_sentence_in_order_and_limits_sources():
    long = Passage("l", "প্রথমে একটি ভূমিকা বাক্য আছে। নমুনায়ন হলো জনসংখ্যা থেকে অংশ বাছাই করার পদ্ধতি। এরপর অন্য একটি কথা। শেষে আরেকটি অপ্রাসঙ্গিক বাক্য।", tier="curated")
    cfg = Config(max_strips=2, max_sources=1)
    strips = refine("নমুনায়ন কী?", [long, KB1], FakeReranker([("হলো", 0.9)], default=0.1), cfg)
    assert len(strips) == 1                                   # max_sources = 1
    kept = split_sentences(strips[0].text)
    original = split_sentences(long.text)
    assert len(kept) <= 2 and "নমুনায়ন হলো জনসংখ্যা থেকে অংশ বাছাই করার পদ্ধতি।" in kept      # the defining sentence is never lost
    assert kept == [s for s in original if s in kept]         # original order is kept


# ---- near-miss protection (found in the first end-to-end run) -----------------------------------------------------------
def test_a_rare_question_word_missing_from_the_evidence_blocks_correct():
    photo = Passage("ph", "আলোক তড়িৎ ক্রিয়া কোয়ান্টাম বলবিজ্ঞানের একটি প্রক্রিয়া, যেখানে আলো পড়লে ইলেকট্রন নির্গত হয়।", tier="curated")
    idf = InMemoryBM25([photo, KB1, KB2]).idf
    rr = FakeReranker(default=0.6)
    q = "কোয়ান্টাম এনট্যাঙ্গলমেন্ট কীভাবে কাজ করে?"
    with_rule = grade(q, [photo], rr, idf=idf)
    assert with_rule.outcome == AMBIGUOUS and with_rule.key_missing and "এনট্যাঙ্গলমেন্ট" in with_rule.key_missing[0]
    assert grade(q, [photo], rr).outcome == CORRECT                    # without the rule the shared word 'কোয়ান্টাম' was enough: the bug
    ok = grade("আলোক তড়িৎ ক্রিয়া কী?", [photo], rr, idf=idf)
    assert ok.outcome != AMBIGUOUS or not ok.key_missing


def test_a_common_word_is_not_a_key_word_and_a_verified_passage_with_a_missing_key_word_is_not_strong():
    idf = InMemoryBM25([KB1, KB2, PHYS]).idf
    g = grade("স্তরায়িত নমুনায়ন কী?", [KB1, KB2], FakeReranker([("স্তরায়িত", 0.95)]), idf=idf)
    assert g.outcome == CORRECT and g.verified_hit and not g.key_missing
    g2 = grade("স্তরায়িত নমুনায়ন ব্লকচেইন কী?", [KB1], FakeReranker([("স্তরায়িত", 0.7)]), idf=idf)
    assert not g2.verified_hit and g2.key_missing                      # 'ব্লকচেইন' is unknown to the KB and not in the passage: below p_strong the lexical veto holds
    g3 = grade("স্তরায়িত নমুনায়ন ব্লকচেইন কী?", [KB1], FakeReranker([("স্তরায়িত", 0.95)]), idf=idf)
    assert g3.outcome == CORRECT and not g3.verified_hit               # a strong cross-encoder score (>= p_strong) overrides the veto, but never makes the passage a verified hit

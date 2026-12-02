import json

import pytest

from crag.config import Config
from crag.corpus_index import SETS, CorpusIndex, build
from crag.grader import LexicalReranker
from crag.pipeline import Components, CRAGPipeline
from crag.retriever import HybridRetriever

from fakes import ScriptedLLM

ROWS = {
    "batc_v5.jsonl": [
        dict(id="a1", text="পলাশীর যুদ্ধ ১৭৫৭ সালে নবাব সিরাজউদ্দৌলা ও ইস্ট ইন্ডিয়া কোম্পানির মধ্যে সংঘটিত হয়েছিল। এতে কোম্পানি জয়ী হয়।", title="পলাশীর যুদ্ধ", kind="wikipedia", url="u1"),
        dict(id="a2", text="ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান প্রযুক্তি, যেখানে লেনদেন ব্লকে সংরক্ষিত হয় এবং শৃঙ্খলে যুক্ত থাকে।", title="ব্লকচেইন", kind="wikipedia", url="u2"),
        dict(id="a3", text="এই পাতায় বিজ্ঞাপন ও অন্যান্য ওয়েব লেখা আছে যা সাধারণ ওয়েবসাইট থেকে নেওয়া হয়েছে।", title="ওয়েব", kind="web", url="u3"),
        dict(id="a4", text="নিউটনের গতির দ্বিতীয় সূত্র অনুসারে বলের মান ভর ও ত্বরণের গুণফলের সমান হয়।", title="পদার্থবিজ্ঞান", kind="textbook", url="u4"),
    ],
    "nctb_archive.jsonl": [
        dict(id="n1", text="রাসায়নিক বিক্রিয়ায় অ্যাসিড ও ক্ষার মিলিত হয়ে লবণ ও পানি উৎপন্ন করে থাকে।", title="রসায়ন", kind="textbook", ocr_quality=0.95),
        dict(id="n2", text="ঞ্চ ঢ় ল্ক ন্ত ব্ধ ম্ফ জ্ছ দ্ঝ ক্ট।", title="নষ্ট", kind="textbook", ocr_quality=0.30),
    ],
}


@pytest.fixture()
def db(tmp_path):
    d = tmp_path / "passages"; d.mkdir()
    for name, rows in ROWS.items():
        with open(d / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = str(tmp_path / "index" / "c.db")
    stats = build(out, ("wikipedia", "textbooks"), passages_dir=str(d), progress=lambda s: None)
    return out, stats


def test_build_keeps_the_wanted_kinds_and_drops_web_and_unreadable_ocr(db):
    path, stats = db
    assert stats == {"batc_v5.jsonl": 3, "nctb_archive.jsonl": 1}               # the web passage and the 0.30 OCR passage are left out
    assert set(SETS) >= {"wikipedia", "wikibooks", "textbooks", "news", "wikisource"} and len(CorpusIndex(path)) == 4


def test_search_finds_the_passage_with_title_url_source_and_tier(db):
    idx = CorpusIndex(db[0])
    p, score = idx.search("পলাশীর যুদ্ধ কেন গুরুত্বপূর্ণ?", 3)[0]
    assert p.id == "a1" and p.title == "পলাশীর যুদ্ধ" and p.url == "u1" and p.tier == "wikipedia" and p.source == "batc_v5" and "সিরাজউদ্দৌলা" in p.text and score > 0
    assert idx.search("অ্যাসিড ও ক্ষার কী?", 3)[0][0].tier == "textbook"
    assert idx.search("কোয়ান্টাম গ্র্যাভিটি", 3) == [] and idx.search("কী?", 3) == []


def test_idf_follows_the_in_memory_contract(db):
    idx = CorpusIndex(db[0])
    from crag.normalize import content_terms
    rare, absent = content_terms("সিরাজউদ্দৌলা")[0], content_terms("মহাকাশযান")[0]
    assert idx.idf(rare) and idx.idf(rare) > 0 and idx.idf(absent) is None


def test_pipeline_answers_from_the_corpus_index(db):
    idx = CorpusIndex(db[0])
    cfg = Config(web_enabled=False)
    ans = "পলাশীর যুদ্ধ ১৭৫৭ সালে নবাব সিরাজউদ্দৌলা ও ইস্ট ইন্ডিয়া কোম্পানির মধ্যে সংঘটিত হয়েছিল [১]।"
    llm = ScriptedLLM([ans])
    p = CRAGPipeline(Components(HybridRetriever(lexical=[idx], cfg=cfg), LexicalReranker(), llm), cfg)
    r = p.answer("পলাশীর যুদ্ধ কী?")
    assert r["route"] == "local" and r["sources"][0]["title"] == "পলাশীর যুদ্ধ" and r["sources"][0]["tier"] == "wikipedia" and "[১]" in r["answer"]
    assert "উৎস:\n[১] পলাশীর যুদ্ধ ১৭৫৭" in llm.prompts[0]


def test_missing_index_is_reported_and_the_factory_skips_it(tmp_path):
    with pytest.raises(FileNotFoundError):
        CorpusIndex(str(tmp_path / "nope.db"))
    from crag.factory import corpus_index
    assert corpus_index(str(tmp_path / "nope.db")) is None and corpus_index("") is None


def test_title_identity_replaces_the_defining_sentence_for_event_articles_but_not_for_look_alikes():
    from crag.grader import title_names_the_topic
    from crag.types import Passage
    ev = [Passage("x", "পলাশীর যুদ্ধ ১৭৫৭ সালে সংঘটিত হয়েছিল।", "পলাশীর যুদ্ধ")]
    assert title_names_the_topic("পলাশীর যুদ্ধ কী?", ev) and title_names_the_topic("বঙ্গভঙ্গ কী?", [Passage("y", "t", "বঙ্গভঙ্গ (১৯০৫)")])
    assert not title_names_the_topic("ডিএনএ কী?", [Passage("z", "t", "ডিএনএস")])                      # look-alike
    assert not title_names_the_topic("যুদ্ধ কী?", [Passage("w", "t", "পলাশীর যুদ্ধের পটভূমি ও ফলাফল")])    # a longer, different article


def test_lead_flag_marks_the_first_passage_of_each_article_only(tmp_path):
    d = tmp_path / "p"; d.mkdir()
    rows = [dict(id=f"w{i}", text=f"ব্লকচেইন নিয়ে একটি বাক্য নম্বর {i} আছে এখানে।", title=t, kind="wikipedia") for i, t in enumerate(["ব্লকচেইন", "ব্লকচেইন", "বিটকয়েন", "বিটকয়েন", "ব্লকচেইন"])]
    rows += [dict(id="t1", text="ব্লকচেইন একটি পাঠ্যবইয়ের অনুচ্ছেদ আছে এখানে।", title="বই", kind="textbook"), dict(id="t2", text="ব্লকচেইন আরেকটি পাঠ্যবইয়ের অনুচ্ছেদ আছে।", title="বই", kind="textbook")]
    with open(d / "batc_v5.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = str(tmp_path / "c.db")
    build(out, ("wikipedia", "textbooks"), passages_dir=str(d), progress=lambda s: None)
    leads = {p.id: p.lead for p, _ in CorpusIndex(out).search("ব্লকচেইন", 10)}
    assert leads == {"w0": True, "w1": False, "w2": True, "w3": False, "w4": True, "t1": False, "t2": False}
    import sqlite3
    c = sqlite3.connect(out); c.execute("UPDATE passages SET lead = 0"); c.commit(); c.close()
    from crag.corpus_index import migrate_lead
    assert migrate_lead(out, progress=lambda s: None) == 3                         # the same three leads are found again on an index built without the flag


def test_ordering_bonuses_prefer_the_titled_lead_and_the_year_but_never_change_the_thresholds():
    from crag.grader import order_bonus
    from crag.types import Passage
    lead = Passage("a", "ব্লকচেইন হলো একটি খাতা।", "ব্লকচেইন", lead=True)
    mid = Passage("b", "ব্লকচেইন কত প্রকার আছে।", "ব্লকচেইন")
    other = Passage("c", "অন্য একটি বিষয়ে লেখা।", "অন্য")
    assert order_bonus("ব্লকচেইন কী?", lead) > order_bonus("ব্লকচেইন কী?", mid) > order_bonus("ব্লকচেইন কী?", other) == 1.0
    when = Passage("d", "বিভাজন ১৯৪৭ সালে হয়েছিল।", "অন্য")
    assert order_bonus("বিভাজন কবে হয়?", when) > order_bonus("বিভাজন কবে হয়?", Passage("e", "বিভাজন নিয়ে কথা।", "অন্য")) == 1.0
    assert order_bonus("বিভাজন কী?", when) == 1.0                                   # no year bonus for a question that is not about time


def test_a_quarantined_copy_of_a_corpus_passage_does_not_replace_it_and_the_lead_mark_survives():
    from crag.retriever import HybridRetriever, InMemoryBM25
    from crag.types import Passage
    text = "ব্লকচেইন হলো একটি বিতরণকৃত খতিয়ান প্রযুক্তি, যেখানে লেনদেন ব্লকে সংরক্ষিত হয় এবং ব্লকগুলো শৃঙ্খলে যুক্ত থাকে।"
    corpus = InMemoryBM25([Passage("c1", text, "ব্লকচেইন", "bnwiki", "wikipedia", "u", lead=True)])
    web = InMemoryBM25([Passage("w1", text, "ব্লকচেইন", "wikipedia-bn", "web_pending", "u")])
    for lexical, extras in (([corpus], [web]), ([web], [corpus])):                       # whichever copy is found first
        out = HybridRetriever(lexical=lexical, extras=extras, cfg=Config(web_enabled=False)).retrieve("ব্লকচেইন কী?")
        assert len(out) == 1 and out[0].tier == "wikipedia" and out[0].lead and out[0].id == "c1"


# ------------------------------------------------------------------------------------------------ the six fixes (tokeniser, aliases, title lookup, logit order, missing terms)
def test_joiners_vowel_spellings_and_latin_abbreviations_are_matched_as_one():
    from crag.normalize import content_terms, words
    assert words("র‍্যামের") == ["র‍্যামের"]                                                     # one word, not cut at the invisible joiner
    assert content_terms("র‍্যামের RAM র্যাম র\u200c্যাম") == ["ram"] * 4
    assert content_terms("পিএইচ pH") == ["ph", "ph"] and content_terms("ডিএনএ-র DNA") == ["dna", "dna"]
    assert content_terms("ঊনসত্তরের") == content_terms("উনসত্তরের")


def test_the_lead_of_an_article_named_in_the_question_is_always_a_candidate(tmp_path):
    d = tmp_path / "p"; d.mkdir()
    rows = [dict(id="dna0", text="ডিঅক্সিরাইবোনিউক্লিক এসিড একটি নিউক্লিক এসিড যা জিনগত নির্দেশ ধারণ করে।", title="ডিএনএ", kind="wikipedia"),
            dict(id="dna1", text="ডিএনএ ডিএনএ ডিএনএ প্রতিলিপন প্রক্রিয়ায় ডিএনএ অণু ভাগ হয়।", title="ডিএনএ", kind="wikipedia")]
    rows += [dict(id=f"v{i}", text=f"ডিএনএ ডিএনএ ডিএনএ পূর্ণরূপ ডিএনএ ভাইরাস নিয়ে বাক্য নম্বর {i} এখানে।", title="ডিএনএ ভাইরাস" if i else "ডিএনএ ভাইরাস", kind="wikipedia") for i in range(30)]
    with open(d / "batc_v5.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = str(tmp_path / "c.db"); build(out, ("wikipedia",), passages_dir=str(d), progress=lambda s: None)
    idx = CorpusIndex(out)
    hits = idx.search("ডিএনএ-র পূর্ণরূপ কী?", 5)
    assert hits[0][0].id == "dna0" and hits[0][0].lead                                  # the article "ডিএনএ" comes first, whatever the word counts say
    assert not any(p.title == "ডিএনএ" and not p.lead for p, _ in hits[:1])
    assert idx.title_leads("কোয়ান্টাম গ্র্যাভিটি কী?") == []


def test_common_words_are_no_longer_dropped_from_the_query(tmp_path):
    d = tmp_path / "p"; d.mkdir()
    rows = [dict(id="bd", text="বাংলাদেশে মোট ৬৪টি জেলা আছে।", title="বাংলাদেশের জেলা", kind="wikipedia")]
    rows += [dict(id=f"x{i}", text=f"ভারতের একটি রাজ্যে মোট জেলা আছে সংখ্যা {i} এবং বাংলাদেশ শব্দ নেই।".replace("এবং বাংলাদেশ শব্দ নেই", "অন্য কথা"), title=f"রাজ্য{i}", kind="wikipedia") for i in range(40)]
    rows += [dict(id=f"b{i}", text=f"বাংলাদেশ নিয়ে সাধারণ বাক্য নম্বর {i} আছে।", title=f"বিষয়{i}", kind="wikipedia") for i in range(40)]
    with open(d / "batc_v5.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = str(tmp_path / "c.db"); build(out, ("wikipedia",), passages_dir=str(d), progress=lambda s: None)
    assert CorpusIndex(out).search("বাংলাদেশে মোট কয়টি জেলা আছে?", 3)[0][0].id == "bd"


def test_a_cross_encoder_is_ordered_by_its_logit_not_by_the_saturated_probability():
    from crag.grader import grade
    from crag.types import Passage

    class Logits:                                              # probabilities of both passages round to 1.00; the logits differ
        def score_raw(self, q, texts): return [9.0 if "ব্রিটিশ" in t else 6.0 for t in texts]
        def score(self, q, texts): return [1.0] * len(texts)
    a = Passage("fr", "ফরাসি কোম্পানি ১৬৬৪ সালে প্রতিষ্ঠিত হয় কোম্পানি ইস্ট ইন্ডিয়া।", "পাঠ্যবই", tier="textbook")
    b = Passage("br", "ব্রিটিশ ইস্ট ইন্ডিয়া কোম্পানি ১৬০০ সালে প্রতিষ্ঠিত হয়।", "ইস্ট ইন্ডিয়া কোম্পানি", tier="wikipedia")
    g = grade("ইস্ট ইন্ডিয়া কোম্পানি কখন প্রতিষ্ঠিত হয়?", [a, b], Logits(), Config(web_enabled=False))
    assert g.ranked[0].id == "br"


def test_a_strong_score_accepted_with_question_words_missing_reports_them_as_data(tmp_path):
    cfg = Config(web_enabled=False)
    from crag.retriever import InMemoryBM25
    from crag.types import Passage
    nob = Passage("n", "রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন।", "রবীন্দ্রনাথ ঠাকুর", tier="wikipedia")
    filler = [Passage(f"f{i}", f"সাধারণ বাক্য নম্বর {i} আছে এখানে নোবেল নিয়ে।", f"বিষয়{i}") for i in range(30)] + [Passage("sci", "বিজ্ঞান একটি পাঠ্য বিষয়।", "বিজ্ঞান")]

    class Strong:
        def score(self, q, texts): return [0.95] * len(texts)
    p = CRAGPipeline(Components(HybridRetriever(extras=[InMemoryBM25([nob] + filler)], cfg=cfg), Strong(), ScriptedLLM(["রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন [১]।"])), cfg)
    r = p.answer("রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?")
    assert r["route"] == "local" and "বিজ্ঞানে" in r.get("missing_terms", [])


def test_the_index_still_finds_its_text_after_the_project_is_copied_elsewhere(tmp_path, db):
    """The index stores the absolute folder of the text files; a copy on another disk (or on Windows) must read the text from the `passages` folder next to `index`."""
    import shutil
    path, _ = db
    root = tmp_path / "copy with spaces"
    shutil.copytree(tmp_path / "passages", root / "passages")
    (root / "index").mkdir()
    shutil.copy(path, root / "index" / "c.db")
    shutil.rmtree(tmp_path / "passages")                                     # the stored absolute folder no longer exists
    ix = CorpusIndex(str(root / "index" / "c.db"))
    hits = ix.search("ব্লকচেইন কী?", 3)
    assert hits and "খতিয়ান" in hits[0][0].text                              # (passage, score): the text was read from the copied file

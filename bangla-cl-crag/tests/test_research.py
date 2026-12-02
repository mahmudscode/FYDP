import pytest

from crag.config import Config, REFUSAL
from crag.kb_extract import Topic
from crag.memory_updater import PendingStore
from crag.research import ResearchQueue, load_urls, research_topic, run
from crag.sources import PageFetcher, extract_paragraphs, load_sources, source_of, sources_for
from crag.types import Passage
from crag.web_fallback import WebCorrector

from fakes import FakeTranslator, make_http

CFG = Config(web_enabled=True, web_english=True, web_min_interval=0.0, web_title_extra=0)
EN = ("A computer network is a set of computers sharing resources. It was first demonstrated in 1969 with four nodes. "
      "Networks use protocols to exchange data between devices.")
BN = "কম্পিউটার নেটওয়ার্ক হলো সম্পদ ভাগ করে নেওয়া একদল কম্পিউটার। এটি ১৯৬৯ সালে প্রথম চারটি নোডে দেখানো হয়। নেটওয়ার্ক প্রোটোকল ব্যবহার করে ডিভাইসের মধ্যে ডেটা আদান-প্রদান করে।"
PAGE = f"<html><head><title>Computer network</title></head><body><nav><p>menu one two three four five six</p></nav><p>{EN}</p></body></html>"
TOPIC = Topic("cs", "কম্পিউটার নেটওয়ার্ক", [("কম্পিউটার", "নেটওয়ার্ক")], ["কম্পিউটার নেটওয়ার্ক"], 1)
URL = "https://www.geeksforgeeks.org/computer-network-tutorials/"


def http(robots="User-agent: *\nAllow: /", page=PAGE, status=200):
    calls = []

    def get(url, ua):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return (status if robots is None else 200), "text/plain", robots or ""
        return status, "text/html; charset=utf-8", page
    get.calls = calls
    return get


def fetcher(**kw):
    return PageFetcher(CFG, http(**kw), min_interval=0.0, sleep=lambda s: None)


def test_allowlist_loads_and_maps_domains():
    srcs = load_sources()
    assert {s.key for s in sources_for("cs", "html", srcs)} == {"geeksforgeeks", "libretexts"}
    assert "banglapedia" in {s.key for s in sources_for("history", "html", srcs)} and "geeksforgeeks" not in {s.key for s in sources_for("history", "html", srcs)}
    assert source_of(URL, "cs", srcs).key == "geeksforgeeks" and source_of(URL, "history", srcs) is None
    assert source_of("https://chem.libretexts.org/x", "chemistry", srcs).key == "libretexts" and source_of("https://evil.example/x", "cs", srcs) is None
    assert not any(s.key == "openstax" for s in sources_for("physics", None, srcs))            # planned, no code yet


def test_paragraph_extraction_skips_menus_and_scripts():
    title, paras = extract_paragraphs(PAGE.replace("<body>", "<body><script>var x=1;</script>"))
    assert title == "Computer network" and paras == [EN]


def test_fetcher_refuses_unlisted_sites_obeys_robots_and_survives_errors():
    assert fetcher().fetch("https://evil.example/a", "cs")["status"] == "not-allowed"
    assert fetcher(robots="User-agent: *\nDisallow: /").fetch(URL, "cs")["status"] == "blocked"
    assert fetcher(robots=None, status=403).fetch(URL, "cs")["status"] == "blocked"            # robots.txt itself refused: treat as no access
    assert fetcher(status=404, robots="").fetch(URL, "cs")["status"] == "error"
    ok = fetcher().fetch(URL, "cs")
    assert ok["status"] == "found" and ok["source"] == "geeksforgeeks" and ok["paragraphs"] == [EN]


def test_english_page_is_translated_checked_and_stored_once(tmp_path):
    store = PendingStore(str(tmp_path / "p.jsonl"))
    tr = FakeTranslator(["Computer network"], BN, EN)
    web = WebCorrector(tr, make_http(), CFG, sleep=lambda s: None)
    out = research_topic(TOPIC, store, web, fetcher(), {("cs", "কম্পিউটার নেটওয়ার্ক"): [URL]}, tr, CFG)
    page = out[-1]
    assert page["status"] == "added" and store.records()[0]["source"] == "geeksforgeeks"
    rec = store.records()[0]
    assert rec["text_en"] == EN and rec["checks"]["licence"].startswith("all rights") and rec["checks"]["domain"] == "cs"
    out2 = research_topic(TOPIC, store, web, fetcher(), {("cs", "কম্পিউটার নেটওয়ার্ক"): [URL]}, tr, CFG)
    assert out2[-1]["status"] == "duplicate" and len(store) == 1                                # same page again: nothing written
    assert store.remove_site("geeksforgeeks") == 1 and len(store) == 0


def test_translation_that_changes_a_number_is_rejected(tmp_path):
    store = PendingStore(str(tmp_path / "p.jsonl"))
    tr = FakeTranslator(["Computer network"], BN.replace("১৯৬৯", "১৯৭০"), EN)
    out = research_topic(TOPIC, store, WebCorrector(tr, make_http(), CFG, sleep=lambda s: None), fetcher(), {("cs", TOPIC.name): [URL]}, tr, CFG)
    assert out[-1]["status"] == "rejected" and "numbers" in out[-1]["detail"] and len(store) == 0


def test_page_about_another_topic_and_missing_translator_are_rejected(tmp_path):
    store = PendingStore(str(tmp_path / "p.jsonl"))
    tr = FakeTranslator(["Operating system"], BN, EN)
    out = research_topic(TOPIC, store, WebCorrector(None, make_http(), Config(web_enabled=True, web_english=False), sleep=lambda s: None), fetcher(), {("cs", TOPIC.name): [URL]}, tr, CFG)
    assert out[-1]["status"] == "rejected" and "topic" in out[-1]["detail"]
    out = research_topic(TOPIC, store, WebCorrector(None, make_http(), Config(web_enabled=True, web_english=False), sleep=lambda s: None), fetcher(), {("cs", TOPIC.name): [URL]}, None, CFG)
    assert out[-1]["status"] == "rejected" and "translator" in out[-1]["detail"]


def test_queue_collects_refused_topics_once_and_the_pipeline_feeds_it(tmp_path):
    q = ResearchQueue(str(tmp_path / "q.jsonl"))
    assert q.add("কোয়ান্টাম গ্র্যাভিটি", "কোয়ান্টাম গ্র্যাভিটি কী?") and not q.add("কোয়ান্টাম গ্র্যাভিটি") and [i["topic"] for i in q.items()] == ["কোয়ান্টাম গ্র্যাভিটি"]
    from crag.grader import LexicalReranker
    from crag.pipeline import Components, CRAGPipeline
    from crag.retriever import HybridRetriever
    from fakes import ScriptedLLM
    off = Config(web_enabled=False)
    p = CRAGPipeline(Components(HybridRetriever(cfg=off), LexicalReranker(), ScriptedLLM([]), None, None, None, q), off)
    r = p.answer("ব্লকচেইন কী?")
    assert r["answer"] == REFUSAL and "queued_for_research" in r["flags"] and "ব্লকচেইন" in [i["topic"] for i in q.items()]
    q.remove("ব্লকচেইন")
    assert [i["topic"] for i in q.items()] == ["কোয়ান্টাম গ্র্যাভিটি"]


def test_run_summarises_outcomes(tmp_path):
    store = PendingStore(str(tmp_path / "p.jsonl"))
    web = WebCorrector(http_get=make_http(bn_pages={"কম্পিউটার নেটওয়ার্ক": "কম্পিউটার নেটওয়ার্ক হলো পরস্পর যুক্ত কম্পিউটারের সমষ্টি। এর মাধ্যমে তথ্য আদান-প্রদান করা যায়।"}), cfg=CFG, sleep=lambda s: None)
    lines = []
    st = run([TOPIC], store, web, None, {}, None, CFG, progress=lines.append)
    assert st == {"added": 1} and "wikipedia-bn" in lines[0]


# ------------------------------------------------------------------------------------------------ sitemaps and other sites
from crag.sources import SitemapReader, match_urls, slug_tokens

GFG = "https://www.geeksforgeeks.org"
INDEX = '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><sitemap><loc>https://www.geeksforgeeks.org/sm1.xml</loc></sitemap></sitemapindex>'
SM1 = ('<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://www.geeksforgeeks.org/computer-network-tutorials/</loc></url>'
       '<url><loc>https://www.geeksforgeeks.org/what-is-a-computer-network-architecture-in-depth/</loc></url><url><loc>https://www.geeksforgeeks.org/operating-systems/</loc></url></urlset>')
ROBOTS = "User-agent: *\nDisallow: /search/\nSitemap: https://www.geeksforgeeks.org/sitemap_index.xml"


def site_http(pages=PAGE, robots=ROBOTS, blocked_sitemap=False):
    calls = []

    def get(url, ua):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return 200, "text/plain", robots
        if url.endswith("sitemap_index.xml"):
            return (403, "", "") if blocked_sitemap else (200, "application/xml", INDEX)
        if url.endswith("sm1.xml"):
            return 200, "application/xml", SM1
        return 200, "text/html; charset=utf-8", pages
    get.calls = calls
    return get


def test_slug_matching_is_strict_and_prefers_short_names():
    urls = ["https://x/computer-network-tutorials/", "https://x/what-is-a-computer-network-architecture-in-depth/", "https://x/operating-systems/"]
    assert slug_tokens("What is a Computer Network?") == ["computer", "network"]
    assert match_urls(["Computer network"], urls, 2) == [urls[0], urls[1]]
    assert match_urls(["Computer network protocol"], urls) == []                       # every word must be in the page name
    assert match_urls(["operating system"], ["https://media.x.org/operating_system.png", "https://x/dsa/free-space-management-in-operating-system-and-more/"]) == []   # image / too many extra words


def test_sitemap_reader_follows_the_index_and_caches(tmp_path):
    h = site_http()
    f = PageFetcher(CFG, h, min_interval=0.0, sleep=lambda s: None)
    src = [s for s in load_sources() if s.key == "geeksforgeeks"][0]
    sr = SitemapReader(f, str(tmp_path))
    pages, st = sr.urls(src, "cs")
    assert st == "ok" and len(pages) == 3
    n = len(h.calls)
    assert sr.urls(src, "cs")[1] == "cached" and len(h.calls) == n
    pages, st = SitemapReader(PageFetcher(CFG, site_http(blocked_sitemap=True), min_interval=0.0, sleep=lambda s: None), str(tmp_path / "b")).urls(src, "cs")
    assert pages == [] and st in ("error", "no-sitemap")


def test_topic_is_found_through_the_sitemap_and_stored(tmp_path):
    store = PendingStore(str(tmp_path / "p.jsonl"))
    tr = FakeTranslator(["Computer network"], BN, EN)
    f = PageFetcher(CFG, site_http(), min_interval=0.0, sleep=lambda s: None)
    web = WebCorrector(tr, make_http(), CFG, sleep=lambda s: None)
    out = research_topic(TOPIC, store, web, f, {}, tr, CFG, sitemaps=SitemapReader(f, str(tmp_path / "sm")), max_sources=2)
    assert any(o["source"] == "geeksforgeeks" and o["status"] in ("added", "extended") for o in out)
    assert store.records()[0]["source"] == "geeksforgeeks"


def test_a_site_that_blocks_us_is_skipped_and_the_next_site_is_used(tmp_path):
    store = PendingStore(str(tmp_path / "p.jsonl"))
    tr = FakeTranslator(["Computer network"], BN, EN)

    def get(url, ua):
        if "geeksforgeeks" in url and url.endswith("/robots.txt"):
            return 200, "text/plain", "User-agent: *\nDisallow: /"
        if url.endswith("/robots.txt"):
            return 200, "text/plain", "User-agent: *\nAllow: /\nSitemap: https://eng.libretexts.org/sm.xml"
        if url.endswith("sm.xml"):
            return 200, "application/xml", '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://eng.libretexts.org/Bookshelves/computer-network/</loc></url></urlset>'
        return 200, "text/html", PAGE
    f = PageFetcher(CFG, get, min_interval=0.0, sleep=lambda s: None)
    web = WebCorrector(tr, make_http(), CFG, sleep=lambda s: None)
    out = research_topic(TOPIC, store, web, f, {}, tr, CFG, sitemaps=SitemapReader(f, str(tmp_path / "sm")), max_sources=2)
    by = {o["source"]: o["status"] for o in out}
    assert by.get("geeksforgeeks") == "blocked" and by.get("libretexts") in ("added", "extended")


def test_history_event_page_without_a_definition_sentence_is_accepted_but_the_title_must_still_match(tmp_path):
    page = "বাংলা ভাষা আন্দোলন তথা রাষ্ট্রভাষা আন্দোলন ১৯৪৭ থেকে ১৯৫৬ পর্যন্ত পূর্ববঙ্গে সংঘটিত হয়েছিল। এর চূড়ান্ত রূপ দেখা যায় ১৯৫২ সালে।"
    web = WebCorrector(http_get=make_http(bn_pages={"বাংলা ভাষা আন্দোলন": page, "অন্য বিষয়": page}), cfg=CFG, sleep=lambda s: None)
    assert web.lookup("বাংলা ভাষা আন্দোলন কী?").status == "not-found"                       # a term: needs a defining sentence
    assert web.lookup("বাংলা ভাষা আন্দোলন কী?", require_definition=False).status == "found"
    assert web.lookup("ভাষা কী?", require_definition=False).status == "not-found"           # exact title still required
    hist = Topic("history", "ভাষা আন্দোলন", [("ভাষা", "আন্দোলন")], ["বাংলা ভাষা আন্দোলন"], 1)
    store = PendingStore(str(tmp_path / "p.jsonl"))
    out = research_topic(hist, store, web, None, {}, None, CFG)
    assert out[0]["status"] == "added"
    store2 = PendingStore(str(tmp_path / "q.jsonl"))
    cs = Topic("cs", "ভাষা আন্দোলন", [("ভাষা", "আন্দোলন")], ["বাংলা ভাষা আন্দোলন"], 1)
    assert research_topic(cs, store2, web, None, {}, None, CFG)[0]["status"] == "not-found"      # other domains keep the definition rule

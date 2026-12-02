import csv

from crag.config import Config
from crag.kb_extract import Topic, load_topics
from crag.kb_web import fetch_topic, run, topics_without_candidates
from crag.memory_updater import PendingStore
from crag.normalize import stem, words
from crag.web_fallback import OfflineError, WebCorrector

from fakes import make_http

CHAIN = "ব্লকচেইন হলো একটি বিতরণকৃত খাতা প্রযুক্তি, যেখানে লেনদেনের তথ্য ব্লকে সংরক্ষিত হয়। প্রতিটি ব্লক আগের ব্লকের সঙ্গে যুক্ত থাকে।"
FAST = Config(web_enabled=True, web_min_interval=0.0)


def topic(name, *aliases, domain="cs", index=1):
    texts = [name, *aliases]
    return Topic(domain, name, [tuple(stem(w) for w in words(a)) for a in texts], texts, index)


def test_only_topics_missing_from_the_local_sheet_are_fetched(tmp_path):
    sheet = tmp_path / "c.csv"
    sheet.write_text("domain,topic\ncs,ব্লকচেইন\n", encoding="utf-8")
    ts = [topic("ব্লকচেইন"), topic("গ্রাফ"), topic("ফায়ারওয়াল")]
    assert [t.name for t in topics_without_candidates(ts, str(sheet))] == ["গ্রাফ", "ফায়ারওয়াল"]


def test_aliases_are_tried_when_the_first_name_has_no_page():
    web = WebCorrector(http_get=make_http(bn_pages={"ব্লকচেইন": CHAIN}), cfg=FAST, sleep=lambda s: None)
    assert fetch_topic(web, topic("বিতরণকৃত খাতা", "ব্লকচেইন")).status == "found"


def test_run_writes_a_draft_review_sheet_and_quarantines_the_page(tmp_path):
    web = WebCorrector(http_get=make_http(bn_pages={"ব্লকচেইন": CHAIN}), cfg=FAST, sleep=lambda s: None)
    store = PendingStore(str(tmp_path / "p.jsonl"))
    out = str(tmp_path / "w.csv")
    stat = run([topic("ব্লকচেইন"), topic("কোনো অজানা বিষয়")], web, store, out, progress=lambda *_: None)
    rows = list(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert stat["found"] == 1 and stat["not-found"] == 1 and len(store) == 1
    assert len(rows) == 1 and rows[0]["status"] == "draft" and "web_unreviewed" in rows[0]["flags"] and rows[0]["url"].startswith("https://bn.wikipedia.org")


def test_run_stops_at_once_when_offline(tmp_path):
    def down(host, params):
        raise OfflineError("no network")
    stat = run([topic("ফায়ারওয়াল"), topic("ব্লকচেইন")], WebCorrector(http_get=down, cfg=FAST, sleep=lambda s: None), PendingStore(str(tmp_path / "p.jsonl")), str(tmp_path / "w.csv"), progress=lambda *_: None)
    assert stat["offline"] == 1                                 # did not keep asking after the first failure


def test_exact_title_mode_rejects_a_more_specific_page_and_wrong_senses():
    from crag.web_fallback import bn_title_matches
    assert not bn_title_matches(["ফাংশন"], "সূচক ফাংশন", 0)            # the exponential function is not 'function'
    assert bn_title_matches(["ফাংশন"], "ফাংশন (গণিত)", 0) and bn_title_matches(["ফাংশন"], "ফাংশন", 0)
    assert not bn_title_matches(["সীমা"], "সীমা (১৯৫৫-এর চলচ্চিত্র)", 0) and not bn_title_matches(["ধাতু"], "ধাতু (দ্ব্যর্থতা নিরসন)", 2)


def test_sheet_flags_formula_damage_and_removes_english_brackets(tmp_path):
    text = "সেট(Set) হলো বস্তুর সুনির্ধারিত সংগ্রহ, যেমন e হলো একটি ধ্রুবক এবং আরও কিছু আছে।"
    web = WebCorrector(http_get=make_http(bn_pages={"সেট": text}), cfg=Config(web_enabled=True, web_min_interval=0.0, web_title_extra=0), sleep=lambda s: None)
    out = str(tmp_path / "w.csv")
    run([topic("সেট", domain="math")], web, PendingStore(str(tmp_path / "p.jsonl")), out, progress=lambda *_: None)
    r = list(csv.DictReader(open(out, encoding="utf-8-sig")))[0]
    assert "(Set)" not in r["text"] and "(Set)" in r["original"]
    assert "english_bracket_removed" in r["flags"] and "formula_or_latin" in r["flags"]


def test_rate_limit_waits_retries_and_then_succeeds(tmp_path):
    from crag.web_fallback import RateLimited
    state = {"n": 0}
    inner = make_http(bn_pages={"ব্লকচেইন": CHAIN})

    def flaky(host, params):
        state["n"] += 1
        if state["n"] == 1:
            raise RateLimited("429", retry_after=30)
        return inner(host, params)

    now = [0.0]
    waits = []
    web = WebCorrector(http_get=flaky, cfg=Config(web_enabled=True, web_min_interval=0.0, web_cooldown=10.0), sleep=lambda s: None, clock=lambda: now[0])
    out = str(tmp_path / "w.csv")
    stat = run([topic("ব্লকচেইন")], web, PendingStore(str(tmp_path / "p.jsonl")), out, progress=lambda *_: None, sleep=lambda s: (waits.append(s), now.__setitem__(0, now[0] + 200)))
    assert stat["found"] == 1 and waits == [10.0]                # waited the cooldown once, then the retry worked


def test_run_is_resumable_and_saves_each_page_at_once(tmp_path):
    web = WebCorrector(http_get=make_http(bn_pages={"ব্লকচেইন": CHAIN}), cfg=Config(web_enabled=True, web_min_interval=0.0, web_title_extra=0), sleep=lambda s: None)
    store, out = PendingStore(str(tmp_path / "p.jsonl")), str(tmp_path / "w.csv")
    run([topic("ব্লকচেইন")], web, store, out, progress=lambda *_: None)
    stat = run([topic("ব্লকচেইন"), topic("ফায়ারওয়াল")], web, store, out, progress=lambda *_: None)
    rows = list(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert stat["skipped"] == 1 and len(rows) == 1                 # the finished topic was not asked again and not duplicated


def test_retry_after_header_longer_than_the_cooldown_is_obeyed():
    from crag.web_fallback import RateLimited
    now = [0.0]

    def limited(host, params):
        raise RateLimited("429", retry_after=600)

    web = WebCorrector(http_get=limited, cfg=Config(web_enabled=True, web_min_interval=0.0, web_cooldown=120.0), sleep=lambda s: None, clock=lambda: now[0])
    web.lookup("ব্লকচেইন কী?")
    now[0] = 300.0                                               # past our own 120 s cooldown but inside the server's 600 s
    assert web.lookup("ব্লকচেইন কী?").status == "unavailable" and web._blocked_until == 600.0

from crag.config import Config
from crag.pipeline import Components, CRAGPipeline, english_chunks
from crag.retriever import HybridRetriever
from crag.term_check import expected_terms, fix_terms, hint, missing_of

from fakes import FakeReranker, ScriptedLLM

FAST = Config(web_enabled=False)
INSTR = "প্রদত্ত ইংরেজি অনুচ্ছেদটি প্রমিত একাডেমিক বাংলায় অনুবাদ করুন। কোনো ইংরেজি শব্দ রাখবেন না এবং মূল অর্থ অক্ষুণ্ণ রাখুন।"


def pipe(outputs):
    llm = ScriptedLLM(outputs)
    return CRAGPipeline(Components(HybridRetriever(cfg=FAST), FakeReranker(), llm), FAST), llm


def test_expected_terms_take_the_longest_match_and_the_hint_names_the_bangla_term():
    t = expected_terms("A relational database has a primary key. The hypotenuse of a right-angled triangle. A queue and a stack.")
    names = [x[0] for x in t]
    assert "relational database" in names and "database" not in names and "hypotenuse" in names and "queue" in names and "stack" in names
    assert hint(t).startswith("পরিভাষা: relational database = রিলেশনাল ডেটাবেজ;") and "hypotenuse = অতিভুজ" in hint(t)
    assert expected_terms("No technical words here.") == [] and hint([]) == ""


def test_an_accepted_alternative_counts_as_present_and_a_wrong_word_is_repaired():
    t = expected_terms("The database stores data.")
    assert missing_of(t, "ডাটাবেজ তথ্য রাখে") == []                      # an accepted spelling is fine
    assert [x[0] for x in missing_of(t, "তথ্যভান্ডার তথ্য রাখে")] == ["database"]
    assert fix_terms("হাইপোটেনিউসের বর্গ", "the hypotenuse") == "অতিভুজের বর্গ"


def test_the_terms_go_into_the_instruction_and_a_missing_term_triggers_one_retry():
    text = "A queue removes the element that was added first."
    p, llm = pipe(["সিউডো প্রথম যোগ করা উপাদান সরায়।", "কিউ প্রথম যোগ করা উপাদান সরায়।"])
    r = p.answer(INSTR + "\n\n" + text)
    assert r["kind"] == "document" and "কিউ" in r["answer"] and "সিউডো" not in r["answer"]
    assert len(llm.prompts) == 2 and "পরিভাষা: queue = কিউ" in llm.prompts[0] and "অবশ্যই ব্যবহার করুন: কিউ" in llm.prompts[1]
    assert "glossary_hint" in r["flags"] and "glossary_retry" in r["flags"]


def test_no_retry_when_the_term_is_there_and_the_second_try_is_only_used_when_it_is_better():
    p, llm = pipe(["কিউ প্রথম যোগ করা উপাদান সরায়।"])
    r = p.answer(INSTR + "\n\nA queue removes the element that was added first.")
    assert len(llm.prompts) == 1 and "glossary_retry" not in r["flags"]
    p, llm = pipe(["সিউডো প্রথম উপাদান সরায়।", "আরও খারাপ উত্তর কিছু একটা।"])
    r = p.answer(INSTR + "\n\nA queue removes the element that was added first.")
    assert len(llm.prompts) == 2 and r["answer"].startswith("সিউডো") and "term_missing" in r["flags"]       # still missing: flagged, the first answer is kept


LONG = "A stack is a linear structure. It removes the newest element first. A queue removes the oldest element first. Both are simple."


def test_a_text_of_three_or_more_sentences_is_translated_two_sentences_at_a_time(monkeypatch):
    assert english_chunks("One sentence only.") == ["One sentence only."] and english_chunks("One. Two.") == ["One.", "Two."] and len(english_chunks(LONG)) == 4
    monkeypatch.delenv("CRAG_DISABLE", raising=False)
    p, llm = pipe(["স্ট্যাক একটি রৈখিক কাঠামো।", "এটি নতুন উপাদান আগে সরায়।", "কিউ পুরোনো উপাদান আগে সরায়।", "দুটিই সরল।"])
    r = p.answer(INSTR + "\n\n" + LONG)
    assert len(llm.prompts) == 4 and "chunked" in r["flags"] and "স্ট্যাক" in r["answer"] and "কিউ" in r["answer"]
    monkeypatch.setenv("CRAG_DISABLE", "chunk")
    p, llm = pipe(["স্ট্যাক ও কিউ দুটি কাঠামো।"])
    r = p.answer(INSTR + "\n\n" + LONG)
    assert len(llm.prompts) == 1 and "chunked" not in r["flags"]


def test_the_glossary_switch_removes_the_hint_and_the_retry(monkeypatch):
    monkeypatch.setenv("CRAG_DISABLE", "glossary")
    p, llm = pipe(["সিউডো প্রথম উপাদান সরায়।"])
    r = p.answer(INSTR + "\n\nA queue removes the element that was added first.")
    assert len(llm.prompts) == 1 and "পরিভাষা" not in llm.prompts[0] and "glossary_hint" not in r["flags"]


def test_digits_for_an_english_number_word_are_not_new_numbers():
    from crag.normalize import number_words_in
    assert number_words_in("about twenty comparisons, one million items, two hundred and five, twenty-one") >= {"20", "1000000", "205", "21"}
    assert number_words_in("no numbers here at all") == set()
    p, llm = pipe(["প্রায় ২০টি তুলনা প্রয়োজন হয়।"])
    r = p.answer(INSTR + "\n\nSearching needs about twenty comparisons.")
    assert "blocked_new_numbers" not in r["flags"] and "২০" in r["answer"]
    p, llm = pipe(["প্রায় ৯৯টি তুলনা প্রয়োজন হয়।"])                      # a number that is neither in the text nor a number word in it: still blocked
    assert "blocked_new_numbers" in p.answer(INSTR + "\n\nSearching needs about twenty comparisons.")["flags"]

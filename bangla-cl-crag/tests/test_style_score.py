import csv
import json

from crag.config import REFUSAL
from crag.style_score import Sample, load_samples, report_text, score, summarize, task_type
from crag.types import Strip

# --- the user's own examples from the rubric (docs/STYLE_RUBRIC.md): the scorer must agree with them -----------------------------------------
QUESTION = "ডেটা ওয়্যারহাউস কী এবং এটি কীভাবে কাজ করে?"
SRC1 = ("ডেটা ওয়্যারহাউস হলো বিভিন্ন উৎস থেকে সংগৃহীত ঐতিহাসিক উপাত্ত একত্রে সংরক্ষণের একটি কেন্দ্রীয় ভান্ডার, যা মূলত বিশ্লেষণ ও সিদ্ধান্ত গ্রহণে ব্যবহৃত হয়। "
        "এতে উপাত্ত সংরক্ষণের পূর্বে সাধারণত নিষ্কাশন, রূপান্তর ও লোড (ইটিএল) প্রক্রিয়ার মাধ্যমে বিভিন্ন উৎসের তথ্য পরিমার্জন ও সুসংগঠিত করা হয়।")
SRC2 = "প্রচলিত লেনদেনভিত্তিক ডেটাবেসের তুলনায় ডেটা ওয়্যারহাউস বৃহৎ পরিসরের জটিল অনুসন্ধান (কোয়েরি) দ্রুত সম্পাদনে অধিক কার্যকর।"
SOURCES = [Strip("s1", SRC1), Strip("s2", SRC2)]
GOOD = ("ডেটা ওয়্যারহাউস হলো বিভিন্ন উৎস থেকে সংগৃহীত ঐতিহাসিক উপাত্ত একত্রে সংরক্ষণের একটি কেন্দ্রীয় ভান্ডার, যা মূলত বিশ্লেষণ ও সিদ্ধান্ত গ্রহণে ব্যবহৃত হয় [১]। "
        "এতে উপাত্ত সংরক্ষণের পূর্বে সাধারণত নিষ্কাশন, রূপান্তর ও লোড (ইটিএল) প্রক্রিয়ার মাধ্যমে বিভিন্ন উৎসের তথ্য পরিমার্জন ও সুসংগঠিত করা হয় [১]। "
        "প্রচলিত লেনদেনভিত্তিক ডেটাবেসের তুলনায় এটি বৃহৎ পরিসরের জটিল অনুসন্ধান (কোয়েরি) দ্রুত সম্পাদনে অধিক কার্যকর [২]।")
BAD = "হ্যালো! Data Warehouse হলো একটি big database যেখানে বিভিন্ন source থেকে historical data store করা হয়। এটি মূলত ETL process ব্যবহার করে data analyze করতে সাহায্য করে।"


def run(instruction, output, sources=None, input_text=""):
    return score(Sample("t", instruction, input_text, output, sources))


def failed(r):
    return {c.rule for c in r.failed}


def test_the_users_good_example_passes_every_rule():
    r = run(QUESTION, GOOD, SOURCES)
    assert r.task == "explain" and r.all_pass, [(c.rule, c.detail) for c in r.failed]


def test_the_users_bad_example_fails_the_rules_it_should():
    r = run(QUESTION, BAD, SOURCES)
    assert {"R3.direct_open", "R2.english_words", "R3.cited", "R3.supported"} <= failed(r)
    assert "Data" in next(c.detail for c in r.checks if c.rule == "R2.english_words")
    assert not r.all_pass


def test_task_types():
    assert task_type("ভরবেগ কী?") == "definition" and task_type("শুধু নিচে দেওয়া উৎস থেকে উত্তর দিন। প্রশ্ন: ভরবেগ কী?") == "definition"
    assert task_type("নমুনা ও জনসংখ্যার পার্থক্য লিখুন") == "comparison" and task_type("গবেষণা পদ্ধতির প্রধান ধাপগুলো লিখুন") == "process"
    assert task_type("ইন্টারনেট সম্পর্কে প্রায় ৫০ শব্দে লিখুন") == "wordcount" and task_type("নিচের অনুচ্ছেদটি পুনর্লিখন করুন। আমরা গেছি।") == "rewrite"
    assert task_type("হ্যালো") == "chat" and task_type("শিক্ষক ও ছাত্রের মধ্যে একটি সংলাপ লিখুন") == "creative"


def test_definition_must_be_one_or_two_sentences_opening_with_a_defining_verb():
    ok = run("ভরবেগ কী?", "ভরবেগ হলো বস্তুর ভর ও বেগের গুণফল [১]।", [Strip("s", "ভরবেগ হলো বস্তুর ভর ও বেগের গুণফল।")])
    assert ok.all_pass
    long = run("ভরবেগ কী?", "ভরবেগ হলো বস্তুর ভর ও বেগের গুণফল। এটি একটি ভেক্টর রাশি। এর একক হলো কেজি মিটার প্রতি সেকেন্ড। আরও একটি বাক্য আছে।")
    assert "R4.format" in failed(long)


def test_comparison_needs_an_intro_and_numbered_parallel_points():
    q = "গুণগত ও পরিমাণগত গবেষণার পার্থক্য লিখুন"
    paragraph = "গুণগত গবেষণায় বর্ণনামূলক তথ্য সংগ্রহ করা হয়। পরিমাণগত গবেষণায় সংখ্যাগত তথ্য সংগ্রহ করা হয়।"
    structured = "দুই ধরনের গবেষণার মূল পার্থক্য তথ্যের প্রকৃতিতে।\n১। গুণগত গবেষণায় বর্ণনামূলক তথ্য সংগ্রহ করা হয়।\n২। পরিমাণগত গবেষণায় সংখ্যাগত তথ্য সংগ্রহ করা হয়।"
    assert "R4.format" in failed(run(q, paragraph)) and "R4.format" not in failed(run(q, structured))


def test_process_needs_a_numbered_list_on_separate_lines_not_inline_numbers():
    q = "গবেষণা পদ্ধতির প্রধান ধাপগুলো লিখুন"
    inline = "ধাপগুলো হলো: ১. সমস্যা নির্ধারণ; ২. উপাত্ত সংগ্রহ; ৩. বিশ্লেষণ।"
    listed = "১। সমস্যা নির্ধারণ।\n২। উপাত্ত সংগ্রহ।\n৩। বিশ্লেষণ।"
    assert "R4.format" in failed(run(q, inline)) and "R4.format" not in failed(run(q, listed))


def test_word_count_within_ten_percent():
    q = "উপাত্ত সম্পর্কে প্রায় ৩০ শব্দে লিখুন"
    make = lambda n: " ".join(["উপাত্ত"] * (n - 1)) + " সংগ্রহ।"
    assert "R4.format" not in failed(run(q, make(30))) and "R4.format" not in failed(run(q, make(32)))
    assert "R4.format" in failed(run(q, make(45)))


def test_rewrite_must_be_output_only_with_no_new_numbers_or_invented_content():
    q = "নিচের অনুচ্ছেদটি আনুষ্ঠানিক ভাষায় পুনর্লিখন করুন।"
    src = "আমরা ১০ জন গিয়েছিলাম, সবাই খুব মজা পাইছি।"
    assert "R4.format" not in failed(run(q, "১০ জন গিয়েছিলেন এবং সবাই আনন্দ পেয়েছেন।", input_text=src))
    assert "R4.format" in failed(run(q, "নিচে পুনর্লিখিত রূপ: ১০ জন গিয়েছিলেন।", input_text=src))
    assert "R4.format" in failed(run(q, "২০ জন গিয়েছিলেন এবং সবাই আনন্দ পেয়েছেন।", input_text=src))
    assert "R4.format" in failed(run(q, "আমরা অংশগ্রহণকারী ১০ জনের একটি দল হিসেবে প্রয়োজনীয় উপকরণ ও অর্থায়নের মাধ্যমে এই অনুষ্ঠানে সভ্যতা বৃদ্ধির উদ্দেশ্যে গিয়েছিলাম।", input_text=src))
    assert run(q, "আমরা ১০ জন গিয়েছিলাম।", input_text=src).status("R1.person") == "na"             # the original already speaks in the first person


def test_register_rules():
    assert "R1.person" in failed(run("ভরবেগ কী?", "আমি মনে করি ভরবেগ হলো ভর ও বেগের গুণফল।"))
    assert "R1.sadhu" in failed(run("ভরবেগ কী?", "ভরবেগ হইতেছে ভর ও বেগের গুণফল।"))
    assert "R1.colloquial" in failed(run("ভরবেগ কী?", "আমরা বানাইছি ভরবেগ হলো ভর ও বেগের গুণফল।"))
    assert "R1.danda" in failed(run("ভরবেগ কী?", "ভরবেগ হলো ভর ও বেগের গুণফল."))
    assert "R1.spelling" in failed(run("ভরবেগ কী?", "ভরবেগ হলো তৈরী করা গুণফল।"))
    assert not {"R1.person", "R1.sadhu", "R1.colloquial", "R1.danda", "R1.spelling"} & failed(run("ভরবেগ কী?", "ভরবেগ হলো ভর ও বেগের গুণফল।"))


def test_false_alarms_found_on_real_answers_stay_fixed():
    assert "R2.english_gloss" not in failed(run("জটিলতা কী?", "রৈখিক অনুসন্ধানের সময় জটিলতা O(n) এবং দ্বিমিক অনুসন্ধানের সময় জটিলতা O(log n)।"))      # a formula, not a gloss
    assert "R1.danda" not in failed(run("ধাপগুলো কী?", "ধাপগুলো হলো: ১. সমস্যা নির্ধারণ; ২. উপাত্ত সংগ্রহ।"))                                                     # '১.' is a list marker
    assert task_type("অ্যালগরিদমের জটিলতা বলতে কী বোঝায়? উদাহরণসহ ব্যাখ্যা করুন।") == "explain"
    no_intro = run("A ও B এর পার্থক্য লিখুন", "১। A হলো একটি।\n২। B হলো অন্যটি।")
    assert "no introductory sentence" in next(c.detail for c in no_intro.checks if c.rule == "R4.format")


def test_terms_english_in_brackets_and_formulas_and_units_are_handled():
    assert "R2.english_gloss" in failed(run("এআই কী?", "কৃত্রিম বুদ্ধিমত্তা (Artificial Intelligence) হলো যন্ত্রের বুদ্ধি।"))
    ok = run("বল কী?", "বল হলো ভর ও ত্বরণের গুণফল, F = ma এবং এর একক N।")
    assert "R2.english_words" not in failed(ok)
    assert "R2.english_words" not in failed(run("ফ্রিকোয়েন্সি কী?", "ফ্রিকোয়েন্সি হলো প্রতি সেকেন্ডে কম্পনের সংখ্যা, যার একক MHz।"))


def test_refusal_must_be_the_exact_fixed_sentence():
    exact = run("অজানা বিষয় কী?", REFUSAL, SOURCES)
    assert exact.status("R3.refusal_exact") == "pass" and not exact.failed
    near = run("অজানা বিষয় কী?", "উৎসগুলোতে এর উত্তর পাওয়া যায়নি।", SOURCES)
    assert "R3.refusal_exact" in failed(near)
    assert run("অজানা বিষয় কী?", REFUSAL, SOURCES).status("R3.cited") == "na"


def test_without_sources_citations_are_not_scored_and_chat_is_not_an_academic_answer():
    r = run("ভরবেগ কী?", "ভরবেগ হলো ভর ও বেগের গুণফল।")
    assert r.status("R3.cited") == "na" and r.status("R3.supported") == "na"
    chat = run("হ্যালো", "হ্যালো। আপনার প্রশ্ন বা লেখার কাজটি জানান, আমি সাহায্য করার চেষ্টা করব।")
    assert chat.task == "chat" and chat.status("R1.person") == "na" and chat.status("R0.clean_end") == "pass"


def test_hygiene_catches_loops_cut_off_text_and_template_leaks():
    assert "R0.no_repeat" in failed(run("ভরবেগ কী?", "ভরবেগ হলো গুণফল। ভরবেগ হলো গুণফল।"))
    assert "R0.clean_end" in failed(run("ভরবেগ কী?", "ভরবেগ হলো ভর ও বেগের"))
    assert "R0.no_leak" in failed(run("ভরবেগ কী?", "ভরবেগ হলো গুণফল। ### নির্দেশ: আরও"))


def test_sources_are_parsed_from_a_rag_format_pair_and_scored(tmp_path):
    p = tmp_path / "pairs.csv"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "instruction", "input", "output"])
        w.writerow(["a", "শুধু নিচে দেওয়া উৎস থেকে উত্তর দিন এবং বন্ধনীতে উৎস নম্বর লিখুন। প্রশ্ন: ভরবেগ কী?", "[১] ভরবেগ হলো বস্তুর ভর ও বেগের গুণফল।\n[২] সেট হলো বস্তুর সংগ্রহ।", "ভরবেগ হলো বস্তুর ভর ও বেগের গুণফল [১]।"])
    s = load_samples(str(p))
    assert len(s[0].sources) == 2
    assert score(s[0]).all_pass


def test_summary_and_report_and_loaders_for_the_kaggle_and_pipeline_shapes(tmp_path):
    gen = tmp_path / "gen.json"
    gen.write_text(json.dumps({"items": [{"id": "x1", "instruction": "ভরবেগ কী?", "input": "", "output": "ভরবেগ হলো ভর ও বেগের গুণফল।"},
                                          {"id": "x2", "instruction": "ভরবেগ কী?", "input": "", "output": "আমি মনে করি ভরবেগ হইতেছে গুণফল."}]}, ensure_ascii=False), encoding="utf-8")
    pipe = tmp_path / "pipe.json"
    pipe.write_text(json.dumps([{"query": QUESTION, "answer": GOOD, "sources": [{"text": SRC1, "tier": "curated"}, {"text": SRC2, "tier": "curated"}]}], ensure_ascii=False), encoding="utf-8")
    g, p = summarize([score(s) for s in load_samples(str(gen))]), summarize([score(s) for s in load_samples(str(pipe))])
    assert g["n"] == 2 and g["all_pass"] == 1 and g["rules"]["R1.person"]["fail"] == 1 and p["all_pass"] == 1
    text = report_text({"kaggle": g, "pipeline": p})
    assert "R3.cited" in text and "kaggle" in text and "Worst examples" in text


def test_group_by_scores_each_origin_separately(tmp_path, monkeypatch, capsys):
    import sys
    from crag.style_score import main
    p = tmp_path / "pairs.csv"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "task", "instruction", "input", "output"])
        w.writerow(["1", "good_set", "ভরবেগ কী?", "", "ভরবেগ হলো ভর ও বেগের গুণফল।"])
        w.writerow(["2", "bad_set", "ভরবেগ কী?", "", "আমি মনে করি ভরবেগ হইতেছে গুণফল."])
    monkeypatch.setattr(sys, "argv", ["style_score", "--input", f"d={p}", "--group-by", "task"])
    main()
    out = capsys.readouterr().out
    assert "d:good_set" in out and "d:bad_set" in out


def test_good_formal_rewrites_that_replace_almost_every_word_are_not_called_invented():
    q = "নিচের লেখাটি প্রমিত ও আনুষ্ঠানিক ভাষায় নতুন করে লিখুন।"
    legit = [("পাসওয়ার্ড অন্য কাউকে বলা ঠিক না, আর সহজ পাসওয়ার্ড দেওয়াও ভালো না।", "পাসওয়ার্ড অন্য কাউকে জানানো উচিত নয় এবং সহজ পাসওয়ার্ড ব্যবহার করাও নিরাপদ নয়।"),
             ("যারা সার্ভের উত্তর দিয়েছে তাদের বেশিরভাগই বলেছে তারা অনলাইন ক্লাস পছন্দ করে না।", "জরিপে অংশগ্রহণকারীদের অধিকাংশ জানিয়েছেন যে তাঁরা অনলাইন ক্লাস পছন্দ করেন না।"),
             ("কম্পিউটারে ডেটা রাখার জন্য অনেক রকম জিনিস আছে, কোনটা দ্রুত আর কোনটা ধীর।", "কম্পিউটারে উপাত্ত সংরক্ষণের জন্য নানা ধরনের মাধ্যম রয়েছে; এদের কোনোটি দ্রুতগতির এবং কোনোটি ধীরগতির।"),
             ("বিদ্যুৎ যখন তার দিয়ে যায় তখন তারটা একটু গরম হয়ে যায়।", "বিদ্যুৎ তারের মধ্য দিয়ে প্রবাহিত হলে তারটি কিছুটা উত্তপ্ত হয়।")]
    for src, out in legit:
        assert "R4.format" not in failed(run(q, out, input_text=src)), out        # the word-overlap version flagged 9 of the 20 reviewed pairs


def test_fixes_found_while_building_the_v5_pairs():
    from crag.normalize import split_sentences
    assert split_sentences("পার্থক্য নিম্নরূপ [১]:\n১। প্রথম বিষয় [১]।\n২। দ্বিতীয় বিষয় [১]।") == ["পার্থক্য নিম্নরূপ [১]:", "১। প্রথম বিষয় [১]।", "২। দ্বিতীয় বিষয় [১]।"]   # "১।" is a list marker
    src = [Strip("s", "প্রথম বিষয় এখানে আছে। দ্বিতীয় বিষয় এখানে আছে।")]
    assert verify_answer("১। প্রথম বিষয় এখানে আছে [১]।\n২। দ্বিতীয় বিষয় এখানে আছে [১]।", src).ok               # the list number is not a number missing from the source
    assert "R1.colloquial" not in failed(run("সংযোগ কী?", "সংযোগ করা যাচ্ছিল না, কারণ চার্জ ছিল না।"))        # "যাচ্ছিল" is formal
    assert "R1.colloquial" in failed(run("সংযোগ কী?", "সংযোগ আমি করছি।"))
    assert task_type("১০ বছরের শিশুকে বোঝান, বিদ্যুৎ কী?") == "explain" and task_type("গরু সম্পর্কে একটি বিস্তারিত অনুচ্ছেদ লিখুন।") == "paragraph"
    assert run("গরু সম্পর্কে একটি অনুচ্ছেদ লিখুন।", "গরু উপকারী প্রাণী। গরুর দুধ পুষ্টিকর। গরু ঘাস খায়। গরুকে যত্ন করতে হয়। গরু গ্রামে কাজে লাগে। তাই গরু গুরুত্বপূর্ণ।").all_pass


from crag.verifier import verify_answer  # noqa: E402  (used by the test above)


def test_a_list_lead_in_is_exempt_from_the_word_overlap_check_and_database_is_not_date():
    src = [Strip("s", "প্রথম বিষয় এখানে আছে। দ্বিতীয় বিষয় এখানে আছে। তৃতীয় বিষয় এখানে আছে।")]
    ok = verify_answer("সম্পূর্ণ অন্য শব্দে লেখা সূচনা বাক্য নিম্নরূপ [১]:\n১। প্রথম বিষয় এখানে আছে [১]।\n২। দ্বিতীয় বিষয় এখানে আছে [১]।", src)
    assert ok.ok and not ok.dropped, ok.dropped
    assert not verify_answer("সম্পূর্ণ অন্য শব্দে লেখা সূচনা বাক্য নিম্নরূপ [১]।", src).ok         # without the colon it is a claim and is checked
    from crag.style_score import discouraged_in
    assert discouraged_in("ডেটাবেসে তথ্য থাকে।") == [] and discouraged_in("পরীক্ষার ডেট এসেছে।") == ["ডেট"] and discouraged_in("ডেটার পরিমাণ বেশি।") == ["ডেটা"]

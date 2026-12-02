from crag.config import SYSTEM_PROMPT, Config
from crag.generator import build_direct_prompt, build_prompt, cut_at_stop, cut_junk, cut_loops, postprocess, trim_to_words
from crag.types import Strip
from crag.verifier import extractive_answer, verify_answer

from fakes import GOOD_ANSWER, KB1, FakeNLI

STRIP = [Strip("kb1", KB1.text, "verified")]


SYS = "<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n<|im_start|>user\n"


def test_prompt_is_the_v6_chatml_format():
    p = build_prompt("X কী?", [Strip("a", "প্রথম উৎস"), Strip("b", "দ্বিতীয় উৎস")])
    assert p == SYS + "উৎস:\n[১] প্রথম উৎস\n[২] দ্বিতীয় উৎস\n\nঅনুরোধ: X কী?<|im_end|>\n<|im_start|>assistant\n"
    assert build_prompt("X কী?", [Strip("a", "উৎস")], "নোট।").count("অনুরোধ: X কী? নোট।") == 1


def test_direct_prompt_with_and_without_input():
    assert build_direct_prompt("লিখুন", "") == SYS + "লিখুন<|im_end|>\n<|im_start|>assistant\n"
    assert "লিখুন\n\nআমার লেখা<|im_end|>" in build_direct_prompt("লিখুন", "আমার লেখা")


def test_loop_stop_and_length_helpers():
    assert cut_loops("ক বাক্য। খ বাক্য। ক বাক্য। গ বাক্য।") == "ক বাক্য। খ বাক্য।"
    assert cut_at_stop("উত্তর।<|im_end|> আরও") == "উত্তর।"
    assert trim_to_words("এক দুই তিন। চার পাঁচ ছয়। সাত আট নয়।", 6) == "এক দুই তিন। চার পাঁচ ছয়।"
    assert postprocess("বাক্য এক। বাক্য এক। বাক্য দুই।", Config(max_answer_words=50)) == "বাক্য এক।"


def test_supported_sentence_passes_lexical_checks():
    r = verify_answer(GOOD_ANSWER, STRIP)
    assert r.ok and r.mode == "lexical" and not r.dropped


def test_missing_citation_and_nonexistent_citation_are_dropped():
    plain = GOOD_ANSWER.replace(" [১]", "")
    assert "no citation" in verify_answer(plain, STRIP).dropped[0][1]
    assert any("does not exist" in x for x in verify_answer(GOOD_ANSWER.replace("১", "২"), STRIP).dropped[0][1])


def test_changed_number_is_dropped():
    strip = [Strip("n", "এই পদ্ধতিতে সাধারণত ২০০ জনের নমুনা নেওয়া হয়।")]
    ok = verify_answer("এই পদ্ধতিতে সাধারণত ২০০ জনের নমুনা নেওয়া হয় [১]।", strip)
    bad = verify_answer("এই পদ্ধতিতে সাধারণত ৩০০ জনের নমুনা নেওয়া হয় [১]।", strip)
    assert ok.ok and not bad.ok and "numbers not in the source" in bad.dropped[0][1][0]


def test_english_word_that_the_source_lacks_is_dropped():
    assert not verify_answer("স্তরায়িত নমুনায়ন হলো Stratified এমন পদ্ধতি [১]।", STRIP).ok


def test_repeated_sentence_is_dropped():
    r = verify_answer(GOOD_ANSWER + " " + GOOD_ANSWER, STRIP)
    assert len(r.kept) == 1 and "repeated sentence" in r.dropped[0][1]


def test_reversed_meaning_passes_words_but_nli_catches_it():
    strip = [Strip("a", "অ্যাসিড নীল লিটমাসকে লাল করে।")]
    reversed_answer = "অ্যাসিড লাল লিটমাসকে নীল করে [১]।"
    assert verify_answer(reversed_answer, strip).ok                                  # word overlap alone is blind to it (why a reranker is not enough)
    r = verify_answer(reversed_answer, strip, FakeNLI(contradict_words=["লাল লিটমাসকে"]))
    assert not r.ok and r.mode == "nli" and "meaning not supported" in r.dropped[0][1][0]


def test_nli_uses_the_english_original_as_premise_when_present():
    seen = {}

    class Spy:
        def probs(self, premise, hypothesis):
            seen["premise"] = premise
            return dict(entail=0.9, neutral=0.05, contradict=0.05)

    verify_answer(GOOD_ANSWER, [Strip("w", KB1.text, "web_pending", text_en="Stratified sampling divides the population into strata.")], Spy())
    assert seen["premise"].startswith("Stratified sampling")


def test_extractive_answer_quotes_the_best_source_sentence_with_citation():
    out = extractive_answer("স্তরায়িত নমুনায়ন কী?", STRIP)
    assert out.endswith("[১]") and out.startswith("স্তরায়িত নমুনায়ন হলো")
    assert extractive_answer("সম্পূর্ণ অন্য প্রশ্ন", STRIP) is None


def test_a_formula_that_the_source_does_not_contain_is_dropped():
    words_only = [Strip("a", "ভরবেগ হচ্ছে বস্তুর একটি ধর্ম বা ভর এবং গতির সাথে সম্পর্কিত।")]
    r = verify_answer("ভরবেগ = m × v [১]।", words_only)
    assert not r.ok and "formula symbols not in the source" in r.dropped[0][1][0]          # the words alone ('ভরবেগ') were enough before
    with_formula = [Strip("b", "ভরবেগ হলো ভর ও বেগের গুণফল, অর্থাৎ ভরবেগ = m × v।")]
    assert verify_answer("ভরবেগ হলো ভর ও বেগের গুণফল, অর্থাৎ ভরবেগ = m × v [১]।", with_formula).ok


def test_the_verifier_accepts_the_citation_placed_after_the_full_stop_the_way_the_model_was_trained():
    after = "স্তরায়িত নমুনায়ন হলো এমন পদ্ধতি, যেখানে জনসংখ্যাকে একাধিক স্তরে ভাগ করে প্রতিটি স্তর থেকে দৈবভাবে নমুনা নির্বাচন করা হয়। [১]"
    r = verify_answer(after, STRIP)
    assert r.ok and not r.dropped, r.dropped                      # before this fix: "no citation" (the marker was cut off as its own sentence)


def test_junk_after_the_end_of_the_turn_is_cut_but_clean_text_with_symbols_is_not():
    assert cut_junk("বলের একক নিউটন।\ufffd\n(egt)\n(egt)") == "বলের একক নিউটন।"                          # the stray marker the 06q adapter writes
    assert cut_junk("সংক্ষেপ করা হলো।\u0eaauser\nপ্রদত্ত") == "সংক্ষেপ করা হলো।"                              # a Lao character: a script that is not Bangla / Latin / Greek
    assert cut_junk("উত্তর [১]। беременнা সম্পর্কে প্রশ্ন") == "উত্তর [১]।"                                  # Cyrillic
    assert cut_junk("অ্যারে আছে [৩]।\u0627\u0644") == "অ্যারে আছে [৩]।"                                      # Arabic
    keep = "বৃত্তের ক্ষেত্রফল A = π r², কোণ θ = ৯০°, রোধ ১০ Ω, পানির সংকেত H₂O (pH ≈ 7) → নিরপেক্ষ। দূরত্ব = ৬০ × ৩ = ১৮০ কিমি।"
    assert cut_junk(keep) == keep and cut_junk("") == "" and cut_junk("TCP/IP হলো প্রোটোকল।") == "TCP/IP হলো প্রোটোকল।"
    assert postprocess("ঘনত্ব হলো ভর ও আয়তনের অনুপাত [১]।\ufffd\n(Initialized)\n(Initialized)", Config(max_answer_words=50)) == "ঘনত্ব হলো ভর ও আয়তনের অনুপাত [১]।"


def test_the_real_06q_outputs_are_recovered_by_the_guard():
    import json, os
    path = "/tmp/claude-1000/-home-rashedul-project-FYDP/956839f0-7013-4f94-b748-4e5622e58a79/scratchpad/res06q/results/stage2_qwen3_v6_chatml_from_noext/probe.json"
    if not os.path.exists(path):
        return                                                                       # the saved result file is not part of the repository
    items = json.load(open(path, encoding="utf-8"))["items"]
    cleaned = [cut_junk(i["output"]) for i in items]
    assert sum(len(c.split()) for c in cleaned) / len(cleaned) < 70 and not any("\ufffd" in c for c in cleaned)


def test_mixed_script_junk_and_unfinished_tail_are_cut():
    from crag.generator import clean_output, cut_mixed_script, end_at_sentence
    assert cut_mixed_script("ঘটনা ঘটে। zaিasবাংলা পরে") == "ঘটনা ঘটে।"                                    # Latin glued to Bangla is never a real word
    keep = "TCP/IP প্রোটোকলের জটিলতা O(log n) এবং BM25 স্কোর।"
    assert cut_mixed_script(keep) == keep                                                             # whole Latin terms stay
    assert end_at_sentence("প্রথম বাক্য। দ্বিতীয় যদিয়") == "প্রথম বাক্য।"                               # run-on tail without a full stop
    assert end_at_sentence("প্রথম বাক্য। [১] দ্বিতীয় যদিয়") == "প্রথম বাক্য। [১]"                       # the citation after the full stop stays
    assert end_at_sentence("কোনো দাঁড়ি নেই") == "কোনো দাঁড়ি নেই"                                        # no complete sentence: leave it
    assert clean_output("সঠিক উত্তর [১]।� junk") == "সঠিক উত্তর [১]।"
    assert clean_output("সঠিক বাক্য। শেষ নয়", finished=True) == "সঠিক বাক্য। শেষ নয়"


def test_a_word_repeated_in_a_row_is_cut_with_its_unfinished_sentence():
    from crag.generator import clean_output, cut_word_runs
    stuck = "প্রথম বাক্য সম্পূর্ণ হলো। ভর ও গতির " + "গতির " * 30
    assert cut_word_runs(stuck).endswith("গতির") and "গতির গতির" not in cut_word_runs(stuck)
    assert clean_output(stuck) == "প্রথম বাক্য সম্পূর্ণ হলো।"
    assert cut_word_runs("ভর ও বেগ, বেগ ও ভর, ভর ভর।") == "ভর ও বেগ, বেগ ও ভর, ভর ভর।"          # a short repeat is normal text


def test_a_foreign_script_glitch_inside_the_answer_triggers_one_retry_with_a_lower_repeat_penalty():
    from crag.generator import generate_guarded, glitch
    bad = "ত্বরণ বলের সঙ্গে স пропোশনাল এবং ভরের সঙ্গে অনুপাতিক।\ufffd user\nজঙ্ক"
    good = "ত্বরণ বলের সঙ্গে সমানুপাতিক এবং ভরের সঙ্গে ব্যস্তানুপাতিক।"
    assert glitch(bad) and not glitch(good) and not glitch("উত্তর শেষ।\ufffd user\nпопо")      # junk AFTER the end marker is not a glitch (cut_junk handles it)

    class LLM:
        def __init__(self, outs): self.outs, self.penalties = list(outs), []
        def generate(self, prompt, temperature, max_tokens, repeat_penalty):
            self.penalties.append(repeat_penalty); return self.outs.pop(0)
    m = LLM([bad, good]); assert generate_guarded(m, "p", 0.0, 100, 1.12) == good and m.penalties == [1.12, 1.05]
    m = LLM([bad, bad]); assert generate_guarded(m, "p", 0.0, 100, 1.12) == bad                  # still a glitch: the first answer is kept
    m = LLM([good]); assert generate_guarded(m, "p", 0.0, 100, 1.12) == good and m.penalties == [1.12]


def test_junk_glued_to_the_end_of_a_finished_sentence_does_not_eat_the_sentence():
    from crag.generator import clean_output, cut_mixed_script
    raw = "একটি সুষম মুদ্রা একবার ছুড়লে হেড পাওয়ার সম্ভাবনা ০.৫।.AbsoluteConstraints\nัดuser\nএই অনুচ্ছেদটি"
    assert clean_output(raw) == "একটি সুষম মুদ্রা একবার ছুড়লে হেড পাওয়ার সম্ভাবনা ০.৫।"                    # the final number and the full stop are kept
    two = "প্রথম বাক্য এখানে। দ্বিতীয় বাক্য ২০টি তুলনা প্রয়োজন।user\nজঙ্ক"
    assert clean_output(two) == "প্রথম বাক্য এখানে। দ্বিতীয় বাক্য ২০টি তুলনা প্রয়োজন।"                      # the second sentence is kept whole
    assert cut_mixed_script("সঠিক উত্তর হলো zaিasবাংলা বাকি") == "সঠিক উত্তর হলো"                           # run-on junk without a sentence end is still cut at the word

from crag.term_suggest import parse_terms


def test_valid_suggestion_is_kept_and_checked_in_code():
    en = "The compiler turns source code into machine code."
    raw = {"terms": [{"en": "compiler", "bn": "কম্পাইলার"}, {"en": "source code", "bn": "উৎস কোড"}]}
    assert parse_terms(raw, en, []) == [("compiler", "কম্পাইলার", []), ("source code", "উৎস কোড", [])]


def test_rejects_word_not_in_sentence_known_term_latin_bangla_and_long_terms():
    en = "A stack is a data structure."
    raw = {"terms": [{"en": "queue", "bn": "সারি"}, {"en": "stack", "bn": "স্ট্যাক"}, {"en": "data structure", "bn": "data কাঠামো"},
                     {"en": "structure", "bn": "এক দুই তিন চার পাঁচ"}]}
    assert parse_terms(raw, en, ["stack"]) == []


def test_bad_shapes_give_nothing():
    assert parse_terms({"terms": "x"}, "text", []) == [] and parse_terms(None, "text", []) == [] and parse_terms({"terms": [1, {"en": "a"}]}, "a b", []) == []

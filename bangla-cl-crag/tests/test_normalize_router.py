from crag.normalize import chunk, content_terms, latin_tokens, numbers_in, split_sentences, stem, to_bn_digits
from crag.router import route


def test_split_sentences_on_danda_and_question_mark():
    assert split_sentences("প্রথম বাক্য। দ্বিতীয় বাক্য কী? তৃতীয়।") == ["প্রথম বাক্য।", "দ্বিতীয় বাক্য কী?", "তৃতীয়।"]


def test_numbers_are_compared_across_bangla_and_english_digits():
    assert numbers_in("১২৩ এবং 123") == {"123"}
    assert numbers_in("১,০০০ জন") == {"1000"}
    assert to_bn_digits("12") == "১২"


def test_stem_and_content_terms_drop_question_words_and_stopwords():
    assert stem("জনসংখ্যাকে") == "জনসংখ্যা"
    assert content_terms("স্তরায়িত নমুনায়ন কী?", drop_question_words=True) == ["স্তরায়িত", "নমুনায়ন"]
    assert content_terms("এবং ও বা") == []


def test_latin_tokens_ignore_short_formula_letters():
    assert latin_tokens("F = ma এবং Newton ও TCP/IP") == ["Newton", "TCP"]      # 'IP' has two letters, 'F' and 'ma' are formula letters
    assert latin_tokens("F = ma") == []


def test_chunk_sizes():
    five = "".join(f"বাক্য নম্বর {i} এখানে আছে। " for i in range(5))
    six = "".join(f"বাক্য নম্বর {i} এখানে আছে। " for i in range(6))
    assert len(chunk(five)) == 1          # a short last chunk is merged into the previous one
    assert [len(split_sentences(c)) for c in chunk(six)] == [4, 2]


def test_router_qa_is_the_default():
    assert route("স্তরায়িত নমুনায়ন কী?")["kind"] == "qa"


def test_router_greeting_is_not_a_prefix_of_another_word():
    assert route("হ্যালো")["kind"] == "chat"
    assert route("হাইজেনবার্গের অনিশ্চয়তা নীতি কী?")["kind"] == "qa"      # 'হাই' must not match 'হাইজেনবার্গ'


def test_router_transform_splits_instruction_and_user_text():
    t = route("নিচের অনুচ্ছেদটি পুনর্লিখন করুন। আমরা ১০ জন গেছি।")
    assert t["kind"] == "document" and t["input"] == "আমরা ১০ জন গেছি।"
    assert route("নিচের লেখাটির সারসংক্ষেপ করুন। আমরা ১০ জন গেছি।")["kind"] == "transform"


def test_router_write_general_and_out_of_scope():
    assert route("বর্ষাকাল বিষয়ে একটি অনুচ্ছেদ লিখুন")["kind"] == "write"
    assert route("Write a C++ program to sort numbers")["kind"] == "general"
    assert route("ক্রিকেট বিশ্বকাপ কবে হবে?")["kind"] == "out_of_scope"


def test_ocr_sentence_ends_split_into_sentences():
    assert split_sentences("ভরবেগ হচ্ছে ভর ও বেগের গুণফল ৷ অর্থাৎ ভর বাড়লে ভরবেগ বাড়ে ॥ আরেকটি বাক্য।") == ["ভরবেগ হচ্ছে ভর ও বেগের গুণফল।", "অর্থাৎ ভর বাড়লে ভরবেগ বাড়ে।", "আরেকটি বাক্য।"]


def test_a_citation_after_the_full_stop_stays_with_its_sentence():
    assert split_sentences("সেট হলো সংগ্রহ। [১] ফাংশন হলো নিয়ম। [২][৩] তৃতীয় বাক্য [১]।") == ["সেট হলো সংগ্রহ। [১]", "ফাংশন হলো নিয়ম। [২][৩]", "তৃতীয় বাক্য [১]।"]


def test_document_route_layouts():
    en = "A stack follows the last-in, first-out principle. The element added most recently is the first one to be removed."
    t = route("নিচের ইংরেজি অনুচ্ছেদটি প্রমিত বাংলায় অনুবাদ করুন।\n\n" + en)
    assert t["kind"] == "document" and t["input"] == en and t["mode"] == "translate"
    t = route("পাঠ্য: " + en)                                       # label only
    assert t["kind"] == "document" and t["input"] == en
    t = route(en + " এটি প্রমিত একাডেমিক বাংলায় লিখুন।")             # instruction last
    assert t["kind"] == "document" and t["input"] == en
    t = route(en)                                                   # bare English document
    assert t["kind"] == "document" and t["mode"] == "translate"
    t = route("অনুচ্ছেদ: র‍্যাম হলো কম্পিউটারের টেম্পোরারি মেমোরি, কারেন্ট চলে গেলে ডাটা মুছে যায়। রমে ডাটা সেভ থাকে।")
    assert t["kind"] == "document" and t["mode"] == "rewrite"


def test_document_route_does_not_catch_other_requests():
    assert route("What is a stack?")["kind"] == "general"
    assert route("র‍্যাম কী?")["kind"] == "qa"
    assert route("বর্ষাকাল বিষয়ে একটি অনুচ্ছেদ লিখুন")["kind"] == "write"
    assert route("Write a Python function to sort a list")["kind"] == "general"


def test_extra_instruction_sentences_belong_to_the_instruction_not_the_text():
    en = "A relational database stores data in tables made up of rows and columns. Each table has a primary key that uniquely identifies every row."
    two = "নিচের ইংরেজি অনুচ্ছেদটি বাংলায় অনুবাদ করুন এবং পারিভাষিক শব্দগুলো প্রমিত বাংলায় লিখুন। মূল অর্থ অক্ষুণ্ণ রাখুন।"
    for q in (two + "\n\n" + en, two + " " + en):                                       # with and without a blank line
        t = route(q)
        assert t["kind"] == "document" and t["input"] == en and "মূল অর্থ অক্ষুণ্ণ রাখুন" in t["instruction"]

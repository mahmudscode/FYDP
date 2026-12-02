from crag.term_check import fix_terms, missing_terms

EN = "The left subtree contains keys. Insertion and deletion take O(log n) time. A node has at most two children."


def test_fix_depends_on_english_source():
    bn = "প্রতিটি নোডের সর্বোচ্ছ দুটি শিকড় থাকে। বাম উপশিকড়ে যোগ ও হালনাগাদ হয়।"
    out = fix_terms(bn, EN)
    assert "সর্বোচ্চ দুটি সন্তান" in out and "উপবৃক্ষে" in out and "অপসারণ" in out
    assert "দুটি শিকড়" in fix_terms("দুটি শিকড়", "A tree has two roots.")      # no 'child' in the source: left alone


def test_missing_terms():
    assert missing_terms("বাম উপবৃক্ষে যোগ ও অপসারণ", EN) == []
    assert missing_terms("বাম উপশাখায় যোগ ও বিলোপ", EN) == ["অপসারণ", "উপবৃক্ষ"]
    assert missing_terms("কিছু", "No technical words.") == []

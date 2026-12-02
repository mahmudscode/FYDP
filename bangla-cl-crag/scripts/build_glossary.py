"""Builds kb/terms_expected.tsv (the expected-term list) and the generated block of kb/term_fixes.tsv.   python scripts/build_glossary.py

DRAFT: written by Claude (2026-11-26; seven preferred forms switched to the spelling the NCTB textbooks use most, by corpus counts, 2026-11-27) from general knowledge and from the term pairs found in the NCTB textbooks (reports/term_pairs_nctb.tsv).
EVERY ENTRY NEEDS A PERSON TO CHECK IT: a wrong "preferred" term makes the system push a wrong word into a translation. Edit this file, run it again.
Where the Bangla world uses several forms (ডেটাবেস / ডাটাবেজ) the first is the preferred one and the others are accepted: the writer is not asked again when it used an accepted form.
Ambiguous English words are left out on purpose (base, current, table, set, work, power, element, solution, partition, area, sum): forcing one Bangla term would often be wrong.

What the system does with these (crag/term_check.py, crag/pipeline.py, document route with an English text):
  1. the terms found in the text go into the writer's instruction ("পরিভাষা: hypotenuse = অতিভুজ; ...")
  2. if the translation lacks a term (preferred or accepted form), the writer is asked once more, naming the missing terms
  3. known wrong words are repaired afterwards (the FIXES below), and a still missing term is flagged `term_missing`
"""
import os
import re

KB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kb")

# (English, preferred Bangla, accepted alternatives separated by |)
TERMS = """
# ---- computer science
algorithm|অ্যালগরিদম|অ্যালগোরিদম|এলগরিদম
data structure|ডেটা স্ট্রাকচার|ডাটা স্ট্রাকচার|উপাত্ত কাঠামো|উপাত্ত সংগঠন|তথ্য কাঠামো
stack|স্ট্যাক|স্ট্যাক
queue|কিউ|সারি
linked list|লিঙ্কড লিস্ট|লিংকড লিস্ট|সংযুক্ত তালিকা
array|অ্যারে|অ্যারে
binary search|বাইনারি সার্চ|বাইনারি অনুসন্ধান|দ্বিমিক অনুসন্ধান|দ্বিভাজন অনুসন্ধান
sorted list|সজ্জিত তালিকা|সাজানো তালিকা|ক্রমানুসারে সাজানো
time complexity|সময় জটিলতা|সময়ের জটিলতা|টাইম কমপ্লেক্সিটি
database|ডেটাবেজ|ডেটাবেস|ডাটাবেস|ডাটাবেজ
relational database|রিলেশনাল ডেটাবেজ|রিলেশনাল ডেটাবেস|রিলেশনাল ডাটাবেস|রিলেশনাল ডাটাবেজ|সম্পর্কিত ডেটাবেস
primary key|প্রাইমারি কী|মূল কী|প্রাথমিক কী
foreign key|ফরেন কী|বহিঃস্থ কী|বিদেশি কী|বিদেশী কী
quer(?:y|ies)|কুয়েরি|কোয়েরি|প্রশ্নবাক্য
SQL|এসকিউএল|এস কিউ এল|SQL
operating system|অপারেটিং সিস্টেম|পরিচালন ব্যবস্থা
computer network|কম্পিউটার নেটওয়ার্ক|কম্পিউটার নেটওয়ার্কিং
protocol|প্রোটোকল|প্রটোকল
IP address|আইপি অ্যাড্রেস|আইপি ঠিকানা|আইপি এড্রেস
domain name system|ডোমেইন নেম সিস্টেম|ডোমেন নেম সিস্টেম|ডোমেইন নাম সিস্টেম|ডিএনএস
hash|হ্যাশ|হ্যাশ
blockchain|ব্লকচেইন|ব্লক চেইন
cryptography|ক্রিপ্টোগ্রাফি|গুপ্তলিখন|তথ্যগুপ্তিবিদ্যা
encryption|এনক্রিপশন|সংকেতায়ন|এনক্রিপ্ট
machine learning|মেশিন লার্নিং|যন্ত্র শিখন|যন্ত্র শিক্ষণ|যান্ত্রিক শিখন
artificial intelligence|কৃত্রিম বুদ্ধিমত্তা|কৃত্রিম বুদ্ধি
neural network|নিউরাল নেটওয়ার্ক|স্নায়ুজাল|স্নায়বীয় জালতন্ত্র|স্নায়বিক নেটওয়ার্ক
neurons?|নিউরন|স্নায়ুকোষ
compiler|কম্পাইলার|কম্পাইলার
programming language|প্রোগ্রামিং ভাষা|প্রোগ্রামিং ল্যাঙ্গুয়েজ
variable|চলক|ভেরিয়েবল
processor|প্রসেসর|সিপিইউ
internet|ইন্টারনেট|ইন্টারনেট
server|সার্ভার|সার্ভার
web browser|ওয়েব ব্রাউজার|ব্রাউজার
# ---- physics
acceleration|ত্বরণ|ত্বরণ
velocity|বেগ|গতিবেগ|দ্রুতি
speed|দ্রুতি|গতিবেগ|বেগ
net force|লব্ধি বল|নিট বল|মোট বল
force|বল|বল
mass|ভর|ভর
momentum|ভরবেগ|ভরবেগ
directly proportional|সমানুপাতিক|সমানুপাতে|সরাসরি সমানুপাতিক
inversely proportional|ব্যস্তানুপাতিক|ব্যস্তানুপাতে|ব্যস্ত অনুপাতে
second law|দ্বিতীয় সূত্র|দ্বিতীয় সূত্রটি
laws? of motion|গতিসূত্র|গতির সূত্র|গতি সূত্র
kinetic energy|গতিশক্তি|গতীয় শক্তি
potential energy|স্থিতিশক্তি|বিভব শক্তি
energy|শক্তি|শক্তি
electric current|তড়িৎ প্রবাহ|বিদ্যুৎ প্রবাহ|তড়িৎপ্রবাহ|বৈদ্যুতিক প্রবাহ
voltage|ভোল্টেজ|বিভব পার্থক্য|বিভবান্তর
resistance|রোধ|রোধ
conductor|পরিবাহী|পরিবাহক
ohm['’]?s law|ওহমের সূত্র|ওমের সূত্র|ওহমের নিয়ম
electron|ইলেকট্রন|ইলেক্ট্রন
proton|প্রোটন|প্রোটন
neutron|নিউট্রন|নিউট্রন
atom|পরমাণু|অ্যাটম
nucleus|নিউক্লিয়াস|কেন্দ্রক
wave|তরঙ্গ|ঢেউ
frequency|কম্পাঙ্ক|ফ্রিকোয়েন্সি
wavelength|তরঙ্গদৈর্ঘ্য|তরঙ্গ দৈর্ঘ্য
reflection|প্রতিফলন|প্রতিফলন
refraction|প্রতিসরণ|প্রতিসরণ
temperature|তাপমাত্রা|তাপমাত্রা
gravity|অভিকর্ষ|মহাকর্ষ|অভিকর্ষজ
constant velocity|সমবেগ|ধ্রুব বেগ|ধ্রুব গতি|সমদ্রুতি
at rest|স্থির|স্থিতিশীল|স্থির অবস্থায়
# ---- chemistry and biology
acid|অ্যাসিড|এসিড|অম্ল
acidic|অম্লীয়|অ্যাসিডিক|এসিডিক|অম্লধর্মী|অম্ল ধর্মী
alkaline|ক্ষারীয়|ক্ষারধর্মী|ক্ষারকীয়
neutral|নিরপেক্ষ|প্রশম
pH|পিএইচ|pH|পি এইচ
solvent|দ্রাবক|দ্রাবক
solute|দ্রাব|দ্রব
ionic bond|আয়নিক বন্ধন|আয়নিক|তড়িৎযোজী বন্ধন
covalent bond|সমযোজী বন্ধন|সমযোজী|কোভ্যালেন্ট বন্ধন
ions?|আয়ন|আয়ন
molecule|অণু|অণু
catalyst|প্রভাবক|অনুঘটক
oxidation|জারণ|জারন
photosynthesis|সালোকসংশ্লেষণ|আলোকসংশ্লেষণ|সালোক সংশ্লেষণ
chlorophyll|ক্লোরোফিল|পত্রহরিৎ
chloroplast|ক্লোরোপ্লাস্ট|ক্লোরোপ্লাস্টিড
glucose|গ্লুকোজ|গ্লুকোজ
carbon dioxide|কার্বন ডাইঅক্সাইড|কার্বন-ডাই-অক্সাইড|কার্বন ডাই অক্সাইড
oxygen|অক্সিজেন|অক্সিজেন
periodic table|পর্যায় সারণি|পর্যায় সারণী|পর্যায়সারণি
atomic number|পারমাণবিক সংখ্যা|পরমাণু ক্রমাঙ্ক
# ---- mathematics
hypotenuse|অতিভুজ|অতিভুজ
right[\\s-]*angled triangle|সমকোণী ত্রিভুজ|সমকোণী ত্রিভুজে
pythagorean theorem|পিথাগোরাসের উপপাদ্য|পীথাগোরাসের উপপাদ্য|পিথাগোরাস উপপাদ্য|পিথাগোরীয় উপপাদ্য
theorem|উপপাদ্য|উপপাদ্য
probability|সম্ভাবনা|সম্ভাব্যতা
fair coin|নিরপেক্ষ মুদ্রা|সুষম মুদ্রা|সুষম কয়েন|সুষম টাকা
prime numbers?|মৌলিক সংখ্যা|মৌলিক
integers?|পূর্ণসংখ্যা|পূর্ণ সংখ্যা
fractions?|ভগ্নাংশ|ভগ্নাংশ
equations?|সমীকরণ|সমীকরণ
derivatives?|অন্তরজ|অন্তরক|অন্তরকলজ|ডেরিভেটিভ
integral|যোগজ|সমাকলন|ইন্টিগ্রাল
matrix|ম্যাট্রিক্স|ম্যাট্রিক্স
circle|বৃত্ত|বৃত্ত
radius|ব্যাসার্ধ|ব্যাসার্ধ
circumference|পরিধি|পরিধি
triangle|ত্রিভুজ|ত্রিভুজ
# ---- history
battle of plassey|পলাশীর যুদ্ধ|পলাশির যুদ্ধ|পলাশী যুদ্ধ
plassey|পলাশী|পলাশির|পলাশীর
east india company|ইস্ট ইন্ডিয়া কোম্পানি|ইস্ট ইন্ডিয়া কোম্পানী|ইস্ট ইন্ডিয়া কম্পানি
nawab|নবাব|নওয়াব
siraj[\\s-]*ud[\\s-]*daul(?:ah|a)|সিরাজউদ্দৌলা|সিরাজ-উদ-দৌলা|সিরাজ উদ্দৌলা|সিরাজদ্দৌলা|সিরাজ-উদ-দৌলা
language movement|ভাষা আন্দোলন|ভাষা-আন্দোলন
state language|রাষ্ট্রভাষা|রাষ্ট্র ভাষা
east pakistan|পূর্ব পাকিস্তান|পূর্ব-পাকিস্তান
liberation war|মুক্তিযুদ্ধ|স্বাধীনতা যুদ্ধ|স্বাধীনতাযুদ্ধ
independence|স্বাধীনতা|স্বাধীনতা
mughal|মুঘল|মোগল
bangabandhu|বঙ্গবন্ধু|বঙ্গবন্ধু
victory day|বিজয় দিবস|বিজয়দিবস
constitution|সংবিধান|সংবিধান
colonial|ঔপনিবেশিক|ঔপনিবেশিক
martyrs?|শহীদ|শহীদ
british rule|ব্রিটিশ শাসন|ব্রিটিশ শাসনামল
dhaka|ঢাকা|ঢাকা
"""

# wrong word -> right word, optionally only when the English text matches. Observed in the first evaluation (2026-11-26): transliterations and wrong words.
FIXES = """
ফটোসিনথেসিস\tসালোকসংশ্লেষণ\tphotosynthesis
হাইপোটেনিউস\tঅতিভুজ\thypotenuse
হাইপোটেনুজ\tঅতিভুজ\thypotenuse
প্লাসেই যুদ্ধ\tপলাশীর যুদ্ধ\tplassey
প্লাসেই\tপলাশী\tplassey
প্লাসি\tপলাশী\tplassey
বাংলাদেশের নওয়াব\tবাংলার নবাব\tnawab
রাজধানী ভাষা\tরাষ্ট্রভাষা\tstate language
আইএসকিউএল\tএসকিউএল\t\\bSQL\\b
বহিরঙ্গ কী\tফরেন কী\tforeign key
উপদ্রবহীন\tনিরপেক্ষ\tneutral
আর্দ্র বা ক্ষারমূলক\tঅম্লীয় বা ক্ষারীয়\tacidic
টেবল\tটেবিল
"""
BEGIN, END = "# --- generated by scripts/build_glossary.py (draft, needs review) ---", "# --- end generated ---"


def regex_for(en):
    if any(ch in en for ch in "\\()?[|") :
        body = en                                              # already a regex
    else:
        body = r"[\s-]+".join(re.escape(w) for w in en.split()) + (r"(?:s|es)?" if not en.endswith("s") else "")
    return r"\b" + body + r"\b"


def main():
    head = ["# Document route: english-regex<TAB>preferred formal Bangla term<TAB>accepted alternatives separated by | (optional).",
            "# If the user's English text matches, the term goes into the writer's instruction; if the translation uses neither the preferred term nor an alternative,",
            "# the writer is asked once more, and a term that is still missing gives the flag term_missing (a warning, not a block).",
            "# The block below the first five lines is generated by scripts/build_glossary.py: edit that script, not this block. DRAFT: needs a human review.",
            r"\bdeletion\b" + "\tঅপসারণ", r"\bsubtree\b" + "\tউপবৃক্ষ", r"\bparameters?\b" + "\tপরামিতি", r"\bpredict(ion|ions|s)?\b" + "\tপূর্বাভাস", r"\bsearch tree\b" + "\tঅনুসন্ধান বৃক্ষ",
            BEGIN]
    rows, n = [], 0
    for line in TERMS.strip().splitlines():
        if line.startswith("#") or not line.strip():
            if line.startswith("#"):
                rows.append(line)
            continue
        # the English part (ASCII, maybe a regex that holds |) ends at the first | that is followed by a Bangla letter; then: preferred | alternative | alternative ...
        cut = next(i for i, ch in enumerate(line) if ch == "|" and i + 1 < len(line) and ord(line[i + 1]) > 127)
        en, rest = line[:cut], line[cut + 1:].split("|")
        bn, alts = rest[0], rest[1:]
        rows.append(f"{regex_for(en)}\t{bn}\t{'|'.join(a for a in alts if a)}")
        n += 1
    open(os.path.join(KB, "terms_expected.tsv"), "w", encoding="utf-8").write("\n".join(head + rows + [END]) + "\n")
    path = os.path.join(KB, "term_fixes.tsv")
    cur = open(path, encoding="utf-8").read()
    cur = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n?", "", cur, flags=re.S)
    cur = cur.rstrip("\n") + "\n" + BEGIN + "\n" + FIXES.strip("\n") + "\n" + END + "\n"
    open(path, "w", encoding="utf-8").write(cur)
    print(f"terms_expected.tsv: {n} entries; term_fixes.tsv: {len(FIXES.strip().splitlines())} generated repairs")


if __name__ == "__main__":
    main()

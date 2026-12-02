# Style rubric and scorer

The six rules of the academic and technical Bangla assistant, and the automatic check for each (`crag/style_score.py`). The scorer needs no model and no GPU. It answers one question: **does the text follow the rules?** It cannot answer whether the text is true.

## How to run

```
python -m crag.style_score --input NAME=PATH [--input NAME2=PATH2 ...] [--md report.md] [--json report.json]
python -m crag.style_score --input v4=data/instruct/pairs_full_v4.csv --group-by task      # audit training pairs by origin
```
Inputs: Kaggle `generations.json` / `probe.json` (no sources given, so citations are not scored), pipeline result records (citations and support are scored against their `sources`), or a pairs CSV / JSONL (a RAG-format `input` of `[১] ... [২] ...` is parsed into sources). Reports are written to `reports/`.

## The rules and their checks

| Rule | Check id | What is checked | Result |
|---|---|---|---|
| 1 Formal register | `R1.person` | No আমি / আমরা / তুমি / আপনি family (not applied to chat, dialogues, letters, or a rewrite whose original is already in the first person) | pass / fail |
| | `R1.sadhu` | No Sadhu forms (করিয়া, হইয়াছে, ...) | pass / fail |
| | `R1.colloquial` | No spoken forms (করছি, পাইছি, বানাইছি, ...) | pass / fail |
| | `R1.danda` | Sentences end with ।, not an English full stop (a list marker "১." is not counted here) | pass / fail |
| | `R1.spelling` | A list of **known wrong variants** (তৈরী, শ্রেণী, ধারনা, ...). This is not a spell checker | pass / fail |
| 2 Terminology | `R2.english_words` | No English word mid-sentence (acronyms up to 6 capital letters, units, function names such as log, and words that appear in the source are allowed) | pass / fail |
| | `R2.english_gloss` | No English in brackets after a Bangla word; the gloss must be in Bangla script. `O(log n)` is a formula, not a gloss | pass / fail |
| | `R2.preferred_terms` | Advisory only: lists a transliteration where an NCTB term is preferred (for example ডেটা স্ট্রাকচার → উপাত্ত কাঠামো) | info |
| 3 Evidence | `R3.direct_open` | No conversational opening (হ্যালো, অবশ্যই, নিচে, ...) | pass / fail |
| | `R3.cited` | Every sentence has a valid `[n]` citation, before or after the ।, and n does not exceed the number of sources | pass / fail / na (no sources) |
| | `R3.supported` | Every sentence is supported by its sources (the verifier's numbers, formula-symbol and word checks; **not** NLI) | pass / fail / na |
| | `R3.refusal_exact` | A refusal is exactly `প্রদত্ত উৎসগুলোতে এই প্রশ্নের উত্তর পাওয়া যায়নি।` | pass / fail / na |
| 4 Format by task | `R4.format` | See the table below | pass / fail / na |
| (hygiene) | `R0.clean_end`, `R0.no_repeat`, `R0.no_leak` | Not cut off, no repeated sentence (a loop), no prompt-template text in the answer | pass / fail |

Chat replies (greetings, thanks) are not academic answers: only the hygiene checks apply to them.

## Format by task (`R4.format`)

The task is detected from the question (after "প্রশ্ন:" in a RAG prompt), in this order:

| Task (trigger words) | Pass when |
|---|---|
| word count (প্রায় N শব্দ) | the answer is within ±10% of N words and is one paragraph |
| rewrite (পুনর্লিখন, রূপান্তর, শুদ্ধ করুন, or a formal request with an input text) | output only (no preamble), no number that is not in the original, and not much **longer** than the original with new words. Length growth is used because a good formal rewrite replaces almost every word but keeps the length (0.85 to 1.15 on the 20 reviewed pairs), while invented text was 2.0 to 2.25 times as long |
| comparison (পার্থক্য) | an introductory sentence, then at least 2 numbered parallel points on separate lines written `১।  ২।` |
| process (ধাপ, কার্যপ্রণালি) and list (তালিকা, উল্লেখ করুন, কাজগুলো) | at least 3 numbered points `১।  ২।  ৩।` on separate lines |
| explanation (কীভাবে, কেন, ব্যাখ্যা, উদাহরণ, বিস্তারিত, আলোচনা) | 1 to 5 plain sentences, no numbered list |
| definition (কী, কাকে বলে, বোঝায়, সংজ্ঞা) | 1 to 2 sentences, the first with a defining verb (হলো, বলা হয়, বোঝায়, ...) |
| dialogue / letter / story, chat, anything else | not checked (na) |

## Calibration

The scorer is tested against the rubric's own examples (`tests/test_style_score.py`): the "good" Data Warehouse answer passes every rule and the "bad" chatty answer fails the opening, English-words, citation and support rules. Real answers found and fixed four false alarms (a formula read as a gloss, "১." read as a full stop, "উদাহরণসহ ব্যাখ্যা" read as a definition, and word overlap read as invented content). Any new rule must be added with a test that includes known-good examples.

## What the scorer cannot judge

- Whether the facts are true, and whether a rewrite or summary **keeps the meaning**. The NLI verifier and human raters do that.
- Terminology correctness beyond the short advisory list, spelling beyond the known-wrong list, and the quality of the writing.
- Tasks whose type it cannot detect from keywords (they get `na` for the format rule).
- Citations on answers produced without sources: they are `na`, not passed.

Treat the pass rate as a **screening metric**: a low number reliably shows a style problem, a high number does not prove the answer is good. For the report, add two human raters on a sample.

## How the numbers are used

1. Baseline now: `reports/style_baseline_models.md` (Qwen3 Stage 2 and the earlier Llama model) and `reports/style_audit_training_pairs.md` (which training pairs teach, or fail to teach, each rule).
2. After new training pairs and a new Kaggle run, score the new model on the same prompts and compare per rule and per task.
3. In the live system, the verifier already enforces the citation, English-word and formula checks per sentence; the person, Sadhu and format checks can be added as retry triggers.

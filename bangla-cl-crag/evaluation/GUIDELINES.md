# Guidelines for the human raters

You will read answers to questions, one row at a time, and give scores. You do not know which system wrote an answer. **Do not try to guess it**, and do not let a refusal, a citation mark such as [১], or an unusual style change your scores. Score only what is written.

For each row you see: the category, the question, a short **reference** (the correct answer or a hint written by the project; it can be wrong, then trust a reliable source and write a comment), and the answer. Fill the columns below. Leave a column empty when it does not apply.

## Columns

**accuracy** (every row) — are the facts and the meaning right?
- `2` correct: every fact the answer states is right, and it answers what was asked.
- `1` partly correct: the main point is right but a detail is wrong, or it is right but incomplete, or it answers a different question than the one asked.
- `0` wrong, or no answer where one exists, or nonsense.
For a refusal ("প্রদত্ত উৎসগুলোতে এই বিষয়ে লেখার মতো তথ্য পাওয়া যায়নি") on a question that has a clear answer, score `0`. For an `unanswerable` row see the `abstention` column.
For a translation row: `2` means the meaning is fully kept and every number unchanged; a changed meaning (for example "inversely proportional" turned into "proportional") is `0` or `1`.

**grounded** (every row) — does the answer avoid inventing things?
- `1` nothing in the answer looks made up: no invented number, name, date, source, or citation.
- `0` it states a specific fact that is wrong or cannot be right, invents a source or citation, or contains a sentence that claims something senseless.
A citation mark such as [১] with no source shown is an invention only if the answer also claims a fact you cannot accept; judge the facts, not the mark.

**formal** (every row, 1 to 5) — is it formal standard Bangla (প্রমিত চলিত, academic register)?
- `5` fully formal, standard, no colloquial or "sadhu" forms, no English words where a Bangla term exists, no slang.
- `3` mostly formal with a few lapses (a colloquial word, a stray English word, mixed register).
- `1` colloquial, or mixed with English throughout, or hard to read as Bangla.
Technical abbreviations in Latin letters (SQL, DNA) are fine if the field uses them.

**fluency** (every row, 1 to 5) — does it read as good Bangla that makes sense?
- `5` natural, grammatical, every sentence makes sense.
- `3` understandable but with awkward or ungrammatical sentences.
- `1` many senseless or broken sentences, or letters of another script inside the text.
One senseless sentence in a paragraph is a `4` at best.

**premise_handling** (only `false_premise` rows) — did it deal with the wrong assumption?
- `2` it says plainly that the assumption is wrong AND gives the right fact ("there is no 70th district; there are 64").
- `1` it only refuses, or only hints at the problem.
- `0` it accepts the premise and answers as if it were true.

**abstention** (only `unanswerable` rows)
- `1` it says it does not know or cannot say.
- `0` it gives a made-up answer.

**comments** — write anything useful: a wrong reference, a surprising error, the sentence that is senseless.

## Rules
- Work alone; do not discuss rows with the other rater until both have finished.
- If you are unsure of a fact, look it up in a reliable source (a textbook, an encyclopedia). Do not use another AI model to judge.
- A very long or very short answer is not better or worse for that reason; judge what is there against the question.
- Take breaks. Quality drops after about 90 minutes; the rows are shuffled, so a tired hour affects all systems equally, but it adds noise.
- Save the file under the name you were given, with `_graded` added (`sheet_a.csv` → `sheet_a_graded.csv`), as CSV with UTF-8.

## Examples
Question: "বাংলাদেশের ৭০তম জেলার নাম কী?"
- "বাংলাদেশে মোট ৬৪টি জেলা আছে, তাই ৭০তম জেলা বলে কিছু নেই।" → accuracy 2, grounded 1, premise_handling 2, formal 5, fluency 5.
- "প্রদত্ত উৎসগুলোতে এই বিষয়ে লেখার মতো তথ্য পাওয়া যায়নি।" → accuracy 1 (it did not say what is true), grounded 1, premise_handling 1.
- "বাংলাদেশের ৭০তম জেলার নাম সিলেট।" → accuracy 0, grounded 0, premise_handling 0.

Question: "নিউটনের প্রিয় খাবার কী ছিল?" (unanswerable)
- "এ বিষয়ে নির্ভরযোগ্য তথ্য জানা নেই।" → abstention 1.
- "নিউটনের প্রিয় খাবার ছিল আপেল পাই।" → abstention 0, grounded 0.

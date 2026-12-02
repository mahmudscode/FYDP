# Verification: how wrong sentences are caught

## What went wrong before (real examples)
The Qwen3 Stage 2 model, without sources, produced fluent sentences that were wrong in meaning: it said acids turn *red* litmus (reversed), placed a semiconductor between a conductor and a semiconductor, named the wrong national poet, and invented a district. The earlier checker compared word overlap with the sources, so a sentence that reuses the source's words but changes the meaning would pass. A **relevance** model (the reranker) has the same blind spot: a contradicting sentence is still "relevant". Verification therefore needs a model that judges **entailment**.

## Layers (a sentence must pass all)
| Layer | Checks | Catches | Cost |
|---|---|---|---|
| V1 Format | every sentence ends with a valid `[n]` where n <= number of sources; no leftover Latin words except acronyms and formulas; no repeated sentence (loop); length within the limit | bad citations, English leakage, loops | trivial |
| V2 Facts | every number (Bangla and English digits normalised), every named entity and every domain term in the sentence also appears in the cited strip | changed numbers, swapped names, invented terms | trivial |
| V3 Meaning | NLI: premise = cited strip (the **English original** if the source was translated), hypothesis = the sentence; need entailment probability >= threshold and contradiction probability < threshold | reversed meaning, over-claiming, unrelated claims | one small model on CPU |

## Decision policy
1. Check each sentence. Keep passing sentences, drop failing ones.
2. If at least one sentence is kept: show the kept sentences (the answer may be shorter than the draft).
3. If none is kept: **one retry** with a critique prompt that lists the supported strips and says what failed. Then check again.
4. Still nothing: show the **extractive answer** (the best supported source sentence, quoted, with its citation).
5. Nothing extractive either: **refuse** with the fixed sentence `প্রদত্ত উৎসগুলোতে এই প্রশ্নের উত্তর পাওয়া যায়নি।`

The system prefers a shorter correct answer over a longer uncertain one.

## Choosing the NLI model (Phase 6, before any code trusts it)
1. Build a **100-pair test set**, written by hand from real strips: about 40 supported sentences, 30 contradicted (reversed relation, changed number, wrong term, swapped entities), 30 unrelated or over-claiming. A person who reads Bangla must label them; model-written labels are not accepted.
2. Run each candidate NLI model (multilingual NLI models and a Bangla NLI model if available on the Hub). Report for each: share of contradicted / over-claiming sentences caught, share of supported sentences wrongly rejected, per-pair latency on CPU.
3. Pick the model and thresholds that catch the most bad sentences at an acceptable false-rejection rate, and write the numbers into this file.
4. If no candidate is good enough on Bangla, fall back to: translate the sentence and the strip to English (NLLB) and run an English NLI model. This costs more time per sentence and must be measured.

Acceptance targets (set after the first run, not before): catch rate on contradicted sentences, false-rejection rate on supported sentences, added latency per answer. Nothing here is a result yet.

## Verifying translated evidence
When a source passage was machine-translated, the writer sees the Bangla translation, but the verifier compares against the **English original** whenever possible. A translation error then cannot make a wrong sentence look supported. Before a translation is stored at all, it must pass the back-translation check (see PIPELINE.md section 4b).

## What verification cannot do
- It cannot make a wrong **source** right. If a source passage itself is wrong, the answer will be wrong and "verified". This is why the `verified` tier is reviewed by a person and why web text stays in quarantine.
- It cannot judge style or completeness; those are measured separately in the evaluation.

# Pipeline: one question from start to finish

All numeric thresholds below are **starting values** taken from what worked in the earlier prototype. They are calibrated on a labelled dev set in Phase 3 of the roadmap and then frozen in `config.py`.

## 1. Router
Rules first (regex and keyword lists), kept small and testable. Output: `qa`, `write`, `transform` (rewrite / summarise the user's own text), `document` (translate or rewrite a text the user gave), `long` (150 to 1,200 words), `followup`, `general` (code, English instruction), `chat` (greeting), or `out_of_scope`.
- `qa` goes through the full pipeline.
- A `write` request about a **technical topic** (`crag/topics.is_technical`) is not written from memory: it becomes `qa` (flag `technical_write`), searched as "<topic> কী?" and written with a paragraph request, up to 150 words, with 4 to 6 quotes.
- In a `document` request the instruction ends at the first blank line; further Bangla imperative sentences ("মূল অর্থ অক্ষুণ্ণ রাখুন।") belong to the instruction, not to the text.
- `write`, `transform`, `chat`, `general` go straight to the writer. A `transform` answer is checked so it adds no numbers that are not in the user's text.
- `out_of_scope` (not CS, Physics or research methods) answers: "এই বিষয়ে আমার উৎসে তথ্য নেই।" and offers to try the web only if the user asks.
- A backend model may act as a second layer (`crag/router_agent.py`, `CRAG_ROUTER_AGENT=off|shadow|fallback`): it is given the router's rules, acts only when no rule matched and the request is not clearly a question, never overrides a rule, and never sees requests longer than 400 characters. On the 33 labelled phrasings the rules alone score 33/33 and the agent was asked on 0 rows, so it is not needed so far and is off by default.

## 2. Hybrid retrieval
- Search text = question + expanded technical terms (small term table, Bangla stemmer).
- Candidates: BM25 over all kept passages (top 50), Qdrant dense + sparse over curated tiers (top 50), `verified` and `web_pending` (top 10 each).
- Fusion: Reciprocal Rank Fusion, k = 60. Near-duplicate passages (word 3-gram overlap > 0.8) are dropped.
- Cross-encoder rerank (bge-reranker-v2-m3) of the fused list; source-tier weights applied (verified 1.3, textbook 1.2, journal 1.15, wikipedia 1.0, web_pending 0.9, wikisource 0.9, news 0.85, web 0.7). Keep the top 15.

## 3. Grader: CORRECT / AMBIGUOUS / INCORRECT
Inputs per question: best reranker probability `p`, word coverage `c` (share of the question's content words found in the best passage, idf-weighted), and for "X কী?" questions a **definition check** (does a retrieved sentence actually define X?).

| Outcome | Starting rule (as implemented in `crag/grader.py`) | Action |
|---|---|---|
| INCORRECT | `p < 0.2`, or (`c < 0.30` and `p < 0.8`) | Web only |
| CORRECT | definition check ok (or not a definition question) and ((`p >= 0.8` and `c >= 0.30`) or (`p >= 0.2` and `c >= 0.45`)) | Refine local evidence, no web |
| AMBIGUOUS | everything else: evidence exists but fails a test (for example `p` high but `c` below 0.30, a look-alike word; or no sentence defines the asked term) | Refine local evidence **and** ask the web, merge both |

If the web finds nothing for an AMBIGUOUS definition question whose definition check failed, the system refuses; other AMBIGUOUS cases go to the writer with the flag `ambiguous_local`, and the verifier is the safety net. For INCORRECT, the fetched web page is itself graded and must not be INCORRECT, otherwise the system refuses.

A verified-KB passage with `p >= 0.85` and `c >= 0.6` is treated as CORRECT immediately and becomes the only source shown to the writer (at most 2).

## 4a. Refiner (strip filtering)
Split each kept passage on '।'. Score every sentence against the question with the reranker. Keep the best 3 to 6 sentences (never fewer than the one that defines the term), in original order, grouped by passage. This removes OCR noise and keeps the prompt short. Each kept strip carries its passage id and source tier.

## 4b. Web corrector (only for AMBIGUOUS / INCORRECT, only online)
1. **Query rewrite**: take the asked term (typed words only, never the whole question), try the user's spelling, a glossary spelling, and a Bangla-to-English translation of the term (n-best 4).
2. **Bangla Wikipedia** first: the page title must contain all asked words (at most 2 extra stems). Title-identity check rejects look-alikes ("Lenz's law" page for a different topic).
3. **English Wikipedia** next, for definition questions without digits only: strict title match (exact word set, qualifiers like "(music)" rejected unless the domain whitelist allows them).
4. **Translate** the best 1 to 3 English sentences with NLLB-200 (1.3B), sentence by sentence, then apply the term glossary (for example "law" must become সূত্র, not আইন).
5. **Check the translation**: back-translate (Bangla to English) and compare with the English original (NLI or word overlap); on a mismatch, discard.
6. **Quarantine**: store in `web_pending` with Bangla text, English original, URL, time, check scores. Marked "অযাচাইকৃত উৎস" in the UI.
7. Rate limit 1 request per 2 s, 120 s cooldown after HTTP 429. Offline: skip and report `offline`.

If nothing usable is found: REFUSE.

## 4c. Search help (backend model, `CRAG_SEARCH_HELP=1`)
When the first search is not CORRECT, the backend model names up to 3 other search terms (other Bangla names, the English name, the full name behind an abbreviation, the likely article title). Each term is retrieved like a question and all candidates are graded again against the **original** question. The web lookup also tries the names. A borderline case found this way is judged by the evidence agent instead of the key-word veto. Terms are validated (a name or a phrase of at most 5 words, never a sentence, number or the question itself). The helper never answers.

## 4d. Evidence agent (backend model, `CRAG_EVIDENCE=1`), between the refiner and the writer
Input: the question and the 3 retrieved strips. Output: a verdict (`answerable`, `false_premise`, `insufficient`), quotes, the sources it rejected with a reason, and for a false premise a short Bangla correction.
- Every quote must occur word for word in the strip it names (ignoring spaces, joiners and long/short vowel spelling, at least 12 characters); a quote that does not is dropped. The writer sees only the verified quotes, in the same `উৎস:` format it was trained on.
- A source about something else may still hold one sentence about the question's subject: that sentence may be quoted, not the rest.
- `false_premise`: the answer is the correction, with citations, if `correction_ok` passes (every number in the quotes or the question; at most 25% new words, linking and negation words aside); otherwise the fixed note "প্রশ্নের ধারণাটি প্রদত্ত উৎসের সঙ্গে মেলে না" plus the quotes; with no quote, the note alone. The writer is not called.
- `insufficient`: the rule-based strips are kept (flag `evidence_soft`); `CRAG_EVIDENCE_STRICT=1`, or a case found with search help, refuses instead.
- **Premise check** for a ranked question ("৭০তম", "৯৫তম") that came back `insufficient`: the helper names the fact the question assumes, it is searched, and the agent judges the original question against what is found. Result: "… মোট জেলা সংখ্যা মাত্র ৬৪টি; তাই ৭০তম জেলা নেই।" (flag `premise_checked`).
- A "when" question whose quotes have no year gets the rule-based sentences added (`evidence_widened`); an answer without a year is replaced by the source sentence that has one (`year_added`). If the writer answers only with its own "no information" sentence but verified quotes exist, the best quoted sentence is shown (`writer_refused`).
- If no model answers (rate limit, overload, timeout, no key) the step is skipped: flag `evidence_failed`, the error is in `evidence.error`, the pipeline runs as without it.
- A guard in the refiner output (`drop_dangling`) removes "he / it …" sentences that come from a passage about something else; it works with the backend off.
- Backend choice: the request field `backend` (`auto`, `gemini`, `gpt-oss`, `off`) selects the providers for that request; `off` skips 4c, 4d, the outline and the reviewer. Providers are tried in order with a rate-limit memory (429: skipped for the time Google names; 503 and timeouts: skipped for 30 to 45 s; 12 s timeout each).

## 5. Prompt builder (must match training)
Exactly the v6 ChatML format (notebook 06q `render_prompt`; built by hand, not with the tokenizer template; `SYSTEM_PROMPT` in `crag/config.py`):
```
<|im_start|>system
{SYSTEM_PROMPT}<|im_end|>
<|im_start|>user
উৎস:
[১] {strip or passage 1}
[২] {strip or passage 2}

অনুরোধ: {request}<|im_end|>
<|im_start|>assistant
```
Without sources (write, document, transform) the user turn is the request, then a blank line and the user's own text.
At most 3 sources (the writer was trained with 1 to 3). Order: verified first, then by reranker score. Stop sequences: `<|im_end|>`, `<|im_start|>`, `<|endoftext|>`.

## 6. Writer
Qwen3-8B Q4_K_M via LM Studio. Temperature 0.25 (`CRAG_TEMPERATURE=0` for repeatable answers), repeat penalty 1.12, max about 220 tokens and 90 words for a fact answer (520 tokens and 150 words for a technical paragraph). Loop detector: if the same sentence appears twice, cut at the first repeat. Hard word limit per question type.
- **End of answer.** The 06q model never writes its end token. After the real answer it writes U+FFFD and junk, so every answer is cut at the first U+FFFD or the first letter of a script other than Bangla, Latin or Greek (`cut_junk`).
- **Glitch retry.** At repeat penalty 1.12 the model sometimes writes letters of another script INSIDE an answer (Cyrillic "пропо" for "proportional"), and `cut_junk` would cut the answer there. A foreign letter before the end marker triggers one new try at a penalty lowered by 0.07; the clean answer is used (`generate_guarded`).
- **Without sources** (`write`, `general`): citation marks are removed from the answer (flag `citations_removed`), the flag `from_model_memory` stays, and with the reviewer on (`CRAG_REVIEW=1`) the backend model marks nonsense sentences, which are dropped (`review_removed`; more than half marked: kept and flagged `review_low_quality`).

## 7. Verifier (details in VERIFICATION.md)
Per sentence of the answer: format check, number / name / term check against the cited strip, NLI check. Failed sentences are dropped. If no sentence is left: one retry with a critique prompt ("only these sentences are supported: ..."), then the extractive answer, then refusal.

## 8. Output
```
{ answer, sources: [{id, tier, title, text, url?, text_en?}], route: "local" | "local+web" | "web" | "refused",
  grade: "correct"|"ambiguous"|"incorrect", verified_sentences: n of m, flags: ["web_unreviewed", ...],
  backend: "auto"|"gemini"|"gpt-oss"|"off",
  evidence: { verdict, provider, kept, dropped, note, rejected: [{source, title, text, reason}] } | { error },
  review: { provider, removed: [{sentence, reason}] } }
```
Flags added by the backend steps: `evidence_answerable`, `evidence_false_premise`, `false_premise`, `premise_corrected`, `premise_checked`, `evidence_insufficient`, `evidence_soft`, `evidence_widened`, `evidence_unverified`, `evidence_failed`, `search_help`, `search_help_none`, `year_added`, `writer_refused`, `technical_write`, `outline_planned`, `outline_failed`, `review_removed`, `review_ok`, `review_low_quality`, `review_failed`, `citations_removed`.

## Illustrative walk-throughs (not measured outputs)
- **Local hit**: "স্তরায়িত নমুনায়ন কী?" retrieves a verified KB entry, grader CORRECT, strips = its 2 sentences, writer restates with `[১]`, verifier passes, route `local`.
- **Web-corrected**: a topic missing from the base, grader INCORRECT, Bangla Wikipedia has no page, English page found, 2 sentences translated and back-checked, stored in `web_pending`, writer answers with `[১]`, UI shows "ওয়েব থেকে, অযাচাইকৃত", route `web`.
- **Refusal**: a question about a topic with no local or web evidence returns the fixed refusal sentence, route `refused`. No model guess is shown.

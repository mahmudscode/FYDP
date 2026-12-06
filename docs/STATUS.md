# FYDP status (current as of 2026-12-07)

**What the project is now:** a Bangla academic and technical **writing helper**, not a question-answering bot. A fine-tuned `Qwen/Qwen3-8B-Base` writer (QLoRA, two stages) sits inside a retrieval pipeline (CL-CRAG) that finds sources, grades them, writes with citations and refuses when the sources do not support the request. A backend LLM (Gemini or GPT-OSS on Groq) picks and checks quotes but never writes the answer or supplies a fact.
Everything below the "Historical log" line is dated and kept as the record; the Llama-3.1 sections (old 1 to 4) are superseded.

## Current state (one page)

| Part | State | Where |
|---|---|---|
| Base model | `Qwen/Qwen3-8B-Base` (Llama-3.1-8B was dropped on 2026-11-23: Stage 1 hurt it on every run) | `notebooks/05q`, `06q`, `11q`, `13q` |
| Stage 1 (continued pre-training) | Done. MCQ 55.5% to 55.0% (no change, p = 0.68); bits per character 1.268 to 1.190 (better on 298 of 300 documents) | `results/`, `mahmud1419/fydp-stage1-qwen3-ckpt-noext` |
| Stage 2 (instruction tuning) | Done, `pairs_v6.jsonl` (2,062 ChatML pairs, 3 epochs, 354 steps). The model never emits its end token, so `crag/generator.cut_junk` cuts the junk after the answer | `mahmud1419/fydp-stage2-qwen3-ckpt` |
| Served writer | GGUF Q4_K_M (5 GB) in LM Studio as `fydp-stage2-qwen3`; setup downloads it to `models/fydp-stage2-qwen3-gguf/` | README "Run the RAG app" |
| RAG system | Built and running: router, hybrid retriever (index of 2.2M passages), bge-reranker-v2-m3 grader, writer client, verifier, term glossary for translation, web research with source allowlist, conversation history, FastAPI app and web page | `bangla-cl-crag/` (docs in `bangla-cl-crag/docs/`) |
| Evaluation | 195 questions, keys reviewed by the user. Full system 81.8% (85.9% with corrected keys); reranked RAG 70.3%; plain RAG 41.6%. Reranking is most of the gain; corrective RAG over reranked RAG is not significant (p = 0.23); full system over reranked RAG +10.0 points (p = 0.0008) | `bangla-cl-crag/evaluation/`, `reports/` |
| Tests | 251 unit tests collected in `bangla-cl-crag/tests` (no models or network needed) | `python -m pytest -q` |
| Report | DIU template, 73 pages, with an interface walkthrough; placeholders still to fill | `report/` (docx, pdf, build scripts) |
| Repo layout | Restructured 2026-12-02: clean tree, one-command setup (`setup.sh` / `.bat` / `.command`), large files on a public Hugging Face repo via `scripts/hf_assets.py` | README.md |

### Known limits
- The writer still invents facts from memory; RAG and the refusal rules are what keep answers grounded. Translation of technical terms outside the reviewed glossary (129 rows) is weak (4/7 with term suggestion against 2/7 without; net zero over the 30 items).
- Essays: 0 to 1 of 5 pass the strict key (too short, sections without evidence are skipped).
- Backend scores depend on free-tier quota (Groq 200,000 tokens a day per model, Gemini 20 requests a day for the newest model). A failing backend step silently falls back to the rule-based answer. Rehearse the day before a demo.
- `backend_alone` baseline is only partly run (116 of 195 questions).
- Answers have not been graded by a second human; the 24-prompt hand grading is one reader, not blind.
- BnMMLU was never checked for contamination (gated). SOMAJGYAAN overlap: 184 of 4,235 questions (4.3%) left in the corpus on purpose; report it.

### To do
1. Fill the report placeholders and rebuild it (`report/run_build.sh`).
2. Re-run the false-premise, everyday and essay categories with a fresh backend quota for clean numbers; finish `backend_alone`.
3. Optional: retrain Stage 2 with `<|endoftext|>` as the end token (about 7 h on a T4) so `cut_junk` is not needed.
4. Get a second human rater for blind grading (`results/rating_stage2/` holds the rubric and sheets).
5. Fill the router evaluation template (`bangla-cl-crag/data/eval/router_eval_template.csv`, 44 rows).

---

# Historical log

## Llama-3.1 phase (2026-11-21, superseded by Qwen3; kept for the record)
Bangla academic LLM: **Llama-3.1-8B + QLoRA**. Stage 1 continues pre-training on Bangla text. Stage 2 is instruction tuning. RAG supplies the facts.
Hub (all private, user `mahmud1419`): `fydp-project` (data), `fydp-results` (answers), `fydp-stage2-ckpt` (adapters), `fydp-stage1-*-ckpt`. Note: the Llama notebooks were removed from the tree on 2026-12-02 (git history, commit `4d7c8a2`); `05k`/`06k` now point at Qwen3 and the `q` notebooks are the ones that produced the final model.
---

## 1. Done

### Models and evaluations
| What | Result | Where |
|---|---|---|
| Base Llama-3.1-8B | Bangla MCQ 45.6%, BPC measured | `fydp-results/results/base_llama3.1-8b/` |
| Stage 1 (continued pre-training) | MCQ worse than the base | `results/stage1*/` |
| Stage 2 `stage2_from_base_bn` (274 pairs, English brackets removed) | Fluent, but every answer has the same 3–4 sentence shape; it ignores length and format requests and gets facts wrong | adapter `fydp-stage2-ckpt/stage2_from_base_bn`, GGUF `fydp-stage2-bn` in LM Studio |
| **Stage 2 v2 `stage2_from_base_bn_v2`** (2,170 train pairs, 2 epochs, Kaggle T4) | **Length and format control now works** (see §2) | adapter `fydp-stage2-ckpt/stage2_from_base_bn_v2/final`, answers `fydp-results/results/stage2_from_base_bn_v2/` (`generations.json`, `probe.json`), local copy `results/probe_stage2_bn_v2.json` |

### Data
- **v2 instruction set, 2,010 pairs, all written by Claude:** `data/instruct/pairs_v2_claude.csv`, builder in `data/instruct/v2/` (`build_v2.py`, rules in `PROGRESS.md`). It covers:
  - length control
  - short answers
  - paragraphs, dialogues, letters, lists and tables
  - writing for a child vs at academic level
  - chat
  - abstention and false premises
  - passage and source-cited (RAG-style) answers
  - step-by-step maths, with every number computed by Python

  All rows are status `check` (not reviewed by a person); training used them through `V2_ACCEPT_UNREVIEWED = True`.
- **Fact set:**
  - `data/instruct/pairs_facts_claude.csv`: 279 pairs on physics "গতি" and the Liberation War. Not reviewed, not used yet (`USE_FACT_PAIRS = False`).
  - `facts_test.csv`: 63 test questions, scored by keywords.
- Older sets: `pairs_manual.jsonl` (187), `pairs_draft_claude.csv` (42 ok), `pairs_fresh_claude.csv` (45 ok).
- **RAG corpus is built:** `bangla-cl-crag/rag_corpus/` (moved there on 2026-11-24 from `rag_corpus/`), 3.07M passages by default.
- Everything in `data/instruct/` is uploaded to `fydp-project`.

### Notebooks and docs
- `notebooks/06k_stage2_kaggle.ipynb`: Stage 2 on Kaggle. It has these switches:
  - `USE_V2_PAIRS`, `V2_ACCEPT_UNREVIEWED`, `USE_FACT_PAIRS`
  - `RUN_PROBE`: the 26-prompt probe
  - `MEMTEST`
- `notebooks/06l_stage2_local.ipynb`: the local 8 GB version, capped at 640 tokens. It would drop 272 long v2 pairs, so use Kaggle for v2.
- `docs/rag_system/rag_system.pdf`: the RAG design, the problem it solves, old vs new novelty, and the evaluation plan (systems A–E).
- `results/probe_stage2_bn.json`: 26-prompt probe of the old Stage 2 model.

---

## 2. v2 result vs old Stage 2 (26-prompt probe)
| Probe | Old | v2 |
|---|---|---|
| "One sentence: capital?" | 26 words of padding | "বাংলাদেশের রাজধানী ঢাকা।" (3 words) ✅ |
| "Only the names of 3 parts" | 40 words | 5 words ✅ |
| Dialogues | narration | one speaker per line ✅ |
| Letter | failed | full structure: date, বরাবর, subject ✅ (but cut off, see below) |
| List / summary / translation / maths | padded | right shape, short ✅ |
| Facts: Mujibnagar, H₂O, light 8 min, 1952, 9 sectors, DNA | right core, but padded with invented details | right and short ✅ |
| National poet | Rabindranath ❌ | **Jibanananda ❌** (correct: Kazi Nazrul Islam) |
| Newton's 2nd law | wrong | **still wrong** (force "proportional to mass", no acceleration) ❌ |
| "95th district?" (false premise) | hallucinated | **"Natore" ❌**: abstention not learned |
| Woodcutter story | ok | off-topic story ❌ |
| Child explanation of rain | ok | garbled ❌ |

**Problems found:**
1. **Facts are still wrong.** This confirms that fine-tuning alone won't fix facts, so **RAG is needed**.
2. **False premises: it still makes up an answer.** About 100 abstention pairs were not enough.
3. **Long answers were cut off.** `len3`, `fmt_para` and `fmt_letter` hit `MAX_NEW_TOKENS = 700`: about 570 Bangla characters, roughly 1.2 tokens per character. The model was not looping; the limit was just too low. Use **1400** for long tasks.
4. 24-prompt test: 45 words per answer, 23 of 24 stopped on their own (old: 49 words, 24 of 24).

---

## 3. To do (in priority order)
1. **Read the v2 answers properly**:
   - `results/probe_stage2_bn_v2.json` and `fydp-results/results/stage2_from_base_bn_v2/generations.json`
   - Re-run the long ones with `MAX_NEW_TOKENS = 1400` (raise it in 06k).
2. **Convert v2 to GGUF for LM Studio**: merge the adapter into the base model, then convert with llama.cpp, the same way as `fydp-stage2-bn`.
3. **Build the RAG pipeline** (`13_rag_local.ipynb`, not started):
   - retriever over `bangla-cl-crag/rag_corpus/`: BM25 and/or a multilingual embedding model
   - top-k passages put in the prompt as numbered sources [১][২]
   - the v2 model answers with citations. v2 already contains source-cited pairs, so it knows the format.
4. **Evaluate**:
   - Systems A–E from the RAG PDF (base / Stage 2 / Stage 2 v2 / + RAG) on `facts_test.csv` (63 questions) and the 24 prompts.
   - Blind rating by **two raters** (`fydp-results/rating_stage2/` holds the rubric and sheets).
5. **Abstention fix**: either more false-premise / "I don't know" pairs, or let RAG handle it ("if the sources don't contain it, say so").
6. **Review the data** (for the report's credibility):
   - Spot-check `pairs_v2_claude.csv`: dates, names, regional specialties. Mark bad rows `bad`.
   - Review `pairs_facts_claude.csv`, then optionally train with `USE_FACT_PAIRS = True` as a fact-teaching comparison.
7. **Open decisions**:
   - Whether to add English textbooks to the RAG corpus. It is retrieval only, so it won't hurt Bangla writing, but answers would need translation.
   - The final project title (proposed in the RAG PDF).
8. **Write-up**: method, the v1 vs v2 probe table above, RAG results, ratings.

---

## 4. Practical notes
- **Kaggle run (06k):**
  - GPU T4 x2, Internet On, secret `HF_TOKEN`.
  - First `MEMTEST = True` with Run All, then `MEMTEST = False` with Save & Run All (Commit).
  - The v2 run takes about 3–4 hours.
- **After editing any data file**, upload it to `fydp-project/data/instruct/` before re-running Kaggle (`HfApi().upload_file(...)`).
- **LM Studio won't start from the VS Code terminal** because of `ELECTRON_RUN_AS_NODE=1`. Launch it with:
  ```
  env -u ELECTRON_RUN_AS_NODE setsid nohup ~/Applications/lmstudio-dl/squashfs-root/AppRun --no-sandbox &
  lms server start && lms load fydp-stage2-bn -y -c 4096 --gpu max
  ```
- **Prompt template** (all Stage 2 models):
  ```
  ### নির্দেশ:
  {instruction}

  ### ইনপুট:        ← only if there is an input
  {input}

  ### উত্তর:
  ```
- **Rules:**
  - Never put the HF token in files or chat.
  - Push only to `mahmud1419`'s private repos.
  - Don't bypass TLS.
  - Don't delete the HF cache `.incomplete` files without asking.

## English web pages, translated to Bangla (added 2026-11-22)
When Bangla Wikipedia has nothing for a "what is X?" question, the system looks for the English page, translates its lead with
NLLB-200-600M (CPU, loaded on demand, unloaded after 5 min), repairs domain terms with `Rag_llm/knowledge/term_fixes.tsv`, and stores it as a
PENDING passage (English original, URL, time kept; shown as "from the web, not yet reviewed").
- Code: `src/retrieval/translator.py`, `WebFallback.lookup_en` in `src/retrieval/web_fallback.py`. Switch: `RAG_WEB_EN=0` = Bangla Wikipedia only.
- Identity rule (a wrong page is worse than none): the English title must have exactly the topic's words, qualifiers such as "(music)" are rejected,
  and questions with numbers or without a named concept never use the English route ("৯৫তম জেলা" must refuse).
- Known weakness: the translator sometimes inverts a meaning ("unconstrained" -> "সীমাবদ্ধ", direction of "map input to output").
  Mitigation so far: the English original is shown beside the Bangla text, and results stay unreviewed until `scripts/review_pending.py`.
  Not yet done: a bigger translator (NLLB-1.3B) or a back-translation check; the 24-question Pure / RAG / RAG+translation comparison.
- The glossary `term_fixes.tsv` is mine and has not been checked by a Bangla-speaking reviewer.

## Evaluation on 24 fresh questions, translator upgrade, knowledge base growth (2026-11-22)
- **Questions:** `Rag_llm/benchmarks/domain_fresh.csv` (8 CS, 8 Physics, 8 Research; half on topics already in the knowledge base, half not). Their topics are on `heldout_exclude.txt`, so the library cannot contain them.
- **Result (hand graded by Claude, original run):** Pure model 0 correct / 3 partly / 21 wrong. RAG (library only) 12 / 2 / 3 wrong / 7 refused. RAG + translation 14 / 1 / 4 wrong / 5 refused.
  On topics in the knowledge base RAG is 11 of 12 correct; on topics outside it RAG answers 1 of 12 and refuses 7, translation lifts that to 3 of 12. Details: `results/rag_llm/fresh24_comparison.md`, answers in `fresh24_answers.json`.
- **Bugs found by the test and fixed:** the router treated "হাইজেনবার্গ..." as the greeting "হাই" (answered from memory); a verified answer was replaced by the passage's first two sentences (ওভারফিটিং); a Bangla web page that only mentioned the term was accepted (লেঞ্জের সূত্র from an MHD article). Re-run of the affected questions: ওভারফিটিং now correct, হাইজেনবার্গ now an honest refusal.
- **Translator:** NLLB-1.3B beats 600M on 12 technical passages (e.g. keeps "map input to output" in the right direction, "abstract data type" = বিমূর্ত), about 2x slower (4.8 s vs 2.6 s per passage). It is converted once to `Rag_llm/models/nllb-1.3b-bf16` (2.6 GB, git-ignored) and is now the default; if that folder is missing the 600M model is used. Remaining errors exist (e.g. "pitch" -> "শ্রবণশক্তি"), so web answers stay "unreviewed".
- **Knowledge base:** 219 entries (33 added: CS 12, Physics 11, Research 9, plus গ্রেডিয়েন্ট ডিসেন্ট and ব্যাকপ্রোপাগেশন). Written by Claude, status `check` until a person reviews `knowledge/kb_verified.csv`.
- **Caveats:** one run per mode, sampling makes some answers flip (F06 flipped between partly right and refused); Wikipedia rate-limits (HTTP 429) made some web lookups return "unavailable"; 24 questions is a small sample.

## Public instruction data check (2026-11-22)
- Downloaded to `data/public/` (git-ignore it): `md-nishat-008/Bangla-Instruct` (TigerLLM, MIT, 342,391 rows in one 867 MB CSV) and `CohereLabs/aya_dataset` (Apache-2.0; 1,534 Bengali rows). TituLM publishes a pretraining corpus and a benchmark on Hugging Face, not instruction pairs.
- `data/instruct/mix/build_public_mix.py` filters them and adds pairs generated from the knowledge base; output `data/instruct/pairs_public_mix.csv` (columns as in pairs_v2) and `mix/review_sample.md` (40 random pairs).
- Hand review of the samples: Aya Bengali is good (human written, 635 pairs pass the filters). The 346 source-answer pairs built from the knowledge base are correct by construction. Bangla-Instruct is poor even after strict filtering (answers are textbook fragments that often do not answer the question, OCR debris, exam-style lists), and the length-control variants built on it inherit that, so both are marked `bad` and must not be trained on.
- Not checked yet: `kamruzzaman-asif/bangla-instruction-dataset` (Apache-2.0), `intelsense/natural-instruction-bangla` (MIT), `AI4BD/Mega-Bengali-Instructions`, `swapnillo/Bangla-Instruction-Tuning-100K`, `BanglaLLM/bangla-alpaca-orca` (GPL-3.0), Bactrian-X (CC BY-NC). Length-control pairs would be better built from real corpus paragraphs than from Bangla-Instruct answers.
- Nothing has been trained or uploaded.

## Qwen3-8B preparation (2026-11-23)

Decision: the writer will be retrained on **Qwen3-8B-Base** (the user chose to try it; the served model is still the Llama GGUF until a Qwen model is trained and converted). Nothing was trained or uploaded.

- `notebooks/06k_stage2_kaggle.ipynb` already points to `Qwen/Qwen3-8B-Base` (hub names `fydp-stage2-qwen3-ckpt`, `base_qwen3-8b_long`). Added: `USE_FULL_PAIRS` flag (off), NaN guard after training (fp16 on the T4), BOS comment fixed.
- Tokenizer check (300 v2 answers): Qwen3 6.5 tokens per Bangla word, Llama-3.1 7.4. About 12% shorter, so `MAX_LEN 1536` still fits every pair and answers can be slightly longer.
- Qwen3 end-of-text token is `<|endoftext|>` (id 151643); no BOS. `llm_client.py` stop list now includes it and `<|im_end|>`.
- New full pair set: `data/instruct/full/build_full_pairs.py` -> `data/instruct/pairs_full_v4.csv` (2,397 pairs, all status `check`) and `data/instruct/full/review_sample.md`. Parts: Aya Bengali 635 + 150 true-length variants, KB style variants (one sentence, short, full, "about N words", list, summary) about 1,000, RAG source-answer 346, refusals 219, hand-written 56.
- Known gap: no long-form (150 to 300 word) examples with true lengths. KB paragraphs are 24 to 74 words and Aya answers are capped at 200 words. Word counts above about 150 need another source or a code-side writer.
- Still to do: read the review sample; upload `pairs_full_v4.csv` to `mahmud1419/fydp-project` (only when the user says so); run 06k with `MEMTEST = True`, then the real run with `USE_V2_PAIRS = False`, `USE_FULL_PAIRS = True`; merge adapter, convert to GGUF (llama.cpp supports Qwen3), re-run the 24-question comparison against Llama v2.

### Qwen3 pipeline: Stage 1 then Stage 2 (decided 2026-11-23)

The user wants the same two-stage method as on Llama (continued pretraining on the Bangla corpus, then instruction pairs). Order of notebooks, all new or changed notebooks are untested on Kaggle:
1. `notebooks/05q_stage1_qwen3_kaggle.ipynb` (Kaggle, about 7 to 8 h): LoRA on `batc_v5`, Qwen3's own tokenizer, LR 1e-4, warmup 10%, mix 60/20/20, all checkpoints pushed to `mahmud1419/fydp-stage1-qwen3-ckpt-noext`.
2. `notebooks/11q_evaluate_qwen3_kaggle.ipynb` (Kaggle, about 2 to 3 h): base Qwen3 vs the Stage 1 adapter, MCQ + fair bits per character + generations. Decision rule in the notebook. Results `results/comparison_qwen3_stage1.json` in `mahmud1419/fydp-results`.
3. `notebooks/06k_stage2_kaggle.ipynb`: `START_FROM = 'noext'` if step 2 says Stage 1 helps, else `'base'`. Pairs: `USE_V2_PAIRS = False`, `USE_FULL_PAIRS = True`.
Llama Stage 1 never beat the base model, so step 2 is required before step 3.

### v3 pairs: hand read and cleanup (2026-11-23)

The v3 set had grown to 1,471 pairs (batch file `raw/rest_generated.jsonl`, 846 passages). A hand read of 30 pairs plus a check of the whole set showed most of it is not usable: garbled or ambiguous questions, paragraphs that copy noisy corpus text (a film review, a village page, textbook exam parts), rewrites that only swap "মানে" for "হলো" (133 of 146), and templated refusals ("প্রথম প্রকাশের সাল কত?", "দাম কত?"). One template, "X সম্পর্কিত আর কী বলা হয়েছে?", pairs a question with an answer about a different topic.
`data/instruct/v3/mark_v3.py` marks those rows `bad` (nothing deleted, reason in `reviewer_note`). Kept as `check`: 331 grounded + 28 paragraph + 13 rewrite = **372** pairs, all based on verified-KB passages. Re-run order: `build_v3.py` then `mark_v3.py`. For the Qwen3 run the better set is `pairs_full_v4.csv` (refusals, rewrites and length / format variants are cleaner there); v3 is optional extra grounded-answer variety. Not trained, not uploaded.

## Qwen3-8B results (read 2026-11-24, Kaggle runs by the user, results in mahmud1419/fydp-results)

**Stage 1 (05q, 199 steps) and evaluation (11q), same 1,050 MCQ questions and same 300 documents x 800 characters as the Llama runs:**
| | MCQ | bits/char |
|---|---|---|
| Llama-3.1-8B base | 45.6% | 1.288 |
| Llama Stage 1 (best of 3) | 39.6% | 1.387 |
| Qwen3-8B base | 55.5% | 1.268 |
| Qwen3 Stage 1 | 55.0% (McNemar p = 0.68, no change) | **1.190** (-0.077, 95% interval [-0.081, -0.074], better on 298 of 300 documents) |
Stage 1 helps on Qwen3 (it hurt on every Llama run). Loss 1.77 -> 1.51, eval loss flat at about 1.47 from step 100.

**Stage 2 (06k, `stage2_qwen3_from_noext_bn_full`, pairs_full_v4):** 24 test prompts, no RAG: 24/24 stop, 44 words per answer. Hand grading by Claude (one reader, not blind): about 10 right, 12 partly right, 2 wrong (Llama v2: about 10 / 5 / 9). Errors are now garbled terms (litmus reversed, "ফেরামার্ণ", semiconductor between conductor and semiconductor), not wrong concepts.
**Probe (26 prompts):** lists, summaries, scalar/vector, arithmetic fine. Problems: 4 of 26 answers loop (rain-season paragraph, dialogue, story, national poet), 2 not stopped; facts from memory still unreliable (national poet = Shamsur Rahman, wrong; Mujibnagar government claimed formed "on the first day"; 95th district invented; DNA answer garbled). Longer answers contain more invented sentences.
Next: merge adapter, GGUF, serve, re-run the 24-question Pure / RAG / RAG+translation comparison against Llama v2 (RAG 12 right of 24).

## 2026-11-24: v5 ChatML instruction pairs + notebook 06q (nothing uploaded, nothing trained)
- `data/instruct/pairs_v5.jsonl`: 3,468 ChatML conversations, all style-scorer validated; spec in `data/instruct/v5/SPEC.md`, report in `BUILD_REPORT.md`, 50-pair `review_sample.md`.
- `notebooks/06q_stage2_chatml_kaggle.ipynb`: ChatML prompt, loss on assistant text + `<|im_end|>`, MAX_LEN 2048, ~2,900 train conversations / ~360 steps, section 8b held-out check (exact refusals, cited sentences). Not run. Logic checked locally (masking assert, 24 test prompt rendering, token lengths).
- Still to do: upload pairs (on "go"), MEMTEST then real run, merge + GGUF, switch `crag/generator.py` and router to ChatML + "উৎস ছাড়া" flag.

## 2026-11-24: v6 pairs (replaces v5), the product is a WRITING helper
The user clarified: not a question-answering system. v5 trained extractive copying (answer = source sentence) and refusal on plain requests, so it was replaced. `data/instruct/pairs_v6.jsonl`: 2,062 ChatML (69 grounded topics) conversations (write from sources in own words with citations, refuse when sources lack the topic, everyday topics from general knowledge, faithful translation of a given document). Spec `data/instruct/v6/SPEC.md`. Changes in code: label `অনুরোধ:`, new SYSTEM_PROMPT and REFUSAL in `crag/config.py`, scorer accepts both labels and has a short-answer task type, `min_term_support` 0.4. Notebook 06q now reads `pairs_v6.jsonl`, 3 epochs. Uploaded 2026-11-24 to mahmud1419/fydp-project (the outdated v5 file also still there), NOT trained. Still to do: router 3rd route (document given), switch `crag/generator.py` to ChatML, NLI check.

## 2026-11-24: router and generator for the v6 writing helper (bangla-cl-crag)
- **Done, 119 tests pass (fakes only, the real writer was NOT run):** `crag/router.py` has a `document` route (translate / rewrite a given text, four layouts) and a `long` route; `transform` now means summarise / shorten only. `crag/generator.py` builds the v6 ChatML prompt (same text as `render_prompt` in notebook 06q); stop sequences are the ChatML tokens. `crag/orchestrator.py` writes long texts section by section; `crag/topics.py` decides technical vs everyday (technical with no evidence: refuse; everyday: general-knowledge paragraphs, no numbers, flagged `everyday_no_sources`).
- **Trial run on `data/kb_dev.jsonl` (248 draft rows, 141 topics), web off, LM Studio down:** routing is correct for all 14 test prompts; QA and `long` return extractive answers because the writer is down; "তাপগতিবিদ্যা" is refused although the topic is in the KB (the lexical reranker, not the real bge reranker); with one or two passages per topic, only the definition section is found and the rest are skipped.
- **Not done:** writer not merged or served (needs a 06q run, merge, GGUF); NLI verifier, bge reranker, NLLB not run; router rules tested only on hand-made prompts; the topic list in `crag/topics.py` is a hand list.

## 2026-11-24: documents mode (NotebookLM way) in bangla-cl-crag
- **Why:** the KB is small (141 draft topics); the user wants the system to answer from documents the user uploads instead of fixing the KB first.
- **Built, 126 tests pass (fakes):** `crag/workspace.py` (readers for .txt .md .docx, .pdf with pypdf; chunks of 2 to 4 sentences, in-memory BM25, tier `user`), `docs_only` pipeline mode (no KB, no web, no write-back, off-topic words do not block, long requests refuse without evidence), API `POST/GET/DELETE /api/docs` and `session` in `POST /api/answer`. Stemmer: added the suffixes টির / টিকে / টাকে / টার / টিতে ("দলটির" vs "দলটি" stemmed differently and caused a false "key word missing"). **The suffix change also affects the KB index; re-run any KB evaluation.**
- **Not done:** no UI for upload in `web/index.html`; whole-document summary ("summarise my file") is not a route yet; no cross-lingual search (Bangla question over an English file needs bge-m3, full mode); pypdf not installed; no OCR; session documents are lost on restart.

## 2026-11-24: web results stored without repeats (bangla-cl-crag)
- `PendingStore.add_new`: duplicate (nothing written) / added / extended (only the new sentences, `checks.extends` names the source record); compares with the whole store and with the local evidence (KB). Result in `web.store` and the flags `web_added`, `web_extended`, `web_duplicate`.
- Off-topic requests are searched on the web (`out_of_scope_refuse` false by default; env `CRAG_SCOPE_GATE=1` restores the old message). `web_always` (env `CRAG_WEB_ALWAYS=1`) grows the store even on a good local hit.
- 131 tests pass (fakes, web faked). **Not run against the real Wikipedia.** Stored text is still unreviewed: it is shown as such and nothing promotes it automatically. Known limit: the web step reads only the intro (3 sentences) of one page, so the store grows slowly; near-duplicate check is word 3-gram overlap, not meaning.

## 2026-11-24: researcher job, source allowlist, history domain (bangla-cl-crag)
- **Built, 139 tests pass (fakes, no network):** `kb/sources.tsv` (allowlist per domain), `crag/sources.py` (host check, robots.txt, 3 s per host, paragraph extraction), `crag/research.py` (job + `ResearchQueue`; translate, number check, back-translation check, `add_new`), `PendingStore.remove_site`, the pipeline logs refused questions to `data/research_queue.jsonl`. History added as a domain: 14 topic names in `kb/topics.tsv`, history stems in `crag/topics.py`, the scope message.
- **User decision:** private non-commercial project, so GeeksforGeeks, MathWorld, Banglapedia text may be stored locally; never uploaded to the Hub or committed.
- **Not run on the real sites.** `openstax` and `wikibooks-en` are `planned` (no code; OpenStax needs a one-time download, which needs the user's go). `kb/urls.tsv` is empty: the html sites have no key-free search, so pages are listed by hand. robots.txt of each site has not been read yet. NLLB must be downloaded for `--english`. Translated text is still unreviewed.
- **Sitemaps (same day):** `SitemapReader` finds the page for a topic from the site's sitemap; `research_topic` tries sources in turn (Wikipedia, curated pages, then each allowed site) until `--max-sources` (default 2) gave a usable page; a blocked site or one with no match is skipped. 143 tests pass. **Live check of geeksforgeeks.org (robots.txt read at that time, our bot allowed on article pages, /search/ disallowed):** the sitemap index has 205 child sitemaps; 4 of them gave about 5,100 pages in 12 s, so the full list is about 10 minutes at 3 s per request and is cached afterwards. The first matcher returned image files and loosely related pages; it now ignores media and allows at most 3 extra words. Matching a Bangla topic needs the NLLB translator (English name); no real research run has been done yet.

## 2026-11-24: conversation history, follow-ups, planner (bangla-cl-crag)
- **Built, 151 tests pass (fakes):** `crag/conversation.py` (turns = exact text the writer saw; last 3 turns; `condense` restores a lost topic), `followup` route (no retrieval; blocked if the reshaped answer adds a number or a citation), history in the prompt (`build_prompt(..., history)`, same layout as the v6 multi-turn pairs), app `session` + `POST /api/reset`, `crag/planner.py` (off by default, valid plans only).
- **Router on 33 paraphrased requests** (`data/eval/router_paraphrases.tsv`, written by me): 29 right at first; the 4 misses were "লিখে দিন / লিখে দাও" not counted as a write verb, "চারশ শব্দে" (words as numerals) and the document cue with "instruction: text" on one line. I fixed those, so 33 of 33 now is a regression test, **not** a fair accuracy figure: a new set written by someone else is needed.
- **Not done / not tested:** nothing ran against the real writer: whether it handles follow-ups as well as in training is unknown; the planner on the real model is untested and expected to be weak; history is a per-session singleton ("default" when no session id: two browser tabs share it); the web page does not send a session id or show a reset button; follow-ups after a `long` text only keep the first 2,500 characters.
- **Router test template (same day):** `bangla-cl-crag/data/eval/router_eval_template.csv` (44 empty rows in 10 categories, to be filled by the user in their own wording; instructions in `data/eval/README.md`) and `scripts/eval_router.py` (accuracy per category + the wrong rows; `--planner` also asks the writer). Smoke-tested on 3 filled rows in a temporary copy; the template itself is empty. No result yet.
- **Live test on history topics (Bangla Wikipedia, temporary stores, 2026-11-24):** 5 topics from `kb/topics.tsv`. First run: 1 stored (the WRONG page: my alias "গণঅভ্যুত্থান" was too generic and fetched the general article), 3 not found, then HTTP 429 from Wikipedia at 3 s spacing (several requests per topic: title search + intro for each match, for each alias). Causes found and fixed: (1) Wikipedia titles differ from my topic names ("বাংলা ভাষা আন্দোলন", "বাংলাদেশের স্বাধীনতা যুদ্ধ"): added as aliases; (2) the definition-sentence filter rejected event pages whose first sentence is not "X হলো ..." (`require_definition=False` for the history domain; the exact-title rule still applies, other domains keep the definition rule); (3) the generic alias was replaced. After the fixes: মুক্তিযুদ্ধ, ভাষা আন্দোলন and ঊনসত্তরের গণঅভ্যুত্থান stored with the right pages; a repeat run wrote nothing (`duplicate`), the first real confirmation of the duplicate check. **Still not found:** বঙ্গভঙ্গ (alias "১৯০৫ সালের বঙ্গভঙ্গ") and ছয় দফা আন্দোলন (not retried): the Wikipedia title is probably worded differently; the titles must be looked up and added as aliases. 152 tests pass. **Not decided:** request spacing (use 6 s or more, and fewer aliases per topic) before a run over all 14 history topics.
- **History run, all 15 topics (2026-11-24, 6 s spacing, no 429):** 14 correct pages stored in `data/web_pending.jsonl` (unreviewed, 3-sentence leads of 30 to 91 words). `সিপাহি বিদ্রোহ` was "not found" in the batch but found when retried (a transient miss; the cause was not identified). `প্রাচীন বাংলার ইতিহাস` has **no matching Bangla Wikipedia article**: the search offers `বাংলার ইতিহাস` (all periods) and `প্রাচীন বাংলা`, which is the Old Bengali LANGUAGE; I wrongly stored that one through an alias, saw it in the text, marked the record `rejected` (kept in the file, no longer searched) and removed the alias. That topic stays without a source. Lesson: an alias that makes a title match does not prove the page is about the topic; read the first sentence of every stored record. Known text problems: bracketed Arabic/Hindi script in the Mughal and British India records; ভারত বিভাজন has no definition sentence.

## 2026-11-24: the RAG corpus moved into bangla-cl-crag and indexed
- **Moved** `rag_corpus/` to `bangla-cl-crag/rag_corpus/` (same disk, a rename). Fixed: `.gitignore` paths, `kb_extract.py` CORPUS (now relative), `rag_corpus/build/01_batc.py` (reads the project's `data/batc_v5` two levels up), `run_final.sh`, DATA.md. `git status` shows the old tracked build scripts as deleted and the new folder as untracked: nothing was committed. `data/batc_v5` (the training corpus) stays where it is. `Rag_llm` stays in the Trash.
- **Bangla Wikipedia is in the corpus (checked):** 149,439 articles in `batc_v5.jsonl` plus 42,731 in `bnwiki_fresh.jsonl`; whole articles (215 passages for the Liberation War). 14 of my 15 history topics are there (all but "প্রাচীন বাংলার ইতিহাস", which has no article of that name). The 14 live web records from earlier are shorter duplicates of local text.
- **Index:** `crag/corpus_index.py`, SQLite FTS5 + BM25 over stems from the same `content_terms` as the rest of the system; text is read back from the jsonl by byte offset. Vowel signs declared word characters (the default tokenizer would cut Bangla words). `build_lite` loads it if present. 158 tests pass (tiny corpus in a temp folder).
- **Found while testing:** the definition-sentence gate refused "পলাশীর যুদ্ধ কী?" although the right article was retrieved (event articles do not start with "X হলো ..."). `title_names_the_topic` now replaces that test when an article title is the asked term; a look-alike title still fails. This changes grading for every domain: KB evaluation should be re-run.
- **Index built (2026-11-24):** 2,218,219 passages (sets: wikipedia, wikibooks, textbooks), 241 s, 696 MB, queries 1 to 182 ms. **Real-question test through the whole pipeline (lexical reranker, writer offline, so extractive answers):** retrieval finds relevant material (ব্লকচেইন, binary search, Newton, পলাশী are all retrieved), but the GRADING is weak in both directions. False accepts: "অ্যাসিড কী?" answered from an amino-acid passage; "মুক্তিযুদ্ধ কী?" from a sentence about the museum; "কোয়ান্টাম গ্র্যাভিটি কী?" from a passage on quantum quadratic gravity (graded correct; before it was refused). False refusals: "পলাশীর যুদ্ধ কী?" (the main article is titled "পলাশী"), Newton's second law (textbook passages exist), database normalisation, stratified sampling, ancient Bengal history (retrieval returned the language article "প্রাচীন বাংলা" and literature, not the history). The extractive fallback also picks poor sentences ("ব্লকচেইন কত প্রকার ..." for "ব্লকচেইন কী?"). Conclusion: the plumbing works; the lexical reranker is the bottleneck; the bge-reranker-v2-m3 grader (written, never run) and the real writer are the next measurable step. The test left 5 entries in `data/research_queue.jsonl`; I deleted that file.
- **Passage-ranking fix (2026-11-24, same day):** the problem was not the router (it sent "ব্লকচেইন কী?" to retrieval correctly) and not access to the document (the right article was found): the DEFINITION passage was the 11th hit and a wrong passage of the right article won. Changes: (1) `lead` flag on the first passage of each encyclopedia article in the index (`corpus_index migrate` added it to the existing index without a rebuild: 196,587 leads; new builds set it); (2) `grader.order_bonus` (ORDER only, thresholds still use the reranker's p): title names the topic x1.25, lead passage for a definition question x1.2, a year in the passage for a "when" question x1.15; (3) `HybridRetriever` de-duplication now keeps the MORE TRUSTED copy and the lead mark (a web copy of a corpus passage in `web_pending` had replaced the corpus lead); (4) disambiguation pages ("(দ্ব্যর্থতা নিরসন)") are never returned; (5) "কবে / হয় / হয়েছিল / সালে" added to the question words; (6) the offline extractive answer prefers a sentence with a year for a "when" question. 161 tests pass. **25-question fact set (my list, `data/eval/fact_set.tsv`), same extractive answers, writer offline:** clearly right 4 -> 7 (Mujibnagar government 10 April 1971, the declaration of independence 26 March 1971, 1905 partition of Bengal, 1857 uprising (a garbled textbook sentence) added); refusals 11 -> 6; but more wrong or irrelevant answers instead of refusals (partition of India picks a sentence about the 1971 secession, East India Company answers with the FRENCH company's 1664 founding, "মুক্তিযুদ্ধ কত সালে" with the museum's 1996 history, stack with a Stack Exchange policy sentence, Pythagoras with the trigonometric-theorem page, prime numbers with twin primes). The automatic regex check over-credits (speed of light, circle area); counts above are by reading. Browser test through the web page could not be run: the Claude in Chrome extension was not connected (two attempts).

## 2026-11-24: the bge reranker is on, 25 + 22 questions rerun (writer still offline, answers are extracted sentences, web off)
- **Model files:** `BAAI/bge-reranker-v2-m3` was ALREADY in the Hugging Face cache (complete, 2.27 GB, since 2026-11-22: the cache folder looks empty to `du` because the blobs sit in sub-folders). A second copy was downloaded to `models/bge-reranker-v2-m3/` (2.2 GB, git-ignored); it can be deleted to get the space back. `CRAG_RERANKER=<folder>` selects it (`factory.make_reranker`); GPU: 44 passages in 0.2 s.
- **Step 1, reranker only (veto unchanged), by reading:** original 25: right 14 (4 flagged by my regex were right: light speed, circle area, Pythagoras, stack), refused 10, wrong 1 (the French East India Company). Stand-in grader before: right 7, refused 6, wrong or irrelevant about 12.
- **Why the 10 refusals:** for 5 of 8 inspected the reranker rated the right passage 0.97 to 1.00 but the old key-word veto refused it ("বাংলাদেশ" is a "key word" in a 2.2 M-passage corpus because `key_idf` 1.5 was set for a small KB; "পিএইচ" vs "pH"; "ঊনসত্তর" vs "উনসত্তর"). **Step 2:** a reranker p >= p_strong (0.8) with coverage >= 0.45 now overrides the key-word and defining-sentence vetoes (`grader.grade`). One unit test that encoded the old behaviour with an over-confident fake reranker was changed (veto still holds below 0.8; a strong score overrides it, never makes a verified hit).
- **Fresh set** (`data/eval/fact_set_fresh.tsv`, 22 questions written before step 2 and not looked at while tuning), by reading: before step 2 about 11 right, 8 refused, 2 false-premise refused correctly, 1 unhelpful; after step 2 about 18 right (1 partial: RAM gives "র‍্যান্ডম" but not the full form), 1 unhelpful (University of Dhaka: no year), **1 false premise accepted** ("বিজ্ঞানে নোবেল" answered with 1913 and no correction: a regression, it was refused before), 1 false premise refused. Original 25 after step 2: right about 18, unhelpful 3 (Newton's second law from a vague KB entry, pH gives the scale not 7, 1969 uprising gives no year), wrong 1 (French company), refused 3 (64 districts, binary search complexity, DNA full form). The original 25 were seen while tuning: the fresh set is the fairer number.
- **Not solved:** the answer is still ONE extracted sentence (the trained writer will see three passages); false premises that match a passage partly are answered, not corrected (needs the writer + NLI); wrong company with the right words (French vs British East India Company); thresholds are the original starting values, not calibrated; both sets are small and written by me. The reranker takes about 2.3 GB of GPU memory in fp32: with the 4-bit writer (about 5.5 to 6 GB) on the 8 GB card use `CRAG_RERANKER_DEVICE=cpu` or fp16.
- **Six fixes (2026-11-24, after the failure analysis; 166 tests pass):** (1) tokeniser: the invisible joiners U+200C/U+200D stay inside the word ("র‍্যামের" was cut into "র" + "্যামের") and `match_form` unifies joiners, long/short vowel signs (ঊ/উ, ী/ি) and case; (2) the index no longer drops words found in more than 5 % of the passages (it removed "বাংলাদেশ" from "বাংলাদেশে মোট কয়টি জেলা আছে?"; the limit is now 30 %); (3) `CorpusIndex.title_leads`: the lead passage of an article whose TITLE is a run of words of the question is always a candidate (column `ntitle`, built for the lead rows); (4) with a cross-encoder the grader orders by the raw logit (+ log of the tier weight and the order bonuses) instead of the sigmoid probability, which was 1.00 for every passage about the topic (`BgeReranker.score_raw`; the refiner too); (5) `ALIASES` map Bangla spellings of abbreviations to the Latin form (পিএইচ = pH, ডিএনএ = DNA, র‍্যাম = RAM, ...) in `stem`; (6) a result accepted on a strong score although the top passage lacks question words lists them as data in `missing_terms` (no text is added to the answer: a word like "বাংলাদেশ" missing from a correct answer would put a false warning on it). The index was rebuilt (2,218,219 passages, 289 s, 738 MB).
- **Result (writer offline, web off, bge reranker).** Metric that matters for the writer: is the expected fact inside the 3 passages it would read? Original 25 (seen while tuning): stand-in grader 13/25, bge + six fixes 19/25; refused 6 -> 2. Fresh 22 (written before the veto change): 14/20 -> 19/20 fact questions, refused 4 -> 0 (regexes are strict: "২.৯৯" vs "২৯৯", "২১শে" vs "২১ ফেব্রুয়ারি" are counted as misses). Fixed: 64 districts, pH = 7, RAM now retrieved (the answer still explains "র‍্যান্ডম" only). **Not fixed:** DNA full form still refused (the lead of the article "ডিএনএ" is a candidate but the grader does not accept it for "পূর্ণরূপ"), binary-search complexity (the corpus text has damaged formulas, "O(১)"), Newton's second law (a vague KB entry wins), false premises still accepted. **One-sentence answers got worse in 3 cases** although the fact is retrieved: partition of India (no year in the chosen sentence), speed of light (no value), Dhaka University (a sentence about a NEW 2026 university): the offline extractive step picks one sentence by word overlap; the writer reads all three passages. Latency about 1.3 s per question (GPU reranker).

## 2026-11-25: 06q finished (Qwen3-8B-Base, pairs_v6, 354 steps, 7.1 h on a T4)
- **Training:** train loss 0.50 -> 0.05; eval loss 0.1418 (epoch 1), 0.1209 (epoch 2), 0.1206 (epoch 3): no overfitting. Adapter (349 MB) in `mahmud1419/fydp-stage2-qwen3-ckpt/stage2_qwen3_v6_chatml_from_noext`; answers in `mahmud1419/fydp-results/results/stage2_qwen3_v6_chatml_from_noext/{generations,probe}.json` (read 2026-11-25; the held-out check was only printed in the notebook log, not saved).
- **The model never stops:** `stopped` 0/50 (the harness stops on `<|im_end|>` 151645 correctly). Every answer is followed by a stray "�" (49 of 50) and then junk ("(egt)", "(Initialized)", role words, Cyrillic / Arabic / Chinese words); the evaluation ran 105 s per prompt because every generation ran to 700 tokens (no repetition penalty in the test). Likely cause (NOT verified): LoRA-only training cannot teach the output for `<|im_end|>`, which a base model may not have learned; the earlier Alpaca-format model ended with `<|endoftext|>` and stopped 24/24.
- **The text before the junk:** clean, grammatical Bangla in most cases. Behaviour on plain requests WITHOUT sources: 9/24 test prompts and 10/26 probes give the exact refusal, including all 8 fact questions and the false-premise question (it does not invent facts); `১২ × ১৫ = ১৮০। এই উত্তর কোনো যাচাইকৃত উৎস থেকে নয়।` shows the labelled free answer. Weak points: 15/24 plain technical requests are still answered from memory, some garbled or wrong (probability, DNA "জাদুনি পদার্থ", transformer), 4 answers carry [১] citations although no sources were given, 2 loops (a dialogue, a photosynthesis paragraph), one probe answers "দিল্লি" then a refusal sentence. In the real pipeline a technical question always arrives WITH sources, so the plain-request numbers are not the product's behaviour; the held-out run WITH sources printed "wrongly refused 0/37", and its sample answers match the expected text almost word for word before the junk, but "cited in every sentence 4/37" and "exact refusal 0/2" were measured with the junk attached and are meaningless.
- **Done 2026-11-25 after the 06q result:** (1) `crag/generator.cut_junk` cuts every answer at the first U+FFFD or the first character of a script other than Bangla, Latin and Greek (Greek stays: π Ω θ); used by `postprocess` and the direct routes; U+FFFD also added to `STOP_SEQUENCES`; 168 tests pass (on the 50 saved 06q answers it takes the average from 135 to 25 words, Latin letters from 15.7 % to 0.7 %, distinct 4-grams from 0.50 to 0.98). (2) `notebooks/13q_merge_gguf_kaggle.ipynb` (NOT run): merges the final adapter (Stage 2 continued the Stage 1 adapter, rank 32, trained on a 4-bit NF4 base) into the bf16 `Qwen/Qwen3-8B-Base` on CPU, converts to GGUF (bf16) and Q4_K_M, tests three prompts with llama.cpp (sourced paragraph, plain technical request, rewrite) and uploads the GGUF to the PRIVATE repo `mahmud1419/fydp-stage2-qwen3-gguf`; Kaggle settings: Accelerator None, Internet On, secret HF_TOKEN. Local merge was ruled out: 27 GB free on `/home`, a local merge needs about 35 GB. **Next:** run 13q, download the GGUF (about 5 GB), load it in LM Studio as `fydp-stage2-qwen3`, rerun `fact_set.tsv` and `fact_set_fresh.tsv` with the writer on, and check false premises and the partial-evidence cases. Retraining with `<|endoftext|>` as the end token (about 7 h) stays an option.


## 2026-11-25 (evening): the writer runs as a GGUF, and a backend model (Gemini / GPT-OSS) checks the sources
- **Writer in LM Studio.** Notebook `13q_merge_gguf_kaggle.ipynb` ran on Kaggle after two fixes (a numpy/scipy mismatch after the pip install in cell 2: reinstall both, test the imports in a fresh process, restart the kernel; cell 2 now says so). Result: `mahmud1419/fydp-stage2-qwen3-gguf` (private, Q4_K_M, 5.03 GB, uploaded 19:54 UTC on 2026-11-24). Downloaded to `models/fydp-stage2-qwen3-gguf/` (git-ignored), imported with a hard link (`lms import -L`), loaded with `lms load ... --context-length 4096 --gpu max` (5.5 GB of 8 GB GPU). Raw test: the answer is followed by U+FFFD and junk as expected; `cut_junk` removes it.
- **Backend model (new).** A background LLM that never writes the answer and never supplies a fact. Modules: `crag/evidence.py`, `search_help.py`, `outline.py`, `reviewer.py`, `router_agent.py` (plus the older `agent.py`, a Groq query agent found in the repo, not written by this work). Description: `README.md` ("The backend model"), `docs/PIPELINE.md` sections 4c and 4d. Providers: Gemini chain (`gemini-3.6-flash`, `3.5-flash`, `3-flash-preview`, `3.5-flash-lite`, `3.1-flash-lite`) and GPT-OSS on Groq (`gpt-oss-120b`, `gpt-oss-20b`), with a rate-limit memory. The page has a dropdown (Auto / Gemini / GPT-OSS / Off) that applies per question.
- **Free-tier facts (measured, not read from a blog).** `gemini-2.5-flash` returns 404 for new accounts. `gemini-3.6-flash`: 20 requests a day on the free tier (Google's message), used up during the tests; resets at midnight Pacific = 14:00 Bangladesh time. Several newer models returned 429 / 503 / timeouts. Groq: both GPT-OSS models answer in about 0.4 s. A Google AI Pro subscription does not raise API quota (Google's docs).
- **48 fact questions, temperature 0, same writer, web off (`scripts/eval_e2e.py`, saved in `reports/t0_base.json` and `reports/t0_agent.json`).** Strict regex match on 45 fact questions: **34 with the Gemini agent, 34 without**; refused 5 vs 2; mean 35.8 s vs 20.8 s per question. Four agent calls failed (HTTP 429 on three models, 503 on two, no Groq key then), including the Tagore false premise, so the comparison is unfair to the agent. The agent helped on the boiling point (clean "১০০°"), the ohm answer and the Victory Day date; it refused Newton's second law and RAM, which the baseline answered, because it judged the sources "insufficient" (now soft by default). The regex is strict and a one-run difference of two questions is within the writer's variation. **After the later changes below the 48 have NOT been rerun.**
- **Router agent (given the router's rules).** Rules alone 33/33 on `data/eval/router_paraphrases.tsv`, but those phrasings were used while the rules were tuned, and the agent was asked on 0 rows (every row is either matched by a rule or a question), so the test says nothing about the agent. A fair test needs the 44-row template `data/eval/router_eval_template.csv` filled by the user.
- **Checked live with the real writer and the backend on:**
  - DNA full form: refused before; now "ডিঅক্সিরাইবোনিউক্লিক অ্যাসিড" through search help (71 s).
  - "রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?": was "১৯৩০ সালে বিজ্ঞানে" (a Raman sentence read as Tagore). Now GPT-OSS twice: "… বিজ্ঞানে নোবেল পুরস্কার পেয়েছেন, কিন্তু সূত্রগুলো দেখায় তিনি ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার পেয়েছেন। [১][২]"; Gemini: "… পাননি; তিনি ১৯১৩ সালে সাহিত্যে …"; backend off: also correct, because the dangling-pronoun guard removed the Raman sentence.
  - "বাংলাদেশের ৭০তম জেলার নাম কী?": GPT-OSS answers that the country has 64 districts so there is no 70th; backend off still refuses (the check needs the model).
  - Binary-search complexity: still refused (the corpus text of the formula is damaged).
  - A technical paragraph request ("কৃত্রিম বুদ্ধিমত্তা কী, তা … একটি অনুচ্ছেদে লিখুন") was written from memory with fake `[১][২][৩]` marks and "এইচ.আই.আই."; now answered from sources (58 words, three citations, "এআই"). Blockchain: 68 words.
  - Everyday paragraph with the reviewer: one nonsense sentence dropped from the rainy-season text and four from a letter, but weaker sentences stay ("গাছের মুড়ি ও ফল পাকা হয়").
- **Writer problems found from screenshots and fixed.** (1) At repeat penalty 1.12 the model wrote Cyrillic letters inside a sentence ("স пропোশনাল") and `cut_junk` cut the answer at that word: one retry at a lower penalty (`generate_guarded`; 1.0 and 1.05 gave clean text). (2) In a translation request the second instruction sentence was treated as text and printed in the answer: the router now ends the instruction at the first blank line and keeps following imperative sentences in it. (3) A style-word filter removed "তা" inside "বুদ্ধিমত্তা" (caught by a test): whole words only.
- **Not fixed.** Translation wording is still the 8B model's: "ব্যস্তানুপাতিক" came out as "অনুপাতিক" (a meaning error that nothing checks, NLI is off), "foreign key" as "বহিরঙ্গ কী", "টেবল" and "টেবিল" in one answer. A reviewed glossary (`kb/glossary.tsv`) was proposed, not built. Everyday paragraphs from memory still contain nonsense the reviewer misses. A technical topic that is not in `kb/topics.tsv` (for example ফটোসিনথেসিস) is still written from memory. The 300-word essay came out at about 216 words and took 261 s before per-section search help was switched off (not re-measured).
- **Tests:** 228 pass (new: `tests/test_evidence.py`, `test_new_steps.py`, `test_router_agent.py`, plus cases in the orchestrator, router and generator tests). New scripts: `scripts/eval_e2e.py` (resumable after a power cut), `eval_router_agent.py`, `try_new_steps.py`.
- **Next.** Rerun the 48 questions with the backend off and with GPT-OSS to check that the dangling-pronoun guard, the paragraph route and the glitch retry broke nothing; run Gemini again after the quota resets; fill the router template; decide on the glossary; add topic names for the five domains to `kb/topics.tsv`.


## 2026-11-26: translation, the quick path (term list + hint + retry + one sentence at a time)
- **Why.** Translation is a core method of the writing assistant and scored 40% (6 of 15) for every system. Reading the answers: 8 of 15 failed on technical TERMS (the writer transliterates or garbles: ফটোসিনথেসিস, হাইপোটেনিউস, প্লাসেই, "state language" -> রাজধানী ভাষা, "inversely proportional" -> অনুপাতিক) and not on the answer key.
- **Corpus mining first (scripts/mine_term_pairs.py, reports/term_pairs*.tsv).** Whole corpus: 61,430 English terms, 129,691 pairs, but only about 11 of 30 sampled pairs were right (title-based pairs are noisy). Textbooks (NCTB) only: 2,084 terms, 3,014 pairs, about 25 of 30 right (extra words stuck on the front), 15 of 30 test terms covered. An earlier statement that the corpus holds "thousands of reliable pairs" was wrong until the looser scan; the raw list is a candidate source, not a glossary.
- **Built.** kb/terms_expected.tsv (124 general terms with accepted alternative spellings) and 13 repair rules in kb/term_fixes.tsv, both generated by scripts/build_glossary.py (DRAFT, a person must review them); crag/term_check.py (expected_terms, hint, missing_of); crag/pipeline.py `_translate`: the terms found in the English text go into the writer's instruction ("পরিভাষা: hypotenuse = অতিভুজ"), one retry naming the terms that are missing, a text of 2 or more sentences is translated ONE SENTENCE at a time (the writer often translates only the first sentence of what it is given), and digits for English number words ("twenty" -> ২০) are no longer treated as new numbers (crag/normalize.number_words_in). Switches: CRAG_DISABLE=glossary | chunk | termfix. 236 tests pass.
- **Held-out set.** 15 new paragraphs (q181 to q195 in evaluation/data/build_questions.py), written AFTER the term list: 8 use terms that are in the list, 7 do not. Results in evaluation/results/exp_translation/ and exp_translation2/.
- **Result (automatic key, 30 items; the key and the term list are Claude's and unreviewed).** Everything off 10/30. Glossary + retry without chunking 18/30. Everything on with one-sentence chunks 19/30 (paired against everything off: 11 items only the new version gets right, 2 only the old). Original 15: 6 -> 10. Held-out terms IN the list: 2/8 -> 7/8. Held-out terms NOT in the list: 2/7 -> 2/7, no gain: the effect does not generalise beyond the list. Chunking on or off: 19 against 18, within noise, at +24 seconds per item (36 s against 12 s). The repair rules (termfix) changed nothing on this set.
- **Still wrong.** Meaning errors and inventions that no term list fixes: q188 "East India Company took control of Bengal" became a sentence that names Bangabandhu and a wrong person; q195 (inflation) and q192 (entropy) are nonsense; q193 left the English text untranslated; several outputs end before the last number (q158, q164, q155), cause not yet found. The metric also counts "log" in "O(log n)" as an English word.
- **Next.** Review the 124 terms; a bigger reviewed term list for the terms not covered; a meaning check against the English (backend model) for the invented sentences; find why outputs stop early; retraining only if these are not enough.


## 2026-11-26 (evening): early-stop fix, reranked-RAG baseline, glossary review, what the re-run showed
- **Early stops, root cause.** `crag/generator.cut_mixed_script` cut the answer at the first word that mixed Bangla and Latin letters. When the writer's junk was glued right after a FINISHED sentence (".. হয়।abc"), it dropped that last sentence too. Now the finished sentence is kept (test added). It affects every answer, most of all translations and long text.
- **Translation re-run (30 items, automatic key):** everything off 11/30; rule-based steps 22/30 (was 19/30 before the fix); rule-based steps + backend meaning check 22/30. The meaning check (`crag/translation_check.py`, flags `transcheck_*`) adds nothing measurable. Held-out sentences whose terms are NOT in the glossary stay at 2/7: the glossary does not generalize.
- **Term review.** Seven preferred forms in `scripts/build_glossary.py` were switched to the NCTB spellings (e.g. রিলেশনাল ডেটাবেজ, কুয়েরি, ভোল্টেজ, লিংকড লিস্ট); `kb/terms_expected.tsv` and `kb/term_fixes.tsv` regenerated. The 124 terms are still a draft that a person should read.
- **New baseline `rag_rerank`** (retrieve 15, bge rerank, top 3, writer; no grading, web, verifier or refusal), 155 questions without translation and everyday. Same questions, automatic score: plain RAG 41.6%, **reranked RAG 70.3%**, corrective RAG with guards off 74.2%, full system 80.6%. Paired tests (150 non-essay questions): reranking over plain RAG +29.7 points (p<0.0001); corrective RAG over reranked RAG only +3.3 [-4.0, +10.7], p=0.23 (NOT significant); full system over reranked RAG +10.0 [+3.0, +17.3], p=0.0008. So most of the earlier "corrective RAG" gain was the reranker; the backend model and guards are what add something.
- **Full re-run (195 questions, crag_gptoss, old run in brackets):** overall 80.0% (78.6%); fact 84/100 (84); false premise 17/25 (19.5); unanswerable 9/10; technical paragraph 14/15 (13); translation 22/30; everyday 9/10; essays 1/5 (2).
- **Why false premise and essays dipped: the backend was partly unavailable during the run.** In the re-run most evidence calls were answered by gpt-oss-20b (not 120b); `review_failed` 9 of 10 everyday items, `transcheck_failed` 7, `outline_failed` 5 of 5 essays. Re-asking q102-q104 ("70th/95th/100th district") later gave the correct "there is no such district" answer each time, so those three were quota failures, not a logic change. A failing backend step degrades silently to the rule-based answer, so a score depends on the free-tier quota at that moment. Essays are not a scoring bug: the five texts are really short (108 to 216 words, target 240) because the outline failed and sections were skipped for lack of evidence.
- **Not significant / not done.** Human grading of the sheets, review of the regex keys, essay set of only 5, glossary coverage beyond the listed terms, Windows test of the launchers.
- **Answer keys reviewed (2026-11-26).** The user read all 195 question keys (`evaluation/data/questions.jsonl`) and found them good. The automatic scores therefore rest on reviewed keys; the answers themselves have not been human-graded yet.
- **Glossary reviewed (2026-11-26).** The user checked all 129 rows of `kb/glossary_review.csv`: 127 right, 2 changed (derivatives → অন্তরজ, integral → যোগজ). The glossary is no longer an unreviewed draft.

## 2026-11-26 (night): why the backend steps failed, and which numbers are clean
- **Cause found: Groq's daily token limit.** A direct test request got "tokens per day (TPD): Limit 200000, Used 198744, Requested 2940" for `openai/gpt-oss-120b` (the free tier gives each model 200,000 tokens a day; the per-minute limit is 8,000). One evidence call costs about 3,000 tokens, so a model gives roughly 60 calls a day. A full 195-question run needs about 600,000 tokens. Gemini's free quota was already spent earlier. My first guess (a per-minute burst) was wrong; the daily limit was used up by the evaluation re-runs of that day.
- **Failure pattern in the late runs:** false-premise `evidence_failed` 18, everyday `review_failed` 6, essays `outline_failed` 5 of 5; the 29-answer re-run still had 23 degraded answers. A degraded answer silently falls back to the rule-based steps, so false premise (19.5 → 17 → 14.5 → 16.5), everyday and essay scores depend on the quota at that minute.
- **Which numbers are clean.** Run 1 (before the early-stop fix): 78.6% overall. First full re-run with the fix (`results/rerun_fix`): 80.0% overall, fact 84/100, translation 22/30; this run still had the backend working for fact and unanswerable. The false-premise, everyday and essay figures of the later re-runs (`rerun_fix2`, `rerun_fix3`) are NOT clean. Merging everything gives 79.7%. A clean figure for those three categories needs a re-run with a fresh quota (e.g. the next day), about 40 questions, 60 000 tokens.
- **Code change (`crag/evidence.py`).** A rate limit that clears within 20 s is now waited out once (Groq says "try again in 6.5s"; the old code only understood Gemini's "retry in", so every Groq 429 became a 60 s cooldown). Longer limits (a daily limit) still put the model in cooldown for as long as it says, at most 90 s. Failures are counted per model and reason (`429 daily token limit`, timeouts), together with tokens used; `/api/health` shows them as `backend_health`. 247 tests pass. The wait does not help against the daily limit.
- **Demo advice.** A Groq model allows about 60 evidence calls a day; Gemini's free tier is 20 requests a day for the newest model (resets about 14:00 Bangladesh time, midnight Pacific). Rehearse with a few questions the day before, not a full run, so the quota is full on the demo day. Check `backend_health` on the health page if a step seems to be skipped.
- **New:** `crag/term_suggest.py` (machine-suggested Bangla terms for technical words not in the glossary, `CRAG_TERMSUGGEST=1`, flag `termsuggest`): built and tested with fake providers, NOT yet measured on the held-out translation sentences (needs quota).
- **Correction (21:40).** `reports/quota_probe.py` first reported "at least 100000 tokens free"; that was wrong (Groq does not count a large `max_tokens` in its daily check), and a clean re-run (`results/rerun_fix4`) started on that report failed on Groq's daily limit again (10 of the first 15 answers `evidence_failed`), so it was stopped; its partial results are not used. The daily limit is a SLIDING 24 hours of 200 000 tokens per model: about 139 tokens come back per minute, about 8 300 per hour, and the quota is only full again after about a day without use. At 21:40 `gpt-oss-120b` had used 199 952 and `gpt-oss-20b` 198 875. The probe now sends a 9 000-token prompt, which Groq refuses at no cost and answers with the tokens used.

## 2026-11-27: clean re-run, term suggestion, corrected keys, backend model alone
- **Clean re-run (auto backend: Gemini first, then GPT-OSS; 70 questions, no backend step failed):** false premise 21.5/25 (the degraded runs of 26 Nov: 14.5 to 19.5), everyday 8/10, essay 1/5 (outline worked on 4 of 5, but 4 essays still under 240 words because sections without evidence are skipped), translation 22/30. Combined final run (facts, unanswerable, paragraphs from 26 Nov; the four categories from 27 Nov): **81.8% overall** (195 q), 83.5% on the 155 shared questions; **85.9% / 88.7% with corrected keys**.
- **Term suggestion** (`crag/term_suggest.py`, active on 28 of 30 paragraphs): 22/30 with it and 22/30 without; held-out paragraphs with unlisted terms 4/7 vs 2/7, but 3 paragraphs became wrong that were right (q154, q156, q194) against 3 that became right (q189, q192, q193). Net zero: optional switch, not a claimed gain.
- **Corrected keys** (`evaluation/data/key_corrections.json`, `metrics.set_corrected(True)`; approved keys in questions.jsonl untouched): 6 per-question fixes (q018, q039, q043, q048, q063, q088) and two generic repairs (LaTeX to plain text; digit + Bangla suffix). Effect on the 155 shared questions: full system 83.5% to 88.7%, Gemini alone 87.3% to 94.0%, reranked RAG 70.3% to 73.5%. Conclusions unchanged.
- **Backend model alone** (`backend_alone`: Gemini models then GPT-OSS, no sources): only 116 of 195 questions answered before both providers ran out of quota (fact 91/100, 96/100 corrected; false premise 14/16). The other 79 (unanswerable, paragraph, translation, everyday, essay, 9 false premise) must be run after the quota refills: `reports/run_backend_alone_tonight.sh` waits for 21:45 and resumes (`python evaluation/run_eval.py --systems backend_alone --out-dir clean_auto`). The `_api_alone` loop now skips a provider that is out of quota (it waited about 50 s per question before).
- **Report** rebuilt (68 pages, `report/`): new numbers, key-sensitivity section 4.3.10, partial backend-alone baseline marked as partial.

## 2026-11-27 (evening): UI demo in the report, source collection for essays
- Report: new section 4.4.1 "Interface Walkthrough" with six real screenshots (`report/figures/ui_*.png`: factual answer with source panel, false-premise correction with trace, same question with backend off, translation with glossary and meaning-check flags, essay with source list) and a table of page elements; the report is now 73 pages. The report build environment lives in `report/.venv-build` (python-docx, defusedxml).
- Essay changes made on 27 Nov (orchestrator/pipeline/outline): word count is read from the request, more sources per section, near-duplicate sentences removed, no fixed spare sections after a working outline, a topic-relevance check (too strict: it skipped a legitimate "causes of the war" section). Essay score stayed 0 of 5 with the strict key (240 words, 2 sections) in v2 and v3 (v3 averages 185 words and 12 sources); some sections still cite off-topic pages (see essay_v3).
- Knowledge base: all 248 development entries were marked `ok` on the author's statement (`data/kb_dev.review_note.txt`, backup `data/kb_dev.before_review.jsonl`); the page banner is gone; evaluation numbers predate this change.

## 2026-12-02: repo restructure
- `Rag_llm/` replaced by `bangla-cl-crag/` (CL-CRAG system); Llama-era notebooks, logs and caches removed; old notebook guide moved to `docs/TRAINING_GUIDE.md`.
- One-command setup (`setup.sh`, `setup.bat`, `setup.command`) and `run_app.sh` / `run_app.bat`. Large files (data, models, RAG passages and index) live on a public Hugging Face repo; `scripts/hf_assets.py upload` / `download` moves them, and no login is needed to download.
- Docs refreshed on 2026-12-07: STATUS (this summary), TRAINING_GUIDE, PIPELINE and its diagram, CONTRIBUTIONS, README test count. `docs/rag_system/` is the 2026-11-21 design note and is historical; the current design is in `bangla-cl-crag/docs/ARCHITECTURE.md`.

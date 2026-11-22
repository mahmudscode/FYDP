# FYDP status: done and to do (2026-11-21)

Bangla academic LLM: **Llama-3.1-8B + QLoRA**. Stage 1 continues pre-training on Bangla text. Stage 2 is instruction tuning. RAG supplies the facts.
Hub (all private, user `mahmud1419`): `fydp-project` (data), `fydp-results` (answers), `fydp-stage2-ckpt` (adapters), `fydp-stage1-*-ckpt`.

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
- **RAG corpus is built:** `rag_corpus/`, 3.07M passages by default.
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
   - retriever over `rag_corpus/`: BM25 and/or a multilingual embedding model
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

# FYDP: Bangla academic/technical LLM (Llama-3.1-8B, QLoRA)

**Read this first.** The RTX 5070 Ti PC is no longer available, so training runs go to Kaggle: use `notebooks/05k_stage1_kaggle.ipynb` in place of notebook 05 (it has its own setup steps). This file says what is already done, in what order to run the notebooks, and what to check at each step. Where it says "the 5070 Ti PC", read "Kaggle".

Everything is run from notebooks in `notebooks/`. There are no separate scripts to run.

## 1. Where things stand

| Step | Notebook | Status |
|---|---|---|
| Environment check | `00_environment_check` | Run on every new PC |
| Corpus audit | `01_corpus_audit` | Done (optional) |
| Decontamination | `02_decontamination` | **Done.** 248 chunks flagged (about 0.12%), 184 of 4,235 SOMAJGYAAN questions (4.3%) have a matching 6-word phrase in the corpus. **Left in the data on purpose** (`WRITE_CLEAN = False`). BnMMLU was **not** checked (gated). Report this overlap in the write-up. Evidence: `data/decontam/flagged.csv` |
| Tokenizer extension | `03_tokenizer_extension` | **Done.** `N_NEW = 8000`, saved in `models/tokenizer_ext_llama3.1-8b_8000/` (136,256 tokens). Technical-term fragmentation 10.57 to 3.05 sub-tokens per term on held-out text, round-trip failures 0.0%. Llama-3.1-8B has separate input and output embeddings (`tied = False`) |
| Baseline evaluation | `04_evaluation` | **Check:** if `results/baseline_llama3.1-8b.json` does not exist, run it first (see step 2 below) |
| Stage 1 training | `05_stage1_continued_pretraining` | Not run yet. Written and checked for syntax only |
| Stage 2 training | `06_stage2_instruction_tuning` | Not run yet |
| Generation quality | `07_generation_eval` | Written and tested on fake data only. 24 fixed prompts, automatic checks (repetition etc.), blind rating sheet and rubric. **Review the prompts and the rubric before the first real run** |
| Final evaluation | `04_evaluation` again | After training |
| Corpus rebuild | `10_corpus_pipeline` | Not needed. Only for rebuilding the corpus |

Corpus used for training: `data/batc_v5` (200,012 train / 4,226 val chunks). Model: `meta-llama/Llama-3.1-8B` (gated; the Hugging Face account `mahmud1419` has access).

## 2. What to do next, in order (written for the 5070 Ti; on Kaggle use notebook 05k)

**Before you start, check the project folder has:** `data/batc_v5/`, `data/benchmarks/`, and `models/tokenizer_ext_llama3.1-8b_8000/` (notebook 05 stops without it). On Kaggle the setup cell in `05k_stage1_kaggle.ipynb` downloads these from your private Hugging Face repo.

1. **`00_environment_check`.** Every line must say OK. Log in to Hugging Face when it asks (read token of the account with Llama access). If PyTorch cannot use the GPU, use the fix cell in that notebook, restart the kernel, run it again.
2. **`04_evaluation` (baseline), only if the baseline result is missing.** Keep `ADAPTER_DIR = None`, `BENCH = 'somajgyaan'`. It downloads the 16 GB model the first time. It writes `results/baseline_llama3.1-8b.json`. Do this **before** training, otherwise there is no "before" number.
3. **`05` smoke test.** Leave `SMOKE_TEST = True` and run all cells (20 steps). It picks the micro-batch from the GPU memory (4 on 16 GB). Read the last lines it prints:
   - `peak GPU memory`: must stay well under 16 GB. If you see a CUDA out-of-memory error, set `MICRO_BS = 2` and `GRAD_ACCUM = 32 // MICRO_BS`, restart the kernel, run again.
   - `tokens/s` and `20M tokens would take ~X h`: decide from this whether the 20M-token default (`TARGET_TOKENS`) fits the time you have.
   - The loss in the logs should go down, not stay flat or show `nan`.
   - The three sample sentences at the end are only a sanity check after 20 steps. Gibberish is expected here.
4. **`05` real run.** Set `SMOKE_TEST = False`, restart the kernel, run all cells. This is the long run. Checkpoints are saved every 100 steps in `models/stage1_llama3.1-8b/ckpt`. If it is interrupted, restart the kernel and run all cells again; it resumes from the last checkpoint. Do not let the PC sleep or restart. The result is `models/stage1_llama3.1-8b/final` (adapter plus tokenizer).
5. **Before `06`, make the instruction data (optional but strongly advised).** Without it, `06` uses only 3,000 template pairs (a title and the first paragraph of a Wikipedia article), which teach the model to restate article openings. Add hand-written pairs to `data/instruct/pairs_manual.jsonl`, one JSON object per line: `{"instruction": "...", "input": "", "output": "..."}`. Hand-check a sample.
6. **`06` smoke test, then real run.** Same pattern: `SMOKE_TEST = True` first (10 steps), then `False`. Needs the Stage 1 output. Result: `models/stage2_llama3.1-8b/final`.
7. **Ablations (needed for the report).** Notebook 05 has two switches: `EXTEND_TOKENIZER = False` (plain base tokenizer, same amount of text) and `SHARE = {'core': 0.75, 'general': 0.25}` (no `web_tech`). Each gets its own folder (`_noext`, `_noweb`). Keep `TARGET_TOKENS`, `SEED` and `MAX_LEN` identical to the main run. These are two more full runs, so if time is short use a smaller `TARGET_TOKENS`, but the **same** value for all three runs.
8. **`04_evaluation` on the trained model.** Set `ADAPTER_DIR = ROOT / 'models' / 'stage1_llama3.1-8b' / 'final'` (or the stage 2 path) and change `RUN_NAME` (for example `stage1_llama3.1-8b`) so it does not overwrite the baseline. The last cell lists all runs side by side: accuracy and bits per character. Compare with the baseline.
9. **`07_generation_eval` for every model state** (base, Stage 1, Stage 2, each ablation). Change `RUN_NAME` and `ADAPTER_DIR` each time; it never overwrites a finished run. Then set `RUNS` and `BUILD_SHEET = True` to make the blind sheet, give a copy to at least **two raters** (`results/rating_sheet_<name>.csv`), and run the last cell. The rubric is inside the notebook. Technical Consistency = the `terminology` score.

## 3. How to read the results

- **Bits per character** is the fair comparison between the base and the extended tokenizer. Lower after training means the model fits Bangla academic text better.
- **Accuracy** is on SOMAJGYAAN (social studies, so it is not a STEM test). Look at the `+/-` figure; small differences inside it mean nothing. Remember the 4.3% overlap noted above.
- **Generation quality** (notebook 07) is the measure closest to the project goal. Look first at `distinct_4gram` (low means looping) and how many answers stopped by themselves.
- Do not claim the model beats GPT-4o or TigerLLM. The honest claim is improvement over its own base on these measures.
- If accuracy or bits per character gets **worse** after Stage 1, stop and send the numbers to Claude before running Stage 2.

## 4. When you are done

1. Copy back to the HDD: `models/` (adapters and tokenizer), `results/`, and any notebook outputs you want to keep.
2. Do not copy `.hf_cache/` (16 GB) unless you want it.
3. **Log out of Hugging Face on the friend's PC.** In a notebook: `from huggingface_hub import logout; logout()`. Revoke the token at huggingface.co/settings/tokens if you will not use it again.
4. Send the printed outputs (smoke test numbers, final loss, `results/*.json`) to Claude to check.

## 5. Known gaps (not done)

- `web_tech` (34,959 docs) is noisy; only a 12-document spot check was done.
- Only 164 journal/textbook records (about 17M characters) are real academic text. More is needed.
- BnMMLU contamination and evaluation need gated access (https://huggingface.co/datasets/samanjoy2/BnMMLU).
- Instruction data does not exist yet apart from the templates. **Still to do by hand: 200 to 500 pairs** in `data/instruct/pairs_manual.jsonl`. Do not copy the notebook 07 prompts into it.
- Raters for notebook 07 must be found, and the 24 prompts reviewed.
- The Stage 1 recipe has never been run end to end, so treat the smoke test as the real test of the code.

## 6. Where things are

| What | Path |
|---|---|
| Training data | `data/batc_v5/train.jsonl`, `val.jsonl` |
| Data cards | `data/README.md`, `data/batc_v5/README.md` |
| Benchmarks | `data/benchmarks/` |
| Extended tokenizer | `models/tokenizer_ext_llama3.1-8b_8000/` |
| Stage 1 / Stage 2 outputs | `models/stage1_llama3.1-8b/final`, `models/stage2_llama3.1-8b/final` |
| Evaluation results | `results/*.json`, `results/generations_*.json`, `results/rating_sheet*.csv` |
| Pipeline and to-do list | `docs/PIPELINE.md` |

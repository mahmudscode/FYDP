# FYDP: Bangla academic/technical LLM (Qwen3-8B-Base, QLoRA)

**Read this first.** The active base model is `Qwen/Qwen3-8B-Base` (8.2B total parameters, about 6.95B excluding embeddings; this is the Qwen3 model closest to “7B”). Stage 1 and Stage 2 training run on Kaggle: use `notebooks/05k_stage1_kaggle.ipynb` and `notebooks/06k_stage2_kaggle.ipynb`. This file says what is already done, in what order to run the notebooks, and what to check at each step. Older Llama experiment notebooks and their recorded results remain historical; use the Qwen3 notebook path listed here.

Run `00_environment_check`, `03_tokenizer_extension`, `04_evaluation`, and `07_generation_eval` locally when the model and data fit your PC. If 4-bit Qwen evaluation runs out of memory locally, use `08k_evaluation_kaggle` on Kaggle instead. Run `05k_stage1_kaggle`, `06k_stage2_kaggle`, and `08k_evaluation_kaggle` on Kaggle. Stage 1 and Stage 2 require a Kaggle GPU; set Internet On and add `HF_TOKEN` as a Kaggle Secret for the private dataset/checkpoint repo. The Kaggle setup uses Transformers 5.20.2, which supports Qwen3 (the model card requires Transformers 4.51 or newer).

## 1. Where things stand

| Step | Notebook | Status |
|---|---|---|
| Environment check | `00_environment_check` | Run on every new PC |
| Corpus audit | `01_corpus_audit` | Done (optional) |
| Decontamination | `02_decontamination` | **Done.** 248 chunks flagged (about 0.12%), 184 of 4,235 SOMAJGYAAN questions (4.3%) have a matching 6-word phrase in the corpus. **Left in the data on purpose** (`WRITE_CLEAN = False`). BnMMLU was **not** checked (gated). Report this overlap in the write-up. Evidence: `data/decontam/flagged.csv` |
| Tokenizer extension | `03_tokenizer_extension` | Rebuild for Qwen3. Output goes to `models/tokenizer_ext_qwen3-8b_8000/`; do not reuse the Llama tokenizer or embedding rows. |
| Baseline evaluation | `04_evaluation` | **Check:** if `results/baseline_qwen3-8b.json` does not exist, run it first (see step 2 below) |
| Stage 1 training | `05k_stage1_kaggle` | Run on Kaggle; first do the 20-step smoke test |
| Stage 2 training | `06k_stage2_kaggle` | Run on Kaggle; first do the MEMTEST |
| Generation quality | `07_generation_eval` | Written and tested on fake data only. 24 fixed prompts, automatic checks (repetition etc.), blind rating sheet and rubric. **Review the prompts and the rubric before the first real run** |
| Final evaluation | `04_evaluation` again | After training |
| Corpus rebuild | `10_corpus_pipeline` | Not needed. Only for rebuilding the corpus |

Corpus used for training: `data/batc_v5` (200,012 train / 4,226 val chunks). Model: `Qwen/Qwen3-8B-Base` (public Hugging Face checkpoint).

## 2. What to do next, in order (for the current Kaggle workflow)

**Before Kaggle Stage 1:** run `03_tokenizer_extension` locally, then upload its `models/tokenizer_ext_qwen3-8b_8000/` folder to the private `mahmud1419/fydp-project` dataset repo. Confirm that repo also contains `data/batc_v5/` and `data/benchmarks/`. Kaggle downloads those files in the Stage 1 setup cell.

1. **`00_environment_check`.** Every line must say OK. The base model is public. Kaggle still needs `HF_TOKEN` in Secrets for the private project-data repo. The Qwen base is public, so no gated-model approval is needed. If PyTorch cannot use the GPU locally, use the fix cell, restart the kernel, and rerun it.
2. **`04_evaluation` (baseline), only if the baseline result is missing.** Keep `ADAPTER_DIR = None`, `BENCH = 'somajgyaan'`. It downloads the 16 GB model the first time. It writes `results/baseline_qwen3-8b.json`. Do this **before** training, otherwise there is no "before" number.
3. **`05k_stage1_kaggle` smoke test.** Leave `SMOKE_TEST = True` and run all cells (20 steps). It selects a micro-batch based on the Kaggle GPU memory. Read the last lines it prints:
   - `peak GPU memory`: must stay well under 16 GB. If you see a CUDA out-of-memory error, set `MICRO_BS = 2` and `GRAD_ACCUM = 32 // MICRO_BS`, restart the kernel, run again.
   - `tokens/s` and `20M tokens would take ~X h`: decide from this whether the 20M-token default (`TARGET_TOKENS`) fits the time you have.
   - The loss in the logs should go down, not stay flat or show `nan`.
   - The three sample sentences at the end are only a sanity check after 20 steps. Gibberish is expected here.
4. **`05k_stage1_kaggle` real run.** Set `SMOKE_TEST = False`, restart the kernel, run all cells. This is the long run. Checkpoints are pushed to the Qwen-specific private Hub repo every 50 steps. If the Kaggle session is interrupted, restart the notebook and run all cells again; it resumes from that repo. The final adapter is also saved under `models/stage1_qwen3-8b/final`. Keep the Kaggle session running until the checkpoint has reached the Hub. The result is `models/stage1_qwen3-8b/final` (adapter plus tokenizer).
5. **Before `06`, make the instruction data (optional but strongly advised).** The Kaggle Stage 2 notebook uses your hand-written and reviewed instruction pairs plus the selected v2/v3 sets; review their status before training. Add hand-written pairs to `data/instruct/pairs_manual.jsonl`, one JSON object per line: `{"instruction": "...", "input": "", "output": "..."}`. Hand-check a sample.
6. **`06k_stage2_kaggle` smoke test, then real run.** Run `MEMTEST = True` first, then `False` for training. By default this notebook instruction-tunes the Qwen base; change `START_FROM` to `noext` only if you ran the no-tokenizer-extension Stage 1 ablation. Its output is saved in the Qwen-specific Stage 2 repo.
7. **Ablations (needed for the report).** The Stage 1 Kaggle notebook has two switches: `EXTEND_TOKENIZER = False` (plain base tokenizer, same amount of text) and `SHARE = {'core': 0.75, 'general': 0.25}` (no `web_tech`). Each gets its own folder (`_noext`, `_noweb`). Keep `TARGET_TOKENS`, `SEED` and `MAX_LEN` identical to the main run. These are two more full runs, so if time is short use a smaller `TARGET_TOKENS`, but the **same** value for all three runs.
8. **`04_evaluation` on the trained model.** Set `ADAPTER_DIR = ROOT / 'models' / 'stage1_qwen3-8b' / 'final'` (or use `08k_evaluation_kaggle` for Kaggle evaluation) and change `RUN_NAME` (for example `stage1_qwen3-8b`) so it does not overwrite the baseline. The last cell lists all runs side by side: accuracy and bits per character. Compare with the baseline.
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
| Extended tokenizer | `models/tokenizer_ext_qwen3-8b_8000/` |
| Stage 1 / Stage 2 outputs | Kaggle local outputs under `models/`; private Hub checkpoint repos `mahmud1419/fydp-stage1-qwen3-ckpt` and `mahmud1419/fydp-stage2-qwen3-ckpt` |
| Evaluation results | `results/*.json`, `results/generations_*.json`, `results/rating_sheet*.csv` |
| Pipeline and to-do list | `docs/PIPELINE.md` |

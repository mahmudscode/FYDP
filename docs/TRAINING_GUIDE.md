# Training guide: Qwen3-8B-Base, two stages, QLoRA (updated 2026-12-07)

**Read this first.** The model is `Qwen/Qwen3-8B-Base` (8.2B parameters). The path that produced the served writer is: `05q` (Stage 1) → `11q` (check Stage 1) → `06q` (Stage 2) → `13q` (merge and GGUF). All four run on Kaggle (GPU T4, Internet On, `HF_TOKEN` in Kaggle Secrets for the private repos). Everything else in `notebooks/` is support work. `05k` and `06k` are earlier Qwen3 versions of Stage 1 and Stage 2 (Alpaca-style prompts, older instruction sets); they are kept for the record, **do not use them for a new run**. The Llama-3.1 notebooks were removed from the tree (git history, commit `4d7c8a2`).

Results of this path are in [STATUS.md](STATUS.md). Final numbers: Stage 1 bits per character 1.268 → 1.190, MCQ unchanged (55.5% → 55.0%); Stage 2 trained 3 epochs on `pairs_v6.jsonl`.

## 1. The notebooks

| Step | Notebook | Where | What it does |
|---|---|---|---|
| Environment check | `00_environment_check` | local | Every line must say OK |
| Corpus audit | `01_corpus_audit` | local | Optional |
| Decontamination | `02_decontamination` | local | **Done.** 248 chunks flagged (about 0.12%); 184 of 4,235 SOMAJGYAAN questions (4.3%) have a matching 6-word phrase in the corpus. Left in the data on purpose (`WRITE_CLEAN = False`). BnMMLU was not checked (gated). Report the overlap. Evidence: `data/decontam/flagged.csv` |
| Tokenizer extension | `03_tokenizer_extension` | local | Prototype only. **Not used in the final model:** Stage 1 ran with Qwen3's own tokenizer (the `_noext` run). Keep for the ablation story |
| Baseline evaluation | `04_evaluation` | local | Base-model MCQ and bits per character (the "before" numbers) |
| **Stage 1** | `05q_stage1_qwen3_kaggle` | Kaggle, about 7 to 8 h | LoRA on `batc_v5`, Qwen3 tokenizer, LR 1e-4, warmup 10%, mix 60/20/20 (core/general/web_tech), `TARGET_TOKENS = 3.3M`. Checkpoints are pushed to `mahmud1419/fydp-stage1-qwen3-ckpt-noext` |
| **Check Stage 1** | `11q_evaluate_qwen3_kaggle` | Kaggle, about 2 to 3 h | Base vs Stage 1 adapter: MCQ, fair bits per character, generations. The decision rule is in the notebook. Writes `results/comparison_qwen3_stage1.json` |
| **Stage 2** | `06q_stage2_chatml_kaggle` | Kaggle, about 7 h | Instruction tuning on top of the Stage 1 adapter (`START_FROM = 'noext'`) with `data/instruct/pairs_v6.jsonl` (ChatML, 3 epochs). Loss only on the assistant text and `<\|im_end\|>`. Output: `mahmud1419/fydp-stage2-qwen3-ckpt/stage2_qwen3_v6_chatml_from_noext` |
| **Merge + GGUF** | `13q_merge_gguf_kaggle` | Kaggle, CPU only | Merges the adapter into bf16 `Qwen/Qwen3-8B-Base`, converts to GGUF (bf16 and Q4_K_M), tests three prompts with llama.cpp, uploads to `mahmud1419/fydp-stage2-qwen3-gguf`. Settings: Accelerator None, Internet On |
| Generation eval | `07_generation_eval` | local | 24 fixed prompts, automatic checks (repetition etc.), blind rating sheet and rubric |
| Kaggle evaluation | `08k_evaluation_kaggle` | Kaggle | Same as `04` when the local GPU is too small |
| Rating analysis | `12_rating_analysis` | local | Reads the filled rating sheets |
| Corpus rebuild | `10_corpus_pipeline` | local | Only for rebuilding the corpus |
| Local Stage 2 | `06l_stage2_local` | local, 8 GB | Capped at 640 tokens; old Llama-era data. Not for the final model |

Kaggle uses Transformers 5.20.2, which supports Qwen3.

## 2. Re-running the pipeline, in order

1. **Data on the Hub.** `mahmud1919/fydp-project` must contain `data/batc_v5/`, `data/benchmarks/` and `data/instruct/pairs_v6.jsonl`. After editing any data file, upload it before the Kaggle run (`scripts/hf_assets.py upload`, or `HfApi().upload_file`).
2. **Baseline (once).** `04_evaluation` with `ADAPTER_DIR = None`. Writes `results/baseline_qwen3-8b.json`. Without it there is no "before" number.
3. **Stage 1.** In `05q`, first `SMOKE_TEST = True` (20 steps). Read the last lines: peak GPU memory (well under 16 GB; if out of memory set `MICRO_BS = 2` and `GRAD_ACCUM = 32 // MICRO_BS`), tokens per second, and that the loss goes down and is not `nan`. Then `SMOKE_TEST = False`, Save & Run All. If the session dies, rerun all cells: it resumes from the Hub repo. Keep the session open until the last checkpoint is on the Hub.
4. **Check Stage 1 with `11q`.** If MCQ accuracy or bits per character gets worse, stop and look at the numbers before Stage 2.
5. **Stage 2.** In `06q`, first `MEMTEST = True` (3 steps on the longest conversations; prints memory and a time estimate; `MAX_LEN` is 2048), then `MEMTEST = False`, Save & Run All. fp16 on the T4: the notebook has a NaN guard after training.
6. **Known behaviour of the Stage 2 model:** it trains fine but never emits its end token, so junk follows the answer. The app removes it with `crag/generator.cut_junk`. Retraining with `<|endoftext|>` as the end token (about 7 h) is optional.
7. **Merge and serve.** Run `13q` (a local merge needs about 35 GB of disk). Download the 5 GB Q4_K_M file; the README shows the `lms import` and `lms load` commands.
8. **Evaluate the whole system** with `bangla-cl-crag/evaluation/` (195 questions, resumable after a power cut) and `scripts/eval_e2e.py`. Notebook `07` is for the writer alone.

Instruction data is built by scripts, not by hand: `data/instruct/v6/build_v6.py` (rules in `data/instruct/v6/SPEC.md`). Earlier sets (`pairs_v2_claude.csv`, `pairs_full_v4.csv`) are kept but not used by the final model. Pairs written by Claude have not been reviewed pair by pair; the 2026-11-23 read-through of v3 is described in STATUS.md.

## 3. How to read the results

- **Bits per character** is the fair comparison between models with different tokenizers. Lower after training means a better fit to Bangla academic text.
- **MCQ accuracy** is on SOMAJGYAAN (social studies, not STEM). Look at the paired test (McNemar) and the interval; small differences mean nothing. Remember the 4.3% overlap.
- **Generation quality** is closest to the project goal. Look at `distinct_4gram` (low means looping) and how many answers stopped by themselves.
- Do not claim the model beats GPT-4o or TigerLLM. The honest claim is improvement over its own base on these measures, and the RAG results in STATUS.md.

## 4. When you are done on a borrowed PC

1. Copy back `models/`, `results/` and any outputs you want. Do not copy `.hf_cache/` (16 GB).
2. Log out of Hugging Face: `from huggingface_hub import logout; logout()`. Revoke the token at huggingface.co/settings/tokens if you will not use it again.

## 5. Known gaps

- `web_tech` (34,959 docs) is noisy; only a 12-document spot check was done.
- Only 164 journal and textbook records (about 17M characters) are real academic text.
- BnMMLU contamination and evaluation need gated access (https://huggingface.co/datasets/samanjoy2/BnMMLU).
- The 24 generation prompts and the rubric in `07` have had one reader, and a second rater has not been found.
- Stage 1 and Stage 2 ablations on the tokenizer extension and on dropping `web_tech` were not run (only the `_noext` run exists).

## 6. Where things are

| What | Path |
|---|---|
| Training data | `data/batc_v5/train.jsonl`, `val.jsonl` |
| Instruction pairs | `data/instruct/pairs_v6.jsonl` |
| Data cards | `data/README.md`, `data/batc_v5/README.md` |
| Benchmarks | `data/benchmarks/` |
| Checkpoint repos (private) | `mahmud1919/fydp-stage1-qwen3-ckpt-noext`, `mahmud1919/fydp-stage2-qwen3-ckpt`, `mahmud1919/fydp-stage2-qwen3-gguf` |
| Served writer | `models/fydp-stage2-qwen3-gguf/` (from Hugging Face) |
| Evaluation results | `results/`, and `bangla-cl-crag/evaluation/results/` for the RAG system |
| Status and pipeline | `docs/STATUS.md`, `docs/PIPELINE.md` |

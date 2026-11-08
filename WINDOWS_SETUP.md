# Running the FYDP notebooks on the Windows training PC

Target machine: Windows 11, RTX 5070 Ti (16 GB), Ryzen 9, 32 GB RAM.

## 1. What to copy

Copy the whole `FYDP` folder from the HDD to an **internal SSD** on the PC (not to run from the HDD: loading a 16 GB model and writing checkpoints from a spinning disk is slow). Needs about 40 GB free.

| Copy | Skip |
|---|---|
| `notebooks/`, `tools/`, `docs/`, `data/` (3.6 GB), `requirements.txt`, the `.bat` files | `.venv/` (Linux environment, does not work on Windows) |
| | `batc_train.jsonl` (3.2 GB raw file; training uses `data/batc_v5`. Keep it on the HDD for rebuilding the corpus) |
| | `data/mined/` and `data/titulm_sample/` if you want a smaller copy (only needed to rebuild the corpus) |

The HDD must be NTFS or exFAT to be read by Windows (ext4 is not).

## 2. One-time setup (about 15 min plus downloads)

1. Install the latest **NVIDIA driver** (580 or newer; get it from nvidia.com/drivers).
2. Install **Python 3.12**: `winget install Python.Python.3.12` (then reopen the terminal).
3. Double-click **`setup_windows.bat`**. It creates `.venv`, installs PyTorch (CUDA 13.0 build), the other packages, and registers the Jupyter kernel `FYDP (.venv)`. This is the only step outside a notebook.
4. Double-click `start_jupyter.bat`, open **`00_environment_check`** and run it top to bottom. Every line must say OK. It also does the Hugging Face login and has a fix cell if PyTorch does not work with the GPU.

**Hugging Face token:** Llama-3.1-8B is gated. Use a *read* token from an account that has accepted the licence at https://huggingface.co/meta-llama/Llama-3.1-8B. When you are done, run `from huggingface_hub import logout; logout()` in a notebook so the token does not stay on the friend's PC.

## 3. Every session

Double-click **`start_jupyter.bat`** (it also stops the PC from sleeping, and keeps the downloaded model in `.hf_cache\` inside the project). Open notebooks from the left panel. Keep the window open while training; do not let Windows Update restart the PC (set active hours).

## 4. Order of notebooks

| # | Notebook | Notes |
|---|---|---|
| 0 | `00_environment_check` | Run first on the new PC. |
| 1 | `01_corpus_audit` | Optional re-check. Label `data/review/web_tech_review.csv` by hand. |
| 2 | `02_decontamination` | Before training. |
| 3 | `04_evaluation` | Run on the **base** model first: this is the "before" number. |
| 4 | `03_tokenizer_extension` | Builds `models/tokenizer_ext_llama3.1-8b_8000/`. Downloads Llama (16 GB) the first time. |
| 5 | `05_stage1_continued_pretraining` | Starts with `SMOKE_TEST = True` (20 steps). Check peak memory and tokens/s, then set `SMOKE_TEST = False` for the real run. |
| 6 | `06_stage2_instruction_tuning` | Same: smoke test first. Needs the Stage 1 output. Hand-made pairs go in `data/instruct/pairs_manual.jsonl`. |
| 7 | `04_evaluation` again | Point it at the trained adapter, compare with step 3. |
| 8 | `07_generation_eval` | Fixed prompts and blind human rating, once per model state. See README.md. |

Notebooks 05 and 06 choose the micro-batch from the GPU memory (4 on a 16 GB card, 1 on 8 GB); the effective batch size stays the same. If the smoke test reports CUDA out-of-memory, set `MICRO_BS = 2` (and `GRAD_ACCUM = 32 // MICRO_BS`).

Training resumes from the last checkpoint (saved every 100 steps in `models\...\ckpt`), so if the run is interrupted, re-run the notebook cells and it continues.

## 5. Getting results back

Copy `models\` (adapters, tokenizer, checkpoints) back to the HDD. The final adapter is in `models\stage1_llama3.1-8b\final` and `models\stage2_llama3.1-8b\final`. Do not copy `.hf_cache\` back unless you want the 16 GB base model with you.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `no kernel image is available` | Wrong PyTorch build. Use the fix cell in notebook 00, then restart the kernel. |
| Notebook 00 says torch cannot see CUDA | Driver too old or CPU-only torch was installed. Update the driver, then use the fix cell. |
| 401/403 downloading Llama | Token missing, or the account has not accepted the licence. |
| Out of memory in smoke test | Lower `MICRO_BS` (see above); close browsers/games using the GPU. |
| Kernel "FYDP (.venv)" missing in Jupyter | `rerun `setup_windows.bat`` |
| Very long path errors | Keep the project at a short path such as `D:\FYDP`. |

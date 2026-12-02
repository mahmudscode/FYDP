# Bangla CL-CRAG — MacBook M4 Setup & Run Guide

This folder contains the complete, self-contained **Bangla CL-CRAG** project (code, verified Knowledge Base, 2.2M-passage SQLite corpus index, `.env` API keys, `bge-reranker-v2-m3`, and your fine-tuned `fydp-stage2-qwen3` GGUF model).

---

## Step 1 — Copy from Pendrive to `Documents`

1. Plug the pendrive into your **MacBook M4**.
2. Drag the entire **`Bangla-CL-CRAG`** folder from the pendrive into your Mac's **`Documents`** folder so its path is:
   ```
   ~/Documents/Bangla-CL-CRAG
   ```
   > **Important:** Copy it to `Documents` before running! The pendrive is formatted as FAT32 (4 GB max file size), so the 4.7 GB Qwen3 GGUF model was split into 2 parts (`.part.aa` and `.part.ab`). The launcher script automatically rejoins them inside `~/Documents/Bangla-CL-CRAG/` on the first run.

---

## Step 2 — One-Time Permission (Allows Double-Click)

FAT32 pendrives do not store macOS executable permissions. Open **Terminal** once and run:

```bash
chmod +x ~/Documents/Bangla-CL-CRAG/Run_Bangla_CL_CRAG.command ~/Documents/Bangla-CL-CRAG/run_mac.sh
```

---

## Step 3 — Run the Project (One Click!)

- **Option A (Double-click):** Open `Documents → Bangla-CL-CRAG` in Finder and double-click **`Run_Bangla_CL_CRAG.command`**.
  *(If macOS shows a security popup on the first click, right-click `Run_Bangla_CL_CRAG.command` → **Open** → **Open**.)*
- **Option B (Terminal):**
  ```bash
  bash ~/Documents/Bangla-CL-CRAG/run_mac.sh
  ```

### What the Script Does Automatically
1. Rejoins the split `qwen3-8b-fydp-v6-Q4_K_M.gguf` model on first run (and cleans up the `.part.*` files).
2. Checks for **Python 3** (installs via Homebrew if missing).
3. Creates `.venv_mac` and installs all Python packages (`fastapi`, `uvicorn`, `torch`, `transformers`, `sentencepiece`, `pypdf`, `python-docx`, etc.) on first run.
4. Checks for **LM Studio** (installs via Homebrew or opens the Mac download page if missing), imports `fydp-stage2-qwen3`, starts the local API server on port `1234`, and loads the model onto your **M4 Metal GPU**.
5. Enables **Apple Silicon Metal (`mps`)** for `bge-reranker-v2-m3`.
6. Launches the web app and automatically opens **http://127.0.0.1:5000** in your browser.

---

## Useful Manual Commands (If Needed)

### Start Manually from Terminal
```bash
cd ~/Documents/Bangla-CL-CRAG/bangla-cl-crag
CRAG_EVIDENCE=1 CRAG_SEARCH_HELP=1 CRAG_OUTLINE=1 CRAG_REVIEW=1 \
CRAG_RERANKER="$HOME/Documents/Bangla-CL-CRAG/models/bge-reranker-v2-m3" \
CRAG_RERANKER_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 PORT=5000 \
~/Documents/Bangla-CL-CRAG/.venv_mac/bin/python app.py
```

### Check Health
```bash
curl -s http://127.0.0.1:5000/api/health
```

### Run Unit Tests
```bash
cd ~/Documents/Bangla-CL-CRAG/bangla-cl-crag
~/Documents/Bangla-CL-CRAG/.venv_mac/bin/python -m pytest -q
```

### Free Memory / Unload Model When Done
```bash
~/.lmstudio/bin/lms unload --all
```

### Troubleshooting on MacBook M4
- **If `mps` gives any PyTorch warning/error:** Run with CPU reranker instead:
  ```bash
  CRAG_RERANKER_DEVICE=cpu bash ~/Documents/Bangla-CL-CRAG/run_mac.sh
  ```
- **If port `5000` is used by macOS AirPlay Receiver:** Run on port `5001`:
  ```bash
  PORT=5001 bash ~/Documents/Bangla-CL-CRAG/run_mac.sh
  ```
  Then open **http://127.0.0.1:5001**.

# FYDP: Bangla academic and technical writing assistant

Final-year design project (Daffodil International University). The project builds a system that writes formal Bangla for academic and technical topics (computer science, physics, chemistry, mathematics, research methods) without inventing facts.

It has two parts:

1. **A fine-tuned writer.** `Qwen/Qwen3-8B-Base` is trained in two stages with QLoRA: Stage 1 continues pre-training on a Bangla corpus (BATC), Stage 2 instruction-tunes it. Training runs on Kaggle GPUs.
2. **Bangla CL-CRAG, a retrieval system around the writer.** The model never supplies facts. Facts come from a 3-million-passage Bangla corpus (plus a key-free Wikipedia lookup), every sentence is checked against the retrieved evidence, and when evidence is missing the system says so.

Current results, open problems and the to-do list are in [docs/STATUS.md](docs/STATUS.md).

## Where the files live

| Place | What is in it |
|---|---|
| **GitHub** (this repo, private) | All code, notebooks, docs, the report, small result files |
| **Hugging Face** dataset repo `mahmud1419/fydp-large-files` (private) | Everything too large for GitHub: datasets, the RAG corpus and index, the model files (about 25 GB) |

The Hugging Face repo mirrors the folder layout of this repo. Downloading it into the cloned folder puts every large file where the code expects it. The setup script below does both steps for you.

## Quick start (any computer)

Needs: Git, Python 3.11 or newer, and about 25 GB of free disk (about 12 GB for the app only). Because both repos are private, you will be asked to log in to GitHub, and to paste a Hugging Face token (create one at https://huggingface.co/settings/tokens, role *read*).

**Linux / macOS**

```bash
git clone --branch rag-system https://github.com/mahmudscode/FYDP.git
cd FYDP
./setup.sh          # everything (about 25 GB)
./setup.sh app      # or: only what the RAG app needs (about 12 GB)
```

On macOS you can also double-click `setup.command` (first time: right-click, then Open).

**Windows** (Command Prompt)

```bat
git clone --branch rag-system https://github.com/mahmudscode/FYDP.git
cd FYDP
setup.bat
setup.bat app
```

Already have only the script? Put `setup.sh` (or `setup.bat`) in an empty folder and run it. It clones the repo first, then does the rest.

What the script does: clones the repo (if needed), creates `.venv`, installs the Python packages, downloads the large files from Hugging Face into the right folders, and creates `bangla-cl-crag/.env` from the example.

## Run the RAG app

1. **Install LM Studio** (https://lmstudio.ai) and make sure its command line tool `lms` works.
2. **Load the writer model** (a 5 GB Q4_K_M file that setup downloaded to `models/fydp-stage2-qwen3-gguf/`):

   ```bash
   lms import -L --user-repo mahmud1419/fydp-stage2-qwen3 models/fydp-stage2-qwen3-gguf/qwen3-8b-fydp-v6-Q4_K_M.gguf
   lms load fydp-stage2-qwen3 --identifier fydp-stage2-qwen3 --context-length 4096 --gpu max -y
   lms server start --port 1234
   ```
3. **Optional API keys.** Edit `bangla-cl-crag/.env` and fill `GEMINI_API_KEY` and/or `GROQ_API_KEY` to enable the backend model that picks and checks quotes (free tiers). Without keys the app still runs in its offline mode. Never commit `.env`.
4. **Start the app:**

   ```bash
   ./run_app.sh        # Linux / macOS
   run_app.bat         # Windows
   ```

5. Open http://127.0.0.1:5000 (set `PORT=5001` first if 5000 is busy; on macOS AirPlay uses 5000).
6. Check it: `curl http://127.0.0.1:5000/api/health`

Run the unit tests (no models or network needed):

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
cd bangla-cl-crag && python -m pytest -q
```

## Run the notebooks

```bash
source .venv/bin/activate
pip install torch                # pick the CUDA build for your GPU: https://pytorch.org/get-started/locally/
jupyter lab notebooks/
```

Kaggle notebooks (`*k_*`, `*q_*`) are meant to run on Kaggle with Internet on and `HF_TOKEN` in Kaggle Secrets. Order and what to check at each step: [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).

## How to navigate the project

```
FYDP/
├── README.md              this file
├── setup.sh / setup.bat / setup.command    one-command setup (code + large files)
├── run_app.sh / run_app.bat                start the RAG web app
├── requirements.txt       packages for the notebooks (install torch separately)
├── scripts/
│   └── hf_assets.py       upload / download the large files to / from Hugging Face
├── bangla-cl-crag/        the RAG system (the main deliverable)
│   ├── crag/              the pipeline: router, retriever, grader, writer client, verifier
│   ├── app.py, web/       FastAPI backend and the web page
│   ├── kb/, data/         verified knowledge base and its sources
│   ├── rag_corpus/        corpus build scripts; passages/ and index/ come from Hugging Face
│   ├── evaluation/, reports/, scripts/   evaluation sets, measured results, helper scripts
│   ├── tests/             251 unit tests
│   ├── docs/              architecture, verification, evaluation, deployment
│   └── mac_bundle/        extra notes for a MacBook launcher
├── notebooks/             training and evaluation, in numbered order
│   ├── 00-04              environment check, corpus audit, decontamination, tokenizer, baseline eval
│   ├── 05q, 06q           Stage 1 and Stage 2 training (Qwen3, Kaggle)
│   ├── 07, 08k, 11q, 12   generation eval, evaluation, rating analysis
│   └── 13q                merge the adapter and make the GGUF file
├── tools/                 scripts that build the BATC corpus and the technical-text classifier
├── data/                  datasets (from Hugging Face): BATC v5, instruction pairs, benchmarks
├── models/                model files (from Hugging Face): GGUF writer, bge reranker
├── results/               evaluation outputs and rating sheets
├── docs/                  STATUS.md, PIPELINE.md, TRAINING_GUIDE.md, CONTRIBUTIONS.md
└── report/                the final report (docx and pdf) and the scripts that build it
```

Start reading here: [docs/STATUS.md](docs/STATUS.md) (what is done), then [bangla-cl-crag/README.md](bangla-cl-crag/README.md) (how the RAG system works), then [bangla-cl-crag/docs/ARCHITECTURE.md](bangla-cl-crag/docs/ARCHITECTURE.md).

## For the project owner: update the large files

After adding or changing anything big (data, models, corpus), upload it again. The upload resumes if it is interrupted.

```bash
source .venv/bin/activate
python scripts/hf_assets.py upload      # asks for a write token the first time
```

Code changes go to GitHub with the usual `git add`, `git commit`, `git push`.

## Notes

- `.env` holds API keys and is never committed. `bangla-cl-crag/.env.example` shows the variables.
- The earlier Llama-3.1 training notebooks were removed from the tree; they remain in the git history (commit `4d7c8a2`). Their recorded results are still under `results/`.
- Do not claim the model beats larger models. The honest claim is improvement over its own base on the measures in `docs/STATUS.md`.


[![Architecture diagram of mahmudscode/fydp](https://gitdiagram.com/mahmudscode/fydp/diagram.png)](https://gitdiagram.com/mahmudscode/fydp?utm_source=readme&utm_medium=picture)

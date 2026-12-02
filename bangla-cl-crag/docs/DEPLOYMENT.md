# Deployment and resource budget

Target machine: RTX 4060 8 GB VRAM, 16 GB RAM, Ryzen 7700, about 40 GB free disk, Fedora Linux. Training and bulk embedding run on Kaggle.

## Memory plan
Only the writer uses the GPU. Everything else runs on the CPU, is loaded lazily and unloaded when idle. This is a lesson from the earlier prototype: the Linux out-of-memory killer ended LM Studio several times when the UI, the translator and the model were loaded together.

| Component | Where | Approximate size | Loaded |
|---|---|---|---|
| Qwen3-8B Q4_K_M, context 4096 | GPU (LM Studio) | about 5 GB weights plus cache; must be measured, expect 5.5 to 6.5 GB of 8 GB | always |
| bge-m3 (query encoding) | CPU | about 1.1 GB (fp16) to 2.3 GB (fp32) | on first query, kept |
| bge-reranker-v2-m3 | CPU | about 1.1 to 2.3 GB | on first query, kept |
| NLI model | CPU | small to medium (model dependent) | on first verification, kept |
| NLLB-200 1.3B bf16 | CPU | 2.6 GB | only for the web route, unloaded after 300 s idle |
| Qdrant server | CPU / disk | depends on vectors (see DATA.md); int8 quantisation recommended | always |
| Python services | CPU | under 1 GB | always |

"Approximate" means from model sizes, not measured. Phase 7 records real peak GPU and RAM per stage in this table.

## Disk
`rag_corpus` 7.6 GB (exists), BM25 index (size measured after the build), Qdrant data (about 0.5 to 2 GB for curated tiers with quantisation), NLLB 2.6 GB, Qwen3 GGUF about 5 GB, bge-m3 and reranker about 2 to 4 GB. Keep at least 10 GB free; free disk was about 40 GB when this was written.

## Start order
1. LM Studio: load the Qwen3 GGUF, context 4096, GPU offload max, server on `localhost:1234`. With the CLI: `lms server start --port 1234`, then `lms load fydp-stage2-qwen3 --identifier fydp-stage2-qwen3 --context-length 4096 --gpu max` (about 5.5 GB of the 8 GB; `lms unload fydp-stage2-qwen3` frees the GPU).
2. Qdrant server on `localhost:6333` (full mode only; lite mode does not need it).
3. Backend (lite mode, the one used so far), from `bangla-cl-crag/`:
   `KB=data/kb_dev.jsonl CRAG_KB_ACCEPT=ok,draft PORT=5001 CRAG_TEMPERATURE=0 CRAG_EVIDENCE=1 CRAG_SEARCH_HELP=1 CRAG_OUTLINE=1 CRAG_REVIEW=1 CRAG_TRANSCHECK=1 CRAG_DENSE=0 CRAG_RERANKER=<path to models/bge-reranker-v2-m3> CRAG_RERANKER_DEVICE=cpu python app.py`
   The index (`rag_corpus/index/corpus.db`, 738 MB) and the reranker take about a minute to load. Keys are read from `.env` when the app starts, so a key saved later needs a restart.
4. Browser: `http://127.0.0.1:5001`; the dropdown next to the web checkbox chooses the backend model per question.
Never start the web UI twice on one port. After a power cut: reload the writer, start the app, and rerun `scripts/eval_e2e.py` (it resumes from the saved answers).

## Modes
| Mode | How | Behaviour |
|---|---|---|
| Online | default | Web corrector available, translator lazy |
| Offline | no internet or `CRAG_WEB=0` | Local evidence only; INCORRECT grade leads to refusal; no error shown |
| English route off | `CRAG_WEB_EN=0` | Only Bangla Wikipedia is tried |
| Degraded | Qdrant down | BM25 only, flagged `degraded` in the result |
| Writer down | LM Studio not reachable | Extractive answer from the best supported source sentence |

Environment variables: `CRAG_WEB`, `CRAG_WEB_EN`, `CRAG_NLLB_MODEL`, `CRAG_NLLB_DTYPE`, `CRAG_WEB_UA` (a generic client name, never personal details), `CRAG_LLM_URL`, `CRAG_LLM_MODEL`, `CRAG_TAVILY_KEY` (optional), `CRAG_RERANKER`, `CRAG_RERANKER_DEVICE`, `CRAG_TEMPERATURE` (0 = repeatable answers), `CRAG_DENSE`, `CRAG_CORPUS_INDEX`.

**Backend model (all off unless set to 1):** `CRAG_EVIDENCE`, `CRAG_SEARCH_HELP`, `CRAG_OUTLINE`, `CRAG_REVIEW`, `CRAG_TRANSCHECK` (meaning check of a translation), `CRAG_TERMSUGGEST` (Bangla terms for technical words the glossary lacks; optional: it helped unlisted terms (4 of 7 against 2 of 7) but broke other translations, net effect zero on 30 paragraphs), `CRAG_ROUTER_AGENT=off|shadow|fallback`, `CRAG_EVIDENCE_STRICT`. Model lists: `CRAG_EVIDENCE_MODELS` (default `gemini-3.6-flash,gemini-3.5-flash,gemini-3-flash-preview,gemini-3.5-flash-lite,gemini-3.1-flash-lite`) and `CRAG_EVIDENCE_GROQ_MODELS` (default `openai/gpt-oss-120b,openai/gpt-oss-20b`).

**Keys** live only in the git-ignored `bangla-cl-crag/.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`), never in code, chat or commits; `crag/config.load_api_keys` and `app.py` read the file at start, and a variable already set in the shell wins. `.env.example` lists the names without values.

**Free-tier limits (measured 2026-11-25).** `gemini-2.5-flash` is closed to new accounts. `gemini-3.6-flash` allows 20 requests a day on the free tier (Google's own error message); the daily limit resets at midnight Pacific time, which is 14:00 in Bangladesh. Limits are per model, so the chain falls through to the next model. Groq `gpt-oss-120b` and `gpt-oss-20b` answered in about 0.4 s. A Google AI Pro subscription does not raise API quota (documented by Google); only billing does. One question can use 1 to 3 backend calls (evidence, search help, premise check) and an essay one per section.

## Latency
Measured on 2026-11-25 (48 fact questions, writer on the GPU, reranker on the CPU): about 20 s per question without the backend model, about 36 s with it (slower when models are rate limited and the chain falls through). A question that needs search help can take about a minute, a 300-word essay about four minutes. Earlier note, still true for the unmeasured parts: The slow steps are expected to be CPU reranking of 15 candidates, NLI per sentence, and NLLB translation on the web route. Phase 7 records seconds per stage; the demo path (local hit) must stay interactive, and the web route may take longer and shows progress in the UI.

## Before a demo
1. Write the demo topic list; make sure each topic is in the verified KB.
2. With internet on, run `scripts/prewarm.py` on the topic list so web results are cached.
3. Run the stress set once offline and once online.
4. Keep the free-answer (no sources) mode off.

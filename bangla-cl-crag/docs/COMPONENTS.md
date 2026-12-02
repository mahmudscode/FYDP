# Components

Each box of the architecture is one Python module, in the package `crag/` (the table lists them without the package prefix). Plain Python, no LangChain; the orchestrator is a small class with injected components so every step can be tested alone with fakes (`tests/fakes.py`). Two additions to the table below: `types.py` (the records) and `stores.py` / `models.py` (the heavy components behind small interfaces).

| Module | Responsibility | Input -> Output | Key parameters | If it fails |
|---|---|---|---|---|
| `config.py` | One place for thresholds, weights, whitelists, the Stage 2 prompt text, refusal sentence | none | all numbers in PIPELINE.md | Process refuses to start with a clear error |
| `normalize.py` | Unicode NFC, digit normalisation (Bangla and English digits compared equal), sentence split on '।' / '?' / '!', chunking | raw text -> chunks | chunk = 2 to 4 sentences, max about 120 words | Skip the document, log it |
| `ingest_kb.py` | Offline build of BM25 and Qdrant tiers from `rag_corpus/passages/*.jsonl` and the verified KB | jsonl -> indices | OCR quality >= 0.80 filter (starting value) | Resumable; reports counts per source |
| `retriever.py` | Hybrid search and RRF, near-duplicate removal | question -> 50 fused candidates | RRF k = 60; BM25 top 50, dense top 50, extras top 10 | If Qdrant is down use BM25 only and flag `degraded` |
| `grader.py` | Rerank with source weights, word coverage, definition check, 3-way grade | question + candidates -> grade, top 15 | thresholds in PIPELINE.md | Reranker unavailable: fall back to coverage only and grade conservatively (AMBIGUOUS at best) |
| `refiner.py` | Sentence strips: score, keep best 3 to 6, always keep the defining sentence | passages -> strips | strips <= 6, sources <= 3 | If scoring fails keep the first 3 sentences of the top passage |
| `router.py` | Rule-based task routing and scope check | message -> kind | keyword lists in config | Unknown -> `qa` |
| `web_fallback.py` | Query rewrite, Wikipedia bn / en lookup, title-identity checks, rate limit | term -> passage or status | 1 request / 2 s, 120 s cooldown after 429 | Returns `offline`, `not-found` or `unavailable`; never raises into the pipeline |
| `translator.py` | NLLB-200 1.3B on CPU, lazy load, unload after 300 s idle, glossary (`term_fixes.tsv`), back-translation | English sentences -> Bangla | bf16, batch 3, beams 4 | If not loadable: web route disabled, local-only |
| `memory_updater.py` | Write-back to `web_pending` only; de-duplication; review queue | passage -> store | store only if translation check passed | Skip the write, answer still works |
| `generator.py` | Exact Stage 2 prompt, OpenAI-compatible call to LM Studio, loop detector, word limit | strips -> raw answer | temp 0.25, repeat penalty 1.12, stop tokens | LM Studio down: return the extractive answer |
| `verifier.py` | Format, number / name / term check, NLI per sentence, retry and fallback policy | answer + strips -> verified answer | NLI threshold from calibration | NLI model missing: use stricter lexical check, mark `verifier=lexical` in the output |
| `pipeline.py` | The orchestrator: calls the modules in order, builds the output record | question -> result | none | Any module error becomes a refusal with the reason in `flags`, never a crash |
| `app.py` | FastAPI backend + static web UI: answer, route badge, source cards, English original in a details block, unreviewed badge | HTTP | per-request switches `web`, `web_en` | n/a |
| `scripts/review_pending.py` | Lists quarantined passages for a person to promote or delete | store -> reviewed KB | n/a | n/a |
| `scripts/prewarm.py` | Before a demo with internet: runs the demo topics through the web route so the answers are cached | topic list -> `web_pending` | n/a | n/a |

## Interfaces that must stay stable
- **Passage record**: `{id, text, title, source, tier, url?, text_en?, ocr_quality?, fetched_at?}`.
- **Strip record**: `{passage_id, sentence_ids, text, tier, score}`.
- **Pipeline result**: see PIPELINE.md section 8.

## Design rules for every module
1. Pure functions where possible (input -> output, no hidden state) so tests need no GPU.
2. Heavy models (embedder, reranker, NLI, translator) are loaded lazily and can be unloaded; only the writer owns the GPU.
3. A module never raises into the pipeline; it returns a status the orchestrator handles.
4. Every decision (grade, route, verifier outcome) is written to the result record so the evaluation can read it.

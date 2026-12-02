# Roadmap

Each phase ends with a measurement. Do not start the next phase until the measurement is written down. Work is done in plain scripts and modules; Kaggle notebooks are used for training and bulk embedding.

| Phase | What is built | Where | Exit measurement |
|---|---|---|---|
| 0. Design (done) | The documents in `docs/` | local | Supervisor / user has read and agreed |
| 1. Data and knowledge base | Normalise and chunk the corpus; new extract-first verified KB for the demo topics (draft -> check -> ok); question sets (dev, final, abstain, stress) written and frozen | local; a person reviews KB and questions | Chunk counts per source; number of `ok` KB entries per domain; question sets frozen, final set not looked at again |
| 2. Retrieval | Rebuild compact BM25 from the corpus; bge-m3 embeddings for the curated tiers (Kaggle T4); Qdrant server; hybrid search with RRF | Kaggle for embedding, local for search | Recall@15 on the dev set: share of questions whose key evidence is in the top 15 (BM25 only vs hybrid) |
| 3. Grader and refiner | Reranker with source weights, coverage, definition check, three-way grade; strip refinement | local CPU | On the dev set: how often CORRECT / AMBIGUOUS / INCORRECT matches a person's label; thresholds frozen in `config.py` |
| 4. Writer serving | Merge the Stage 2 adapter into Qwen3-8B, convert to Q4_K_M GGUF, load in LM Studio; exact prompt builder; loop detector | local (conversion run by the user) | Writer-only test: format correct, no loops, stops, memory fits in 8 GB |
| 5. Web corrector | Wikipedia bn / en lookup with title identity, NLLB 1.3B (re-download), glossary, back-translation check, `web_pending` store | local | On 30 missing-topic questions: share with a usable, correct passage; share of wrong pages accepted (must be near 0) |
| 6. Verifier | V1 to V3, NLI model chosen on the 100-pair hand-labelled set, decision policy | local | Catch rate on contradicted sentences vs false-rejection rate (numbers written into VERIFICATION.md) |
| 7. Integration and evaluation | `pipeline.py`, API, UI; run all five variants on the final and abstain sets; measure latency and memory | local | The EVALUATION.md table, reported honestly including negative results |
| 8. Demo hardening | Demo topic list, prewarm, offline rehearsal, UI polish, crash handling | local | Two clean offline runs and one online run of the demo script |

## Rules while building
- Thresholds change only in Phase 3 / 6 on the dev set, never on the final set.
- Anything fetched from the web goes to quarantine; promotion is a person's decision.
- Never put tokens or API keys in files or chat; services read them from environment variables.
- Do not train or upload new data without an explicit go-ahead.

## Not in scope (for now)
Dense retrieval over the full corpus, a trained retrieval evaluator, an LLM router, long-document writing, other languages, other domains.

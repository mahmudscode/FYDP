# FYDP pipeline and to-do list

Project: *Domain-Specific Fine-Tuned LLM for Bangla Academic and Technical Writing* (FYDP, Daffodil International University).
Status as of 2026-12-07. Numbers come from [STATUS.md](STATUS.md) and the repo. The RAG system has its own detailed pipeline description in `bangla-cl-crag/docs/PIPELINE.md`.

![pipeline](pipeline.png)

(`pipeline.dot` is the source; re-render with `dot -Tpng docs/pipeline.dot -o docs/pipeline.png`.)

## Where things stand

| # | Stage | Status | Evidence |
|---|---|---|---|
| 1-2 | Corpus (BATC) | Done, with gaps | `data/batc_v5/`: 200,012 train / 4,226 val chunks. See `data/README.md` |
| 3 | Baseline | Done | Qwen3-8B base: MCQ 55.5%, 1.268 bits per character (Llama-3.1-8B: 45.6%, 1.288) |
| 4 | Stage 1 | Done | Qwen3 + QLoRA (`05q`, `11q`): 1.190 bits per character, MCQ 55.0% (no change). Hurt Llama on every run, so the project moved to Qwen3 on 2026-11-23 |
| 5-6 | Instruction data, Stage 2 | Done | `pairs_v6.jsonl` (2,062 ChatML pairs), `06q`, merged and converted with `13q` to a 5 GB GGUF |
| 7 | CL-CRAG system | Done | `bangla-cl-crag/`, 251 unit tests |
| 8 | Backend LLM | Done, limited by free-tier quota | Gemini chain and GPT-OSS on Groq; falls back to rules when the quota is gone |
| 9 | Evaluation | Mostly done | 195 questions: full system 81.8% (85.9% corrected keys), reranked RAG 70.3%, plain RAG 41.6% |
| 10 | Report and release | In progress | `report/` (73 pages, placeholders left), public Hugging Face repo and one-command setup |

Tokenizer extension (6,097 then 8,000 added tokens, fragmentation 10.57 to 3.05 on held-out terms) is a finished prototype but **not part of the final model**.

## To do (in order)

### A. Finish the report
- [ ] Fill the placeholders in `report/` and rebuild (`report/run_build.sh`).
- [ ] State the limits listed in STATUS.md (one-reader grading, regex keys, quota-dependent backend, SOMAJGYAAN overlap, BnMMLU unchecked).
- [ ] Keep the claim measurable: improvement over the model's own base and over plain RAG. No claim of beating GPT-4o or TigerLLM.

### B. Evaluation
- [ ] Clean re-run of false-premise, everyday and essay categories with a fresh backend quota (about 40 questions, 60,000 tokens per model).
- [ ] Finish the `backend_alone` baseline (116 of 195 questions done).
- [ ] Second human rater for the blind sheets (`results/rating_stage2/`); then run `12_rating_analysis`. Without it, report no rubric results.
- [ ] Fill `bangla-cl-crag/data/eval/router_eval_template.csv` (44 rows) to test the router agent fairly.

### C. System weaknesses to fix or document
- [ ] Essays: sections without evidence are skipped, so essays stay short (0 to 1 of 5 pass).
- [ ] Translation of technical terms outside the reviewed glossary (129 rows).
- [ ] Optional: retrain Stage 2 with `<|endoftext|>` as the end token (about 7 h on a T4) to remove the need for `cut_junk`.
- [ ] Windows test of `setup.bat` and `run_app.bat` (not done).

### D. Corpus gaps (carried over from the Phase-I plan)
- [ ] More real academic text (only 164 journal and textbook records, about 17M characters). Check licences first.
- [ ] Read about 100 random `web_tech` documents; raise the classifier threshold if needed.
- [ ] Fill provenance TODOs in `data/README.md`.
- [ ] BnMMLU decontamination once gated access is granted.

## Known risks
- The fine-tuned writer alone invents facts. Answers are only as reliable as retrieval, the grader and the refusal rules.
- Free-tier API quotas change; a demo should be rehearsed the day before, not run in full.
- Continued pre-training can help or hurt depending on the base model (Llama worse, Qwen3 better on bits per character, flat on MCQ). Do not generalise.

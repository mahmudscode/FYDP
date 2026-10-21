# TB-LLM pipeline and to-do list

Project: *Domain-Specific Fine-Tuned LLM for Bangla Academic and Technical Writing* (FYDP, Daffodil International University).
Status as of 2026-10-22. Source for the plan: Title Phase and Phase-I reports; numbers below come from the repo and those reports.

![pipeline](pipeline.png)

(`pipeline.dot` is the source; re-render with `dot -Tpng docs/pipeline.dot -o docs/pipeline.png`.)

## Where things stand

| # | Stage | Status | Evidence |
|---|---|---|---|
| 1-2 | Corpus (BATC) | Done, with gaps | `data/batc_v5/`: 200,012 train / 4,226 val chunks. See `data/README.md` |
| 5 | Tokenizer extension | Prototype | 6,097 tokens added; technical-term fragmentation 11.40 -> 8.90 sub-tokens (Phase-I report) |
| 7 | Continued pretraining (LoRA + embeddings) | Prototype | Qwen2.5-1.5B-Instruct, Colab T4, 3,246 steps; output not factually reliable |
| 3, 4, 6, 8-11 | everything else | Not started | nothing in the repo |

## To do (in order)

### A. Corpus (finish before training)
- [ ] **Real academic text.** Only 95 journal and 69 textbook records exist (about 17M chars). Get more from the Bangla Academy journals portal (`https://journal.banglaacademy.gov.bd/`, cited in the Phase-I report) and Bangla theses. Get permission or confirm the licence first; BanglaJOL says copyright stays with each journal or author.
- [ ] **Review `web_tech`.** Read about 100 random docs, then raise the classifier threshold (0.90 -> 0.95) or add a second filter for marketing and general news. Only a 12-doc spot check has been done.
- [ ] **Decontaminate.** SOMAJGYAAN is built from national curriculum textbooks, and BATC contains NCTB textbooks. Check n-gram overlap against BnMMLU and SOMAJGYAAN items and remove or report overlaps.
- [ ] **Coverage check.** Count CS, Physics and Research Methodology content in `core` (the declared scope). Unmeasured so far.
- [ ] **Fill provenance TODOs** in `data/README.md` (dump dates, news outlets, licences).
- [ ] **Update the Phase-I numbers.** The report says 486,969 records, 0.04% academic and 61.2% "technical-filtered" news. The stricter v4 filter rejected 261k of the 268k news records. Report the v5 figures.

### B. Baseline before any training
- [ ] Run the chosen base model (Llama-3.1-8B) on BnMMLU (STEM subset) and SOMAJGYAAN. These are the "before" numbers.
- [ ] Measure perplexity of the base model on a held-out academic set (`val.jsonl`, `core` tier).

### C. Tokenizer
- [ ] Scale the extension to the target model (Phase-I plan: 10-26). Try 16k-32k tokens; TituLM added 48k.
- [ ] Measure fertility on **held-out** text and on general Bangla (tokens per word), not only on terms drawn from the training corpus.
- [ ] Initialize new embeddings as the mean of each token's old sub-token embeddings, then check whether the frozen-body warm-start is still needed.

### D. Stage 1: continued pretraining (Phase-I plan: 11-26)
- [ ] Move from the free T4 to a rented 24 GB GPU (QLoRA on 8B). Add the compute cost to the budget; the Phase-I budget shows 4,500 BDT total.
- [ ] Train on the corpus mix (`core` + `web_tech` + a replay share of `general`). Train embeddings and LM head as well as LoRA.
- [ ] Save checkpoints to the Hugging Face Hub (Drive already lost writes once). Log runs (loss, seed, config).

### E. Stage 2: instruction tuning
- [ ] Build 2-5k Bangla academic prompt/response pairs (summarize, rewrite formally, define terms, explain), generated from `core` documents. Hand-check a sample.
- [ ] Train Stage 2 on top of the Stage 1 checkpoint.

### F. Evaluation and report (Phase-I plan: 12-26)
- [ ] BnMMLU-HARD and SOMAJGYAAN after training, compared against the baseline from B.
- [ ] Define the "Technical Consistency" rubric (criteria, 1-5 scale, number of raters) and run it on a fixed prompt set.
- [ ] Compare against GPT-4o and TigerLLM (API cost needs budgeting).
- [ ] Reword the outcome claim to be measurable: improvement over the model's own base on the BnMMLU STEM subset, plus fewer terminology errors by the rubric. Beating GPT-4o by 15-20% is not a safe promise for a 7-8B QLoRA model.
- [ ] Write up, with the corpus card and the limits (machine-translated `translated` tier, noisy `web_tech`).

## Known risks
- The Phase-I sample outputs show repetition and wrong facts. No quantitative result exists yet, so the Stage 1 recipe is not validated.
- A larger vocabulary makes the embeddings and LM head expensive to train on 24 GB. Use 8-bit or paged optimizers and gradient checkpointing.
- Continued pretraining on raw text can weaken chat behavior of an instruct base. Decide between the base and instruct checkpoints before Stage 1.
- Free-tier sessions of 1-2 hours cannot finish an 8B run.

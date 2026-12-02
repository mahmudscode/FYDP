# Soundness review of the first proposed design

The first proposal (a "self-updating cross-lingual corrective RAG" with Qdrant, bge-m3, a bge-reranker grader at 0.45, Tavily plus translation as fallback, write-back into the index, and a reranker used as an entailment verifier) was reviewed against what the project has measured.

## Verdict
**The shape is sound, several details are not.** Hybrid retrieval, a grader that routes to a corrective step, grounded generation, post-generation verification and a calibrated refusal are the right ideas. These are kept. Eleven details would have undermined the goal of fixing the facts, or break your own rules, and are changed in this design.

| # | In the proposal | Problem | Changed to |
|---|---|---|---|
| 1 | The reranker "verifies entailment" | A reranker scores relevance. A sentence that contradicts its source is still relevant, so reversed or changed meanings pass. The Qwen3 outputs "acids turn red litmus" and "semiconductor between conductor and semiconductor" are exactly that kind of error | A real NLI check, tested on 100 hand-labelled Bangla pairs, plus number, name and term checks (VERIFICATION.md) |
| 2 | Write-back when reranker score >= 0.55 and similarity < 0.90 | That measures relevance, not correctness. Machine-translated text then returns later as "local knowledge", and the earlier tests showed translation errors (reversed meaning, wrong terms) | Quarantine tier `web_pending`, back-translation check, English original kept, a person promotes (DATA.md) |
| 3 | One threshold (0.45) for "local hit" | Uncalibrated, and the reranker rates look-alike words highly (ডিএনএস / ডিএনএ). The original CRAG idea has three outcomes | Three-way grade calibrated on a dev set; "ambiguous" uses local and web together (PIPELINE.md) |
| 4 | Whole passages go to the writer | Textbook passages are long and OCR-noisy; Bangla costs about 6.5 tokens per word on Qwen3 in a 4096 window | Sentence-strip refinement, at most 3 sources |
| 5 | Tavily with an API key | A key, a paid service, queries leaving the machine, and a demo that fails offline. Your rule: no API keys pasted | Key-free Wikipedia family by default; Tavily optional through an environment variable |
| 6 | Storing text from geeksforgeeks, khanacademy, britannica | Copyright and paywalls | Persist only CC BY-SA sources (Wikipedia family) with attribution |
| 7 | Qdrant embedded for everything | Embedded mode is documented for small data; the corpus has over a million passages (a full dense index would be about 4.8 GB of vectors in 16 GB RAM next to the model) | Qdrant server for curated tiers only; compact BM25 for the full corpus |
| 8 | Facts that do not match the project: `pairs_full_v5.csv` with 1,940 pairs, attention-only LoRA r=16 at MAX_LEN 1024, "BOU modules" | Those artefacts do not exist; documenting them would misdescribe the thesis | The real values: `pairs_full_v4.csv`, Stage 1 LoRA r=32 on all linear layers at MAX_LEN 512, Stage 2 LoRA r=16 at MAX_LEN 1536 (see README) |
| 9 | Topic router including History and general STEM | Outside the project scope (CS, Physics, Social Research Methodology) | Three domains in scope; everything else is an honest "not in my sources" |
| 10 | Self-correction retry with the 8B model | An 8B model rarely repairs its own invented fact | One constrained retry, then an extractive answer, then refusal |
| 11 | No evaluation plan, latency or memory budget, offline behaviour | "Solves the facts problem" cannot be claimed without numbers | EVALUATION.md, DEPLOYMENT.md |

## What stays risky even in the corrected design
1. **Coverage.** In the earlier prototype, topics inside the knowledge base were answered correctly 11 of 12 times, topics outside only 1 to 3 of 12. The largest improvement comes from a bigger, **human-reviewed** knowledge base for the demo topics, more than from the web step.
2. **Bangla NLI quality.** No Bengali in XNLI. The verifier is only as good as its test on Bangla pairs; the English-pivot fallback costs time.
3. **Translation.** Even with checks, a translated sentence can be slightly off. It is labelled unreviewed and never promoted without review.
4. **The sources themselves.** Verification checks an answer against its sources, not the sources against the world.
5. **Long answers.** The writer was trained on short answers. Asking for 300 words still needs a separate section-by-section writer.

## Realistic expectation
The design should make wrong answers rare and visible (a refusal or a labelled unreviewed source instead of a confident error). It will not make every question answerable. The thesis claim should be: fewer wrong answers at the cost of more refusals, measured on a fixed question set, with the knowledge-base coverage reported separately.

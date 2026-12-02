# Related work (draft for the report)

**Read this first.** I (Claude) found the papers in section A with two web searches on 2026-11-25 and saw only their search snippets, not the full texts. Section B is from memory. Neither list is a literature review: before you cite a paper, open it, read it, and check the authors, year, venue and what it really claims. Where a snippet could not confirm a detail I say so. Section D lists searches to run to find what I missed; a claim of novelty is only as good as that search.

## A. Found by search (snippets only)

### Bangla RAG and Bangla writing systems
| Work | What it is, per its snippet | How it differs from this project |
|---|---|---|
| [MINA](https://aclanthology.org/2026.findings-acl.1295.pdf) (ACL 2026 Findings) | A Bengali/English legal assistant built on RAG: retrieval, drafting, translation, citation insertion. | Closest in "formal drafting". Citations are inserted; I could not tell whether each sentence is checked against its source. Legal domain, not academic and technical writing. |
| [BanglaRAG](https://research.daffodilvarsity.edu.bd/scopus-article/7721) (QPAIN 2026, Scopus-indexed) | A university learning-management-system tool with page-level citation retrieval and deterministic citation mapping. Authors report 100% citation reliability (their own claim) and an 82.61% answer success rate. | Question answering over course material; citations come from retrieval mapping, not from checking the generated sentence. |
| [HybridRAG-BN](https://arxiv.org/pdf/2608.13004) | A retrieval-augmented framework with fine-tuned verification for Bangla knowledge-base QA. The snippet did not show the verification method or results. | Read it in full: it is the nearest work on verification in Bangla. A learned verifier is not the same as a quote check in code. |
| [BanglaMedQA / BanglaMMedBench](https://arxiv.org/html/2511.04560v1) | A Bangla biomedical QA benchmark comparing several RAG strategies. | A benchmark for QA, not for writing. Useful as a model for how to report RAG comparisons in Bangla. |
| arXiv [2512.14179](https://arxiv.org/abs/2512.14179v1), [2601.02065](https://arxiv.org/abs/2601.02065v1), ACL Anthology [2025.lm4uc-1.2](https://aclanthology.org/2025.lm4uc-1.2), [2025.banglalp-1.22](https://aclanthology.org/2025.banglalp-1.22/) | Returned by the same search; **I did not read what they are about.** | Check them. |

### False premises and presuppositions in question answering
| Work | What it is, per its snippet | Relation |
|---|---|---|
| [CREPE](https://ar5iv.labs.arxiv.org/html/2211.17257) (open-domain QA with false presuppositions) | About 8,400 Reddit questions, about 25% with a false presupposition; the model must find the false presupposition and write a correction. It finds retrieval is the bottleneck: passages on the topic are not enough. | The task of this project's "correction of a false premise". Their data are English. |
| [Identifying and Answering Questions with False Assumptions](https://arxiv.org/html/2508.15139v2) (EMNLP 2025 per the snippet) | Retrieval-augmented methods to reduce hallucination on such questions; separates false assumptions from false facts. | Same problem, English, no Bangla. |
| ["Don't Let It Hallucinate": premise verification](https://arxiv.org/html/2504.06438v2) (TMLR 2026 per the snippet) | Verifies the premises of a query before generation, by turning the query into a logical form and checking each premise against a knowledge graph; reports that simply asking an LLM to detect false premises can hurt on valid premises. | Check-before-generate, like this project's premise check; theirs uses a knowledge graph, this one uses retrieved passages and a deterministic check of the correction. Their warning is relevant: measure the false-alarm rate on valid questions (your `fact` rows with ranks or counts). |
| FPDAR (a [TU Delft thesis](https://repository.tudelft.nl/file/File_2e69ce5b-ccee-4fa2-986d-68896904ab1f?preview=1)) | Abductive reasoning as a plug-in stage after QA to detect and diagnose false premises. | Related; not Bangla. |

### Bangla language-model evaluation (for choosing and justifying the backend model)
- [Artificial Analysis, Bangla leaderboard](https://artificialanalysis.ai/models/multilingual/bengali): top Bangla scorers are proprietary models (Gemini 3.1 Pro Preview first per the snippet).
- [Evaluating LLMs' multilingual capabilities for Bengali](https://arxiv.org/html/2507.23248v1) and [BnMMLU](https://arxiv.org/html/2505.18951v2) (2025): in the snippet Gemini 2.5 Flash led, DeepSeek-V3.2 and Qwen-Plus were close, Llama-3.3-70B lower.
- [GSM-Plus-BN](https://arxiv.org/abs/2607.13248) (July 2026): Bangla maths; GPT-OSS-20B highest on the base questions, larger models more robust to perturbation.
- [Script and tokenizer study](https://aclanthology.org/2026.mmlow-main.1.pdf) (2026): a large Bengali gap for open models; tokenizer choice matters (the same Bengali word averages 7.9 tokens under the Llama 3 tokenizer and 4.0 under Mistral's).
No single test compares all the models you use on Bangla reading and quoting, so the evaluation here includes `gemini_alone` and `gptoss_alone`.

## B. From memory (verify every detail before citing)
- Retrieval-augmented generation: Lewis et al., 2020 (NeurIPS).
- **Corrective RAG (CRAG)**: Yan et al., 2024, "Corrective Retrieval Augmented Generation" (arXiv 2401.15884): a retrieval evaluator that grades retrieved documents and triggers a corrective action such as web search. The grade-then-correct structure of this project follows it; it is not new here.
- **Self-RAG**: Asai et al., 2023 (arXiv 2310.11511): a model trained to retrieve on demand and to critique its own output.
- **Citation-generating LLMs and their evaluation**: Gao et al., 2023, "Enabling Large Language Models to Generate Text with Citations" (ALCE, arXiv 2305.14627): measures whether generated statements are supported by the cited passages. The right place to look for how to evaluate "every sentence is supported".
- LoRA: Hu et al., 2021 (arXiv 2106.09685).
- Dense and sparse multilingual retrieval (bge-m3) and rerankers (bge-reranker-v2-m3): BAAI, 2024. Cite the model cards you used.
Add: NLI-based factual-consistency checking of generated text, and the work on machine-translated NLI data for Bangla, if you turn the NLI check on.

## C. How this project relates, and what may honestly be claimed
Not new: retrieve, grade, correct (CRAG), hybrid retrieval with a reranker, LoRA tuning of a small model, using a stronger LLM as a helper, false-premise question answering, Bangla RAG for question answering and for legal drafting.

What the project contributes, to be supported by the numbers from this harness and not merely asserted:
1. **The task.** Formal Bangla academic and technical writing with source-checked sentences, rather than question answering or legal drafting. (Search found no Bangla system for this; the search was not exhaustive.)
2. **A two-role design.** A small fine-tuned writer supplies the Bangla; a backend model is limited to choosing quotes that code verifies word for word, so the helper cannot add a fact. Evidence: `crag_guards` against `crag_gptoss` / `crag_gemini`, and the fake-citation and unsupported-claim rates for the `_alone` baselines.
3. **Grounded correction of false premises in Bangla**, including the "N-th item that does not exist" case, with a deterministic check on the correction. Evidence: the `false_premise` category, the `premise` and `correction` ablations, and the false-alarm check on valid rank questions.
4. **Rule-based guards that catch failures of a small tuned model**: the dangling-pronoun guard, the foreign-script glitch retry, the year check. Evidence: the ablation table (a guard that does nothing in the ablation should be dropped from the claims).
5. **A style rubric and an automatic style scorer for formal Bangla**, plus an audit of the training pairs (`docs/STYLE_RUBRIC.md`, `reports/style_*`). Evidence: table 5 and the human `formal` and `fluency` scores; report the correlation between the scorer and the raters.
6. **Honest negative and null results**, for example the tie between backend on and off on plain facts.

## D. Searches to run before you write the novelty claim
Run these in Google Scholar and on arXiv, and read the top results: "Bangla retrieval-augmented generation academic writing", "Bengali RAG citation verification", "Bangla scientific text generation", "Bangla false premise question answering", "low-resource language RAG quote verification", "attributed question answering Bengali", "formal register Bangla generation evaluation", "Bangla NLI factual consistency". Also check the proceedings of BanglaLP 2025 and 2026 workshops, and the papers that cite MINA, BanglaRAG and HybridRAG-BN.

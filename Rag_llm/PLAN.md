# Rag_llm: Strategic Project Plan & Implementation Blueprint

> **Reference Document:** Built directly from `docs/STATUS.md`, `docs/rag_system/rag_system.html`, and `docs/PIPELINE.md`.  
> **Date:** November 2026  
> **Target Platform:** Consumer local hardware (NVIDIA RTX 4060 8GB / 16GB RAM / Linux) + LM Studio local inference.

---

## 1. Executive Summary & Problem Framing

### 1.1 Empirical Findings from Stage 1 & Stage 2
As documented in `docs/STATUS.md` and benchmarked across three iterations:
1. **Base Model (`meta-llama/Llama-3.1-8B`):** Achieves **45.6%** on SOMAJGYAAN MCQ with bits-per-character (BPC) of 1.288. However, it loops incessantly (on 18/24 probes) and lacks native format adherence in Bangla.
2. **Stage 1 (Continued Pre-training on BATC v5 with 8,000 extended tokens):** Degraded factual performance (**39.6%** and **33.9%** MCQ, $p < 0.001$), while increasing BPC (1.387 / 1.502). Large vocabulary extensions without multi-billion token compute damaged parameter alignment.
3. **Stage 2 v1 (Instruction Tuning - 274 pairs):** Stylistic loops eliminated, but responses froze into uniform 3–4 sentence shapes; formatting instructions and factual specifics were ignored.
4. **Stage 2 v2 (`stage2_from_base_bn_v2` - 2,170 pairs, 2 epochs Kaggle T4):** 
   - **Stylistic Success:** Strict adherence to length, structured dialogue (turn-by-turn), letters (formal header/salutation), summary, and tabular requests.
   - **Factual Failure:** Hallucinations persisted (e.g., claiming Jibanananda Das is the National Poet instead of Kazi Nazrul Islam; giving wrong formulations for Newton's 2nd law).
   - **Abstention Failure:** On false-premise questions (e.g., *"Name the 95th district of Bangladesh"*), it hallucinated *"Natore"* rather than abstaining.
   - **Token Truncation:** Long outputs were cut off prematurely due to `MAX_NEW_TOKENS = 700` (~570 Bangla characters at ~1.2 tokens/char). Long generation requires `MAX_NEW_TOKENS = 1400`.

### 1.2 Core Thesis: Decoupling Knowledge from Generation
Parametric memory in an 8B model cannot reliably memorize nuanced academic curricula without catastrophic forgetting or hallucinations. **Fine-tuning provides the linguistic and stylistic vehicle (the writer), while RAG provides verifiable, localized ground-truth facts (the library).**

---

## 2. Project Goals & Success Criteria

1. **Local & Low-Resource Deployment:** Zero reliance on paid third-party APIs (OpenAI/Anthropic) or cloud clusters. The entire RAG indexing, retrieval, reranking, and generation pipeline runs locally on an RTX 4060 GPU and consumer CPU.
2. **High Factual Faithfulness:** Eliminate factual hallucinations on high-school and university-level STEM/humanities queries from the National Curriculum and Textbook Board (NCTB) and Bangladeshi academic domain.
3. **Verifiable In-Text Citations:** Enforce strict citation generation (`[১]`, `[২]`) linking every asserted claim to passage IDs, titles, and archive URLs.
4. **Calibrated Abstention:** Gracefully decline to answer queries whose premise is false or unsupported by retrieved passages (*"প্রদত্ত তথ্যে এর উত্তর পাওয়া যায়নি"*).
5. **Rigorous Empirical Validation:** Benchmark Systems A through E across standard benchmarks (SOMAJGYAAN, 63-question `facts_test.csv`, and a newly curated 200-question NCTB QA benchmark).

---

## 3. System Taxonomy (Systems A – E)

To provide an empirical, thesis-grade contribution, the project benchmarks five distinct configurations:

| System | Base Generator | Knowledge Source | Retrieval Method | Role in Study |
|---|---|---|---|---|
| **System A** | Base Llama-3.1-8B | Parametric only | None | Initial untrained baseline |
| **System B** | Stage 2 v2 (`stage2_from_base_bn_v2`) | Parametric only | None | Measures gains from instruction tuning alone |
| **System C** | Base Llama-3.1-8B | Non-parametric (RAG) | Hybrid BM25 + BGE-M3 + Reranker | Isolates the impact of retrieval on an unadapted model |
| **System D** | **Stage 2 v2 (`stage2_from_base_bn_v2`)** | **Non-parametric (RAG)** | **Hybrid BM25 + BGE-M3 + Reranker** | **Proposed Primary System** |
| **System E** | Fact-tuned Stage 2 (`USE_FACT_PAIRS=True`) | Parametric vs Non-parametric | Optional (ablation) | Direct comparison: teaching facts via weights vs retrieval |

---

## 4. Phase-by-Phase Implementation Roadmap

```mermaid
flowchart TD
    subgraph P0["Phase 0: Base & Adapter Setup"]
        A1["Inspect S2v2 Probe Answers"] --> A2["Re-run long answers with MAX_NEW_TOKENS=1400"]
        A2 --> A3["Merge Adapter + Export GGUF (Q4_K_M/Q5_K_M)"]
        A3 --> A4["Configure LM Studio Local Server"]
    end

    subgraph P1["Phase 1: Corpus Indexing"]
        B1["Filter Default Corpus (3.07M Passages)"] --> B2["Bangla Suffix Stripping & Normalization"]
        B1 --> B3["EN-BN Academic Term Expansion Dict"]
        B2 --> B4["BM25 Lexical Index (Pyserini / rank-bm25)"]
        B1 --> B5["Dense Embedding (BAAI/bge-m3)"]
        B5 --> B6["FAISS IVF-PQ Compressed Vector Index"]
    end

    subgraph P2["Phase 2: Hybrid Retrieval & Reranker"]
        C1["User Query (Bangla / Code-mixed)"] --> C2["Stemming & Term Expansion"]
        C2 --> C3["Parallel Retrieval: BM25 (Top 50) + Dense FAISS (Top 50)"]
        C3 --> C4["Reciprocal Rank Fusion (RRF)"]
        C4 --> C5["Cross-Encoder Reranker (bge-reranker-v2-m3)"]
        C5 --> C6["Source-Aware Heuristic & OCR Filter (>= 0.8)"]
        C6 --> C7["Top-k (k=5) Evidence Passages"]
    end

    subgraph P3["Phase 3: Generation & Grounding"]
        D1["Top-5 Passages + Citations"] --> D2["Construct Prompt (### নির্দেশ / ### ইনপুট / ### উত্তর)"]
        D2 --> D3["LM Studio Local Inference (Stage 2 v2 GGUF)"]
        D3 --> D4["Enforce Citation Insertion [১][২] & Abstention Filter"]
    end

    subgraph P4["Phase 4: Systematic Evaluation"]
        E1["Test Sets: SOMAJGYAAN, facts_test.csv (63), NCTB QA (200)"]
        E2["Retrieval Eval: Recall@5, MRR"]
        E3["Generation Eval: Accuracy, Citation Precision, Abstention Rate"]
        E4["Blind 2-Rater Human Evaluation (Rubric)"]
    end

    P0 --> P3
    P1 --> P2
    P2 --> P3
    P3 --> P4
```

### Phase 0: Base Model & Adapter Setup (Immediate Sprint)
- [ ] **Task 0.1:** Inspect `results/probe_stage2_bn_v2.json` and `fydp-results/results/stage2_from_base_bn_v2/generations.json`.
- [ ] **Task 0.2:** Re-run the truncated outputs (`len3`, `fmt_para`, `fmt_letter`) with `MAX_NEW_TOKENS = 1400` in notebook `06k_stage2_kaggle.ipynb`.
- [ ] **Task 0.3:** Merge LoRA adapter (`fydp-stage2-ckpt/stage2_from_base_bn_v2/final`) with base `meta-llama/Llama-3.1-8B`.
- [ ] **Task 0.4:** Convert merged FP16 weights to GGUF format (`Q4_K_M` and `Q5_K_M`) using `llama.cpp`.
- [ ] **Task 0.5:** Configure LM Studio local server daemon on Linux:
  ```bash
  env -u ELECTRON_RUN_AS_NODE setsid nohup ~/Applications/lmstudio-dl/squashfs-root/AppRun --no-sandbox &
  lms server start && lms load fydp-stage2-bn-v2 -y -c 4096 --gpu max
  ```

### Phase 1: Corpus Pre-processing & Dual Indexing
- [ ] **Task 1.1: Default Corpus Extraction (`rag_corpus/passages/`):**
  - Extract the recommended default set of **3,067,128 passages** (1.19B characters):
    - `batc_v5.jsonl` (2.14M)
    - `bnwiki_fresh.jsonl` (258k)
    - `bnwikibooks_fresh.jsonl` (16k)
    - `nctb_tigerllm.jsonl` (192k)
    - `nctb_archive.jsonl` filtered to `ocr_quality >= 0.8` (133k)
    - `bnwikisource_fresh.jsonl` filtered to `ocr_quality >= 0.8` (220k)
- [ ] **Task 1.2: Bangla Morphological Suffix Stripper:**
  - Build a rule-based stemmer in `src/retrieval/bangla_stemmer.py` stripping common inflections and case markers:
    - `-এর`, `-কে`, `-তে`, `-র`, `-গুলো`, `-গুলি`, `-টা`, `-টি`, `-খানা`, `-খানি`, `-দের`.
- [ ] **Task 1.3: Code-Mixed Academic Term Expansion:**
  - Build an English $\leftrightarrow$ Bangla technical dictionary in `src/retrieval/term_expander.py` (e.g., *"Newton's 2nd Law"* $\leftrightarrow$ *"নিউটনের গতির দ্বিতীয় সূত্র"*, *"Normalisation"* $\leftrightarrow$ *"নর্মালাইজেশন / স্বাভাবিকীকরণ"*).
- [ ] **Task 1.4: BM25 Keyword Indexing:**
  - Build an inverted index over stemmed passage text using BM25 with Lucene or PySerini/rank-bm25 in `src/retrieval/bm25.py`.
- [ ] **Task 1.5: Dense Vector Indexing (`BAAI/bge-m3` + FAISS):**
  - Dense embedding generator in `src/retrieval/dense_faiss.py` utilizing `bge-m3` (1024-dim dense representation, supports multi-lingual code-mixed inputs).
  - Quantize embeddings into a FAISS `IndexIVFPQ` or `IndexScalarQuantizer` (SQ8) to reduce storage from 12.6 GB to ~1.5–3 GB RAM footprint, enabling fast GPU/CPU vector lookups.

### Phase 2: Hybrid Retrieval & Reranker Pipeline
- [ ] **Task 2.1: Hybrid Fusion Engine (`src/retrieval/hybrid.py`):**
  - Execute BM25 and Dense FAISS in parallel; retrieve Top-50 candidates from each.
  - Merge rankings via Reciprocal Rank Fusion (RRF):
    $$\text{RRF\_Score}(d) = \sum_{m \in \{\text{BM25}, \text{Dense}\}} \frac{1}{60 + \text{rank}_m(d)}$$
- [ ] **Task 2.2: Cross-Encoder Reranker (`src/retrieval/reranker.py`):**
  - Rerank Top-50 fused candidates down to Top-10 using `BAAI/bge-reranker-v2-m3`.
- [ ] **Task 2.3: Source-Aware Priority & Quality Heuristics:**
  - Apply domain weighting when reranker scores are close:
    $$\text{Final\_Score} = \text{Rerank\_Score} \times w_{\text{kind}} \times \text{ocr\_quality}$$
    Where $w_{\text{kind}} \in \{\text{textbook}: 1.2, \text{journal}: 1.15, \text{wikipedia}: 1.0, \text{wikibooks}: 1.0, \text{news}: 0.85, \text{web}: 0.70\}$.
- [ ] **Task 2.4: Context Window Selection:**
  - Select Top $k=5$ passages (totaling ~600–900 tokens), formatted with citation tags `[১]`, `[২]`, ..., `[৫]` alongside source document titles and reference URLs.

### Phase 3: Prompt Engineering & Grounded Generation
- [ ] **Task 3.1: Instruction Template Matching:**
  - Format prompts according to Stage 2 training protocol:
    ```markdown
    ### নির্দেশ:
    নিচের তথ্যের ভিত্তিতে প্রশ্নের উত্তর দিন। শুধুমাত্র প্রদত্ত তথ্য থেকে উত্তর লিখুন। তথ্যে যা উল্লেখ নেই তা বানিয়ে লিখবেন না। উত্তরের সাথে প্রাসঙ্গিক সূত্রের নম্বর [১], [২] উল্লেখ করুন। যদি প্রদত্ত তথ্যে উত্তর না থাকে, স্পষ্টভাবে বলুন "প্রদত্ত তথ্যে এর উত্তর নেই"।

    ### ইনপুট:
    সূত্র [১] ({title_1}): {text_1}
    সূত্র [২] ({title_2}): {text_2}
    সূত্র [৩] ({title_3}): {text_3}

    প্রশ্ন: {user_query}

    ### উত্তর:
    ```
- [ ] **Task 3.2: LM Studio Integration Client (`src/generation/llm_client.py`):**
  - OpenAI-compatible asynchronous HTTP client connecting to `http://localhost:1234/v1/chat/completions`.
  - Set generation parameters: `temperature = 0.2`, `top_p = 0.9`, `max_tokens = 1400`, `repetition_penalty = 1.1`.
- [ ] **Task 3.3: Citation Parser & Post-Processor (`src/generation/citation_parser.py`):**
  - Validate that generated citations match retrieved passage indices.
  - Build metadata citation cards linking directly to passage IDs, titles, and archive URLs.

### Phase 4: Systematic Evaluation Benchmark
- [ ] **Task 4.1: Dataset Preparation:**
  - `facts_test.csv`: 63 curated factual test questions (physics, chemistry, Liberation War).
  - `somajgyaan`: 1,050 social studies MCQs.
  - `nctb_qa_200.jsonl`: Curate 200 science and humanities questions explicitly mapped to answering passage IDs in NCTB textbooks.
- [ ] **Task 4.2: Automated Metrics (`src/evaluation/metrics.py`):**
  - **Retrieval:** Recall@1, Recall@5, MRR (Mean Reciprocal Rank).
  - **Generation:** Exact Match / Token F1 on fact keywords, Faithfulness (citation validation via NLI/overlap), and Abstention Accuracy (rejection rate on 50 false-premise probe questions).
- [ ] **Task 4.3: Comparative Ablation Matrix:**
  - System A vs B vs C vs D vs E.
  - Ablations within System D:
    1. Lexical BM25 only vs Dense only vs Hybrid.
    2. With vs without Bangla suffix stripping.
    3. With vs without EN-BN term expansion.
    4. With vs without cross-encoder reranker.
    5. With vs without source-priority heuristic.
- [ ] **Task 4.4: Blind 2-Rater Evaluation:**
  - Export anonymized answers from Systems A–D to `results/rating_stage2/` rating sheets.
  - Score across Fluency, Factual Correctness, Citation Faithfulness, and Terminology. Measure inter-rater agreement (Cohen's Kappa).

### Phase 5: Local Serving & Interactive UI
- [ ] **Task 5.1: FastAPI Core Engine (`src/api/server.py`):**
  - Provide endpoints: `/query` (full RAG answer + citations + retrieved passages) and `/retrieve` (retrieval-only diagnostic endpoint).
- [ ] **Task 5.2: Terminal & Web Demo UI:**
  - Lightweight interactive CLI and web interface displaying the generated answer alongside collapsible evidence cards showing exact passage texts, OCR scores, and source links.

---

## 5. Hardware, Compute & Resource Budgeting

| Component | Target Hardware | Memory Footprint | Runtime / Latency |
|---|---|---|---|
| **Passage Embedding (3.07M passages)** | RTX 4060 8GB | ~6.5 GB VRAM | ~9–13 hours (one-time offline run) |
| **FAISS Vector Index (IVF-PQ)** | System RAM / Disk | ~1.5 GB – 2.5 GB RAM | Instant load ($< 500$ ms) |
| **BM25 Inverted Index** | System RAM | ~1.2 GB RAM | Instant load ($< 300$ ms) |
| **BGE-Reranker-v2-m3** | RTX 4060 or CPU | ~1.5 GB VRAM / CPU RAM | ~150–250 ms for Top-50 candidates |
| **Stage 2 v2 GGUF (Q4_K_M)** | RTX 4060 (Offloaded) | ~4.9 GB VRAM | ~45–55 tokens/second in LM Studio |
| **End-to-End Latency per Query** | Local PC | Peak VRAM: ~7.2 GB | **~3.5 – 5.0 seconds total per answer** |

---

## 6. Risk Assessment & Mitigation Strategies

| Risk | Impact | Likelihood | Mitigation Strategy |
|---|---|---|---|
| **GPU VRAM Contention (8GB limit)** | OOM crash during simultaneous embedding or generation | Medium | Separate workflows: Indexing is run offline with LM Studio stopped. During online serving, BGE-M3 query embedder runs on CPU or shares lightweight VRAM while GGUF is quantized to Q4_K_M. |
| **OCR Noise in NCTB Archive Scans** | Garbled retrieval or hallucinated generation | High | Strict pre-filtering on `ocr_quality >= 0.8`. Source-aware heuristic downweights low-quality scans in favor of clean TigerLLM or Wikipedia texts. |
| **Hallucination under Partial Retrieval** | Model ignores retrieved facts and reverts to parametric bias | Medium | Prompt engineering with explicit abstention negative constraints; Stage 2 v2 already trained on source-cited pairs. |
| **Code-Mixed Term Mismatches** | Student asks *"Newton er 2nd law"* while textbook uses *"নিউটনের গতির দ্বিতীয় সূত্র"* | High | Bidirectional English-Bangla terminology dictionary integrated directly into query pre-processing. |
| **Long Answer Truncation** | Cut off sentences in complex explanations | Low | Set `MAX_NEW_TOKENS = 1400` in LM Studio and generation client. |

---

## 7. Immediate Sprint Checklist

1. [ ] Check and read `results/probe_stage2_bn_v2.json`.
2. [ ] Test LM Studio local server connectivity.
3. [ ] Scaffold and initialize all files in `Rag_llm/src/`.
4. [ ] Implement `src/retrieval/bangla_stemmer.py` and `src/retrieval/term_expander.py`.
5. [ ] Run a test embedding slice on 10,000 passages to verify BGE-M3 throughput and FAISS index stability.

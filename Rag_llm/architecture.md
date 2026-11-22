# Rag_llm System Architecture & Data Flow

This document details the software architecture, data structures, and algorithmic flow of the **Rag_llm** system.

---

## 1. End-to-End System Architecture

```mermaid
graph TB
    subgraph Client["Client Interface"]
        User["User Question (Bangla / Code-mixed)"]
        UI["Web Interface / CLI"]
    end

    subgraph QueryProcessing["Query Pre-Processing"]
        Stemmer["Bangla Suffix Stripper (Rule-based)"]
        Expander["EN-BN Term Expander (Academic Lexicon)"]
    end

    subgraph HybridRetrieval["Hybrid Retrieval Layer"]
        subgraph Lexical["Lexical Branch"]
            BM25["BM25 Index (Stemmed Tokens)"]
            TopBM25["Top 50 Lexical Passages"]
        end
        subgraph Semantic["Semantic Dense Branch"]
            Embedder["BAAI/bge-m3 Query Encoder"]
            FAISS["FAISS Index (IVF-PQ Compressed)"]
            TopDense["Top 50 Semantic Passages"]
        end
        RRF["Reciprocal Rank Fusion (RRF)"]
    end

    subgraph RerankerLayer["Reranking & Filtering"]
        CrossEnc["Cross-Encoder (bge-reranker-v2-m3)"]
        Filter["Source Priority & OCR Quality Weighter"]
        TopK["Top-5 Evidence Passages"]
    end

    subgraph GenerationLayer["Generation & Verification"]
        PromptBuilder["Prompt Builder (Stage 2 v2 Template)"]
        LLM["LM Studio (Llama-3.1-8B-Stage2v2 GGUF)"]
        Parser["Citation Validator & Post-Processor"]
    end

    subgraph Output["Output Response"]
        Ans["Grounded Bangla Answer"]
        Cites["Numbered Citations [১] [২] + Source Links"]
    end

    User --> UI
    UI --> QueryProcessing
    Stemmer --> BM25
    Expander --> BM25
    Expander --> Embedder
    Embedder --> FAISS
    BM25 --> TopBM25
    FAISS --> TopDense
    TopBM25 --> RRF
    TopDense --> RRF
    RRF --> CrossEnc
    CrossEnc --> Filter
    Filter --> TopK
    TopK --> PromptBuilder
    PromptBuilder --> LLM
    LLM --> Parser
    Parser --> Ans
    Parser --> Cites
    Ans --> UI
    Cites --> UI
```

---

## 2. Core Modules & Component Specifications

### 2.1 Query Pre-Processing
* **`bangla_stemmer.py`**:
  Bangla is an agglutinative language where case markers, plurals, and definitional suffixes attach directly to noun and verb stems. Without stripping these suffixes, lexical search fails:
  - Example: Query *"ত্বরণের একক কি?"* (What is the unit of acceleration?)
  - Suffix stripped: *"ত্বরণ"* + *"একক"*
  - Target textbook text contains: *"ত্বরণ হলো সময়ের সাথে বেগের পরিবর্তনের হার..."*
* **`term_expander.py`**:
  Bangladeshi students frequently code-mix English technical terms in Bangla script or Latin script:
  - Input: *"Newton er 2nd law ta ki?"* or *"নর্মালাইজেশন"*
  - Expanded: *"নিউটনের গতির দ্বিতীয় সূত্র"*, *"ডাটাবেজ স্বাভাবিকীকরণ"*

### 2.2 Dual Retrieval Strategy
1. **Lexical (BM25):**
   - Ideal for exact formula names, proper nouns, historical dates (e.g. *"১৭ এপ্রিল ১৯৭১"*, *"মুজিবনগর সরকার"*).
   - Operates on pre-stemmed tokens.
2. **Dense Vector Search (`BAAI/bge-m3`):**
   - 1024-dimensional multilingual embeddings.
   - Captures contextual semantics when question wording differs from textbook phrasing.
   - Quantized into FAISS IVF-PQ (Inverted File with Product Quantization) to keep memory consumption under 2 GB RAM.

### 2.3 Reciprocal Rank Fusion (RRF)
Merges ranked lists from lexical ($L$) and dense ($D$) retrieval without score normalization distortion:
$$\text{Score}(d) = \frac{1}{k + \text{rank}_L(d)} + \frac{1}{k + \text{rank}_D(d)}, \quad \text{with } k = 60$$

### 2.4 Cross-Encoder Reranking & Quality Gating
Top-50 candidates from RRF are fed to `bge-reranker-v2-m3` which computes full cross-attention between `(query, passage)`.
Final ranking includes source reliability and OCR confidence:
$$\text{Score}_{\text{final}} = \text{Score}_{\text{rerank}} \times w_{\text{source}} \times \text{ocr\_quality}$$
- Textbooks: $w = 1.2$
- Academic Journals: $w = 1.15$
- Wikipedia / Wikibooks: $w = 1.0$
- News / Web text: $w = 0.75$
- Reject any passage with $\text{ocr\_quality} < 0.80$.

### 2.5 Generator & Prompt Engineering
* Model: Fine-tuned `meta-llama/Llama-3.1-8B` with Stage 2 v2 LoRA merged and converted to GGUF `Q4_K_M`.
* Template:
  ```markdown
  ### নির্দেশ:
  নিচের তথ্যের ভিত্তিতে প্রশ্নের উত্তর দিন। শুধুমাত্র প্রদত্ত তথ্য থেকে উত্তর লিখুন। তথ্যে যা উল্লেখ নেই তা বানিয়ে লিখবেন না। উত্তরের সাথে প্রাসঙ্গিক সূত্রের নম্বর [১], [২] উল্লেখ করুন। যদি প্রদত্ত তথ্যে উত্তর না থাকে, স্পষ্টভাবে বলুন "প্রদত্ত তথ্যে এর উত্তর নেই"।

  ### ইনপুট:
  সূত্র [১] ({title_1}): {text_1}
  সূত্র [২] ({title_2}): {text_2}
  ...

  প্রশ্ন: {query}

  ### উত্তর:
  ```

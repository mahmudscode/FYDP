# Rag_llm: Retrieval-Augmented Generation for Bangla Academic QA

**Rag_llm** is a modular, high-performance RAG pipeline engineered specifically for Bangla academic and technical question answering. It runs completely offline on consumer hardware (NVIDIA RTX 4060 GPU and CPU) by combining:
1. **A 3.07M-passage Bangla Academic Corpus** (NCTB textbooks, Wikipedia, Wikibooks, proofread Wikisource, and BATC).
2. **Morphologically-aware Hybrid Retrieval:**
   - Lexical keyword search (BM25) enhanced with Bangla suffix stripping / stemming.
   - Multilingual semantic dense retrieval using `BAAI/bge-m3` and compressed FAISS indexes.
   - Code-mixed English $\leftrightarrow$ Bangla technical terminology expansion.
3. **Cross-Encoder Reranking & Source-Aware Quality Filtering:**
   - Deep contextual reranking via `BAAI/bge-reranker-v2-m3`.
   - Source tier weighting (NCTB textbooks > academic journals > Wikipedia > web text) and OCR quality filtering ($\ge 0.8$).
4. **Locally Hosted Stage 2 v2 Generator:**
   - Fine-tuned `meta-llama/Llama-3.1-8B` (`stage2_from_base_bn_v2`), quantized into GGUF format and served locally via LM Studio or llama.cpp.
   - Generates answers grounded strictly in retrieved passages with numbered citations (`[১]`, `[২]`).

---

## Directory Structure

```
Rag_llm/
├── PLAN.md                  # Comprehensive implementation roadmap & experimental plan
├── README.md                # Project overview and usage guide
├── architecture.md          # Technical architecture & data flow diagrams
├── configs/
│   └── config.yaml          # Master configuration for corpus, retrieval, and LLM
├── requirements.txt         # Subsystem python dependencies
├── benchmarks/              # Benchmark evaluation datasets (facts_test, NCTB QA)
├── scripts/                 # Utility scripts (index builder, GGUF conversion, batch evaluation)
└── src/
    ├── retrieval/           # Retrieval & reranking modules
    │   ├── bangla_stemmer.py   # Bangla inflection & suffix removal
    │   ├── term_expander.py    # English-Bangla academic synonym expansion
    │   ├── bm25.py             # Lexical indexer & searcher
    │   ├── dense_faiss.py      # BGE-M3 embedding & FAISS IVF-PQ searcher
    │   ├── reranker.py         # Cross-encoder reranker
    │   └── hybrid.py           # Reciprocal Rank Fusion & source-aware ranking
    ├── generation/          # Grounded prompt construction & inference
    │   ├── prompt_builder.py   # Stage 2 v2 formatted prompt generator with citations
    │   ├── llm_client.py       # Async LM Studio / llama.cpp API client
    │   └── citation_parser.py  # In-text citation validator & metadata extractor
    ├── evaluation/          # Retrieval & generation benchmark metrics
    │   └── metrics.py          # Recall@k, MRR, citation faithfulness, abstention rate
    └── api/                 # Local serving API
        └── server.py           # FastAPI server with /query and /retrieve endpoints
```

---

## Quickstart

### 1. Requirements
Ensure your Python virtual environment has the required packages installed:
```bash
pip install -r Rag_llm/requirements.txt
```

### 2. LM Studio Server
Launch LM Studio and load the fine-tuned Stage 2 v2 GGUF model (`fydp-stage2-bn-v2`):
```bash
env -u ELECTRON_RUN_AS_NODE setsid nohup ~/Applications/lmstudio-dl/squashfs-root/AppRun --no-sandbox &
lms server start && lms load fydp-stage2-bn-v2 -y -c 4096 --gpu max
```

### 3. Run Query Diagnostic
```bash
python -m Rag_llm.src.api.server
```

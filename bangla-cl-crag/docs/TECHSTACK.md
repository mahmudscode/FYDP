# Tech stack

"Decided" means chosen for this design. "Candidate" means it must pass a test (named) before it is used. Licences marked *verify* must be checked on the model card before the thesis lists them.

| Layer | Choice | Why | Runs on | Licence | Status |
|---|---|---|---|---|---|
| Language | Python 3 (the project `.venv`) | One language end to end | local | n/a | decided |
| Writer model | Qwen3-8B, Stage 1 + Stage 2 LoRA, merged, Q4_K_M GGUF (about 5 GB file) | Trained for formal Bangla and the `[১] [২] [৩]` citation format; Qwen3 base scored 55.5% on the Bangla MCQ set against 45.6% for Llama-3.1-8B | RTX 4060 via LM Studio | Apache-2.0 | decided (GGUF conversion pending) |
| Model server | LM Studio, OpenAI-compatible API on `localhost:1234` | Already used, simple, GPU offload | local | freeware | decided |
| Dense and sparse embeddings | BAAI/bge-m3 | Multilingual, handles Bangla, gives dense and sparse vectors | CPU at query time; bulk embedding on Kaggle T4 | MIT | decided |
| Vector database | Qdrant, **server binary** (not embedded mode) | Native hybrid (dense + sparse) search; embedded mode is documented for small data only | local process, port 6333 | Apache-2.0 | decided; check the current docs for the embedded limit before the build |
| Lexical search | Compact BM25 (numpy postings) over all kept passages | Handles 1M+ passages in modest RAM, exact term match | CPU | own code | decided (rebuilt from scratch) |
| Reranker / grader | BAAI/bge-reranker-v2-m3 | Strong multilingual cross-encoder | CPU | *verify* | decided |
| Strip scorer | same reranker | No second model | CPU | as above | decided |
| NLI verifier | one of: multilingual NLI (mDeBERTa-v3 family), BanglaBERT fine-tuned on Bangla NLI (check it exists on the Hub) | Needed to catch sentences that contradict their source; XNLI has no Bengali, so cross-lingual transfer must be tested | CPU | *verify per model* | **candidate**; chosen by the 100-pair test in VERIFICATION.md |
| Translation | NLLB-200 1.3B (bf16, local copy) | Best open translator tested earlier for en to bn on technical text | CPU, lazy | CC-BY-NC 4.0 (non-commercial, fine for the thesis) | decided |
| Glossary | `term_fixes.tsv` (regex rules with an English-source condition) | Repairs terms NLLB gets wrong (law -> সূত্র) | CPU | own | decided (rewritten) |
| Web search | MediaWiki APIs: Bangla and English Wikipedia, Wikibooks, Wikisource | No API key, topic words only leave the machine, CC BY-SA allows storing with attribution | internet | CC BY-SA 4.0 | decided |
| Optional web | Tavily with `include_domains` | Broader reach | internet + API key from an env var | paid service | optional, off by default |
| Backend | FastAPI | Small, async, typed | local | MIT | decided |
| Frontend | Static HTML + JS (the earlier UI design: answer, route badge, source cards, English original in a details block) | No build step | browser | own | decided |
| Orchestration | Plain functions in `pipeline.py` (LangGraph optional later) | Easy to test and explain; the flow is short and mostly linear | local | n/a | decided |
| Tests | pytest | Unit tests for every module | local | MIT | decided |
| Training | Hugging Face `transformers` 5.20.2, `peft` 0.21.2, `accelerate` 1.15.0, `bitsandbytes` 0.50.2 (the versions used in the Kaggle notebooks) | Reproducible | Kaggle T4 | Apache-2.0 | already used |
| Data hosting | Private Hugging Face repos under `mahmud1419` | Already used for pairs, adapters, results | cloud | n/a | already used |

## Not used, and why
- **LangChain / LlamaIndex**: the flow is short; a framework would hide the decisions the thesis must explain.
- **Closed APIs for answering or translating**: the system must run offline and the writer is the thesis contribution.
- **A large LLM as the grader or verifier**: too slow and too much memory next to the writer on 8 GB; a cross-encoder and an NLI model are enough and testable.

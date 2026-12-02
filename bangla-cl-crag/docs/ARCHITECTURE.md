# Architecture

## Principles
1. **Evidence first.** The writer only rephrases and combines sentences it is given. It is never asked to recall.
2. **Grade before you write.** Retrieved text is judged for relevance (correct / ambiguous / incorrect) before the writer sees it. Weak evidence is replaced or the question is refused.
3. **Check after you write.** Every sentence is checked against the evidence it cites, for meaning (NLI) and for numbers, names and terms.
4. **Refuse rather than guess.** A short, fixed refusal sentence beats a fluent wrong answer.
5. **Offline first.** The demo must work with no internet. The web is a bonus that is never required.
6. **Quarantine what you learn.** Text fetched from the web and translated is stored in a separate, lower-trust tier. A person promotes it. It never silently becomes "verified".
7. **Say where it came from.** Every answer shows its sources and whether they came from the local base or the web.

## System diagram

```
OFFLINE (built once, rebuilt when data changes)
===============================================================================
 rag_corpus passages ──► normalise, split on '।', chunk 2-4 sentences, OCR filter
 (batc, NCTB, Wikipedia,                │
  Wikibooks, Wikisource)                ├─► compact BM25 index (all kept passages)
                                        └─► bge-m3 dense + sparse vectors ─► Qdrant (curated tiers only)
 verified KB (reviewed, extract-first) ─────────────────────────────────────► Qdrant tier "verified" + BM25
 web_pending store (quarantine) ◄───────────────────────────────────────────── written online, reviewed offline

 Qwen3-8B-Base ─► Stage 1 (LoRA, corpus) ─► Stage 2 (LoRA, pairs) ─► merge ─► Q4_K_M GGUF ─► LM Studio

ONLINE (one question)
===============================================================================
 Question (Bangla)
      │
 [1] Router ──────────── chat / write / rewrite / summarise ───────────► Writer directly (no facts claimed)
      │ factual question, in scope (CS, Physics, Research methods)
      ▼
 [2] Hybrid retrieval: BM25 (all) + Qdrant dense/sparse (curated) + web_pending ─► RRF ─► top 15
      ▼
 [3] Grader: reranker score + word coverage + definition check
      │
      ├── CORRECT ───────► [4a] Refiner: keep the best 3 to 6 sentence strips
      │
      ├── AMBIGUOUS ─────► [4a] Refiner on local evidence  +  [4b] Web corrector, merge both
      │
      └── INCORRECT ─────► [4b] Web corrector
                              │  query rewrite (term expansion, bn<->en, split)
                              │  Wikipedia bn ─► Wikipedia en ─► translate the best sentences (NLLB)
                              │  glossary fixes, title-identity check, back-translation check
                              │  result goes to web_pending (quarantine), never to verified
                              └─ nothing usable ─► REFUSE
      ▼
 [5] Prompt builder: exact Stage 2 RAG prompt, at most 3 sources [১] [২] [৩]
      ▼
 [6] Writer: Qwen3-8B GGUF (LM Studio), low temperature, repeat penalty, word limit, loop detector
      ▼
 [7] Verifier: format ─► numbers / names / terms ─► NLI per sentence against the cited strip
      │                                              (English original when the source was translated)
      ├── all sentences pass ───────────────► Verified answer + source cards + route badge
      ├── some fail ────► drop failed sentences; if nothing is left ─► retry once with a critique prompt
      ├── still failing ─► extractive answer (best supported source sentence, quoted)
      └── no usable sentence ─► REFUSE: "প্রদত্ত উৎসগুলোতে এই প্রশ্নের উত্তর পাওয়া যায়নি।"
```

## Data stores
| Store | Holds | Trust | Notes |
|---|---|---|---|
| `verified` | Reviewed knowledge-base entries (extract-first, each with source and reviewer status `ok`) | highest | Small, hand-checked. Weight 1.3 at rerank time (starting value) |
| `curated` | NCTB textbooks, Bangla Wikipedia, Wikibooks | high | In Qdrant and BM25 |
| `bulk` | batc_v5, Wikisource | medium | BM25 only (too big for dense) |
| `web_pending` | Fetched, translated, quarantined passages with English original, URL and time | low (weight below `curated`) | Promoted to `verified` only by a person |

## Why these choices (short)
- **Hybrid retrieval** because Bangla has many spelling variants: BM25 catches exact terms, dense vectors catch paraphrase.
- **Three-way grading** (from the CRAG idea) because "good enough" and "clearly missing" need different actions; one threshold treats them the same.
- **Strip refinement** because textbook passages are long and noisy, and Bangla costs about 6.5 tokens per word on Qwen3 in a 4096-token window.
- **NLI verifier, not a reranker**, because a relevance score cannot tell that a sentence contradicts its source.
- **Quarantine** because machine translation changes meaning sometimes, and a stored mistake would be retrieved as "local knowledge" forever.

## Known limits (stated up front)
- Coverage is bounded by the knowledge base. Topics outside it get web-only evidence, which is weaker.
- NLI models for Bangla are not as strong as for English; the verifier is tested on hand-labelled Bangla pairs before it is trusted (`VERIFICATION.md`).
- The writer was trained on short answers (1 to 3 sources, about 40 to 80 words). Long documents need a separate section-by-section writer and are out of scope for the fact pipeline.

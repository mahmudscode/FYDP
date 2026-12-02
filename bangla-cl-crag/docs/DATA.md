# Data

## Corpus (already on disk, outside the old prototype folder)
`rag_corpus/passages/` inside `bangla-cl-crag/` (7.6 GB). Line counts at the time of writing:

| File | Passages | Kind | Planned tier |
|---|---|---|---|
| `batc_v5.jsonl` | 2,143,906 | Cleaned Bangla academic and web text (your own corpus) | `bulk` (BM25 only) |
| `bnwiki_fresh.jsonl` | 258,598 | Bangla Wikipedia | `curated` |
| `bnwikibooks_fresh.jsonl` | 16,439 | Bangla Wikibooks | `curated` |
| `nctb_archive.jsonl` | 162,323 | NCTB textbooks (archive) | `curated` |
| `nctb_tigerllm.jsonl` | 192,148 | NCTB textbooks (TigerLLM extraction) | `curated` |
| `bnwikisource_fresh.jsonl` | 313,560 | Wikisource, proofread | `bulk` |
| `bnwikisource_unproofread.jsonl` | 1,784,553 | Wikisource, unproofread | **excluded** (noisy) |

The earlier prototype used about 1.18M passages after quality filters (OCR quality >= 0.80, duplicates removed). The same rule is the starting point here; the exact count is written to `docs/DATA.md` after the first ingest run.

## Processing
Unicode NFC, digit normalisation, sentence split on '।', chunks of 2 to 4 sentences (max about 120 words), near-duplicate removal (word 3-gram overlap > 0.8), OCR-quality filter. Each chunk keeps `source`, `tier`, `title` and the original passage id so a citation can always be traced back.

## Dense index size (arithmetic, so the disk plan is honest)
A bge-m3 vector has 1,024 floats = 4,096 bytes. 500,000 curated chunks about 2 GB; 1.18M chunks about 4.8 GB (too much RAM next to LM Studio), so the dense index covers the **curated tiers only**; scalar (int8) quantisation in Qdrant cuts this to about a quarter. Free disk at the time of writing: about 40 GB.

## The verified knowledge base
- **Extract first.** An entry is built from a **real sentence or paragraph in a textbook or Wikipedia**, with its source id, not written from a model's memory.
- **Review.** Each entry has a status: `draft` -> `check` -> `ok` (a person who reads Bangla has confirmed it matches its source and is correct) or `bad`. Only `ok` entries are `verified`.
- **Honest note about the earlier prototype:** its 219 knowledge-base entries were written by an AI assistant from its own knowledge and stayed at status `check`, that is, never confirmed by a Bangla-speaking reviewer. They are **not** copied into this system. A clean KB is built in Phase 1, starting from the demo topics.
- Topics in scope: Computer Science, Physics, Chemistry, Mathematics (first KB, `kb/topics.tsv`, about 200 syllabus-level topic names) and Social Research Methodology (later). Held-out evaluation topics are never added to the KB (guard list in `benchmarks/heldout_exclude.txt`, to be recreated).
- **How it is built (`kb/`):** `python -m crag.kb_extract --topics kb/topics.tsv --out kb/candidates.csv` scans Bangla Wikipedia (the lead passage of the article whose title is the topic, from `bnwiki_fresh` and from the Wikipedia articles inside `batc_v5`), Bangla Wikibooks and the scanned NCTB textbooks for a sentence that defines the topic (`nctb_tigerllm` is excluded: it looks partly model-written and contains wrong definitions), keeps up to 3 distinct candidates per topic with their source, book / article, URL and passage id, and writes them with status `draft`. English brackets are removed from `text`; the untouched sentence is kept in `original`. A person sets `ok` or `bad` in the sheet; `python kb/build_kb.py` then writes only `ok` rows to `data/kb.jsonl`. Topics with no local candidate are then fetched from the live Bangla Wikipedia (exact title) by `python -m crag.kb_web` into `kb/web_candidates.csv` and the quarantine store. For development, `CRAG_KB_ACCEPT=ok,draft` loads unreviewed rows at the lower `curated` tier so they never get verified weight.

## `web_pending` (quarantine)
Each record: Bangla text, English original, URL, fetch time, translation-check scores, model versions. It is searchable (weight below `curated`) so a topic fetched once works offline later, and it is always labelled "অযাচাইকৃত" in the UI. `scripts/review_pending.py` shows records for a person to promote to `verified` (after checking against the source URL) or delete. Records older than a set age without review can be hidden from retrieval.

## Licences and storage rules
| Source | Licence | May it be stored? |
|---|---|---|
| Wikipedia, Wikibooks, Wikisource | CC BY-SA 4.0 | Yes, with the URL as attribution |
| NCTB textbooks | Government textbooks, terms unclear | Academic use inside this project; keep the source and do not redistribute the corpus |
| batc_v5 | Mixed sources, licence to be checked per source before any public release | Local use only |
| Other websites (for example geeksforgeeks, khanacademy, britannica) | All rights reserved or paywalled | Not stored; not used in the default configuration |

## Privacy
Only the typed topic words are sent to Wikipedia (and, if enabled, a search provider). The whole question and the user's own text never leave the machine.

## Training data (for reference, already used)
Stage 1: `batc_v5` train split, about 3.3M tokens of the budget. Stage 2: `pairs_full_v4.csv` (2,397 pairs: Aya Bengali 635 + 150 length variants, style variants built from verified entries, 346 source-answer and 219 refusal pairs in the RAG prompt format, 56 hand-written) plus 187 hand-written and 87 reviewed pairs; 2,222 examples after the test-topic filter. Because those refusal and source-answer pairs were generated from the old KB, the writer already knows the *format*; it does not need those exact entries.

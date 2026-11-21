# RAG corpus (built 2026-11-21)

A passage collection for retrieval-augmented generation (RAG): the search finds the most relevant passages and gives them to the model with the question. This is the **corpus only**; nothing is embedded or indexed yet.

**Total: 4,871,527 passages, 1.89 billion characters, 6.3 GB** (`passages/`). The recommended default set (below) has **3,067,128 passages, 1.19 billion characters**.

## Files

| File | Passages | Characters | What it is |
|---|---:|---:|---|
| `passages/batc_v5.jsonl` | 2,143,906 | 829M | All of `data/batc_v5` (train + val, all tiers), re-split into passages |
| `passages/bnwiki_fresh.jsonl` | 258,598 | 96M | Bangla Wikipedia dump (latest, Nov 2026): 43,841 articles **not** in batc_v5 (148,913 already-present titles skipped) |
| `passages/bnwikibooks_fresh.jsonl` | 16,439 | 6M | Bangla Wikibooks dump: books not in batc_v5 |
| `passages/bnwikisource_fresh.jsonl` | 313,560 | 119M | Bangla Wikisource, **proofread** pages only (level 3 = proofread, 4 = validated): old histories, literature, folk texts, an encyclopedia |
| `passages/bnwikisource_unproofread.jsonl` | 1,784,553 | 695M | Bangla Wikisource pages **not proofread** (raw OCR). Kept separately; leave out of search by default |
| `passages/nctb_tigerllm.jsonl` | 192,148 | 77M | NCTB textbooks, classes 6-12, from TigerLLM's Bangla-TextBook (163 books, MIT licence) |
| `passages/nctb_archive.jsonl` | 162,323 | 65M | NCTB textbooks from archive.org (253 items with Bangla OCR text, Tesseract) |

`samples/` has 25 random passages from each file, to look at quickly. `manifest.json` has all counts.

### By type (`kind` field)

| kind | Passages | Characters | Search priority |
|---|---:|---:|---|
| textbook | 397,393 | 160M | **1 (highest)** |
| journal | 6,240 | 2.5M | 1 |
| wikipedia | 1,697,188 | 653M | 2 |
| wikibooks | 123,106 | 48M | 2 |
| wikisource | 313,560 | 119M | 3 |
| news | 72,388 | 28M | 3 |
| web_translated | 121,850 | 46M | 4 (machine-translated) |
| web | 355,249 | 138M | 4 (classifier-selected web text, noisy) |
| wikisource_unproofread | 1,784,553 | 695M | leave out by default |

## Passage format (one JSON object per line)

```json
{"id": "nctb_archive-00097422", "text": "...", "source": "nctb_archive", "kind": "textbook",
 "tier": "nctb", "title": "রসায়ন", "doc_id": "...", "url": "https://archive.org/details/...", "ocr_quality": 0.94}
```

- `id`: unique across all files (checked: 0 duplicates).
- `kind`: source type (table above). `tier`: batc_v5 tier (core / general / web_tech) or `fresh` / `nctb`.
- `title`, `url`, `doc_id`: where the passage came from, for citing the source in answers. batc_v5 passages also keep `domains`. Wikisource passages have `book` and `proofread_level`.
- `ocr_quality` (scanned-text files only: nctb_archive, nctb_tigerllm, both Wikisource files): the share of the passage's Bangla words found in a 584,941-word vocabulary built from clean text (Wikipedia + TigerLLM, words seen at least 3 times). 0.9 or higher reads cleanly; below 0.8 usually has OCR damage.

| File | ocr_quality ≥ 0.9 | 0.8-0.9 | < 0.8 |
|---|---:|---:|---:|
| nctb_archive | 82.4% | 14.2% | 3.4% |
| bnwikisource_fresh (proofread) | 70.0% | 25.5% | 4.5% |
| bnwikisource_unproofread | 22.4% | 42.1% | 35.5% |
| nctb_tigerllm | 99.3% (part of the vocabulary, so biased upward) | | |

## Recommended default set for the search

1. Everything in `batc_v5.jsonl`, `bnwiki_fresh.jsonl`, `bnwikibooks_fresh.jsonl`, `nctb_tigerllm.jsonl`.
2. `nctb_archive.jsonl` and `bnwikisource_fresh.jsonl` with `ocr_quality >= 0.8`.
3. Leave out `bnwikisource_unproofread.jsonl` (try it later as an experiment: 1.15M of its passages score ≥ 0.8).
4. When ranking, prefer by `kind` priority (textbook first) when scores are close, and show `title` / `url` as the source.

## How it was built (code in `build/`, run in this order)

| Step | Script | What it does |
|---|---|---|
| 1 | `01_batc.py` | batc_v5 → passages (about 450 characters, cut at sentence ends, one sentence of overlap); drops passages under 80 characters or under 60% Bangla letters |
| 2 | `02_wiki.py bnwiki / bnwikisource / bnwikibooks` | Wikimedia dumps → plain text (templates, references, tables, files, categories and "তথ্যসূত্র / বহিঃসংযোগ" sections removed) → passages. Skips titles already in batc_v5; splits Wikisource by proofreading level |
| 3 | `03_textbooks.py` | NCTB books from TigerLLM + archive.org; OCR lines joined into paragraphs, page numbers and repeated page headers removed; **near-duplicate removal** (MinHash on word 5-grams, similarity ≥ 0.7) against batc_v5 textbooks and between the two sources: 24,485 + 14,752 near-duplicates removed |
| 4 | `04_manifest.py` | counts, checks ids, writes `manifest.json` and `samples/` |
| 5 | `05_quality.py` | unique ids for the unproofread file; `ocr_quality` score |

All steps share one **exact-duplicate list** (`build/seen_keys.pkl`; text compared on letters and digits only), so the same passage never appears twice across files. `rebuild_seen.py` rebuilds that list; `dl_archive_nctb.py` downloads the archive.org text. Raw downloads are in `raw/` (1.3 GB). Logs and per-step statistics are in `logs/`. The scripts need `mwparserfromhell`, `datasketch` (installed with `WITH_EXTENSION=0` for Python 3.14) and `pymupdf`.

## Sources and licences

| Source | Licence | Note |
|---|---|---|
| batc_v5 | see `data/batc_v5/README.md` | your existing corpus; its licence notes apply |
| Bangla Wikipedia, Wikibooks, Wikisource | CC BY-SA 4.0 (Wikisource texts mostly public domain) | dumps from dumps.wikimedia.org, "latest" as of 2026-11-21 |
| TigerLLM Bangla-TextBook | MIT (dataset), content NCTB | huggingface.co/datasets/md-nishat-008/Bangla-TextBook |
| archive.org NCTB items | mostly no licence stated (41 of 253 have one) | NCTB textbooks are distributed free by the government, but a few items are **third-party guide books or unrelated documents** (for example "SSC Christian Religion Guide", ERIC papers). Fine for research use; check before publishing the corpus |

**Not used:** nctb.gov.bd directly (its HTTPS certificate is issued for a different site, ndmis.gov.bd, so downloads could not be verified); `Adiuk/noor-nctb-text` (gated, licence "other"); `Asifkarim/nctb-curriculum-packs` (no licence).

## Known limits

- **OCR errors** remain in the scanned sources (see `ocr_quality`). The archive.org books include some primary-school, religious and English-medium books; English text was filtered out by the 60-70% Bangla rule, but other subjects remain.
- **Overlap between sources** is removed only for exact duplicates everywhere and near-duplicates among textbooks. The same fact can still appear in Wikipedia and a textbook, which is fine for search.
- **Wikisource** is mostly 19th-20th century literature in old-style Bangla (সাধু ভাষা), useful for history and literature, rarely for science.
- `bnwiki_fresh` includes some list and navigation pages that batc_v5 had filtered out.

## Next step

Embed the recommended set with `BAAI/bge-m3`, build a FAISS index plus BM25 keyword search, and connect it to the Stage 2 model through LM Studio's local server (planned notebook `notebooks/13_rag_local.ipynb`). Embedding about 3.1M passages takes roughly 9-13 hours on the RTX 4060; start with textbooks + Wikipedia to test faster.

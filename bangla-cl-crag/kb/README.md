# Knowledge base: math, physics, chemistry, computer science

Rule: **nothing in the KB is written from a model's memory.** Every entry is a real sentence (plus up to two clean following sentences)
from Bangla Wikipedia, Bangla Wikibooks or a scanned NCTB textbook, with its source kept.

Decisions (2026-11-24, after reading real candidates):
- **`nctb_tigerllm` is not a source.** It looks partly model-written (markdown bold, vague or wrong statements, for example a wrong definition of ল.সা.গু.), so it cannot back a verified entry.
- **`batc_v5` is used only for its Wikipedia articles** (records with `kind: wikipedia`, lead passage of the article whose title is the topic). Its other kinds have no traceable origin.
- **Topics with no local candidate are filled from the live web** (`crag.kb_web`): the Bangla Wikipedia article with exactly that title. They go into a second review sheet and into the quarantine store, never straight into the KB.

## Files
| File | What |
|---|---|
| `topics.tsv` | Topic names and aliases per domain (names only, no facts) |
| `candidates.csv` | The review sheet written by the extractor (local sources). Columns: `id, domain, topic, title, text, original, source, book_or_article, url, passage_id, score, flags, status, reviewer_note` |
| `web_candidates.csv` | Same columns, for topics the local sources missed: lead of the exact-title Bangla Wikipedia article, `web_unreviewed` flag |
| `build_kb.py` | Writes `data/kb.jsonl` from the rows you marked `ok` (repeat `--sheet` for each reviewed sheet) |

## Review (the only manual step)
Open `candidates.csv` in a spreadsheet or VS Code. For each row read `text`, compare it with `original` / `url` if in doubt, then set `status`:
- `ok`: correct, self-contained, formal enough. It will be a verified entry.
- `bad`: wrong, a fragment, exam debris, wrong subject, a definition of something else.
- leave `draft` if you have not decided. Only `ok` rows are used.
Mark the weaker of several candidates for one topic `bad`. Put a short reason in `reviewer_note`.

**Web rows (`web_candidates.csv`):** Wikipedia's plain text flattens formulas ('e^x' becomes 'ex', 'p/q' becomes 'pq'), so every row flagged `formula_or_latin` needs a formula check against the URL. The title is an exact match, so a page is the topic itself, but read the first sentence: some leads are a disambiguation or a very general statement.

Flags to look at first: `formula_or_latin` (check symbols and formulas, OCR damages them), `low_ocr`, `other_subject_book`, `tail_pattern`, `english_bracket_removed` (the bracket was removed from `text`; `original` still has it).

## Rebuild
```
python -m crag.kb_extract --topics kb/topics.tsv --out kb/candidates.csv     # re-runs the scan (overwrites the sheet: copy your reviewed sheet first)
python -m crag.kb_web --topics kb/topics.tsv --have kb/candidates.csv --out kb/web_candidates.csv     # live Wikipedia for the missing topics
python kb/build_kb.py --sheet kb/candidates.csv --sheet kb/web_candidates.csv --out data/kb.jsonl
```

## Licences
Wikipedia and Wikibooks text is CC BY-SA 4.0: keep the `url` as attribution. NCTB textbook text: academic use inside this project, keep the book title, do not redistribute.

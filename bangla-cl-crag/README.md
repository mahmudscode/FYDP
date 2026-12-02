# Bangla CL-CRAG

A cross-lingual **Corrective RAG** system for formal Bangla academic and technical writing (Computer Science, Physics, Chemistry, Mathematics, History, Social Research Methodology; the first knowledge base covers the first four), built around a fine-tuned Qwen3-8B writer.

**One rule drives the whole design: the model never supplies facts. Facts come from retrieved evidence, every sentence is checked against that evidence, and when the evidence is missing the system says so.**

## Why this exists
The fine-tuned Qwen3-8B writes good formal Bangla, but asked from memory it invents facts (wrong national poet, wrong Mujibnagar government details, a made-up "95th district") and sometimes loops. The earlier RAG prototype (Llama, now retired) got 12 of 24 fresh questions right, only 1 to 3 of 12 on topics outside its small knowledge base, and its checker compared words, not meaning. This system fixes those three weaknesses: better retrieval and grading, a corrective step when the local base misses, and a verifier that checks meaning.

## Status
**Runs end to end (2026-11-25).** 228 unit tests pass (fakes for the network and the models). The real parts that now run: the 06q writer as a Q4_K_M GGUF in LM Studio, the bge reranker, the 2.2 million passage corpus index, a web page at `http://127.0.0.1:5001` and an optional **backend model** (Gemini or GPT-OSS on Groq, free tiers) that reads the retrieved sources and picks, checks and corrects (see "The backend model" below). Not run: NLI, NLLB, bge-m3 dense search and Qdrant (lite mode). Decisions (2026-11-24): everything rebuilt from scratch, web fallback uses the key-free Wikipedia family, folder is `bangla-cl-crag/`. Measured results and open problems: `../docs/STATUS.md`.

## Code
```
crag/config.py          thresholds, weights, exact Stage 2 prompt, refusal sentence, env flags
crag/types.py           Passage, Strip, Grade
crag/normalize.py       clean, digits, sentence split, chunk, stem, numbers
crag/router.py          rule-based routing: qa | document | transform | long | write | general | chat | out_of_scope
crag/orchestrator.py    long writing, section by section (150 to 1,200 words), everyday-topic fallback
crag/conversation.py    chat memory for follow-ups (the exact turns the writer saw, as in the v6 multi-turn pairs)
crag/planner.py         optional: the writer reads a request no rule recognised and picks a route (CRAG_PLANNER=1, off by default)
crag/corpus_index.py    disk index (SQLite FTS5, BM25) over rag_corpus/passages: Wikipedia, Wikibooks, textbooks (python -m crag.corpus_index build)
crag/sources.py         allowlist of sites per domain (kb/sources.tsv), robots-aware page reader
crag/research.py        the researcher job: find, translate to Bangla, check, store what is new; ResearchQueue
crag/workspace.py       document workspace (NotebookLM way): upload .txt .md .docx .pdf, answers from those documents only, no KB, no web
crag/topics.py          technical or everyday topic (kb/topics.tsv names + domain stems)
crag/retriever.py       InMemoryBM25 + HybridRetriever (RRF, near-duplicate removal)
crag/grader.py          3-way grade (correct / ambiguous / incorrect), definition check, LexicalReranker fallback
crag/refiner.py         sentence-strip refinement
crag/web_fallback.py    key-free Wikipedia bn / en lookup, title identity, rate limit, back-translation check
crag/translator.py      NLLB-200 (lazy, CPU) + glossary                         (not run in tests)
crag/memory_updater.py  web_pending quarantine store
crag/generator.py       v6 ChatML prompt, LM Studio client, loop / length limits
crag/verifier.py        format + facts + NLI, drop / retry / extractive policy
crag/pipeline.py        the orchestrator
crag/evidence.py        the backend model (Gemini / GPT-OSS): picks quotes from the retrieved sources, checked in code; false premise + correction; per-request backend choice; rate-limit memory
crag/search_help.py     backend model names other search terms when retrieval is weak, and the fact a ranked question assumes ("৭০তম জেলা" -> how many districts)
crag/outline.py         backend model plans the sections of a long essay from the sources
crag/reviewer.py       backend model marks nonsense sentences in a paragraph written without sources
crag/router_agent.py    backend model given the router's rules (off / shadow / fallback); measured, not needed so far
crag/agent.py           older Groq query agent: turns an English request into a Bangla search question (CRAG_AGENT=1)
crag/factory.py         build_lite (runs now) and build_full (needs Phases 2 to 6)
crag/models.py          BgeReranker, HFNLI, BgeM3Encoder                         (not run in tests)
crag/stores.py          CompactBM25 (TODO Phase 2), QdrantDense                  (not run)
crag/ingest_kb.py       corpus -> chunks CLI
crag/kb_extract.py      extract-first KB candidates from the corpus (kb/topics.tsv -> kb/candidates.csv)
crag/kb_web.py          fill missing KB topics from the live Wikipedia (quarantined, reviewed)
crag/style_score.py     style scorer: the six rubric rules as automatic checks (docs/STYLE_RUBRIC.md, reports/)
app.py + web/index.html FastAPI backend and a minimal page
scripts/                review_pending.py, prewarm.py, eval_e2e.py (48 fact questions through a running app, resumable), eval_router_agent.py, try_new_steps.py
rag_corpus/            the RAG corpus (moved here from the project root on 2026-11-24): passages/ (jsonl), build/ (how it was made), index/ (built index, git-ignored)
tests/                  228 tests with fakes
```
Run the tests: `/home/rashedul/project/FYDP/.venv/bin/python -m pytest -q` from this folder.
Run lite mode (verified KB in memory, coverage-based grading, lexical verification, LM Studio writer): `pip install fastapi uvicorn`, put a KB in `data/kb.jsonl` (`id`, `title`, `text`, `status: ok`), then `python app.py`. Lite mode says `verifier.mode = lexical` in every result because it is weaker than the full system.

## What the system does with a request (routes)
| Request | Route | What happens |
|---|---|---|
| Technical question or topic | `qa` | search KB (and web), write from the sources with `[১]` citations, verify, or refuse |
| Text given + "translate / rewrite in formal Bangla" (or a bare English paragraph) | `document` | no retrieval; faithful translation or rewrite; a new number blocks the answer; much longer output is flagged |
| "Summarise / shorten" + text | `transform` | no retrieval; same number check |
| Topic + length of 150 to 1,200 words ("ব্লকচেইন সম্পর্কে ৪০০ শব্দের প্রবন্ধ লিখুন") | `long` | one grounded section per aspect (সংজ্ঞা, কার্যপদ্ধতি, প্রকারভেদ, ব্যবহার, সুবিধা, সীমাবদ্ধতা), each through the full pipeline; unsupported sections are left out; one source list; a technical topic with no evidence is refused; an everyday topic with no sources is written from general knowledge, flagged `everyday_no_sources` |
| Everyday paragraph ("বর্ষাকাল নিয়ে একটি অনুচ্ছেদ লিখুন") | `write` | general knowledge, formal Bangla, flagged `from_model_memory`; citation marks are removed; with the reviewer on, nonsense sentences are dropped |
| Technical paragraph ("কৃত্রিম বুদ্ধিমত্তা কী, তা … একটি অনুচ্ছেদে লিখুন") | `qa` (flag `technical_write`) | never written from memory: asked as "কৃত্রিম বুদ্ধিমত্তা কী?", answered from sources with more room (4 to 6 quotes, up to 150 words) |
| Greeting, code, English, off-scope | `chat` / `general` / `out_of_scope` | fixed reply, direct write, or a scope message |

**The corpus index.** `python -m crag.corpus_index build` indexes the corpus into `rag_corpus/index/corpus.db` (about 2.2 million passages: all Bangla Wikipedia articles, Wikibooks and the textbooks; not the noisy web text; `--sets news,wikisource` adds more). `build_lite` loads it automatically when it exists (`CRAG_CORPUS_INDEX=<path>` overrides, empty switches it off) and the HybridRetriever searches it with the knowledge base and the web store. Results carry the article title and URL as the source. For a question whose asked term is the TITLE of the retrieved article, the "X হলো ..." defining-sentence test is not required (event articles do not start that way); a look-alike title still fails.

**The real reranker.** `CRAG_RERANKER=models/bge-reranker-v2-m3` (the folder, or `BAAI/bge-reranker-v2-m3`) switches the grader from the word-overlap stand-in to the bge cross-encoder; `CRAG_RERANKER_DEVICE=cuda|cpu` (default cpu). A reranker score of 0.8 or more overrides the two lexical vetoes (a rare question word missing from the passage, no "X হলো ..." sentence); the stand-in is capped below 0.8 so its behaviour is unchanged. `/api/health` shows which reranker runs.

**Documents mode (like NotebookLM).** `POST /api/docs` uploads a document into a session (in memory, never stored, never sent to the web); `POST /api/answer` with that `session` answers from the uploaded documents only, with the file name on every source card, the same sentence checks, and the fixed refusal when the documents say nothing about the question. Every request type is answered from the documents (an off-topic word does not block, a long request with no evidence in the documents is refused instead of written from memory). Limits: the question and the document must share words (no cross-lingual search in lite mode), `.pdf` needs `pip install pypdf` and a text layer (no OCR), nothing is kept after the server restarts.

**Web results go into the database (knowledge-base mode).** When the local evidence is weak, or the request is off-topic (no more "out of scope" message unless `CRAG_SCOPE_GATE=1`), the system searches Wikipedia (bn, then en with translation) and writes what it finds to the `web_pending` store, searchable at once. Only what is new is written: a sentence already in the store or in the local evidence (same text, or 80% word 3-gram overlap) is skipped; a page that adds some new sentences is stored as just those sentences; a page with nothing new writes nothing. Stored text stays `web_pending` (shown as unreviewed, never `verified` without `scripts/review_pending.py`). `CRAG_WEB_ALWAYS=1` also searches when the local evidence is good, to grow the store; the answer then still uses the local evidence only. When the web has nothing either, the fixed refusal is returned: the system never writes a technical answer from memory.

**The researcher (background job).** `python -m crag.research [--domain cs] [--english] [--queue-only]` fills the store ahead of questions. Topics come from `kb/topics.tsv` (cs, physics, chemistry, math, history) and from `data/research_queue.jsonl`, where the pipeline logs every question it had to refuse (flag `queued_for_research`). For each topic it reads Wikipedia, then the curated pages in `kb/urls.tsv`, but only from the sites allowed for that domain in `kb/sources.tsv` (geeksforgeeks for cs; libretexts for physics, chemistry, math; mathworld for math; banglapedia for history; robots.txt obeyed, 3 s per host). An English page is translated by NLLB and kept only if every number is unchanged and the back-translation matches the original. Pages are found through each site's own sitemap (listed in its robots.txt; cached in `data/sitemap_cache/` for 30 days; the page name must hold every word of the topic's English name and at most 3 more), because the sites' search pages are not allowed to bots. Sources are tried in turn until two gave a usable page: a site that blocks us or has no matching page is skipped and the next one is used. Stored records carry site, licence and domain; `PendingStore.remove_site("geeksforgeeks")` deletes a site's records. Private, non-commercial project: text from sites without an open licence stays on this machine, never uploaded to the Hub. The LLM decides nothing about answers: the job only fills the store.

**Conversation.** `answer(query, conv=Conversation())` (the app keeps one per `session`, `POST /api/reset` clears it). A turn stores the exact user text the writer saw (sources block + `অনুরোধ:`) and its answer, so a follow-up prompt has the same shape as the v6 multi-turn pairs. A short request that refers to the previous answer ("সংক্ষেপে দুই বাক্যে লিখুন", "আরও সহজ করে বলুন") is route `followup`: no retrieval, and the reshaped answer may not contain a number or a citation that the earlier turns did not have (otherwise it is blocked). A question that lost its topic ("এর প্রকারভেদ কী?") gets the last topic back before retrieval. Refusals are not remembered. Only the last 3 turns are sent.

**Planner (optional).** When no router rule matches, `CRAG_PLANNER=1` lets the writer return a JSON plan (qa, long + topic + length, write, chat). Only a valid plan is used (the topic must appear in the request); anything else stays `qa`. The 06q model was trained to write, not to classify, so this is untested on the real model. `data/eval/router_paraphrases.tsv` (33 requests, written by the author) measures the rules.

**The backend model (Gemini / GPT-OSS).** A background LLM that never writes the answer and never supplies a fact: the Qwen writer stays the only voice. It works on text the retrieval already found, and every quote it returns is checked word for word in code.
- **Evidence step** (`CRAG_EVIDENCE=1`): reads the question and the retrieved sources, returns quotes, the sources it rejected (with a reason, shown in the page), and a verdict: `answerable`, `false_premise` or `insufficient`. A false premise gets a short Bangla correction ("রবীন্দ্রনাথ ঠাকুর বিজ্ঞানে নোবেল পুরস্কার পাননি; তিনি ১৯১৩ সালে সাহিত্যে …"), shown only if every number is in the quotes or the question and at most a quarter of its words are new; otherwise a fixed note plus the quotes. `insufficient` keeps the rule-based sources (strict mode `CRAG_EVIDENCE_STRICT=1` refuses instead). A "when" question without a year in the quotes gets the rule-based sentences added, and an answer without a year is replaced by the source sentence that has one.
- **Search help** (`CRAG_SEARCH_HELP=1`): when retrieval is weak the model names other terms to search (DNA -> ডিঅক্সিরাইবোনিউক্লিক অ্যাসিড); for a ranked question the evidence agent cannot answer ("বাংলাদেশের ৭০তম জেলা") it names the fact that must be true (how many districts) and the answer says there is no 70th district and that there are 64.
- **Outline** (`CRAG_OUTLINE=1`): a long essay gets sections that fit the topic and that the sources can support; each section then runs through the normal pipeline.
- **Reviewer** (`CRAG_REVIEW=1`): drops nonsense sentences from an everyday paragraph; it catches only gross errors.
- **Choosing the model.** The page has a dropdown: Auto (Gemini, then GPT-OSS), Gemini, GPT-OSS (Groq), Off. The choice travels with each request (`backend` in `POST /api/answer`), so no restart is needed; Off skips every step above. Keys are read from the git-ignored `.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`), never from code. Free-tier limits are real: `gemini-3.6-flash` allows 20 requests a day (resets at midnight Pacific time, 14:00 in Bangladesh), a model that is rate limited, overloaded or slow is skipped for a while, and when every model fails the pipeline runs as it did before (flag `evidence_failed`; the page shows why).
- **Privacy.** Only the question and the few retrieved public passages are sent. Uploaded documents never are. Requests longer than 400 characters never go to the router agent.

**Translation (document route, English text).** The expected technical terms found in the text (kb/terms_expected.tsv, a DRAFT of 124 terms generated by scripts/build_glossary.py, to be reviewed by a person) go into the writer's instruction, the writer is asked once more when a term is missing, a text of two or more sentences is translated one sentence at a time, and known wrong words are repaired (kb/term_fixes.tsv). Measured on 30 translation items: 10 right without these steps, 19 with them; no gain for terms that are not in the list (docs/STATUS.md, 2026-11-26). Switches: CRAG_DISABLE=glossary | chunk | termfix.

**Guards that work without any backend model.** (1) A sentence that says "he / it …" without naming the question's subject, taken from a passage about something else, is dropped (the Raman page answered a question about Tagore). (2) A foreign-script glitch inside a writer answer (Cyrillic letters at repeat penalty 1.12) triggers one new try at a lower penalty, because the junk guard would otherwise cut the answer at that word. (3) Extra instruction sentences stay with the instruction in a translation request, not in the text. (4) Citation marks are removed from answers written without sources.

The writer prompt is the v6 ChatML format of notebook 06q (`crag/generator.py`, `docs/PIPELINE.md` section 5).

## Read in this order
| File | What it answers |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | The whole system on one page: diagram, principles, data stores |
| [docs/PIPELINE.md](docs/PIPELINE.md) | What happens to one question, step by step; the three grading outcomes |
| [docs/COMPONENTS.md](docs/COMPONENTS.md) | Each module: input, output, thresholds, what it does when it fails |
| [docs/TECHSTACK.md](docs/TECHSTACK.md) | Every tool and model, why, where it runs, licence |
| [docs/VERIFICATION.md](docs/VERIFICATION.md) | How wrong sentences are caught and when the system refuses |
| [docs/DATA.md](docs/DATA.md) | Corpus tiers, the knowledge base, the quarantine for web-learned text |
| [docs/EVALUATION.md](docs/EVALUATION.md) | How "solves the facts problem" will be measured |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Memory and disk budget, start order, offline behaviour |
| [docs/SOUNDNESS_REVIEW.md](docs/SOUNDNESS_REVIEW.md) | Review of the first proposed design: what was kept, what was changed and why |
| [docs/STYLE_RUBRIC.md](docs/STYLE_RUBRIC.md) | The six style rules of the assistant and the automatic check for each |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Phases, each with a measurement that must pass before the next |

## Hardware this is designed for
RTX 4060 8 GB, 16 GB RAM, Ryzen 7700, about 40 GB free disk. Training and bulk embedding run on Kaggle (T4).

## The writer model (already trained)
Qwen3-8B-Base, Stage 1 (continued pretraining, LoRA) then Stage 2 (instruction pairs, LoRA). Adapter: `mahmud1419/fydp-stage2-qwen3-ckpt/stage2_qwen3_from_noext_bn_full/final` (private). It is merged and converted (notebook `13q_merge_gguf_kaggle.ipynb`): `mahmud1419/fydp-stage2-qwen3-gguf` (private, Q4_K_M, 5.03 GB). Download it with `hf download mahmud1419/fydp-stage2-qwen3-gguf --local-dir models/fydp-stage2-qwen3-gguf` (the folder is git-ignored), then `lms import -L --user-repo mahmud1419/fydp-stage2-qwen3 models/fydp-stage2-qwen3-gguf/qwen3-8b-fydp-v6-Q4_K_M.gguf` (a hard link, no second copy), then `lms load fydp-stage2-qwen3 --identifier fydp-stage2-qwen3 --context-length 4096 --gpu max` and `lms server start --port 1234` (no chat template). The model never writes its end token: answers are cut at the first U+FFFD or foreign-script letter (`crag/generator.cut_junk`). The system uses the exact Stage 2 prompt format (see `docs/PIPELINE.md`).

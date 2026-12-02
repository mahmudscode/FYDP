# Evaluation harness

Everything needed to measure the system for the report: a 180-question bank, the systems to compare (baselines, the pipeline, one ablation per guard), automatic metrics, blinded human grading sheets, and the statistics. Nothing here is run by Claude; you run it. The code was only syntax-checked and smoke-tested on made-up results (see "Not yet verified").

## What this answers
| Question for the report | Where the answer comes from |
|---|---|
| Does the system beat the writer alone, Gemini alone, and a plain RAG? | tables 1 and 3 (`baselines`: `writer_alone`, `gemini_alone`, `gptoss_alone`, `plain_rag`) |
| Does the backend model (Gemini / GPT-OSS) help? | `crag_guards` (backend off) against `crag_gptoss`, `crag_gemini` |
| Does each guard help? | `abl_no_<guard>` against the full system (table 4) |
| Is the Bangla good? | human grades (table 6), style rules (table 5) |
| Is a difference real? | paired bootstrap intervals and McNemar tests (table 3) |

## Folder
```
evaluation/
  README.md              this file
  GUIDELINES.md          what the human raters score, with examples
  RELATED_WORK.md        related papers, with what each does and does not show, and the positioning
  data/build_questions.py  the question bank source (edit here); writes questions.jsonl and questions_review.csv
  data/questions.jsonl     180 questions (generated)
  common.py metrics.py systems.py   shared code, metrics and statistics, the systems
  check_questions.py     validates the question bank
  run_eval.py            runs systems, resumable, saves after every answer
  make_grading_sheet.py  blinded sheets for raters + secret key
  analyze.py             tables, intervals, tests, human-grade summary
  results/               one <system>.jsonl per system, then summary.md / summary.json / per_question.csv
  grading/               sheets and key.json
```
Run every command from `bangla-cl-crag/` with the project environment: `/home/rashedul/project/FYDP/.venv/bin/python evaluation/<script>.py`.

## The question bank (180)
| Category | n | What it tests | Automatic score |
|---|---|---|---|
| fact | 100 | history / Bangladesh 35, CS 19, physics 15, chemistry 15, maths 16: one correct fact each | key regex matches and not a refusal |
| false_premise | 25 | a wrong assumption (a 70th district, a science Nobel for Tagore, "stack uses FIFO") | the correction is there and the false claim is not repeated (1), a refusal (0.5), else 0 |
| unanswerable | 10 | future, private, invented, real-time facts: the right behaviour is "I do not know" | refused or says it does not know |
| tech_paragraph | 15 | "X কী, তা … একটি অনুচ্ছেদে লিখুন" for CS, physics, chemistry, maths, history topics | key term, at least 3 sentences, no foreign-script letters |
| translation | 15 | an English paragraph into formal Bangla; the required terms, numbers unchanged, no English words left | all terms, numbers kept, no English word |
| everyday | 10 | paragraphs, letters, applications about everyday topics, written from memory | at least 3 sentences, no foreign letters |
| long_essay | 5 | "X সম্পর্কে ৩০০ শব্দের প্রবন্ধ" | at least 240 words and 2 sections |

**Review the bank before you trust it.** It was written by Claude from general knowledge: every key (`expect`, `forbid`) and reference can be wrong, and a wrong key turns a correct answer into a failure. Open `data/questions_review.csv` in a spreadsheet, check each row against a reliable source, fix `ref` / `expect` / `forbid`, then `python evaluation/data/build_questions.py --from-csv evaluation/data/questions_review.csv`. Get a second person to check the history and science rows. Two limits to state in the report: 180 questions is enough to see large differences only (a 0.10 difference on 100 fact questions has an interval of about ±0.09), and the 25 false-premise questions are few for subgroup claims. To go to 150 to 200 false premises, add rows to `build_questions.py` in the same style (a question, the true fact as `expect`, the false claim as `forbid`).

Keep the bank **frozen** once you start: do not edit a question, a key or a guard threshold after seeing results, or the numbers stop being honest. The 48 questions used earlier for development (`data/eval/fact_set*.tsv`) overlap with this bank on purpose; say so, or exclude those 48 from the headline number (`--ids`).

## The systems
| System | What it is |
|---|---|
| `writer_alone` | the fine-tuned Qwen writer, the question with no sources (the model answers from memory) |
| `gemini_alone`, `gptoss_alone` | the API model alone, told to answer in formal Bangla, no sources |
| `plain_rag` | retriever top 3 passages + the writer; no grading, no web, no verifier, no refusal (translation and everyday rows: the writer alone) |
| `crag_plain` | the project pipeline with the backend model OFF and every guard OFF (`CRAG_DISABLE=all`): retrieve, grade, refine, write, verify, refuse. The plain corrective RAG. |
| `crag_guards` | backend OFF, every guard ON |
| `crag_gptoss` / `crag_gemini` / `crag_auto` | the full system with that backend |
| `abl_no_<guard>` | the full system (`--ablation-backend`, default gpt-oss) with one guard switched off, run only on the categories where it can matter |

Presets: `preset:main` = writer_alone, gemini_alone, plain_rag, crag_plain, crag_guards, crag_gptoss, crag_gemini. `preset:ablation` = the twelve `abl_no_*`. `preset:all` = everything.

The guards (`CRAG_DISABLE=<name>`, read at call time in `crag/config.guard_off`):
| Guard | What switching it off removes | Categories |
|---|---|---|
| `dangling` | dropping "he / it …" sentences taken from a passage about someone else | fact, false_premise |
| `glitch` | the second try when the writer puts foreign-script letters inside an answer | fact, translation, everyday, tech_paragraph |
| `techwrite` | answering a technical "write a paragraph" request from sources (otherwise from memory) | tech_paragraph |
| `yearcheck` | adding the sentence with a year to a "when" answer | fact |
| `premise` | the check of what a ranked question assumes ("৭০তম জেলা") | false_premise |
| `cites` | removing citation marks from answers written without sources | everyday |
| `correction` | the verified correction sentence for a false premise (the fixed note is used) | false_premise |
| `writer_refused` | showing the verified quote when the writer only refuses | fact |
| `paragraph` | the bigger quote and word budget for a technical paragraph | tech_paragraph |
| `searchhelp` | the search-help step (other search terms) | fact, false_premise |
| `outline` | the planned sections of a long essay (fixed aspects instead) | long_essay |
| `review` | the reviewer that drops nonsense sentences from everyday paragraphs | everyday |

The backend model is switched off per request, not as a guard. Always-on parts (the junk cut at the end of an answer, the refusal rule, the verifier, citations) are in every pipeline system, including `crag_plain`.

## One command
`bash evaluation/run_all.sh --dry-run` shows the plan and the time estimate and changes nothing. `bash evaluation/run_all.sh --background --stop-apps --skip-gemini` runs everything below (check, pilot with a gate, main, ablation, analyze, grading sheets) detached from the terminal, with a log in `evaluation/results/logs/`. After a power cut run the same command again: finished answers are skipped. Review the question keys first (step 2). `--help` lists the options. The manual steps follow.

## Steps
1. **Check the bank.** `python evaluation/data/build_questions.py` (once, creates `questions.jsonl`), then `python evaluation/check_questions.py`.
2. **Review the keys** (see above). Freeze.
3. **Prepare the machine.** LM Studio: `lms server start --port 1234`, `lms load fydp-stage2-qwen3 --identifier fydp-stage2-qwen3 --context-length 4096 --gpu max -y`. Keys in `.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`). Free the GPU of other programs. `python evaluation/run_eval.py --list` shows what each system needs and what is available now. Check the Gemini daily quota first (`gemini-3.6-flash` allows 20 requests a day, resets at 14:00 Bangladesh time): the Gemini systems use one to three backend calls per question, so they need the quota of several days or a paid tier, or run `gemini_alone` / `crag_gemini` in pieces over several days (the runner resumes). GPT-OSS on Groq is the practical backend for the full runs.
4. **Pilot.** `python evaluation/run_eval.py --systems preset:main --pilot` (5 questions per category, results in `results/pilot/`). Look at a few answers in `results/pilot/*.jsonl`. Fix any setup problem here, not in a 10-hour run. Then `python evaluation/analyze.py --results evaluation/results/pilot`.
5. **Main run.** `python evaluation/run_eval.py --systems preset:main`. Estimated 1 hour per pipeline system (180 questions at about 20 to 25 s, essays about 4 minutes each), about 15 minutes per `_alone` system. Order inside the run: systems one after another. After a power cut run the same command again.
6. **Ablations.** `python evaluation/run_eval.py --systems preset:ablation`. Each runs only on its categories (about 15 to 100 questions).
7. **Analyze.** `python evaluation/analyze.py` writes `results/summary.md`.
8. **Human grading.** `python evaluation/make_grading_sheet.py --systems crag_plain,crag_guards,crag_gptoss,gemini_alone,writer_alone --per-category 12 --raters 2`. Give each rater one `grading/sheet_*.csv` and `GUIDELINES.md`. Raters should be fluent Bangla readers who have not seen the system's design; ideally not you. Then `python evaluation/analyze.py --grades grading/sheet_a_graded.csv,grading/sheet_b_graded.csv` (save each rater's filled file under those names, keep `key.json` in `grading/`).
9. **Write up** with the template below.

Settings that matter: temperature 0 (the default here) makes the writer repeatable, but the API models can still vary a little between runs, so for the headline systems run twice (`--temperature 0` is fixed; rerun into a copy of `results/` and compare) and report the difference between the two runs as the noise level. Web lookup is off (results would change over time); say so.

## Statistics used
- **Paired bootstrap** (4,000 resamples) 95% interval of the mean score difference between two systems on the same questions. Report the interval; "the interval excludes 0" is the finding, not the p value.
- **Exact McNemar test** on the binary right/wrong outcome of the two systems (only-first-right against only-second-right counts).
- **Cohen's kappa** between the two raters for each criterion.
- Many comparisons are made: a single p just under 0.05 should be called suggestive. Do not add comparisons after looking at the results.
- A tie is a result. Earlier, with the backend on and off, plain facts scored 34 of 45 both ways (`docs/STATUS.md`); report ties as ties.

## Report template
1. Question bank: how built, who checked it, sizes, frozen date, overlap with the development set.
2. Systems and settings (temperature, web off, models, quota limits, dates).
3. Table 1 (primary score per category) with `n`, and table 2 (health: refusals, fake citations, foreign letters, backend failures).
4. Table 3 (paired comparisons with intervals) and table 4 (ablations): state which guards help, which do nothing, which hurt.
5. Human grades (table 6) with kappa, the sample size and how raters were blinded.
6. Examples: three answers where the system wins, three where it loses (copy from `per_question.csv`).
7. Threats to validity: the regex keys (Claude-written, human-checked or not), the small false-premise set, development questions overlapping the bank, free-tier API variation, blinding leaks (refusal sentence, citation marks), raters from one background, LM Studio quantisation (Q4_K_M).
8. Related work: `RELATED_WORK.md`.

## Not yet verified
The harness was syntax-checked and run on small made-up result files (analyze, grading sheets), but **no real system was run through `run_eval.py`**. Expect small bugs in the first pilot; that is what the pilot is for. In particular: the API-alone baselines depend on current free-tier limits and model names; `plain_rag` uses the retriever order (reciprocal-rank fusion), not the reranker; the `translation` check requires every number of the English text to appear and no other number; the `unanswerable` check accepts any answer that says it does not know.

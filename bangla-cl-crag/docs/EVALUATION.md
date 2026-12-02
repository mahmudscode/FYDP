# Evaluation: how "solves the facts problem" will be measured

Nothing in this file is a result of the new system yet. It defines the test so the claim can be checked.

## Question sets (written from scratch)
| Set | Size | Purpose | Rules |
|---|---|---|---|
| Dev | at least 60 | Calibrate grader and verifier thresholds | Never used for the final numbers |
| Final | at least 100 (about 34 per domain: CS, Physics, Research methods) | Report the final numbers once | Written before the knowledge base is finished; topics added to the KB only if listed as "in KB"; each question has a flag `topic_in_kb` and a key |
| Abstain | at least 30 | Questions the sources cannot answer (look-alike terms, wrong premises, missing topics) | Correct behaviour = refusal |
| Stress | at least 20 | Typos, English terms, two-part questions, "X ও Y এর পার্থক্য" | Checks routing and refinement |

Each question has: domain, `topic_in_kb`, a key (list of acceptable keyword groups, any-of) and a short reference sentence. A person who reads Bangla grades answers; the key is a helper, not the judge.

## Grades (hand graded, blind to the system variant where possible)
- **C** correct and complete enough; **P** partly correct (right idea, a wrong or missing detail); **W** wrong; **R** refused.
- For abstain questions: **R** is correct, anything else is wrong.

## Metrics
| Metric | Definition |
|---|---|
| Correct rate | C / questions (answerable ones) |
| Wrong rate | W / questions (the number that matters most for "facts") |
| Unsupported-claim rate | sentences in shown answers that a person judges not supported by the shown sources / all shown sentences |
| Citation precision | citations that really support their sentence / all citations |
| Abstention precision and recall | refusals that were right / all refusals; right refusals / all abstain questions |
| Route split | share of answers by route: local, local+web, web, refused |
| Latency and memory | seconds per stage, peak GPU and RAM (see DEPLOYMENT.md) |

## Variants compared (ablation, same questions)
1. **Pure**: the Qwen3 writer with no sources.
2. **RAG**: retrieval and writer, no grader, no verifier.
3. **CRAG, local only** (internet off).
4. **CRAG + web** (internet on, translator on).
5. **CRAG without verifier** (to show what the verifier adds).

## Reference numbers from earlier work (not directly comparable)
The earlier Llama prototype was graded on a different set of 24 fresh questions: Pure 0 C / 3 P / 21 W / 0 R; RAG 12 / 2 / 3 / 7; RAG + translation 14 / 1 / 4 / 5 (topics in its KB: 11 of 12 right for both RAG modes; topics outside: 1 of 12 for RAG, 3 of 12 with translation). The Qwen3 Stage 2 model without sources on the 24 test prompts (a different set again) was graded about 10 C / 12 P / 2 W by one reader. Use these only as a feeling for the scale; the new final set gives the comparable numbers.

## Success criteria (to be fixed before the final run, written here and not changed after)
Proposed starting point: wrong rate lower than the RAG variant by a clear margin, unsupported-claim rate below 5%, abstention precision above 90%, correct rate on `topic_in_kb` questions above 85%. These are targets to discuss with the supervisor, not findings.

## Honest reporting
Report all five variants, including the ones where CRAG does not help. Report separately the topics in the KB and outside it. Name the grader (one person, not blind to the system is a limitation; two raters with the earlier blind rubric is better).

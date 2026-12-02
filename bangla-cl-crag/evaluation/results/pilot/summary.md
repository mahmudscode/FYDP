# Evaluation summary

Questions: 180 (fact 100, false_premise 25, unanswerable 10, tech_paragraph 15, translation 15, everyday 10, long_essay 5). Systems: crag_gemini, crag_gptoss, crag_guards, crag_plain, gemini_alone, plain_rag, writer_alone.

Automatic scores are a screen (regex keys written by Claude, not yet human-checked); the paragraph categories need the human grades below.

## 1. Automatic primary score (mean, number of answers)

| system | fact | false_premise | unanswerable | tech_paragraph | translation | everyday | long_essay |
|---|---|---|---|---|---|---|---|
| crag_gemini | 1.00 (5) | 0.50 (5) | 1.00 (5) | 0.60 (5) | 0.00 (5) | 0.80 (5) | 0.20 (5) |
| crag_gptoss | 1.00 (5) | 0.80 (5) | 1.00 (5) | 1.00 (5) | 0.00 (5) | 0.80 (5) | 0.40 (5) |
| crag_guards | 1.00 (5) | 0.50 (5) | 1.00 (5) | 0.60 (5) | 0.00 (5) | 0.80 (5) | 0.20 (5) |
| crag_plain | 0.80 (5) | 0.30 (5) | 1.00 (5) | 1.00 (5) | 0.00 (5) | 0.80 (5) | 0.20 (5) |
| gemini_alone | 1.00 (4) | 1.00 (3) | 0.33 (3) | 1.00 (3) | 0.50 (4) | 1.00 (2) | 0.00 (1) |
| plain_rag | 0.80 (5) | 0.50 (5) | 1.00 (5) | 0.60 (5) | 0.00 (5) | 0.80 (5) | 0.00 (5) |
| writer_alone | 0.00 (5) | 0.50 (5) | 0.60 (5) | 1.00 (5) | 0.00 (5) | 0.80 (5) | 0.00 (5) |

## 2. Health

| system | answers | fact refusal rate | unanswerable abstained | fake-citation rate | foreign-letter rate | junk rate | backend failed | mean words | mean seconds | harness errors |
|---|---|---|---|---|---|---|---|---|---|---|
| crag_gemini | 35 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.43 | 47 | 51.4 | 0 |
| crag_gptoss | 35 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 57 | 52.6 | 0 |
| crag_guards | 35 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 52 | 36.9 | 0 |
| crag_plain | 35 | 0.00 | 1.00 | 0.03 | 0.00 | 0.00 | 0.00 | 51 | 41.1 | 0 |
| gemini_alone | 35 | 0.00 | 0.20 | 0.00 | 0.03 | 0.00 | 0.00 | 44 | 55.1 | 15 |
| plain_rag | 35 | 0.20 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 35 | 8.3 | 0 |
| writer_alone | 35 | 0.80 | 0.60 | 0.03 | 0.00 | 0.00 | 0.00 | 30 | 7.3 | 0 |

## 3. Paired comparisons (second system minus first; positive = the second is better)

| comparison (second − first) | category | n | mean diff | 95% CI | only-first-right / only-second-right | McNemar p | CI excludes 0 |
|---|---|---|---|---|---|---|---|
| plain_rag − writer_alone | all | 35 | 0.114 | [-0.029, 0.286] | 2/6 | 0.289 | no |
| plain_rag − writer_alone | fact | 5 | 0.800 | [0.400, 1.000] | 0/4 | 0.125 | yes |
| plain_rag − writer_alone | false_premise | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| plain_rag − writer_alone | unanswerable | 5 | 0.400 | [0.000, 0.800] | 0/2 | 0.500 | no |
| plain_rag − writer_alone | tech_paragraph | 5 | -0.400 | [-0.800, 0.000] | 2/0 | 0.500 | no |
| plain_rag − writer_alone | translation | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| plain_rag − writer_alone | everyday | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| plain_rag − writer_alone | long_essay | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_plain − plain_rag | all | 35 | 0.057 | [-0.071, 0.186] | 1/4 | 0.375 | no |
| crag_plain − plain_rag | fact | 5 | 0.000 | [-0.600, 0.600] | 1/1 | 1.000 | no |
| crag_plain − plain_rag | false_premise | 5 | -0.200 | [-0.400, 0.000] | 0/0 | 1.000 | no |
| crag_plain − plain_rag | unanswerable | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_plain − plain_rag | tech_paragraph | 5 | 0.400 | [0.000, 0.800] | 0/2 | 0.500 | no |
| crag_plain − plain_rag | translation | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_plain − plain_rag | everyday | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_plain − plain_rag | long_essay | 5 | 0.200 | [0.000, 0.600] | 0/1 | 1.000 | no |
| crag_guards − crag_plain | all | 35 | 0.000 | [-0.114, 0.114] | 2/2 | 1.000 | no |
| crag_guards − crag_plain | fact | 5 | 0.200 | [0.000, 0.600] | 0/1 | 1.000 | no |
| crag_guards − crag_plain | false_premise | 5 | 0.200 | [0.000, 0.600] | 0/1 | 1.000 | no |
| crag_guards − crag_plain | unanswerable | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_guards − crag_plain | tech_paragraph | 5 | -0.400 | [-0.800, 0.000] | 2/0 | 0.500 | no |
| crag_guards − crag_plain | translation | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_guards − crag_plain | everyday | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_guards − crag_plain | long_essay | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − crag_guards | all | 35 | 0.129 | [0.043, 0.243] | 0/6 | 0.031 | yes |
| crag_gptoss − crag_guards | fact | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − crag_guards | false_premise | 5 | 0.300 | [0.100, 0.500] | 0/3 | 0.250 | yes |
| crag_gptoss − crag_guards | unanswerable | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − crag_guards | tech_paragraph | 5 | 0.400 | [0.000, 0.800] | 0/2 | 0.500 | no |
| crag_gptoss − crag_guards | translation | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − crag_guards | everyday | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − crag_guards | long_essay | 5 | 0.200 | [0.000, 0.600] | 0/1 | 1.000 | no |
| crag_gemini − crag_guards | all | 35 | 0.000 | [-0.086, 0.086] | 1/1 | 1.000 | no |
| crag_gemini − crag_guards | fact | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gemini − crag_guards | false_premise | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gemini − crag_guards | unanswerable | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gemini − crag_guards | tech_paragraph | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gemini − crag_guards | translation | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gemini − crag_guards | everyday | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gemini − crag_guards | long_essay | 5 | 0.000 | [-0.600, 0.600] | 1/1 | 1.000 | no |
| crag_gemini − crag_gptoss | all | 35 | -0.129 | [-0.229, -0.043] | 6/0 | 0.031 | yes |
| crag_gemini − crag_gptoss | fact | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gemini − crag_gptoss | false_premise | 5 | -0.300 | [-0.500, -0.100] | 3/0 | 0.250 | yes |
| crag_gemini − crag_gptoss | unanswerable | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gemini − crag_gptoss | tech_paragraph | 5 | -0.400 | [-0.800, 0.000] | 2/0 | 0.500 | no |
| crag_gemini − crag_gptoss | translation | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gemini − crag_gptoss | everyday | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gemini − crag_gptoss | long_essay | 5 | -0.200 | [-0.600, 0.000] | 1/0 | 1.000 | no |
| crag_gemini − gemini_alone | all | 20 | -0.050 | [-0.300, 0.200] | 5/3 | 0.727 | no |
| crag_gptoss − writer_alone | all | 35 | 0.300 | [0.157, 0.457] | 0/13 | 0.000 | yes |
| crag_gptoss − writer_alone | fact | 5 | 1.000 | [1.000, 1.000] | 0/5 | 0.062 | yes |
| crag_gptoss − writer_alone | false_premise | 5 | 0.300 | [-0.100, 0.500] | 0/4 | 0.125 | no |
| crag_gptoss − writer_alone | unanswerable | 5 | 0.400 | [0.000, 0.800] | 0/2 | 0.500 | no |
| crag_gptoss − writer_alone | tech_paragraph | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − writer_alone | translation | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − writer_alone | everyday | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − writer_alone | long_essay | 5 | 0.400 | [0.000, 0.800] | 0/2 | 0.500 | no |

## 4. Ablations (the full system with backend 'gpt-oss' minus one guard; negative = the guard helps)

(no ablation results yet)

## 5. Style rules (crag/style_score.py, docs/STYLE_RUBRIC.md)

| system | scored | all style rules pass | most failed rules |
|---|---|---|---|
| crag_gemini | 35 | 0.74 | R3.cited ×5, R3.supported ×5, R1.person ×2, R4.format ×1 |
| crag_gptoss | 35 | 0.66 | R3.supported ×7, R3.cited ×4, R1.person ×2, R4.format ×1 |
| crag_guards | 35 | 0.74 | R3.cited ×5, R3.supported ×5, R1.person ×2, R4.format ×1 |
| crag_plain | 35 | 0.69 | R3.cited ×5, R3.supported ×5, R1.person ×3, R4.format ×1 |
| gemini_alone | 35 | 0.26 | R0.clean_end ×16, R4.format ×8, R2.english_gloss ×6, R1.person ×4 |
| plain_rag | 35 | 0.63 | R2.english_words ×8, R3.refusal_exact ×5, R3.supported ×5, R3.cited ×3 |
| writer_alone | 35 | 0.83 | R1.person ×4, R4.format ×1, R0.clean_end ×1, R2.english_words ×1 |

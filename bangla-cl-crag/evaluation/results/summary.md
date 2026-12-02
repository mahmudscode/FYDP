# Evaluation summary

Questions: 180 (fact 100, false_premise 25, unanswerable 10, tech_paragraph 15, translation 15, everyday 10, long_essay 5). Systems: abl_no_cites, abl_no_correction, abl_no_dangling, abl_no_glitch, abl_no_outline, abl_no_paragraph, abl_no_premise, abl_no_review, abl_no_searchhelp, abl_no_techwrite, abl_no_writer_refused, abl_no_yearcheck, crag_gptoss, crag_guards, crag_plain, gemini_alone, plain_rag, writer_alone.

Automatic scores are a screen (regex keys written by Claude, not yet human-checked); the paragraph categories need the human grades below.

## 1. Automatic primary score (mean, number of answers)

| system | fact | false_premise | unanswerable | tech_paragraph | translation | everyday | long_essay |
|---|---|---|---|---|---|---|---|
| abl_no_cites | – | – | – | – | – | 0.80 (10) | – |
| abl_no_correction | – | 0.66 (25) | – | – | – | – | – |
| abl_no_dangling | 0.85 (100) | 0.68 (25) | – | – | – | – | – |
| abl_no_glitch | 0.83 (100) | – | – | 0.93 (15) | 0.40 (15) | 0.80 (10) | – |
| abl_no_outline | – | – | – | – | – | – | 0.00 (5) |
| abl_no_paragraph | – | – | – | 0.07 (15) | – | – | – |
| abl_no_premise | – | 0.70 (25) | – | – | – | – | – |
| abl_no_review | – | – | – | – | – | 0.80 (10) | – |
| abl_no_searchhelp | 0.83 (100) | 0.68 (25) | – | – | – | – | – |
| abl_no_techwrite | – | – | – | 0.60 (15) | – | – | – |
| abl_no_writer_refused | 0.82 (100) | – | – | – | – | – | – |
| abl_no_yearcheck | 0.82 (100) | – | – | – | – | – | – |
| crag_gptoss | 0.84 (100) | 0.78 (25) | 0.90 (10) | 0.87 (15) | 0.40 (15) | 0.80 (10) | 0.40 (5) |
| crag_guards | 0.78 (100) | 0.62 (25) | 1.00 (10) | 0.80 (15) | 0.40 (15) | 0.80 (10) | 0.20 (5) |
| crag_plain | 0.77 (100) | 0.52 (25) | 1.00 (10) | 0.93 (15) | 0.40 (15) | 0.80 (10) | 0.20 (5) |
| gemini_alone | 0.91 (96) | 0.92 (24) | 0.40 (10) | 1.00 (15) | 0.47 (15) | 0.70 (10) | 0.60 (5) |
| plain_rag | 0.31 (100) | 0.54 (25) | 1.00 (10) | 0.67 (15) | 0.40 (15) | 0.80 (10) | 0.00 (5) |
| writer_alone | 0.02 (100) | 0.50 (25) | 0.60 (10) | 0.93 (15) | 0.40 (15) | 0.80 (10) | 0.00 (5) |

## 2. Health

| system | answers | fact refusal rate | unanswerable abstained | fake-citation rate | foreign-letter rate | junk rate | backend failed | mean words | mean seconds | harness errors |
|---|---|---|---|---|---|---|---|---|---|---|
| abl_no_cites | 10 | – | – | 0.00 | 0.00 | 0.00 | 0.00 | 35 | 14.1 | 0 |
| abl_no_correction | 25 | – | – | 0.00 | 0.00 | 0.00 | 0.00 | 25 | 22.0 | 0 |
| abl_no_dangling | 125 | 0.02 | – | 0.00 | 0.00 | 0.00 | 0.00 | 18 | 19.4 | 0 |
| abl_no_glitch | 140 | 0.03 | – | 0.00 | 0.00 | 0.00 | 0.00 | 24 | 15.8 | 0 |
| abl_no_outline | 5 | – | – | 0.00 | 0.00 | 0.00 | 0.00 | 148 | 148.6 | 0 |
| abl_no_paragraph | 15 | – | – | 0.00 | 0.00 | 0.00 | 0.00 | 22 | 14.5 | 0 |
| abl_no_premise | 25 | – | – | 0.00 | 0.00 | 0.00 | 0.00 | 17 | 21.5 | 0 |
| abl_no_review | 10 | – | – | 0.00 | 0.00 | 0.00 | 0.00 | 42 | 13.4 | 0 |
| abl_no_searchhelp | 125 | 0.04 | – | 0.00 | 0.00 | 0.00 | 0.00 | 18 | 15.0 | 0 |
| abl_no_techwrite | 15 | – | – | 0.00 | 0.00 | 0.00 | 0.00 | 32 | 13.6 | 0 |
| abl_no_writer_refused | 100 | 0.04 | – | 0.00 | 0.00 | 0.00 | 0.00 | 18 | 16.5 | 0 |
| abl_no_yearcheck | 100 | 0.02 | – | 0.00 | 0.00 | 0.00 | 0.00 | 18 | 16.2 | 0 |
| crag_gptoss | 180 | 0.02 | 0.90 | 0.00 | 0.00 | 0.00 | 0.00 | 29 | 24.1 | 0 |
| crag_guards | 180 | 0.04 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 29 | 20.4 | 0 |
| crag_plain | 180 | 0.04 | 1.00 | 0.02 | 0.00 | 0.00 | 0.00 | 28 | 18.0 | 0 |
| gemini_alone | 180 | 0.00 | 0.40 | 0.00 | 0.08 | 0.00 | 0.00 | 67 | 53.6 | 5 |
| plain_rag | 180 | 0.60 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 23 | 6.2 | 0 |
| writer_alone | 180 | 0.97 | 0.60 | 0.02 | 0.00 | 0.00 | 0.00 | 17 | 5.5 | 0 |

## 3. Paired comparisons (second system minus first; positive = the second is better)

| comparison (second − first) | category | n | mean diff | 95% CI | only-first-right / only-second-right | McNemar p | CI excludes 0 |
|---|---|---|---|---|---|---|---|
| plain_rag − writer_alone | all | 180 | 0.167 | [0.103, 0.231] | 5/36 | 0.000 | yes |
| plain_rag − writer_alone | fact | 100 | 0.290 | [0.200, 0.380] | 1/30 | 0.000 | yes |
| plain_rag − writer_alone | false_premise | 25 | 0.040 | [0.000, 0.100] | 0/2 | 0.500 | no |
| plain_rag − writer_alone | unanswerable | 10 | 0.400 | [0.100, 0.700] | 0/4 | 0.125 | yes |
| plain_rag − writer_alone | tech_paragraph | 15 | -0.267 | [-0.467, -0.067] | 4/0 | 0.125 | yes |
| plain_rag − writer_alone | translation | 15 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| plain_rag − writer_alone | everyday | 10 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| plain_rag − writer_alone | long_essay | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_plain − plain_rag | all | 180 | 0.281 | [0.200, 0.361] | 7/64 | 0.000 | yes |
| crag_plain − plain_rag | fact | 100 | 0.460 | [0.340, 0.570] | 5/51 | 0.000 | yes |
| crag_plain − plain_rag | false_premise | 25 | -0.020 | [-0.180, 0.140] | 1/7 | 0.070 | no |
| crag_plain − plain_rag | unanswerable | 10 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_plain − plain_rag | tech_paragraph | 15 | 0.267 | [0.067, 0.467] | 0/4 | 0.125 | yes |
| crag_plain − plain_rag | translation | 15 | 0.000 | [-0.200, 0.200] | 1/1 | 1.000 | no |
| crag_plain − plain_rag | everyday | 10 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_plain − plain_rag | long_essay | 5 | 0.200 | [0.000, 0.600] | 0/1 | 1.000 | no |
| crag_guards − crag_plain | all | 180 | 0.008 | [-0.028, 0.047] | 5/7 | 0.774 | no |
| crag_guards − crag_plain | fact | 100 | 0.010 | [-0.020, 0.040] | 1/2 | 1.000 | no |
| crag_guards − crag_plain | false_premise | 25 | 0.100 | [0.000, 0.220] | 0/3 | 0.250 | no |
| crag_guards − crag_plain | unanswerable | 10 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_guards − crag_plain | tech_paragraph | 15 | -0.133 | [-0.400, 0.133] | 3/1 | 0.625 | no |
| crag_guards − crag_plain | translation | 15 | 0.000 | [-0.200, 0.200] | 1/1 | 1.000 | no |
| crag_guards − crag_plain | everyday | 10 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_guards − crag_plain | long_essay | 5 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − crag_guards | all | 180 | 0.061 | [0.017, 0.106] | 4/18 | 0.004 | yes |
| crag_gptoss − crag_guards | fact | 100 | 0.060 | [0.000, 0.120] | 2/8 | 0.109 | no |
| crag_gptoss − crag_guards | false_premise | 25 | 0.160 | [0.000, 0.320] | 1/8 | 0.039 | no |
| crag_gptoss − crag_guards | unanswerable | 10 | -0.100 | [-0.300, 0.000] | 1/0 | 1.000 | no |
| crag_gptoss − crag_guards | tech_paragraph | 15 | 0.067 | [0.000, 0.200] | 0/1 | 1.000 | no |
| crag_gptoss − crag_guards | translation | 15 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − crag_guards | everyday | 10 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − crag_guards | long_essay | 5 | 0.200 | [0.000, 0.600] | 0/1 | 1.000 | no |
| crag_gptoss − writer_alone | all | 180 | 0.517 | [0.442, 0.594] | 3/107 | 0.000 | yes |
| crag_gptoss − writer_alone | fact | 100 | 0.820 | [0.740, 0.900] | 1/83 | 0.000 | yes |
| crag_gptoss − writer_alone | false_premise | 25 | 0.280 | [0.120, 0.420] | 0/18 | 0.000 | yes |
| crag_gptoss − writer_alone | unanswerable | 10 | 0.300 | [0.000, 0.600] | 0/3 | 0.250 | no |
| crag_gptoss − writer_alone | tech_paragraph | 15 | -0.067 | [-0.267, 0.133] | 2/1 | 1.000 | no |
| crag_gptoss − writer_alone | translation | 15 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − writer_alone | everyday | 10 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | no |
| crag_gptoss − writer_alone | long_essay | 5 | 0.400 | [0.000, 0.800] | 0/2 | 0.500 | no |

## 4. Ablations (the full system with backend 'gpt-oss' minus one guard; negative = the guard helps)

| guard switched off | categories | n | score without it − full (crag_gptoss) | 95% CI | only-full-right / only-ablated-right | McNemar p |
|---|---|---|---|---|---|---|
| dangling | fact, false_premise | 125 | -0.012 | [-0.064, 0.040] | 8/6 | 0.791 |
| glitch | fact, translation, everyday, tech_paragraph | 140 | 0.000 | [-0.043, 0.043] | 5/5 | 1.000 |
| techwrite | tech_paragraph | 15 | -0.267 | [-0.600, 0.067] | 6/2 | 0.289 |
| yearcheck | fact | 100 | -0.020 | [-0.080, 0.040] | 6/4 | 0.754 |
| premise | false_premise | 25 | -0.080 | [-0.160, -0.020] | 3/0 | 0.250 |
| cites | everyday | 10 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 |
| correction | false_premise | 25 | -0.120 | [-0.240, -0.040] | 4/0 | 0.125 |
| writer_refused | fact | 100 | -0.020 | [-0.080, 0.040] | 6/4 | 0.754 |
| paragraph | tech_paragraph | 15 | -0.800 | [-1.000, -0.600] | 12/0 | 0.000 |
| searchhelp | fact, false_premise | 125 | -0.028 | [-0.072, 0.016] | 9/3 | 0.146 |
| outline | long_essay | 5 | -0.400 | [-0.800, 0.000] | 2/0 | 0.500 |
| review | everyday | 10 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 |

## 5. Style rules (crag/style_score.py, docs/STYLE_RUBRIC.md)

| system | scored | all style rules pass | most failed rules |
|---|---|---|---|
| abl_no_cites | 10 | 0.80 | R1.person ×2 |
| abl_no_correction | 25 | 0.48 | R3.cited ×12, R3.supported ×12, R4.format ×3, R2.english_gloss ×1 |
| abl_no_dangling | 125 | 0.69 | R4.format ×32, R3.supported ×6, R3.direct_open ×3, R3.cited ×3 |
| abl_no_glitch | 140 | 0.74 | R4.format ×29, R1.person ×4, R2.english_gloss ×3, R3.direct_open ×2 |
| abl_no_outline | 5 | 0.00 | R3.cited ×5, R3.supported ×5 |
| abl_no_paragraph | 15 | 1.00 |  |
| abl_no_premise | 25 | 0.72 | R3.supported ×6, R3.cited ×3, R4.format ×2, R3.direct_open ×1 |
| abl_no_review | 10 | 0.80 | R1.person ×2 |
| abl_no_searchhelp | 125 | 0.70 | R4.format ×30, R3.supported ×5, R3.direct_open ×3, R3.cited ×2 |
| abl_no_techwrite | 15 | 1.00 |  |
| abl_no_writer_refused | 100 | 0.69 | R4.format ×29, R3.direct_open ×2, R1.person ×1, R2.english_gloss ×1 |
| abl_no_yearcheck | 100 | 0.69 | R4.format ×29, R3.direct_open ×2, R1.person ×1, R2.english_gloss ×1 |
| crag_gptoss | 180 | 0.73 | R4.format ×29, R3.supported ×9, R2.english_gloss ×5, R3.cited ×4 |
| crag_guards | 180 | 0.72 | R4.format ×34, R1.person ×5, R3.cited ×5, R3.supported ×5 |
| crag_plain | 180 | 0.75 | R4.format ×34, R3.cited ×5, R3.supported ×5, R1.person ×3 |
| gemini_alone | 180 | 0.31 | R2.english_gloss ×65, R4.format ×63, R2.english_words ×43, R1.person ×29 |
| plain_rag | 180 | 0.62 | R3.refusal_exact ×40, R2.english_words ×38, R3.supported ×15, R0.clean_end ×12 |
| writer_alone | 180 | 0.94 | R1.person ×5, R3.refusal_exact ×2, R4.format ×2, R0.clean_end ×1 |

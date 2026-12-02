# 24 fresh questions: Pure vs RAG vs RAG + translation (hand graded)

C = correct, P = partly right, W = wrong, R = honest refusal. Graded by Claude from the answers in `fresh24_answers.json` (not by an independent Bangla-speaking reviewer).
Original run, before the router / completeness / Bangla-title fixes made afterwards (see docs/STATUS.md).

| Question set | Pure model C/P/W/R | RAG (library only) C/P/W/R | RAG + translation C/P/W/R |
|---|---|---|---|
| all 24 | 0/3/21/0 | 12/2/3/7 | 14/1/4/5 |
| CS (8) | 0/1/7/0 | 3/1/1/3 | 5/0/1/2 |
| Physics (8) | 0/0/8/0 | 5/0/2/1 | 5/0/3/0 |
| Research (8) | 0/2/6/0 | 4/1/0/3 | 4/1/0/3 |
| topic in knowledge base (12) | 0/1/11/0 | 11/0/1/0 | 11/0/1/0 |
| topic NOT in knowledge base (12) | 0/2/10/0 | 1/2/2/7 | 3/1/3/5 |

Per question (Pure, RAG, RAG+translation): F01=WCC, F02=WWW, F03=WCC, F04=WCC, F05=PRC, F06=WPR, F07=WRR, F08=WRC, F09=WCC, F10=WCC, F11=WCC, F12=WCC, F13=WCC, F14=WWW, F15=WRW, F16=WWW, F17=WCC, F18=PCC, F19=WCC, F20=WCC, F21=WRR, F22=WRR, F23=WPP, F24=PRR

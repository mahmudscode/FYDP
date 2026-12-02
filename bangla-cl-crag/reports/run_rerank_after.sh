#!/bin/bash
# waits for the full re-run (pid 66234) to end, then runs the reranked-RAG baseline
cd /home/rashedul/project/FYDP/bangla-cl-crag
while kill -0 66234 2>/dev/null; do sleep 30; done
echo "RERUN DONE $(date +%H:%M)" > reports/rerank_started.txt
../.venv/bin/python evaluation/run_eval.py --systems rag_rerank --categories fact,false_premise,unanswerable,tech_paragraph,long_essay > reports/rerank.log 2>&1
echo "RERANK DONE $(date +%H:%M)" > reports/rerank_done.txt

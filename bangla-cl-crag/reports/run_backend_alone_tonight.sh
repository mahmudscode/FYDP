#!/bin/bash
# finish the backend-alone baseline (79 questions failed when both providers ran out of quota) once the Groq window has refilled; resumable
cd /home/rashedul/project/FYDP/bangla-cl-crag
while [ "$(date +%H%M)" -lt 2145 ]; do sleep 60; done
echo "BACKEND_ALONE RETRY START $(date +%H:%M)" >> reports/clean_progress.txt
../.venv/bin/python evaluation/run_eval.py --systems backend_alone --out-dir clean_auto >> reports/clean_3.log 2>&1
echo "BACKEND_ALONE RETRY DONE $(date +%H:%M)" >> reports/clean_progress.txt

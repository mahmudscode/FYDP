#!/bin/bash
# clean re-run with the auto backend (Gemini, then GPT-OSS): starts after Gemini's daily reset (about 14:00 Bangladesh time)
cd /home/rashedul/project/FYDP/bangla-cl-crag
P=../.venv/bin/python
LOG=reports/clean_progress.txt
while [ "$(date +%H%M)" -lt 1403 ] && [ "$(date +%H)" -ge 12 ]; do sleep 30; done
echo "START $(date +%H:%M)" > $LOG
$P evaluation/run_eval.py --systems crag_auto --categories false_premise,everyday,long_essay,translation --out-dir clean_auto > reports/clean_1.log 2>&1
echo "STEP1+2a crag_auto done $(date +%H:%M)" >> $LOG
$P evaluation/run_eval.py --systems abl_no_termsuggest --ablation-backend auto --categories translation --out-dir clean_auto > reports/clean_2.log 2>&1
echo "STEP2b termsuggest ablation done $(date +%H:%M)" >> $LOG
$P evaluation/run_eval.py --systems backend_alone --out-dir clean_auto > reports/clean_3.log 2>&1
echo "backend_alone done $(date +%H:%M)" >> $LOG
echo "ALL DONE $(date +%H:%M)" >> $LOG

#!/bin/bash
# resume after the power cut: finished answers are skipped
cd /home/rashedul/project/FYDP/bangla-cl-crag
P=../.venv/bin/python
LOG=reports/clean_progress.txt
echo "RESUME $(date +%H:%M)" >> $LOG
$P evaluation/run_eval.py --systems abl_no_termsuggest --ablation-backend auto --categories translation --out-dir clean_auto >> reports/clean_2.log 2>&1
echo "STEP2b termsuggest ablation done $(date +%H:%M)" >> $LOG
$P evaluation/run_eval.py --systems backend_alone --out-dir clean_auto >> reports/clean_3.log 2>&1
echo "backend_alone done $(date +%H:%M)" >> $LOG
echo "ALL DONE $(date +%H:%M)" >> $LOG

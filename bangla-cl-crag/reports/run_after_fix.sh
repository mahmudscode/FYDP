#!/bin/bash
cd /home/rashedul/project/FYDP/bangla-cl-crag
PY=/home/rashedul/project/FYDP/.venv/bin/python
$PY evaluation/run_eval.py --systems crag_plain,crag_guards,crag_gptoss --categories translation --ablation-backend off --out-dir exp_translation3 > reports/exp_translation3.log 2>&1
echo "TRANSLATION DONE $(date +%H:%M)" > reports/after_fix_done.txt
$PY evaluation/run_eval.py --systems crag_gptoss --out-dir rerun_fix > reports/rerun_fix.log 2>&1
echo "ALL DONE $(date +%H:%M)" >> reports/after_fix_done.txt

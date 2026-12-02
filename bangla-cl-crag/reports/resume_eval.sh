#!/bin/bash
# waits for each app, then resumes its evaluation run (finished questions are skipped)
cd /home/rashedul/project/FYDP/bangla-cl-crag
P=/home/rashedul/project/FYDP/.venv/bin/python
for cfg in "5005 base" "5006 agent"; do set -- $cfg
  ( until curl -s -m 3 localhost:$1/api/health | grep -q reachable; do sleep 5; done
    $P scripts/eval_e2e.py http://127.0.0.1:$1 reports/t0_$2.json >> reports/t0_$2.log 2>&1 ) &
done
wait

#!/bin/bash
cd /home/rashedul/project/FYDP/bangla-cl-crag
for i in $(seq 1 30); do curl -s -m 3 localhost:5001/api/health | grep -q reachable && break; sleep 5; done
n=0
for b in gpt-oss gpt-oss gemini off; do
  n=$((n+1))
  curl -s -m 200 -X POST localhost:5001/api/answer -H 'Content-Type: application/json' -d "{\"query\":\"রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?\",\"web\":false,\"session\":\"tg$n\",\"backend\":\"$b\"}" -o reports/tg_$n_$b.json
  cp reports/tg_$n_$b.json reports/tg_run$n.json 2>/dev/null
done
echo finished > reports/tg_done.txt

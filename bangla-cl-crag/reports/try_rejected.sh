#!/bin/bash
cd /home/rashedul/project/FYDP/bangla-cl-crag
for i in $(seq 1 30); do curl -s -m 3 localhost:5001/api/health | grep -q reachable && break; sleep 5; done
curl -s -m 200 -X POST localhost:5001/api/answer -H 'Content-Type: application/json' -d '{"query":"রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?","web":false,"session":"rj1","backend":"gpt-oss"}' -o reports/rj_gptoss.json
echo finished > reports/rj_done.txt

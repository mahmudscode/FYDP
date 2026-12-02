#!/bin/bash
cd /home/rashedul/project/FYDP/bangla-cl-crag
for i in $(seq 1 30); do curl -s -m 3 localhost:5001/api/health | grep -q reachable && break; sleep 5; done
for b in gpt-oss; do
  curl -s -m 200 -X POST localhost:5001/api/answer -H 'Content-Type: application/json' -d "{\"query\":\"রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?\",\"web\":false,\"session\":\"cr-$b\",\"backend\":\"$b\"}" -o reports/cr2_$b.json
done
echo finished > reports/cr2_done.txt

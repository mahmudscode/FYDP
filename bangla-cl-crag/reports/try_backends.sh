#!/bin/bash
cd /home/rashedul/project/FYDP/bangla-cl-crag
for b in gpt-oss gemini off; do
  curl -s -m 200 -X POST localhost:5001/api/answer -H 'Content-Type: application/json' -d "{\"query\":\"রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?\",\"web\":false,\"session\":\"bk-$b\",\"backend\":\"$b\"}" -o reports/bk_$b.json
done
echo finished > reports/bk_done.txt

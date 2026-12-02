#!/bin/bash
cd /home/rashedul/project/FYDP/bangla-cl-crag
i=0
while IFS= read -r q; do i=$((i+1)); curl -s -m 280 -X POST localhost:5001/api/answer -H 'Content-Type: application/json' -d "$(python3 -c 'import json,sys;print(json.dumps(dict(query=sys.argv[1],web=True,backend="auto",session="t%s"%sys.argv[2])))' "$q" $i)" -o reports/essay_try_$i.json; done <<'Q'
কম্পিউটার নেটওয়ার্ক নিয়ে ১২০ শব্দের প্রবন্ধ লিখুন।
বাংলাদেশের মুক্তিযুদ্ধ সম্পর্কে ১০০ শব্দের একটি সংক্ষিপ্ত প্রবন্ধ লিখুন।
মেশিন লার্নিং কী, তা প্রমিত একাডেমিক বাংলায় প্রায় ১০০ শব্দের একটি অনুচ্ছেদে লিখুন।
ব্লকচেইন সম্পর্কে ৩০০ শব্দের প্রবন্ধ লিখুন।
Q
echo done > reports/essay_try_done.txt

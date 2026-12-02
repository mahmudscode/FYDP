"""Rebuild the shared duplicate-key set from passage files (all except those given as arguments)."""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import key
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = os.path.join(ROOT, 'passages')
skip = set(sys.argv[1:]); seen = set()
for fn in sorted(os.listdir(P)):
    if fn.endswith('.jsonl') and fn not in skip:
        for line in open(os.path.join(P, fn), encoding='utf-8'): seen.add(key(json.loads(line)['text']))
        print(fn, len(seen), flush=True)
pickle.dump(seen, open(os.path.join(ROOT, 'build', 'seen_keys.pkl'), 'wb'))

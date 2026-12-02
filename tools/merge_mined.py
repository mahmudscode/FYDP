"""Merge per-worker mined shards into one file, dedupe across workers, write stats.
usage: merge_mined.py out.jsonl stats.json shard.jsonl [...]"""
import json, sys, collections
out = open(sys.argv[1], 'w', encoding='utf-8'); seen = set(); st = collections.Counter(); dup = 0
for f in sys.argv[3:]:
    for l in open(f, encoding='utf-8'):
        d = json.loads(l)
        if d['doc_id'] in seen: dup += 1; continue
        seen.add(d['doc_id']); out.write(l)
        st['docs|' + d['source']] += 1; st['chars|' + d['source']] += len(d['text'])
st['cross_worker_duplicates'] = dup
json.dump(dict(st), open(sys.argv[2], 'w'), indent=1)
print(dict(st))

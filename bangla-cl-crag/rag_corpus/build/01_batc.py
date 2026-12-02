"""Step 1: passages from data/batc_v5 (train + val, all tiers). Output: passages/batc_v5.jsonl"""
import json, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import Writer, chunk, clean, good_passage, key

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, '..', '..', 'data', 'batc_v5')     # the project's data/batc_v5 (moved with the corpus into bangla-cl-crag/)
OUT = os.path.join(ROOT, 'passages', 'batc_v5.jsonl')

# source type, used later for search priority: textbook > academic > encyclopedia > news > web
def kind(d):
    s = f"{d.get('source', '')}|{d.get('original_source', '')}"
    if 'textbook' in s: return 'textbook'
    if 'journal' in s: return 'journal'
    if 'wikibooks' in s: return 'wikibooks'
    if 'wikipedia' in s: return 'wikipedia'
    if 'translated' in s: return 'web_translated'
    if 'common_crawl' in s: return 'web'
    if s.startswith('data-3'): return 'news'
    return 'other'

seen = set()
w = Writer(OUT, seen)
t0 = time.time(); docs = 0; dropped = 0; by_kind = {}
for split in ('train', 'val'):
    for line in open(os.path.join(SRC, f'{split}.jsonl'), encoding='utf-8'):
        d = json.loads(line); docs += 1
        k = kind(d)
        for p in chunk(clean(d['text'])):
            if not good_passage(p, 0.6 if k != 'web_translated' else 0.5):
                dropped += 1; continue
            if w.add(p, source='batc_v5', kind=k, tier=d.get('tier'), title=d.get('title') or '',
                     doc_id=d.get('doc_id'), batc_split=split, domains=d.get('domains') or []):
                by_kind[k] = by_kind.get(k, 0) + 1
        if docs % 50000 == 0:
            print(f'{docs:,} chunks read, {w.n:,} passages, {time.time() - t0:.0f}s', flush=True)
stats = w.close(); stats.update(batc_chunks_read=docs, short_or_non_bangla_dropped=dropped, by_kind=by_kind)
print(json.dumps(stats, indent=1))
json.dump(stats, open(os.path.join(ROOT, 'logs', 'stats_batc_v5.json'), 'w'), indent=1)
pickle.dump(seen, open(os.path.join(ROOT, 'build', 'seen_keys.pkl'), 'wb'))

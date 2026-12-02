"""Step 5: (a) unique ids for the unproofread Wikisource file; (b) an OCR quality score for scanned-text passages.
ocr_quality = share of a passage's Bangla words that occur in a vocabulary built from clean text
(Wikipedia + TigerLLM textbooks, words seen at least 3 times). Clean prose scores about 0.95+; noisy OCR lower."""
import collections, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, 'passages')
WORD = re.compile(r'[ঀ-৿]+')

counts = collections.Counter()
for fn, kinds in (('batc_v5.jsonl', {'wikipedia'}), ('nctb_tigerllm.jsonl', None)):
    for line in open(os.path.join(P, fn), encoding='utf-8'):
        d = json.loads(line)
        if kinds is None or d['kind'] in kinds:
            counts.update(WORD.findall(d['text']))
vocab = {w for w, c in counts.items() if c >= 3}
print(f'vocabulary: {len(vocab):,} words (from {sum(counts.values()):,} tokens)', flush=True)

def score(text):
    ws = WORD.findall(text)
    return round(sum(w in vocab for w in ws) / len(ws), 3) if ws else 0.0

def rewrite(fn, new_prefix=None):
    src = os.path.join(P, fn); tmp = src + '.tmp'; hist = collections.Counter()
    with open(src, encoding='utf-8') as f, open(tmp, 'w', encoding='utf-8') as g:
        for line in f:
            d = json.loads(line)
            if new_prefix: d['id'] = new_prefix + d['id'].split('-', 1)[1]
            d['ocr_quality'] = q = score(d['text']); hist[min(9, int(q * 10))] += 1
            g.write(json.dumps(d, ensure_ascii=False) + '\n')
    os.replace(tmp, src)
    total = sum(hist.values())
    print(fn, {f'{b / 10:.1f}+': f'{100 * n / total:.1f}%' for b, n in sorted(hist.items())}, flush=True)
    return hist

stats = {}
for fn, prefix in (('nctb_archive.jsonl', None), ('bnwikisource_unproofread.jsonl', 'bnwikisource_u-'),
                   ('bnwikisource_fresh.jsonl', None), ('nctb_tigerllm.jsonl', None)):
    stats[fn] = {f'{b / 10:.1f}+': n for b, n in sorted(rewrite(fn, prefix).items())}
json.dump({'vocab_size': len(vocab), 'ocr_quality_histogram': stats}, open(os.path.join(ROOT, 'logs', 'stats_quality.json'), 'w'), indent=1)

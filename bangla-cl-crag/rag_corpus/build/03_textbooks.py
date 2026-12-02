"""Step 3: NCTB textbook passages from (a) TigerLLM Bangla-TextBook (MIT) and (b) archive.org OCR text.
Near-duplicate removal (MinHash, word 5-grams, Jaccard >= 0.7) against batc_v5 textbook passages and
between the two sources, because the same book OCR'd twice gives slightly different text."""
import csv, glob, json, os, pickle, re, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import Writer, chunk, clean, good_passage
from datasketch import MinHash, MinHashLSH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv.field_size_limit(10**9)
PERM = 64
lsh = MinHashLSH(threshold=0.7, num_perm=PERM)


def minhash(text):
    words = re.sub(r'[^ঀ-৿\w\s]', ' ', text).split()
    m = MinHash(num_perm=PERM)
    for i in range(max(1, len(words) - 4)):
        m.update(' '.join(words[i:i + 5]).encode())
    return m


import itertools
_uid = itertools.count()

def near_dup(text, ident=None):
    ident = f'p{next(_uid)}'          # unique id for every inserted passage
    m = minhash(text)
    if lsh.query(m):
        return True
    lsh.insert(ident, m)
    return False


PAGE_NUM = re.compile(r'^[\s০-৯0-9\-–—.,:|]*$')
def ocr_to_text(raw):
    """Join OCR lines into paragraphs, drop page numbers, headers repeated on every page and fragments."""
    lines = [l.strip() for l in raw.replace('\f', '\n').split('\n')]
    counts = {}
    for l in lines:
        if 3 <= len(l) <= 60: counts[l] = counts.get(l, 0) + 1
    out, para = [], ''
    for l in lines:
        if not l or PAGE_NUM.match(l) or counts.get(l, 0) >= 5 or len(l) < 3:
            if para: out.append(para); para = ''
            continue
        para = (para + ' ' + l) if para else l
        if l.endswith(('।', '?', '!', ':')):
            out.append(para); para = ''
    if para: out.append(para)
    return clean('\n'.join(out))


if __name__ == '__main__':
    seen = pickle.load(open(os.path.join(ROOT, 'build', 'seen_keys.pkl'), 'rb'))
    t0 = time.time()
    n = 0
    for line in open(os.path.join(ROOT, 'passages', 'batc_v5.jsonl'), encoding='utf-8'):
        d = json.loads(line)
        if d['kind'] == 'textbook':
            lsh.insert(f'batc{n}', minhash(d['text'])); n += 1
    print(f'{n:,} batc_v5 textbook passages indexed for near-duplicate check, {time.time() - t0:.0f}s', flush=True)

    stats = {}
    # (a) TigerLLM Bangla-TextBook: 128-word rows, concatenated back into running text in order
    w = Writer(os.path.join(ROOT, 'passages', 'nctb_tigerllm.jsonl'), seen); near = 0
    rows = [r['text'] for r in csv.DictReader(open(os.path.join(ROOT, 'raw', 'tigerllm_textbook',
                                                                 'bangla_textbook_128w_cleaned.csv'), encoding='utf-8'))]
    print(f'TigerLLM rows: {len(rows):,}', flush=True)
    block = []
    def flush_block():
        global near
        for p in chunk(clean('\n'.join(block))):
            if not good_passage(p): continue
            if near_dup(p, f'tg{w.n}-{near}'): near += 1; continue
            w.add(p, source='nctb_tigerllm', kind='textbook', tier='nctb',
                  title='NCTB textbook (TigerLLM Bangla-TextBook)', url='https://huggingface.co/datasets/md-nishat-008/Bangla-TextBook')
    for i, r in enumerate(rows):
        block.append(r)
        if len(block) >= 40:
            flush_block(); block = []
        if i % 20000 == 0: print(f'  tigerllm {i:,}/{len(rows):,} rows, {w.n:,} passages, {time.time() - t0:.0f}s', flush=True)
    if block: flush_block()
    stats['nctb_tigerllm'] = {**w.close(), 'near_duplicates_skipped': near}

    # (b) archive.org NCTB OCR text
    items = {d['identifier']: d for d in json.load(open(os.path.join(ROOT, 'raw', 'archive_nctb', '_items.json')))}
    w = Writer(os.path.join(ROOT, 'passages', 'nctb_archive.jsonl'), seen); near = 0
    for path in sorted(glob.glob(os.path.join(ROOT, 'raw', 'archive_nctb', '*.txt'))):
        ident = os.path.basename(path)[:-4]; meta = items.get(ident, {})
        for p in chunk(ocr_to_text(open(path, encoding='utf-8').read())):
            if not good_passage(p, 0.7): continue
            if near_dup(p, f'ar{w.n}-{near}'): near += 1; continue
            w.add(p, source='nctb_archive', kind='textbook', tier='nctb', title=str(meta.get('title') or ident),
                  doc_id=ident, url=meta.get('url', f'https://archive.org/details/{ident}'))
    stats['nctb_archive'] = {**w.close(), 'near_duplicates_skipped': near}
    print(json.dumps(stats, indent=1))
    json.dump(stats, open(os.path.join(ROOT, 'logs', 'stats_nctb.json'), 'w'), indent=1)
    pickle.dump(seen, open(os.path.join(ROOT, 'build', 'seen_keys.pkl'), 'wb'))

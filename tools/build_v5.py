"""batc_v5 = batc_v4 + mined web_tech tier (data/mined/titulm_web_tech.jsonl). v4 is never modified.
usage: build_v5.py data/batc_v4 data/mined/titulm_web_tech.jsonl data/batc_v5
Mined docs are split train/val by doc_id hash (~2% val), so no leakage; v4 splits are kept as is."""
import sys, os, json, shutil, hashlib, collections
v4, mined, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
for s in ('train', 'val'): shutil.copyfile(f'{v4}/{s}.jsonl', f'{out}/{s}.jsonl')
w = {s: open(f'{out}/{s}.jsonl', 'a', encoding='utf-8') for s in ('train', 'val')}
st = json.load(open(f'{v4}/stats.json')); n = collections.Counter(); ch = collections.Counter(); long = 0
for l in open(mined, encoding='utf-8'):
    d = json.loads(l); s = 'val' if int(hashlib.md5(d['doc_id'].encode()).hexdigest(), 16) % 50 == 0 else 'train'
    w[s].write(l); n[s] += 1; ch[f"web_tech|{d['source']}|{s}"] += len(d['text']); long += len(d['text']) > 18000
st['mined_titulm_chunks_train'] = n['train']; st['mined_titulm_chunks_val'] = n['val']; st['mined_docs_over_18k_chars_not_split'] = long
st['chars_by_tier_source_isval'].update(ch)
json.dump(st, open(f'{out}/stats.json', 'w'), indent=1); print(dict(n), 'over 18k:', long)

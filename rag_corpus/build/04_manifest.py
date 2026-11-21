"""Step 4: count everything, write manifest.json, sample passages per source (samples/), and check the files."""
import collections, json, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, 'passages')
os.makedirs(os.path.join(ROOT, 'samples'), exist_ok=True)
manifest = {'files': {}, 'by_kind': collections.Counter(), 'by_kind_chars': collections.Counter()}
ids, total, chars, bad = set(), 0, 0, 0
for fn in sorted(os.listdir(P)):
    if not fn.endswith('.jsonl'): continue
    n = c = 0; kinds = collections.Counter(); reservoir = []
    rng = random.Random(7)
    for line in open(os.path.join(P, fn), encoding='utf-8'):
        try: d = json.loads(line)
        except Exception: bad += 1; continue
        if d['id'] in ids: bad += 1
        ids.add(d['id']); n += 1; c += len(d['text']); kinds[d['kind']] += 1
        manifest['by_kind'][d['kind']] += 1; manifest['by_kind_chars'][d['kind']] += len(d['text'])
        if len(reservoir) < 25: reservoir.append(d)
        elif rng.random() < 25 / n: reservoir[rng.randrange(25)] = d
    manifest['files'][fn] = {'passages': n, 'chars': c, 'mb': round(os.path.getsize(os.path.join(P, fn)) / 1e6), 'by_kind': dict(kinds)}
    with open(os.path.join(ROOT, 'samples', fn.replace('.jsonl', '_sample.txt')), 'w', encoding='utf-8') as f:
        for d in reservoir:
            f.write(f"[{d['id']}] kind={d['kind']} title={d.get('title', '')}\n{d['text']}\n\n")
    total += n; chars += c
manifest.update(total_passages=total, total_chars=chars, bad_or_duplicate_id_lines=bad,
                by_kind=dict(manifest['by_kind'].most_common()), by_kind_chars=dict(manifest['by_kind_chars'].most_common()))
json.dump(manifest, open(os.path.join(ROOT, 'manifest.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps(manifest, ensure_ascii=False, indent=1))

"""Score TiTuLM shards with the tech classifier and write a mined tier.
usage: mine_titulm.py out.jsonl shard.parquet [...]   (threshold/length knobs below)"""
import pickle, sys, re, json, hashlib, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, 'tools'); import prepare_batc as pb
THR = 0.90; MIN_CHARS = 800
SEO = re.compile(r'Pic Download|Download Pic|ডাউনলোড|ক্লিক করুন|Subscribe|Copyright ©|সর্বস্বত্ব|কমেন্ট|Comment|Facebook|ফেসবুকে')
hv, tf, clf = pickle.load(open('data/tech_clf.pkl', 'rb'))
out = open(sys.argv[1], 'w', encoding='utf-8'); seen = set(); kept = chars = 0
for f in sys.argv[2:]:
    src = 'titulm_' + f.rstrip('/').split('/')[-2]
    rows = pq.read_table(f).to_pylist()
    tx = []; meta = []
    for r in rows:
        t = pb.tidy(pb.URL.sub('', pb.normalize(r['text'])))
        if len(t) >= MIN_CHARS and len(pb.BN_CHAR.findall(t)) / len(t) >= 0.8 and len(re.findall(r'[A-Za-z]', t)) / len(t) <= 0.1:
            tx.append(t); meta.append(r['document_id'])
    p = clf.predict_proba(tf.transform(hv.transform([t[:3000] for t in tx])))[:, 1]
    for t, did, s in zip(tx, meta, p):
        if s < THR or len(SEO.findall(t)) >= 2: continue
        h = hashlib.md5(re.sub(r'\s+', '', t)[:250].encode()).hexdigest()
        if h in seen: continue
        seen.add(h); kept += 1; chars += len(t)
        out.write(json.dumps(dict(id='tl-' + str(did), doc_id=h[:16], chunk=0, text=t, source=src, original_source='titulm', title=None, tier='web_tech', domains=['web_tech'], tech_score=round(float(s), 3)), ensure_ascii=False) + '\n')
    print(f, 'kept so far', kept, 'chars(M)', round(chars / 1e6, 1), flush=True)

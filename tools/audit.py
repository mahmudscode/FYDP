import json,re,hashlib,collections,random,statistics,sys
random.seed(0)
P=sys.argv[1]
bn=re.compile(r'[ঀ-৿]'); lat=re.compile(r'[A-Za-z]')
src=collections.Counter(); osrc=collections.Counter(); lens=collections.defaultdict(list)
hashes=collections.Counter(); bad=bad_utf8=bad_json=empty=0
c=collections.Counter(); samples=collections.defaultdict(list); n=0
for raw in open(P,'rb'):
    try: l=raw.decode('utf-8')
    except UnicodeDecodeError: bad_utf8+=1; continue
    try: d=json.loads(l)
    except Exception: bad_json+=1; continue
    n+=1
    t=d.get('text') or ''
    s=d.get('source_dataset'); src[s]+=1; osrc[d.get('original_source')]+=1
    if not t.strip(): empty+=1; continue
    L=len(t); lens[s].append(L)
    hashes[hashlib.md5(t.encode()).hexdigest()]+=1
    if len(bn.findall(t))/L<0.5: c['bangla<50%']+=1
    if len(lat.findall(t))/L>0.2: c['latin>20%']+=1
    if re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f�]',t): c['ctrl/replacement']+=1
    if 'http' in t or 'www.' in t: c['url']+=1
    if re.search(r'(.)\1{9,}',t): c['repeat-char']+=1
    if re.search(r'[​‌‍﻿]',t): c['zero-width']+=1
    if L<200: c['<200ch']+=1
    if L>100000: c['>100k ch']+=1
    if len(samples[s])<3 and random.random()<0.001: samples[s].append(t[:300])
print('records',n,'bad_utf8_lines',bad_utf8,'bad_json',bad_json,'empty',empty)
print('source_dataset',src); print('original_source',osrc.most_common(10))
for s,v in lens.items(): print(s,'n',len(v),'median',statistics.median(v),'mean',int(statistics.mean(v)),'max',max(v),'p99',sorted(v)[int(len(v)*.99)])
print('exact dups',sum(x-1 for x in hashes.values() if x>1)); print(dict(c))
for s,v in samples.items():
    for x in v: print('---',s,repr(x))

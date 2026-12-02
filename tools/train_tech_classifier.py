"""Train a 'technical/academic Bangla' classifier on BATC v4 and save it.
positives: Wikipedia STEM-category articles, NCTB textbooks, journals (labels come from categories/source, not keywords)
negatives: general Wikipedia (non-STEM) + news that failed the STEM-lexicon filter
"""
import json, random, re, sys, pickle
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
random.seed(0)
V4 = 'data/batc_v4/train.jsonl'; RAW = 'batc_train.jsonl'
pos, neg = [], []
for l in open(V4, encoding='utf-8'):
    d = json.loads(l)
    if d['tier'] == 'core' and d['source'] in ('data-1', 'data-2'):
        if random.random() < (1.0 if d['source'] == 'data-2' else 0.5): pos.append(d['text'][:3000])
    elif d['tier'] == 'general' and random.random() < 0.04: neg.append(d['text'][:3000])
n_wiki_neg = len(neg)
sys.path.insert(0, 'tools'); import prepare_batc as pb
news = 0
for raw in open(RAW, 'rb'):
    if b'"data-3"' not in raw[-400:] and b'"source_dataset": "data-3"' not in raw[-400:]: continue
    try: d = json.loads(raw)
    except Exception: break
    if d['source_dataset'] != 'data-3': continue
    t = pb.tidy(pb.URL.sub('', pb.normalize(d['text'])))
    if pb.tech_score(t)[0] < 2 and random.random() < 0.05: neg.append(t[:3000]); news += 1
print('pos', len(pos), 'neg', len(neg), '(wiki', n_wiki_neg, 'news', news, ')')
X = pos + neg; y = np.array([1] * len(pos) + [0] * len(neg))
idx = np.random.RandomState(0).permutation(len(X)); X = [X[i] for i in idx]; y = y[idx]
cut = int(len(X) * 0.85)
hv = HashingVectorizer(n_features=2**20, token_pattern=r'[ঀ-৿]+', ngram_range=(1, 2), alternate_sign=False, norm=None)
tf = TfidfTransformer(sublinear_tf=True)
Xtr = tf.fit_transform(hv.transform(X[:cut])); Xte = tf.transform(hv.transform(X[cut:]))
clf = LogisticRegression(C=4, max_iter=300, class_weight='balanced').fit(Xtr, y[:cut])
p = clf.predict_proba(Xte)[:, 1]
print('AUC', round(roc_auc_score(y[cut:], p), 4))
for th in (0.5, 0.7, 0.85, 0.95):
    pr, rc, f, _ = precision_recall_fscore_support(y[cut:], p >= th, average='binary'); print('thr', th, 'P', round(pr, 3), 'R', round(rc, 3))
pickle.dump((hv, tf, clf), open('data/tech_clf.pkl', 'wb'))

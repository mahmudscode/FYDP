"""Shared helpers for building the RAG corpus: cleaning, Bangla checks, sentence-based chunking."""
import hashlib, json, re, unicodedata

BN = re.compile(r'[ঀ-৿]')
LATIN = re.compile(r'[A-Za-z]')
SENT_END = re.compile(r'(?<=[।?!;])\s+|\n+')
SPACES = re.compile(r'[ \t ​]+')

TARGET, MAX_LEN, MIN_LEN = 450, 700, 80      # characters per passage


def clean(text):
    text = unicodedata.normalize('NFC', text)
    text = text.replace('‌', '‌')   # keep ZWNJ (meaningful in Bangla)
    text = SPACES.sub(' ', text)
    text = re.sub(r' *\n *', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def bangla_ratio(text):
    """Bangla characters / (Bangla + any other letters: Latin, Arabic, Devanagari...)."""
    bn = len(BN.findall(text))
    other = sum(1 for ch in text if ch.isalpha() and not 'ঀ' <= ch <= '৿')
    return bn / max(1, bn + other)


def split_sentences(text):
    out = []
    for s in SENT_END.split(text):
        s = s.strip()
        if not s:
            continue
        while len(s) > MAX_LEN:                 # very long "sentence": cut at a space
            cut = s.rfind(' ', 0, MAX_LEN)
            cut = cut if cut > MAX_LEN // 2 else MAX_LEN
            out.append(s[:cut].strip()); s = s[cut:].strip()
        if s:
            out.append(s)
    return out


def chunk(text):
    """Sentence-packed passages of about TARGET chars, one sentence of overlap."""
    sents = split_sentences(text)
    passages, cur = [], []
    for s in sents:
        if cur and sum(len(x) + 1 for x in cur) + len(s) > TARGET:
            passages.append(' '.join(cur))
            cur = cur[-1:] if len(cur[-1]) < TARGET // 2 else []
        cur.append(s)
    if cur:
        p = ' '.join(cur)
        if passages and len(p) < MIN_LEN * 2 and len(passages[-1]) + len(p) < MAX_LEN:
            passages[-1] += ' ' + p
        else:
            passages.append(p)
    return passages


def good_passage(p, min_bn=0.6):
    return len(p) >= MIN_LEN and bangla_ratio(p) >= min_bn


def key(p):
    """Duplicate key: letters/digits only, so spacing/punctuation differences still match."""
    return hashlib.md5(re.sub(r'[\W_]+', '', p).encode()).hexdigest()[:16]


class Writer:
    """Writes passages to a jsonl file, skipping duplicates across the whole corpus (shared `seen` set)."""
    def __init__(self, path, seen):
        self.f = open(path, 'w', encoding='utf-8'); self.seen = seen
        self.n = self.dup = self.chars = 0

    def add(self, text, **meta):
        k = key(text)
        if k in self.seen:
            self.dup += 1; return False
        self.seen.add(k)
        self.n += 1; self.chars += len(text)
        self.f.write(json.dumps({'id': f"{meta.get('source', 'x')}-{self.n:08d}", 'text': text, **meta},
                                ensure_ascii=False) + '\n')
        return True

    def close(self):
        self.f.close()
        return {'passages': self.n, 'duplicates_skipped': self.dup, 'chars': self.chars}

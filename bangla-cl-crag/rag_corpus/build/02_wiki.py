"""Step 2: passages from fresh Wikimedia dumps (bnwiki, bnwikisource, bnwikibooks).
Usage: python 02_wiki.py bnwiki|bnwikisource|bnwikibooks
Skips redirects, non-content namespaces, and (for wiki/wikibooks) titles already in batc_v5."""
import bz2, json, os, pickle, re, sys, time
import xml.etree.ElementTree as ET
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import Writer, chunk, clean, good_passage

import mwparserfromhell

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIKI = sys.argv[1]
KIND = {'bnwiki': 'wikipedia', 'bnwikisource': 'wikisource', 'bnwikibooks': 'wikibooks'}[WIKI]
NAMESPACES = {'bnwikisource': {'0', '104'}}.get(WIKI, {'0'})   # 104 = Page: (proofread scans) on Wikisource
DROP_SECTIONS = re.compile(r'^(তথ্যসূত্র|আরও দেখুন|বহিঃসংযোগ|টীকা|গ্রন্থপঞ্জি|আরো দেখুন|পাদটীকা|উৎস|References|External links)\s*$')
FILE_LINK = re.compile(r'\[\[(?:চিত্র|ফাইল|File|Image|বিষয়শ্রেণী|Category):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]', re.I)


def wikitext_to_text(wt):
    wt = FILE_LINK.sub('', wt)
    wt = re.sub(r'<ref[^>/]*/>|<ref[^>]*>.*?</ref>', '', wt, flags=re.S)
    wt = re.sub(r'\{\|.*?\|\}', '', wt, flags=re.S)                 # tables
    wt = re.sub(r'<!--.*?-->', '', wt, flags=re.S)
    code = mwparserfromhell.parse(wt)
    for t in code.filter_templates(recursive=False):
        try: code.remove(t)
        except ValueError: pass
    text = code.strip_code(normalize=True, collapse=True)
    lines, skip = [], False
    for line in text.split('\n'):
        s = line.strip().strip('=').strip()
        if DROP_SECTIONS.match(s): skip = True; continue
        if line.startswith('=='): skip = False
        if not skip: lines.append(line)
    return clean('\n'.join(lines))


QUALITY = re.compile(r'<pagequality level="(\d)"')

def work(args):
    title, wt = args
    m = QUALITY.search(wt[:500])
    level = int(m.group(1)) if m else None          # Wikisource Page: 1 = not proofread, 3 = proofread, 4 = validated
    wt = re.sub(r'<noinclude>.*?</noinclude>', ' ', wt, flags=re.S)
    try:
        return title, [p for p in chunk(wikitext_to_text(wt)) if good_passage(p)], level
    except Exception:
        return title, [], level


def pages(path):
    ns_tag = None
    for ev, el in ET.iterparse(bz2.open(path), events=('end',)):
        tag = el.tag.rsplit('}', 1)[-1]
        if tag != 'page':
            continue
        q = lambda name: el.find('{*}' + name)
        ns, title = q('ns').text, q('title').text
        rev = q('revision')
        text = rev.find('{*}text').text if rev is not None else None
        if ns in NAMESPACES and q('redirect') is None and text and not text.lower().startswith('#redirect') \
                and not text.startswith('#পুনর্নির্দেশ'):
            yield title, text
        el.clear()


if __name__ == '__main__':
    seen = pickle.load(open(os.path.join(ROOT, 'build', 'seen_keys.pkl'), 'rb'))
    known_titles = set()
    if KIND in ('wikipedia', 'wikibooks'):
        for line in open(os.path.join(ROOT, 'passages', 'batc_v5.jsonl'), encoding='utf-8'):
            d = json.loads(line)
            if d['kind'] == KIND: known_titles.add(d['title'])
        print(f'{len(known_titles):,} {KIND} titles already in batc_v5 (skipped)', flush=True)
    w = Writer(os.path.join(ROOT, 'passages', f'{WIKI}_fresh.jsonl'), seen)
    # Wikisource: pages that are not proofread (level < 3) go to a separate file, so search can leave them out
    w_low = Writer(os.path.join(ROOT, 'passages', f'{WIKI}_unproofread.jsonl'), seen) if WIKI == 'bnwikisource' else None
    t0 = time.time(); n_pages = n_skipped = 0
    feed = ((t, x) for t, x in pages(os.path.join(ROOT, 'raw', f'{WIKI}.xml.bz2'))
            if t not in known_titles or not (n_skipped := n_skipped + 1))
    with Pool(12) as pool:
        for title, ps, level in pool.imap_unordered(work, feed, chunksize=64):
            n_pages += 1
            low = w_low is not None and (level is None or level < 3)
            extra = {'proofread_level': level} if WIKI == 'bnwikisource' else {}
            if WIKI == 'bnwikisource':
                extra['book'] = re.sub(r'\.(djvu|pdf)$', '', title.split(':', 1)[-1].rsplit('/', 1)[0])
            for p in ps:
                (w_low if low else w).add(p, source=WIKI, kind=KIND + ('_unproofread' if low else ''), tier='fresh', title=title, **extra,
                      url=f"https://bn.{ {'bnwiki': 'wikipedia', 'bnwikisource': 'wikisource', 'bnwikibooks': 'wikibooks'}[WIKI]}.org/wiki/"
                          + title.replace(' ', '_'))
            if n_pages % 20000 == 0:
                print(f'{n_pages:,} pages, {w.n:,} passages, {time.time() - t0:.0f}s', flush=True)
    stats = w.close()
    if w_low is not None: stats['unproofread_file'] = w_low.close()
    stats.update(pages_processed=n_pages, pages_skipped_already_in_batc=n_skipped)
    print(json.dumps(stats, indent=1))
    json.dump(stats, open(os.path.join(ROOT, 'logs', f'stats_{WIKI}.json'), 'w'), indent=1)
    pickle.dump(seen, open(os.path.join(ROOT, 'build', 'seen_keys.pkl'), 'wb'))

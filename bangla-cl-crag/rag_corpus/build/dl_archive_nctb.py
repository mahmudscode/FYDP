"""Download the OCR text (_djvu.txt, Tesseract Bangla) of NCTB textbook items on archive.org.
Only items whose identifier starts with 'nctb-' or whose title/creator mention NCTB. Text only, no PDFs."""
import json, os, time, urllib.parse, urllib.request

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'raw', 'archive_nctb')
os.makedirs(OUT, exist_ok=True)
UA = {'User-Agent': 'fydp-rag-corpus/1.0 (research; text download)'}

def get(url, timeout=60):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:
            if attempt == 3: raise
            time.sleep(5 * (attempt + 1))

items = {}
for q in ['identifier:nctb-*', 'title:(NCTB) OR creator:(NCTB) OR subject:(NCTB)',
          '"National Curriculum and Textbook Board"', 'জাতীয় শিক্ষাক্রম ও পাঠ্যপুস্তক বোর্ড']:
    url = ('https://archive.org/advancedsearch.php?q=' + urllib.parse.quote(q) +
           '&fl[]=identifier&fl[]=title&fl[]=language&rows=2000&output=json')
    for d in json.loads(get(url))['response']['docs']:
        items[d['identifier']] = d
print('items found:', len(items), flush=True)

from concurrent.futures import ThreadPoolExecutor
def one(item):
    ident, d = item
    dest = os.path.join(OUT, ident + '.txt')
    try:
        m = json.loads(get(f'https://archive.org/metadata/{urllib.parse.quote(ident)}'))
        txts = [f['name'] for f in m.get('files', []) if f['name'].endswith('_djvu.txt')]
        if not txts:
            return None
        if not os.path.exists(dest):
            parts = [get(f'https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(t)}', 180)
                     .decode('utf-8', 'replace') for t in txts]
            open(dest + '.part', 'w', encoding='utf-8').write('\n\n'.join(parts)); os.replace(dest + '.part', dest)
        md = m.get('metadata', {})
        time.sleep(0.5)
        return {'identifier': ident, 'title': md.get('title'), 'language': md.get('language'), 'ocr': md.get('ocr'),
                'licenseurl': md.get('licenseurl'), 'files': txts, 'url': f'https://archive.org/details/{ident}'}
    except Exception as e:
        print('skip', ident, type(e).__name__, flush=True); return None

meta_out = []
with ThreadPoolExecutor(4) as ex:                      # 4 at a time: polite to archive.org
    for n, r in enumerate(ex.map(one, sorted(items.items())), 1):
        if r: meta_out.append(r)
        if n % 10 == 0: print(f'{n}/{len(items)} checked, {len(meta_out)} with text', flush=True)
old = []
json.dump(old + meta_out, open(os.path.join(OUT, '_items.json'), 'w'), ensure_ascii=False, indent=1)
print('done:', len(old) + len(meta_out), 'items with text')

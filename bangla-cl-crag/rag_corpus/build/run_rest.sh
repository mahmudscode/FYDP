#!/usr/bin/env bash
# Runs steps 2-3 in order once each download is complete (they share the duplicate-key set, so not in parallel).
set -u
B="$(cd "$(dirname "$0")" && pwd)"; R="$B/../raw"; L="$B/../logs"
PY="${PY:-python3}"
wait_full() {   # wait until a dump has its full size
    local f="$R/$1.xml.bz2" want
    want=$(curl -sI "https://dumps.wikimedia.org/$1/latest/$1-latest-pages-articles.xml.bz2" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}')
    until [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$want" ]; do sleep 20; done
    bzip2 -tq "$f" && echo "$1 complete and valid ($want bytes)" || { echo "$1 CORRUPT"; return 1; }
}
for w in bnwiki bnwikisource bnwikibooks; do
    wait_full "$w" && { echo "== $w start $(date +%T)"; "$PY" "$B/02_wiki.py" "$w" > "$L/02_$w.log" 2>&1; echo "== $w exit $? $(date +%T)"; tail -8 "$L/02_$w.log"; }
done
echo "== waiting for the archive.org download"
until grep -q '^done:' "$L/dl_archive_nctb.log" 2>/dev/null; do sleep 30; done
echo "== textbooks start $(date +%T)"
"$PY" "$B/03_textbooks.py" > "$L/03_textbooks.log" 2>&1; echo "== textbooks exit $? $(date +%T)"; tail -15 "$L/03_textbooks.log"

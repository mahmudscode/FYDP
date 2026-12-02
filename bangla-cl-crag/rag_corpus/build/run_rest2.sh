#!/usr/bin/env bash
# Remaining steps after the restart: duplicate list -> Wikisource (proofread split) -> NCTB textbooks -> manifest.
set -u
B="$(cd "$(dirname "$0")" && pwd)"; L="$B/../logs"; PY="${PY:-python3}"
echo "== rebuild seen $(date +%T)"; python3 "$B/rebuild_seen.py" > "$L/rebuild_seen.log" 2>&1 || { echo "rebuild FAILED"; exit 1; }
echo "== bnwikisource start $(date +%T)"; "$PY" "$B/02_wiki.py" bnwikisource > "$L/02_bnwikisource.log" 2>&1; echo "== bnwikisource exit $? $(date +%T)"; tail -14 "$L/02_bnwikisource.log"
echo "== waiting for the archive.org download"
until grep -q '^done:' "$L/dl_archive_nctb.log" 2>/dev/null; do sleep 30; done
echo "== textbooks start $(date +%T)"; "$PY" "$B/03_textbooks.py" > "$L/03_textbooks.log" 2>&1; echo "== textbooks exit $? $(date +%T)"; tail -16 "$L/03_textbooks.log"
echo "== manifest $(date +%T)"; python3 "$B/04_manifest.py" > "$L/04_manifest.log" 2>&1; echo "== ALL DONE exit $? $(date +%T)"

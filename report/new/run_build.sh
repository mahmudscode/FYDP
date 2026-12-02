#!/bin/bash
# two passes: build, render, measure the pages, build again with the real page numbers, render, check
set -e
cd "$(dirname "$0")"
PY=${PY:-/home/rashedul/project/FYDP/report/.venv-build/bin/python}
render() { rm -rf render && mkdir render && cp FYDP_Report.docx render/r.docx && (cd render && timeout 240 soffice --headless --convert-to pdf r.docx >/dev/null 2>&1); }
rm -f data/pages.json
$PY build_report.py && render && $PY measure_pages.py render/r.pdf data/pages.json
$PY build_report.py data/pages.json && render && $PY measure_pages.py render/r.pdf data/pages2.json
diff <(python3 -c "import json;print(json.dumps(json.load(open('data/pages.json')),sort_keys=True,indent=1))") <(python3 -c "import json;print(json.dumps(json.load(open('data/pages2.json')),sort_keys=True,indent=1))") >/dev/null && echo "page numbers stable" || echo "page numbers moved after pass 2 (run again)"

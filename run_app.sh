#!/usr/bin/env bash
# Start the Bangla CL-CRAG web app. LM Studio must be running with the model loaded (see README.md).
cd "$(dirname "$0")"
[ -d .venv ] && source .venv/bin/activate
cd bangla-cl-crag && exec python app.py

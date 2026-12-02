#!/usr/bin/env bash
# One-command setup for Linux and macOS.
#   ./setup.sh          full project (code + all large files, about 25 GB)
#   ./setup.sh app      only what runs the RAG app (about 12 GB)
# Works two ways: inside an already cloned repo, or as a single downloaded file (it clones the repo first).
set -euo pipefail

MODE="${1:-all}"
GITHUB_URL="https://github.com/mahmudscode/FYDP.git"
BRANCH="${FYDP_BRANCH:-rag-system}"
PY="${PYTHON:-python3}"

# 1. find or clone the repo
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -d "$HERE/bangla-cl-crag" ] && [ -d "$HERE/notebooks" ]; then
  ROOT="$HERE"
else
  command -v git >/dev/null || { echo "git is not installed"; exit 1; }
  echo ">> cloning $GITHUB_URL (private repo: log in to GitHub when asked)"
  git clone --branch "$BRANCH" "$GITHUB_URL" "$HERE/FYDP"
  ROOT="$HERE/FYDP"
fi
cd "$ROOT"
echo ">> project folder: $ROOT"

# 2. python environment
command -v "$PY" >/dev/null || { echo "Python 3.11 or newer is required (set PYTHON=/path/to/python)"; exit 1; }
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || { echo "Python 3.11 or newer is required"; exit 1; }
[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install huggingface_hub
if [ "$MODE" = "app" ]; then
  python -m pip install -r bangla-cl-crag/requirements.txt
else
  python -m pip install -r requirements.txt -r bangla-cl-crag/requirements.txt
fi

# 3. large files from Hugging Face (asks for your token the first time)
python scripts/hf_assets.py download "$MODE"

# 4. settings file for the app
[ -f bangla-cl-crag/.env ] || cp bangla-cl-crag/.env.example bangla-cl-crag/.env

cat <<MSG

Setup finished.
  Activate the environment:  source .venv/bin/activate
  Start the RAG app:         ./run_app.sh
  Notebooks:                 jupyter lab notebooks/
See README.md for details (LM Studio model import, API keys).
MSG

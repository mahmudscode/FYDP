#!/usr/bin/env bash
# Start the Rag_llm Web UI server on port 5000
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

echo "Checking if LM Studio is running on port 1234..."
if ! curl -s http://localhost:1234/v1/models >/dev/null; then
    echo "Starting LM Studio daemon and loading fydp-stage2-bn..."
    env -u ELECTRON_RUN_AS_NODE setsid nohup "$HOME/Applications/lmstudio-dl/squashfs-root/AppRun" --no-sandbox > /dev/null 2>&1 &
    sleep 4
    "$HOME/.lmstudio/bin/lms" server start || true
    "$HOME/.lmstudio/bin/lms" load fydp-stage2-bn -y -c 4096 --gpu max || true
fi

echo "Starting Rag_llm Web Interface..."
exec "$ROOT_DIR/.venv/bin/python" "$SCRIPT_DIR/web/app.py" 5000

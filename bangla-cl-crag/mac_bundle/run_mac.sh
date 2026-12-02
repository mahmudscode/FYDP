#!/usr/bin/env bash
# ==============================================================================
# Bangla CL-CRAG — One-Click Launcher for MacBook M4 (Apple Silicon / macOS)
# Double-click Run_Bangla_CL_CRAG.command OR run: bash run_mac.sh
# ==============================================================================
set -euo pipefail

# Ensure Homebrew (Apple Silicon & Intel) and LM Studio CLI are on PATH
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.lmstudio/bin:$PATH"

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="$ROOT_DIR/bangla-cl-crag"
VENV_DIR="$ROOT_DIR/.venv_mac"
GGUF_DIR="$ROOT_DIR/models/fydp-stage2-qwen3-gguf"
GGUF_FILE="$GGUF_DIR/qwen3-8b-fydp-v6-Q4_K_M.gguf"
RERANKER_DIR="$ROOT_DIR/models/bge-reranker-v2-m3"
PORT="${PORT:-5000}"

echo "============================================================"
echo "  Bangla CL-CRAG — MacBook M4 Auto-Setup & Launcher"
echo "  Folder: $ROOT_DIR"
echo "============================================================"
echo ""

# ------------------------------------------------------------------------------
# 0. Warn if running directly from a FAT32 USB drive with split GGUF parts
# ------------------------------------------------------------------------------
if [[ "$ROOT_DIR" == /Volumes/* ]] && ls "$GGUF_DIR"/*.part.* >/dev/null 2>&1; then
  echo "⚠️  You are running directly from the USB drive ($ROOT_DIR)."
  echo "   Please copy the entire 'Bangla-CL-CRAG' folder to ~/Documents first,"
  echo "   then run it from ~/Documents/Bangla-CL-CRAG/."
  echo ""
  read -r -p "Press Enter to exit..."
  exit 1
fi

# ------------------------------------------------------------------------------
# 1. Reassemble split GGUF model (split for FAT32 USB compatibility)
# ------------------------------------------------------------------------------
if [[ ! -f "$GGUF_FILE" ]] && ls "$GGUF_DIR/qwen3-8b-fydp-v6-Q4_K_M.gguf.part."* >/dev/null 2>&1; then
  echo "[1/6] Reassembling Qwen3-8B GGUF model from USB parts (one-time)..."
  cat "$GGUF_DIR/qwen3-8b-fydp-v6-Q4_K_M.gguf.part."* > "$GGUF_FILE"
  if [[ -f "$GGUF_FILE" ]]; then
    SIZE_BYTES=$(stat -f%z "$GGUF_FILE" 2>/dev/null || stat -c%s "$GGUF_FILE")
    if (( SIZE_BYTES > 4000000000 )); then
      rm -f "$GGUF_DIR/qwen3-8b-fydp-v6-Q4_K_M.gguf.part."*
      echo "      ✅ Model reassembled successfully ($(du -h "$GGUF_FILE" | awk '{print $1}'))."
    else
      echo "      ❌ Reassembled file looks too small ($SIZE_BYTES bytes). Check disk space."
      read -r -p "Press Enter to exit..."
      exit 1
    fi
  fi
fi

# ------------------------------------------------------------------------------
# 2. Check Homebrew & Python 3
# ------------------------------------------------------------------------------
echo "[2/6] Checking Python 3..."
if ! command -v python3 >/dev/null 2>&1; then
  echo "      Python 3 not found."
  if command -v brew >/dev/null 2>&1; then
    echo "      Installing Python 3.12 via Homebrew..."
    brew install python@3.12
  else
    echo "      Installing Homebrew first (required to auto-install Python & LM Studio)..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
    brew install python@3.12
  fi
fi
PYTHON_BIN="$(command -v python3)"
echo "      ✅ Using: $PYTHON_BIN ($($PYTHON_BIN --version))"

# ------------------------------------------------------------------------------
# 3. Create Mac virtual environment & install dependencies if missing
# ------------------------------------------------------------------------------
echo "[3/6] Checking Python virtual environment & packages..."
if [[ ! -d "$VENV_DIR" ]]; then
  echo "      Creating virtual environment at $VENV_DIR..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"
VENV_PIP="$VENV_DIR/bin/pip"

if [[ ! -f "$VENV_DIR/.deps_installed" ]]; then
  echo "      Installing Python dependencies (first run only — may take 1-3 min)..."
  "$VENV_PIP" install --upgrade pip
  "$VENV_PIP" install -r "$APP_DIR/requirements.txt" pypdf python-docx
  touch "$VENV_DIR/.deps_installed"
  echo "      ✅ All Python packages installed."
else
  echo "      ✅ Python environment ready."
fi

# ------------------------------------------------------------------------------
# 4. Check LM Studio (install if missing) & load fydp-stage2-qwen3
# ------------------------------------------------------------------------------
echo "[4/6] Checking LM Studio..."
if [[ ! -d "/Applications/LM Studio.app" ]]; then
  echo "      LM Studio is not installed."
  if command -v brew >/dev/null 2>&1; then
    echo "      Installing LM Studio via Homebrew..."
    brew install --cask lm-studio
  else
    echo "      Opening LM Studio download page in your browser..."
    open "https://lmstudio.ai/download"
    echo "      Please install LM Studio into /Applications, then return here."
    read -r -p "      Press Enter after LM Studio is installed..."
  fi
fi

# Bootstrap lms CLI if not yet installed
LMS_BIN="$HOME/.lmstudio/bin/lms"
if [[ ! -x "$LMS_BIN" ]]; then
  BOOTSTRAP="/Applications/LM Studio.app/Contents/Resources/app/.webpack/lms"
  if [[ -x "$BOOTSTRAP" ]]; then
    "$BOOTSTRAP" bootstrap || true
  fi
fi

# Start LM Studio app so its daemon is ready
open -a "LM Studio" || true
echo "      Waiting for LM Studio daemon..."
for _ in $(seq 1 20); do
  if [[ -x "$LMS_BIN" ]] && "$LMS_BIN" status >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

if [[ -x "$LMS_BIN" ]]; then
  # Import bundled GGUF if not already in LM Studio
  if ! "$LMS_BIN" ls 2>/dev/null | grep -q "fydp-stage2-qwen3"; then
    if [[ -f "$GGUF_FILE" ]]; then
      echo "      Importing fydp-stage2-qwen3 into LM Studio..."
      "$LMS_BIN" import -L --user-repo mahmud1419/fydp-stage2-qwen3 "$GGUF_FILE" -y || \
      "$LMS_BIN" import --user-repo mahmud1419/fydp-stage2-qwen3 "$GGUF_FILE" -y
    else
      echo "      ⚠️  GGUF file not found at $GGUF_FILE."
      echo "         Please download mahmud1419/fydp-stage2-qwen3-gguf from Hugging Face."
    fi
  fi

  echo "      Starting LM Studio API server on port 1234..."
  "$LMS_BIN" server start --port 1234 || true

  if ! "$LMS_BIN" ps 2>/dev/null | grep -q "fydp-stage2-qwen3"; then
    echo "      Loading fydp-stage2-qwen3 onto Apple Silicon GPU (Metal)..."
    "$LMS_BIN" load fydp-stage2-qwen3 --identifier fydp-stage2-qwen3 --context-length 4096 --gpu max -y
  else
    echo "      ✅ fydp-stage2-qwen3 is already loaded."
  fi
else
  echo "      ⚠️  'lms' CLI not found automatically."
  echo "         In LM Studio, load 'fydp-stage2-qwen3' (context 4096) and start Local Server on port 1234."
fi

# ------------------------------------------------------------------------------
# 5. Configure Reranker (Apple Silicon Metal MPS or CPU) & Knowledge Base
# ------------------------------------------------------------------------------
echo "[5/6] Configuring reranker & knowledge base..."
if [[ -d "$RERANKER_DIR" && -f "$RERANKER_DIR/model.safetensors" ]]; then
  export CRAG_RERANKER="$RERANKER_DIR"
  echo "      ✅ Using bundled bge-reranker-v2-m3."
else
  export CRAG_RERANKER="BAAI/bge-reranker-v2-m3"
  echo "      ℹ️  Will auto-download BAAI/bge-reranker-v2-m3 on first run."
fi

if [[ "$(uname -m)" == "arm64" ]]; then
  export CRAG_RERANKER_DEVICE="${CRAG_RERANKER_DEVICE:-mps}"
  export PYTORCH_ENABLE_MPS_FALLBACK=1
  echo "      ✅ Apple Silicon (M-series) detected — Metal GPU (MPS) enabled for reranker."
else
  export CRAG_RERANKER_DEVICE="${CRAG_RERANKER_DEVICE:-cpu}"
fi

export CRAG_EVIDENCE="${CRAG_EVIDENCE:-1}"
export CRAG_SEARCH_HELP="${CRAG_SEARCH_HELP:-1}"
export CRAG_OUTLINE="${CRAG_OUTLINE:-1}"
export CRAG_REVIEW="${CRAG_REVIEW:-1}"

# macOS AirPlay Receiver often occupies port 5000; auto-switch to 5001 if 5000 is busy
if [[ -z "${PORT_OVERRIDE:-}" ]] && command -v lsof >/dev/null 2>&1 && lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "      ℹ️  Port $PORT is already in use (e.g. macOS AirPlay Receiver). Switching to port 5001."
  PORT=5001
fi
export PORT="$PORT"

# ------------------------------------------------------------------------------
# 6. Launch Bangla CL-CRAG Web App & open browser automatically
# ------------------------------------------------------------------------------
echo "[6/6] Starting Bangla CL-CRAG at http://127.0.0.1:$PORT ..."
echo "      (Keep this Terminal window open. Press Ctrl+C to stop.)"
echo ""

# Open browser automatically once server is responding
(
  for _ in $(seq 1 60); do
    if curl -s "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
      open "http://127.0.0.1:$PORT"
      break
    fi
    sleep 2
  done
) &

cd "$APP_DIR"
exec "$VENV_PY" app.py

#!/usr/bin/env bash
# Set up the FYDP project on a new Linux PC (x86_64) and load the Stage 2 model in LM Studio.
#
# What it does, in order:
#   0. checks the tools and the free disk space (about 70 GB needed while it runs, about 35 GB at the end)
#   1. creates a Python environment in <TARGET>/.venv
#   2. logs in to Hugging Face (uses HF_TOKEN if set, otherwise asks)
#   3. runs setup_new_pc.py: downloads the whole project from mahmud1419/fydp-project,
#      downloads Llama-3.1-8B and the Stage 2 adapter, and merges them
#   4. downloads llama.cpp and builds its quantizer
#   5. converts the merged model to GGUF and shrinks it to Q4_K_M (about 4.9 GB, fits an 8 GB GPU)
#   6. downloads LM Studio, puts the model in its model folder, starts it and tries to load the model
#
# Usage:   bash setup_new_pc.sh
# Options (environment variables):
#   TARGET=~/FYDP              where the project goes
#   TOOLS=~/fydp-tools         where llama.cpp, LM Studio and the model files go
#   QUANT=Q4_K_M               GGUF size/quality (Q4_K_M ~4.9 GB, Q5_K_M ~5.7 GB, Q8_0 ~8.5 GB)
#   TORCH=auto                 auto | cuda | cpu   (CUDA build if an NVIDIA GPU is found)
#   ADAPTER_DIR=...            Stage 2 adapter folder (default stage2_from_base_bn/final, the Bangla-only model)
#   SKIP_PROJECT=1             do not download the project folder (only the model)
#   SKIP_LMSTUDIO=1            do not download or start LM Studio
#   KEEP_INTERMEDIATE=1        keep the 15 GB merged model and the 16 GB f16 GGUF
#   HF_TOKEN=...               Hugging Face token of mahmud1419 (never write it into this file)
# Needs: python3 (3.10+), git, gcc/g++, make, curl. On Fedora: sudo dnf install python3 git gcc-c++ make curl
#                                                   On Ubuntu: sudo apt install python3-venv git build-essential curl
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${TARGET:-$HOME/FYDP}"
TOOLS="${TOOLS:-$HOME/fydp-tools}"
QUANT="${QUANT:-Q4_K_M}"
TORCH="${TORCH:-auto}"
SKIP_PROJECT="${SKIP_PROJECT:-0}"
SKIP_LMSTUDIO="${SKIP_LMSTUDIO:-0}"
KEEP_INTERMEDIATE="${KEEP_INTERMEDIATE:-0}"
ADAPTER_DIR="${ADAPTER_DIR:-stage2_from_base_bn/final}"     # which Stage 2 adapter (stage2_from_base/final = the first one, with English brackets)
MODEL_NAME="fydp-stage2-bn-llama3.1-8b"
LMS_MODEL_DIR="$HOME/.lmstudio/models/mahmud1419/fydp-stage2-bn"
LMSTUDIO_URL="https://lmstudio.ai/download/latest/linux/x64"

step() { echo; echo "==================== $* ===================="; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "MISSING: $1. $2"; exit 1; }; }

step "0. Checks"
[ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ] || { echo "This script is for Linux on x86_64."; exit 1; }
need python3 "Install Python 3.10 or newer."
need git "Install git."
need gcc "Install a C/C++ compiler (gcc-c++ / build-essential)."
need g++ "Install a C++ compiler (gcc-c++ / build-essential)."
need make "Install make."
need curl "Install curl."
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || { echo "Python 3.10+ needed."; exit 1; }
python3 -c 'import venv' 2>/dev/null || { echo "Python venv module missing (Ubuntu: sudo apt install python3-venv)."; exit 1; }
mkdir -p "$TARGET" "$TOOLS"
FREE_GB=$(df -BG --output=avail "$TOOLS" | tail -1 | tr -dc '0-9')
echo "free disk space: ${FREE_GB} GB"
[ "$FREE_GB" -ge 70 ] || { echo "Need about 70 GB free while it runs (about 35 GB stay used afterwards). Free some space and run again."; exit 1; }
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true; else echo "no NVIDIA GPU found (LM Studio will run on the CPU, slowly)"; fi

step "1. Python environment ($TARGET/.venv)"
[ -x "$TARGET/.venv/bin/python" ] || python3 -m venv "$TARGET/.venv"
PY="$TARGET/.venv/bin/python"
"$PY" -m pip install -q --upgrade pip
if [ "$TORCH" = "auto" ]; then command -v nvidia-smi >/dev/null 2>&1 && TORCH=cuda || TORCH=cpu; fi
if [ "$TORCH" = "cuda" ]; then
    "$PY" -m pip install -q torch --index-url https://download.pytorch.org/whl/cu130
else
    "$PY" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
fi
"$PY" -m pip install -q "huggingface_hub==2.2.0" "hf-xet==1.7.0" "transformers==5.20.2" safetensors sentencepiece numpy protobuf cmake
"$PY" -c 'import torch; print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())'

step "2. Hugging Face login"
if [ -z "${HF_TOKEN:-}" ] && ! "$PY" -c 'from huggingface_hub import get_token; import sys; sys.exit(0 if get_token() else 1)'; then
    echo "Log in with the mahmud1419 account (a token from https://huggingface.co/settings/tokens):"
    "$TARGET/.venv/bin/hf" auth login
fi
"$PY" "$HERE/setup_new_pc.py" --check-only

step "3. Project download and model merge"
ARGS=(--target "$TARGET" --work "$TOOLS/model" --adapter-dir "$ADAPTER_DIR")
[ "$SKIP_PROJECT" = "1" ] && ARGS+=(--skip-project)
if [ -f "$TOOLS/model/merged/model.safetensors.index.json" ] || [ -f "$LMS_MODEL_DIR/$MODEL_NAME-$QUANT.gguf" ]; then
    echo "merged model (or final GGUF) already present: skipping the merge"; ARGS+=(--skip-merge)
fi
"$PY" "$HERE/setup_new_pc.py" "${ARGS[@]}"
if [ "$SKIP_PROJECT" != "1" ] && [ -f "$TARGET/requirements.txt" ]; then
    echo "installing the project's Python packages (requirements.txt) ..."
    "$PY" -m pip install -q -r "$TARGET/requirements.txt" || echo "WARNING: some packages in requirements.txt failed to install; the notebooks may need them."
fi

step "4. llama.cpp (conversion and quantization tools)"
LCPP="$TOOLS/llama.cpp"
[ -d "$LCPP/.git" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LCPP"
CMAKE="$TARGET/.venv/bin/cmake"
if [ ! -x "$LCPP/build/bin/llama-quantize" ]; then
    "$CMAKE" -S "$LCPP" -B "$LCPP/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > "$TOOLS/cmake.log" 2>&1
    "$CMAKE" --build "$LCPP/build" --target llama-quantize -j "$(nproc)" > "$TOOLS/build.log" 2>&1
fi
echo "quantizer: $LCPP/build/bin/llama-quantize"

step "5. GGUF conversion ($QUANT)"
mkdir -p "$LMS_MODEL_DIR"
FINAL="$LMS_MODEL_DIR/$MODEL_NAME-$QUANT.gguf"
F16="$TOOLS/model/$MODEL_NAME-f16.gguf"
if [ -f "$FINAL" ]; then
    echo "already there: $FINAL"
else
    [ -f "$F16" ] || "$PY" "$LCPP/convert_hf_to_gguf.py" "$TOOLS/model/merged" --outtype f16 --outfile "$F16"
    "$LCPP/build/bin/llama-quantize" "$F16" "$FINAL" "$QUANT"
    ls -la "$FINAL"
    if [ "$KEEP_INTERMEDIATE" != "1" ]; then
        rm -f "$F16"; rm -rf "$TOOLS/model/merged"; echo "removed the intermediate files (f16 GGUF and merged model)"
    fi
fi

if [ "$SKIP_LMSTUDIO" = "1" ]; then
    echo; echo "Done (LM Studio skipped). Model file: $FINAL"; exit 0
fi

step "6. LM Studio"
LMS_APP="$TOOLS/lmstudio"
mkdir -p "$LMS_APP"
if [ ! -x "$LMS_APP/squashfs-root/AppRun" ]; then
    curl -L --fail -o "$LMS_APP/LM-Studio.AppImage" "$LMSTUDIO_URL"
    chmod +x "$LMS_APP/LM-Studio.AppImage"
    (cd "$LMS_APP" && ./LM-Studio.AppImage --appimage-extract > /dev/null)     # works without FUSE
fi
LAUNCHER="$TOOLS/start-lmstudio.sh"
printf '#!/usr/bin/env bash\nexec "%s/squashfs-root/AppRun" --no-sandbox "$@"\n' "$LMS_APP" > "$LAUNCHER"; chmod +x "$LAUNCHER"
mkdir -p "$HOME/.local/share/applications"
cat > "$HOME/.local/share/applications/lmstudio-fydp.desktop" <<EOF
[Desktop Entry]
Name=LM Studio
Exec=$LAUNCHER
Type=Application
Categories=Development;
EOF
echo "LM Studio installed. Start it any time with: $LAUNCHER"

if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    echo "starting LM Studio ..."
    nohup "$LAUNCHER" > "$TOOLS/lmstudio.log" 2>&1 &
    LMS="$HOME/.lmstudio/bin/lms"
    for _ in $(seq 1 60); do [ -x "$LMS" ] && break; sleep 2; done
    if [ -x "$LMS" ]; then
        sleep 5
        "$LMS" server start >/dev/null 2>&1 || true
        if "$LMS" load "$FINAL" --gpu max -y 2>/dev/null || "$LMS" load "mahmud1419/fydp-stage2-bn" --gpu max -y; then
            echo "model loaded in LM Studio"
        else
            echo "Could not load it automatically: in LM Studio open My Models -> fydp-stage2-bn -> Load."
        fi
    else
        echo "LM Studio is starting; when it is open: My Models -> fydp-stage2-bn -> Load."
    fi
else
    echo "No desktop session found: start LM Studio later with $LAUNCHER, then My Models -> fydp-stage2-bn -> Load."
fi

cat <<EOF

==================== Done ====================
Project:      $TARGET   (Python: $PY)
Model (GGUF): $FINAL
LM Studio:    $LAUNCHER
In LM Studio: My Models -> fydp-stage2-bn -> Load (GPU offload: max). Chat settings: temperature 0 to 0.3, repeat penalty about 1.1.
The prompt format "### নির্দেশ: ... ### উত্তর:" is built into the model file.
Reminder: the model writes formal Bangla well but about a third of its facts were wrong in testing, so check its answers.
EOF

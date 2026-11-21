#!/usr/bin/env bash
# Download the FYDP Stage 2 model (Bangla-only, Q4_K_M GGUF, 4.9 GB) from Hugging Face, put it
# into LM Studio, install LM Studio if needed, start it and load the model.
# No Python, no merge, no llama.cpp. Linux on x86_64 only. Works without a dedicated GPU.
#
# Usage:
#   bash load_model_lmstudio.sh
#        -> downloads the model from mahmud1419/fydp-stage2-gguf (private: asks for a Hugging Face
#           token of mahmud1419 once; the token is not saved), then installs/starts LM Studio and loads it.
#           If the model is already in LM Studio it skips the download. An interrupted download resumes.
#   bash load_model_lmstudio.sh /path/to/fydp-stage2-bn-llama3.1-8b-Q4_K_M.gguf
#        -> uses a file you already have (USB drive) instead of downloading.
#           If the .gguf file is in the same folder as this script (e.g. both on a pendrive),
#           it is used automatically: no path, no token, no download.
#
# Options (environment variables):
#   HF_TOKEN=...  Hugging Face token (read access is enough); otherwise uses a saved `hf auth login`
#                 token, otherwise asks. Never write the token into this file.
#   GPU=auto      auto | off | max   (off = CPU only; auto lets LM Studio decide)
#   CTX=2048      context length (2048 saves RAM; 4096 if you have 16 GB or more)
#   APP_DIR=~/Applications/lmstudio   where LM Studio is put if it is not installed yet
# Needs: curl, sha256sum. Disk: about 6 GB (model) + 1.5 GB (LM Studio). RAM: 8 GB minimum, 16 GB recommended.
set -euo pipefail

FILE_NAME="fydp-stage2-bn-llama3.1-8b-Q4_K_M.gguf"
MODEL_KEY="fydp-stage2-bn"
MODELS_DIR="$HOME/.lmstudio/models/mahmud1419/fydp-stage2-bn"
TARGET="$MODELS_DIR/$FILE_NAME"
GGUF_REPO="mahmud1419/fydp-stage2-gguf"
APP_DIR="${APP_DIR:-$HOME/Applications/lmstudio}"
LMSTUDIO_URL="https://lmstudio.ai/download/latest/linux/x64"
GPU="${GPU:-auto}"
CTX="${CTX:-2048}"
LMS="$HOME/.lmstudio/bin/lms"
SIZE=4920734560
SHA256=27e06bde43ed4bc0469045323510dfbe1e198509702b5e711e9b38f4c8fe9945

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
step() { echo; echo "==================== $* ===================="; }
size_of() { stat -c %s "$1" 2>/dev/null || echo 0; }
check_sha() {   # verify a model file is complete and not corrupted
    echo "checking the file (sha256) ..."
    [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$SHA256" ]
}

[ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ] || { echo "This script is for Linux on x86_64."; exit 1; }
for c in curl sha256sum; do command -v "$c" >/dev/null || { echo "MISSING: $c (Fedora: sudo dnf install $c, Ubuntu: sudo apt install $c)"; exit 1; }; done
RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
echo "RAM: ${RAM_GB} GB"
[ "$RAM_GB" -ge 7 ] || echo "WARNING: less than 8 GB RAM; the model (4.9 GB) may not fit."

# ---------------------------------------------------------------- 1. model file
step "1. Model file"
mkdir -p "$MODELS_DIR"
if [ "$(size_of "$TARGET")" = "$SIZE" ]; then
    echo "already in LM Studio: $TARGET"
elif [ $# -ge 1 ] || [ -f "$HERE/$FILE_NAME" ]; then
    SRC="${1:-$HERE/$FILE_NAME}"     # a path you gave, or the file next to this script (pendrive)
    echo "using the model file: $SRC"
    [ -f "$SRC" ] || { echo "File not found: $SRC"; exit 1; }
    check_sha "$SRC" || { echo "$SRC is incomplete or damaged. Copy it again, or run without a path to download it."; exit 1; }
    echo "copying the model into LM Studio (4.9 GB) ..."
    cp "$SRC" "$TARGET.part" && mv "$TARGET.part" "$TARGET"
else
    FREE_GB=$(df -BG --output=avail "$MODELS_DIR" | tail -1 | tr -dc '0-9')
    [ "$FREE_GB" -ge 6 ] || { echo "Need about 6 GB free disk space (have ${FREE_GB} GB)."; exit 1; }
    TOKEN="${HF_TOKEN:-}"
    [ -z "$TOKEN" ] && [ -f "$HOME/.cache/huggingface/token" ] && TOKEN="$(cat "$HOME/.cache/huggingface/token")"
    if [ -z "$TOKEN" ]; then
        echo "The model is in a private Hugging Face repo. Paste a token of the mahmud1419 account"
        echo "(https://huggingface.co/settings/tokens, 'Read' is enough). It is used only for this download."
        read -rsp "Hugging Face token (input hidden): " TOKEN; echo
    fi
    [ -n "$TOKEN" ] || { echo "No token given."; exit 1; }
    URL="https://huggingface.co/$GGUF_REPO/resolve/main/$FILE_NAME"
    # quick access test first, so a wrong token gives a clear message instead of a failed 5 GB download
    CODE=$(curl -s -o /dev/null -w '%{http_code}' -I -H @<(printf 'Authorization: Bearer %s\n' "$TOKEN") "$URL" || true)
    case "$CODE" in
        200|302|307) ;;
        401|403) echo "The token was refused (HTTP $CODE). Use a token of the mahmud1419 account."; exit 1 ;;
        404)     echo "Not found (HTTP 404): $GGUF_REPO/$FILE_NAME. Check the token belongs to mahmud1419."; exit 1 ;;
        *)       echo "Cannot reach Hugging Face (HTTP ${CODE:-none}). Check the internet connection."; exit 1 ;;
    esac
    echo "downloading the model (4.9 GB; if it stops, run the script again and it continues) ..."
    # the token goes through a file descriptor, so it does not show up in the process list
    curl -L --fail -C - --retry 5 --retry-delay 5 -o "$TARGET.part" \
         -H @<(printf 'Authorization: Bearer %s\n' "$TOKEN") "$URL" \
      || { echo "Download stopped. Run the script again to continue it."; exit 1; }
    if ! check_sha "$TARGET.part"; then
        rm -f "$TARGET.part"; echo "The downloaded file is damaged and was deleted. Run the script again."; exit 1
    fi
    mv "$TARGET.part" "$TARGET"
    unset TOKEN
fi
ls -la "$TARGET"

# ---------------------------------------------------------------- 2. LM Studio app
step "2. LM Studio"
APPRUN=""
for d in "$APP_DIR/squashfs-root" "$HOME/Applications/lmstudio-dl/squashfs-root" "$HOME/fydp-tools/lmstudio/squashfs-root"; do
    [ -x "$d/AppRun" ] && { APPRUN="$d/AppRun"; break; }
done
if [ -z "$APPRUN" ]; then
    echo "LM Studio not found: downloading it ..."
    mkdir -p "$APP_DIR"
    curl -L --fail -o "$APP_DIR/LM-Studio.AppImage" "$LMSTUDIO_URL"
    chmod +x "$APP_DIR/LM-Studio.AppImage"
    (cd "$APP_DIR" && ./LM-Studio.AppImage --appimage-extract > /dev/null)    # works without FUSE
    rm -f "$APP_DIR/LM-Studio.AppImage"
    APPRUN="$APP_DIR/squashfs-root/AppRun"
fi
echo "LM Studio: $APPRUN"

# app-menu entry with icon
ICON_DIR="$HOME/.local/share/icons"; mkdir -p "$ICON_DIR" "$HOME/.local/share/applications"
[ -f "$(dirname "$APPRUN")/lm-studio.png" ] && cp "$(dirname "$APPRUN")/lm-studio.png" "$ICON_DIR/lm-studio.png"
cat > "$HOME/.local/share/applications/lm-studio.desktop" <<EOF
[Desktop Entry]
Name=LM Studio
Comment=Chat with local LLMs (FYDP Stage 2 model)
Exec="$APPRUN" --no-sandbox %U
Icon=$ICON_DIR/lm-studio.png
Terminal=false
Type=Application
StartupWMClass=ai.elementlabs.lmstudio
Categories=Development;
EOF
echo "added LM Studio to the app menu"

# ---------------------------------------------------------------- 3. start and load
step "3. Start LM Studio and load the model"
if [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    echo "No desktop session: open LM Studio from the app menu, then Ctrl+L -> $MODEL_KEY -> Load."; exit 0
fi
if pgrep -f "$(dirname "$APPRUN")/lm-studio" >/dev/null; then
    echo "LM Studio is already running"
else
    echo "starting LM Studio ..."
    nohup "$APPRUN" --no-sandbox > /dev/null 2>&1 &
fi
echo -n "waiting for LM Studio "
for _ in $(seq 1 90); do [ -x "$LMS" ] && "$LMS" ls >/dev/null 2>&1 && break; echo -n "."; sleep 2; done; echo
if ! [ -x "$LMS" ]; then
    echo "LM Studio is still starting. When it is open: Ctrl+L -> $MODEL_KEY -> Load."; exit 0
fi

"$LMS" unload --all >/dev/null 2>&1 || true            # free RAM: only one 5 GB model at a time
LOAD_ARGS=(-y -c "$CTX")
[ "$GPU" != "auto" ] && LOAD_ARGS+=(--gpu "$GPU")
echo "loading $MODEL_KEY (context $CTX, GPU $GPU) ..."
if "$LMS" load "$MODEL_KEY" "${LOAD_ARGS[@]}"; then
    echo "model loaded"
elif [ "$GPU" != "off" ] && "$LMS" load "$MODEL_KEY" -y -c "$CTX" --gpu off; then
    echo "model loaded on the CPU (GPU offload did not work)"
else
    echo "Could not load it automatically. In LM Studio: Ctrl+L -> $MODEL_KEY -> Load."
fi

cat <<EOF

==================== Done ====================
In LM Studio: start a New Chat (Ctrl+N) and ask in Bangla.
Chat settings (right panel): temperature 0 to 0.3, repeat penalty 1.1, system prompt empty.
The prompt format "### নির্দেশ: ... ### উত্তর:" is built into the model file.
Next time just open LM Studio from the app menu (or run this script again to load the model).
Reminder: about a third of the model's facts were wrong in testing, so check its answers.
EOF

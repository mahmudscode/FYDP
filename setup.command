#!/usr/bin/env bash
# macOS: double-click this file (first time: right-click, Open). Runs setup.sh in this folder.
cd "$(dirname "$0")" && bash ./setup.sh "$@"
read -r -p "Press Enter to close..."

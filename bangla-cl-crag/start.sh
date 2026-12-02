#!/usr/bin/env bash
# Start the app. Settings and the API key come from .env (git-ignored); LM Studio must have the model loaded.
cd "$(dirname "$0")" && exec "${FYDP_PYTHON:-python3}" app.py

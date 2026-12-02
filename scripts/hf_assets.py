#!/usr/bin/env python3
"""Move the large files between this project and the private Hugging Face dataset repo.

    python scripts/hf_assets.py upload             # publish the large files (needs a write token)
    python scripts/hf_assets.py download all       # everything (about 25 GB)
    python scripts/hf_assets.py download app       # only what runs the RAG app (about 12 GB)

The repo mirrors the local folder layout, so a download puts every file where the code expects it.
"""
import sys
from pathlib import Path

HF_REPO = "mahmud1419/fydp-large-files"   # private dataset repo (user id is 1419, not 1919)
ROOT = Path(__file__).resolve().parent.parent

# Needed to run the RAG app: the writer model, the reranker, the corpus and its index.
APP = [
    "models/fydp-stage2-qwen3-gguf/**",
    "models/bge-reranker-v2-m3/**",
    "bangla-cl-crag/rag_corpus/passages/**",
    "bangla-cl-crag/rag_corpus/index/**",
    "bangla-cl-crag/rag_corpus/build/seen_keys.pkl",
]
# Everything else that is too large for GitHub.
REST = [
    "batc_train.jsonl",
    "data/**",
    "bangla-cl-crag/rag_corpus/raw/**",
    "docs/reference/**",
]
IGNORE = ["**/__pycache__/**", "**/.ipynb_checkpoints/**", "**/.DS_Store"]


def token():
    from huggingface_hub import get_token, login
    if not get_token():
        print("No Hugging Face token found. Create one at https://huggingface.co/settings/tokens "
              "(read for download, write for upload), then paste it below.")
        login()
    return get_token()


def upload():
    from huggingface_hub import HfApi
    api = HfApi(token=token())
    api.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)
    # resumable: safe to stop and run again
    api.upload_large_folder(repo_id=HF_REPO, repo_type="dataset", folder_path=str(ROOT),
                            allow_patterns=APP + REST, ignore_patterns=IGNORE)
    print("Upload finished: https://huggingface.co/datasets/" + HF_REPO)


def download(what):
    from huggingface_hub import snapshot_download
    patterns = APP if what == "app" else APP + REST
    snapshot_download(repo_id=HF_REPO, repo_type="dataset", local_dir=str(ROOT),
                      allow_patterns=patterns, token=token())
    print("Download finished into", ROOT)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "upload":
        upload()
    elif cmd == "download":
        download(sys.argv[2] if len(sys.argv) > 2 else "all")
    else:
        sys.exit(__doc__)

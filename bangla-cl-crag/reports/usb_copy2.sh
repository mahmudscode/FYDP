#!/bin/bash
S=/home/rashedul/project/FYDP; T=/run/media/rashedul/Ventoy/CRAG_FYDP
R="rsync -rt --no-perms --no-owner --no-group --modify-window=2 --partial --human-readable --info=progress2"
echo "== reranker ($(date +%H:%M:%S))"
$R --exclude '.cache/' "$S/models/bge-reranker-v2-m3/" "$T/models/bge-reranker-v2-m3/" || echo "RERANKER FAILED"
echo "== writer GGUF ($(date +%H:%M:%S))"
$R --exclude '.cache/' --exclude '.gitattributes' "$S/models/fydp-stage2-qwen3-gguf/" "$T/models/fydp-stage2-qwen3-gguf/" || echo "GGUF FAILED"
sync
echo "COPY2 FINISHED $(date +%H:%M:%S)"

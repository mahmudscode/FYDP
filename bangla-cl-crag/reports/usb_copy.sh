#!/bin/bash
# copies the project to the pendrive (exFAT): code + the corpus files the index uses + the two models the system needs. No keys (.env), no virtualenv, no raw data.
S=/home/rashedul/project/FYDP; T=/run/media/rashedul/Ventoy/CRAG_FYDP
R="rsync -rt --no-perms --no-owner --no-group --modify-window=2 --partial --human-readable --info=progress2"
echo "== 1/4 project folder ($(date +%H:%M:%S))"
$R --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '.env' --exclude '*.log' --exclude 'start.sh' \
   --exclude 'rag_corpus/raw/' --exclude 'rag_corpus/build/' --exclude 'rag_corpus/samples/' --exclude 'rag_corpus/logs/' --exclude 'rag_corpus/passages/bnwikisource_*' \
   "$S/bangla-cl-crag/" "$T/bangla-cl-crag/" || echo "STEP 1 FAILED"
echo "== 2/4 reranker model ($(date +%H:%M:%S))"
$R --exclude '.cache/' "$S/models/bge-reranker-v2-m3/" "$T/models/bge-reranker-v2-m3/" || echo "STEP 2 FAILED"
echo "== 3/4 writer GGUF ($(date +%H:%M:%S))"
$R --exclude '.cache/' --exclude '.gitattributes' "$S/models/fydp-stage2-qwen3-gguf/" "$T/models/fydp-stage2-qwen3-gguf/" || echo "STEP 3 FAILED"
echo "== 4/4 status log ($(date +%H:%M:%S))"
cp "$S/docs/STATUS.md" "$T/STATUS.md" || echo "STEP 4 FAILED"
sync
echo "COPY FINISHED $(date +%H:%M:%S)"

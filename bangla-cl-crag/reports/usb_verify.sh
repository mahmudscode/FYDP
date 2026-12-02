#!/bin/bash
S=/home/rashedul/project/FYDP; T=/run/media/rashedul/Ventoy/CRAG_FYDP
C="rsync -rcn --no-perms --no-owner --no-group --itemize-changes"
echo "== verify start $(date +%H:%M:%S)"
echo "-- project"; $C --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '.env' --exclude '*.log' --exclude 'start.sh' --exclude 'usb_*.sh' --exclude 'rag_corpus/raw/' --exclude 'rag_corpus/build/' --exclude 'rag_corpus/samples/' --exclude 'rag_corpus/logs/' --exclude 'rag_corpus/passages/bnwikisource_*' $S/bangla-cl-crag/ $T/bangla-cl-crag/
echo "-- reranker"; $C --exclude '.cache/' $S/models/bge-reranker-v2-m3/ $T/models/bge-reranker-v2-m3/
echo "-- writer"; $C --exclude '.cache/' --exclude '.gitattributes' $S/models/fydp-stage2-qwen3-gguf/ $T/models/fydp-stage2-qwen3-gguf/
echo "VERIFY FINISHED $(date +%H:%M:%S)"

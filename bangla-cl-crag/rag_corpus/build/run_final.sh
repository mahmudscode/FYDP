#!/usr/bin/env bash
cd "/home/rashedul/project/FYDP/bangla-cl-crag/rag_corpus/build"
echo "== textbooks start $(date +%T)"; /tmp/claude-1000/-home-rashedul-project-FYDP/956839f0-7013-4f94-b748-4e5622e58a79/scratchpad/ragenv/bin/python 03_textbooks.py > ../logs/03_textbooks.log 2>&1; echo "== textbooks exit $? $(date +%T)"; tail -16 ../logs/03_textbooks.log
echo "== manifest $(date +%T)"; python3 04_manifest.py > ../logs/04_manifest.log 2>&1; echo "== ALL DONE exit $? $(date +%T)"

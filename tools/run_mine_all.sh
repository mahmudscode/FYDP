#!/bin/sh
# mine all TiTuLM shard lists, 3 workers at a time (memory-bound); lists come from `split` of data/mined/shardlist.txt
ls data/mined/shards/list_0? | xargs -P3 -I{} sh -c 'n=$(basename {}); .venv/bin/python -I tools/mine_titulm.py data/mined/shards/$n.jsonl $(cat {}) > logs/mine_$n.log 2>&1'

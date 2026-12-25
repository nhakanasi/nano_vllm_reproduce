#!/bin/bash
# Step profile on Kaggle 2x T4: where one prefill step and one decode step spend their time,
# for 1 GPU, EP=2 over NCCL and EP=2 over ThunderEP (without and with prefill overlap).
# Run from the repo root:  bash scripts/kaggle_profile.sh 2>&1 | tee profile_results.txt
# Results: profile_results.txt (tables) and profile_{ep1,nccl,thunder_seq,thunder}.json (raw numbers).
#
# Workload: 64 requests x 1024 tokens in, 16 out. With EP=2 each rank gets 32 requests, so
# prefill runs 4 steps of 8192 tokens per rank (1 GPU: 8 steps of 8192) and decode runs
# 32 sequences per rank (1 GPU: 64), the same per-GPU shapes as the earlier benchmark.
set -u
MODEL=${MODEL:-/tmp/granite-3.1-3b-a800m-instruct}   # not /kaggle/working: kept out of the saved output
COMMON="--model $MODEL --dtype float16 --num-seqs 64 --input-len 1024 --output-len 16"

nvidia-smi --query-gpu=name,clocks.max.sm,memory.total --format=csv
pip install -q "transformers>=4.47" safetensors huggingface_hub xxhash 2>&1 | tail -1
[ -d "$MODEL" ] || python -c "
from huggingface_hub import snapshot_download
snapshot_download('ibm-granite/granite-3.1-3b-a800m-instruct', local_dir='$MODEL',
                  allow_patterns=['*.json', '*.safetensors', '*.txt'])"

python bench_ep.py profile $COMMON --ep 1 --prof-out profile_ep1.json
python bench_ep.py profile $COMMON --ep 2 --ep-comm nccl --prof-out profile_nccl.json
python bench_ep.py profile $COMMON --ep 2 --ep-comm thunderep --thunderep-no-overlap --prof-out profile_thunder_seq.json
python bench_ep.py profile $COMMON --ep 2 --ep-comm thunderep --prof-out profile_thunder.json

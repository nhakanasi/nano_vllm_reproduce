#!/bin/bash
# Expert-parallel benchmark on Kaggle 2x T4: NCCL vs ThunderEP (arXiv 2609.40093).
# Run from the repo root in a Kaggle notebook cell:  !bash scripts/kaggle_ep.sh 2>&1 | tee ep_results.txt
# Results: ep_results.txt (log) and ep_bench.csv (one row per end-to-end run).
set -u
MODEL=${MODEL:-/tmp/granite-3.1-3b-a800m-instruct}   # not /kaggle/working: kept out of the saved output
COMMON="--model $MODEL --dtype float16"   # T4 has no bf16

echo "=== 0. Hardware: can the two T4s reach each other directly? ==="
# ThunderEP assumes no P2P. If this prints True, NCCL already copies GPU to GPU and the
# comparison is against a stronger baseline than the paper's.
nvidia-smi --query-gpu=name,pci.bus_id,memory.total --format=csv
nvidia-smi topo -m
python - <<'EOF'
import torch
print("peer access 0->1:", torch.cuda.can_device_access_peer(0, 1))
EOF
df -h /dev/shm   # ThunderEP stages through POSIX shared memory (~0.5 GB at the defaults below)

echo "=== 1. Setup ==="
pip install -q "transformers>=4.47" safetensors huggingface_hub xxhash pytest 2>&1 | tail -1
[ -d "$MODEL" ] || python -c "
from huggingface_hub import snapshot_download
snapshot_download('ibm-granite/granite-3.1-3b-a800m-instruct', local_dir='$MODEL',
                  allow_patterns=['*.json', '*.safetensors', '*.txt'])"

echo "=== 2. Unit tests ==="
python -m pytest -q tests/test_fused_moe.py tests/test_thunderep.py

echo "=== 3. Accuracy: greedy tokens vs Hugging Face, 1 GPU and EP=2 ==="
python bench_ep.py hf-ref $COMMON --out ref_fp16.json --output-len 64
python bench_ep.py check $COMMON --ref ref_fp16.json --output-len 64 --save cand_ep1.json
python bench_ep.py check $COMMON --ref ref_fp16.json --output-len 64 --ep 2 --ep-comm nccl --save cand_nccl.json
python bench_ep.py check $COMMON --ref ref_fp16.json --output-len 64 --ep 2 --ep-comm thunderep --save cand_thunder.json
python bench_ep.py margin $COMMON --ref ref_fp16.json --cand cand_thunder.json

if [ -z "${QUICK:-}" ]; then   # QUICK=1 skips the transport checks (sections 4-5)
echo "=== 4. NCCL transport actually used (look for 'via P2P' or 'via SHM') ==="
NCCL_DEBUG=INFO python bench_ep.py comm $COMMON --ep 2 --ep-comm nccl --comm-tokens 8 --iters 5 2>&1 | grep -E "via |Channel 00" | head -4

echo "=== 5. Collectives alone (paper Sec. 5.2) ==="
python bench_ep.py comm $COMMON --ep 2 --ep-comm nccl
python bench_ep.py comm $COMMON --ep 2 --ep-comm thunderep

fi

echo "=== 6. End-to-end: prefill-heavy and decode-heavy, 1 GPU / NCCL / ThunderEP without and with prefill overlap ==="
for shape in "24 1024 32" "64 256 256"; do
  set -- $shape
  for cfg in "--ep 1" "--ep 2 --ep-comm nccl" "--ep 2 --ep-comm thunderep --thunderep-no-overlap" "--ep 2 --ep-comm thunderep"; do
    python bench_ep.py bench $COMMON $cfg --num-seqs $1 --input-len $2 --output-len $3 --csv ep_bench.csv
  done
done
cat ep_bench.csv

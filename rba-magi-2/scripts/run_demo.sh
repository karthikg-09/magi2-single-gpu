#!/usr/bin/env bash
# Generate the demo batch in assets/demo_samples.json with a single model load.
#
#   bash scripts/run_demo.sh
#   KERNEL_BACKEND=b300 bash scripts/run_demo.sh
#   KERNEL_BACKEND=pro6000 QUANT_MODE=nvfp4 bash scripts/run_demo.sh
#   GPUS=1 KERNEL_BACKEND=pro6000 DRAM_MODE=in_memory bash scripts/run_demo.sh
#   GPUS=1 KERNEL_BACKEND=pro6000 DRAM_MODE=nvme_64g bash scripts/run_demo.sh
#   GPUS=4 KERNEL_BACKEND=hopper HOPPER_TIER=fp8_4g bash scripts/run_demo.sh
#   GPUS=2 KERNEL_BACKEND=hopper HOPPER_TIER=w4_2g bash scripts/run_demo.sh
#   GPUS=1 KERNEL_BACKEND=hopper HOPPER_TIER=extreme_1g bash scripts/run_demo.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUTPUT_DIR=${OUTPUT_DIR:-output/demo}
SEED=${SEED:-42}
SAMPLES=${SAMPLES:-assets/demo_samples.json}
RESOLUTION=${RESOLUTION:-720p}
FPS=${FPS:-25}
KERNEL_BACKEND=${KERNEL_BACKEND:-${MAGI2_KERNEL_BACKEND:-auto}}
DRAM_MODE=${DRAM_MODE:-${MAGI2_DRAM_MODE:-auto}}
QUANT_MODE=${QUANT_MODE:-${MAGI2_QUANT_MODE:-auto}}
HOPPER_TIER=${HOPPER_TIER:-${MAGI2_LOWGPU_TIER:-auto}}
SPARSE_MODE=${SPARSE_MODE:-${MAGI2_SPARSE_MODE:-auto}}

export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}

if [ -z "${GPUS:-}" ]; then
    GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
    [ "$GPUS" -eq 0 ] && GPUS=8
fi

echo "[demo] $(date +%T) gpus=$GPUS backend=$KERNEL_BACKEND dram_mode=$DRAM_MODE quant=$QUANT_MODE hopper_tier=$HOPPER_TIER sparse=$SPARSE_MODE resolution=$RESOLUTION fps=$FPS samples=$SAMPLES"

exec torchrun --nnodes=1 --nproc_per_node="$GPUS" --rdzv-backend=c10d \
    --rdzv-endpoint="localhost:${MASTER_PORT:-29500}" \
    inference/pipeline/entry.py \
    --kernel-backend "$KERNEL_BACKEND" \
    --dram-mode "$DRAM_MODE" \
    --quant "$QUANT_MODE" \
    --hopper-tier "$HOPPER_TIER" \
    --sparse "$SPARSE_MODE" \
    --resolution "$RESOLUTION" --fps "$FPS" --seed "$SEED" --samples "$SAMPLES" --output "$OUTPUT_DIR"

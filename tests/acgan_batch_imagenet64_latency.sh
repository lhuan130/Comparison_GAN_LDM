#!/bin/bash

cd /scratch/lhuan130/Comparison_GAN_LDM/
cd PyTorch-StudioGAN

# The training script saves runs under ../results/reacgan_tiny/checkpoints/.
# Benchmark the newest run unless CKPT_DIR is supplied by the caller.
CKPT_DIR="${CKPT_DIR:-$(ls -dt ../results/reacgan_tiny/checkpoints/*/ 2>/dev/null | head -n 1)}"
CKPT_DIR="${CKPT_DIR%/}"

if [ -z "$CKPT_DIR" ] || [ ! -d "$CKPT_DIR" ]; then
    echo "No checkpoint directory found under ../results/reacgan_tiny/checkpoints/" >&2
    exit 1
fi

echo "Benchmarking checkpoint: $CKPT_DIR"

../.venv/bin/python src/benchmark_latency.py \
    -cfg src/configs/Tiny_ImageNet/ReACGAN.yaml \
    -ckpt "$CKPT_DIR" \
    -data ../data_in64/TINY_ILSVRC2012 \
    -save ../results/reacgan_tiny_latency

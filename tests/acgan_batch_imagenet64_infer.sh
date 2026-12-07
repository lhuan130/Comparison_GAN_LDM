#!/bin/bash

cd /scratch/lhuan130/Comparison_GAN_LDM/
cd PyTorch-StudioGAN

# The training script saves runs under ../results/reacgan_tiny/checkpoints/.
# Evaluate the newest run unless CKPT_DIR is supplied by the caller.
CKPT_DIR="${CKPT_DIR:-$(ls -dt ../results/reacgan_tiny/checkpoints/*/ 2>/dev/null | head -n 1)}"
CKPT_DIR="${CKPT_DIR%/}"

if [ -z "$CKPT_DIR" ] || [ ! -d "$CKPT_DIR" ]; then
    echo "No checkpoint directory found under ../results/reacgan_tiny/checkpoints/" >&2
    exit 1
fi

echo "Evaluating checkpoint: $CKPT_DIR"

../.venv/bin/python src/main.py \
    -cfg src/configs/Tiny_ImageNet/ReACGAN.yaml \
    -ckpt "$CKPT_DIR" \
    -data ../data_in64/TINY_ILSVRC2012 \
    -save ../results/reacgan_tiny_infer \
    -metrics is fid prdc \
    -ref "valid" \
    --num_eval 1 \
    -mpc \
    --pre_resizer "lanczos" \
    --post_resizer "friendly" \
    --eval_backbone "InceptionV3_tf" \
    -sf -sf_num 64

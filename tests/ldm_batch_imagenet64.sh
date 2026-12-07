#!/bin/bash

cd /scratch/lhuan130/Comparison_GAN_LDM

# Use a local AutoencoderKL checkpoint when supplied; otherwise download
# the standard SD VAE once and let diffusers cache it.
if [ -n "${VAE_CKPT:-}" ]; then
    VAE_ARGS=(--vae-ckpt "$VAE_CKPT")
else
    VAE_ARGS=(--vae-model "${VAE_MODEL:-stabilityai/sd-vae-ft-mse}")
fi

.venv/bin/python ldm/ldm_complete_imagenet64.py \
    --stage all \
    --data-root ./data_in64/TINY_ILSVRC2012 \
    --outdir runs/imagenet64_ldm \
    "${VAE_ARGS[@]}" \
    --image-size 64 \
    --num-classes 200 \
    --batch-size 128 \
    --encode-batch-size 64 \
    --epochs 100 \
    --lr 1e-4 \
    --num-workers 8 \
    --amp bf16 \
    --resume \
    --sample-classes 16 \
    --samples-per-class 4

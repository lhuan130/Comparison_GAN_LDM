#!/bin/bash

#SBATCH -N 1
#SBATCH -c 8
#SBATCH -G a100.20gb:1
#SBATCH -t 0-2:15
#SBATCH --mail-type=ALL
#SBATCH --mail-user="lhuan130@asu.edu"


cd /scratch/lhuan130/Comparison_GAN_LDM

mkdir -p benchmark

#gpu benchmarking
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > benchmark/ldm_imagenet64_train_${SLURM_JOB_ID}.csv &
SMI_PID=$!
cleanup() {
    if [ -n "$SMI_PID" ]; then
        kill "$SMI_PID" 2>/dev/null
        wait "$SMI_PID" 2>/dev/null
    fi
}
trap cleanup EXIT

# Use a local AutoencoderKL checkpoint when supplied; otherwise download
# the standard SD VAE once and let diffusers cache it.
if [ -n "${VAE_CKPT:-}" ]; then
    VAE_ARGS=(--vae-ckpt "$VAE_CKPT")
else
    VAE_ARGS=(--vae-model "${VAE_MODEL:-stabilityai/sd-vae-ft-mse}")
fi

#job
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

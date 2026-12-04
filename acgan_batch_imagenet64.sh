#!/bin/bash

#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 0-1:30
#SBATCH -G a100.20gb:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user="lhuan130@asu.edu"

cd /scratch/lhuan130/Comparison_GAN_LDM/PyTorch-StudioGAN/

#gpu benchmarking
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > benchmark/acgan_imagenet64_train_${SLURM_JOB_ID}.csv &
SMI_PID=$!
cleanup() {
    if [ -n "$SMI_PID" ]; then
        kill "$SMI_PID" 2>/dev/null
        wait "$SMI_PID" 2>/dev/null
    fi
}
trap cleanup EXIT

#job
../.venv/bin/python src/main.py -t -hdf5 -l -metrics is fid prdc -ref "train" -cfg src/configs/Tiny_ImageNet/ReACGAN.yaml -data ../data_in64/TINY_ILSVRC2012 -save ../results/reacgan_tiny -mpc --pre_resizer "lanczos" --post_resizer "friendly" --eval_backbone "InceptionV3_tf"

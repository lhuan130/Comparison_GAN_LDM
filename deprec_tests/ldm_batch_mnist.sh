#!/bin/bash

#SBATCH -N 1
#SBATCH -c 4
#SBATCH -G a100.20gb:1
#SBATCH -t 0-0:45
#SBATCH --mail-type=ALL
#SBATCH --mail-user="lhuan130@asu.edu"


cd /scratch/lhuan130/Comparison_GAN_LDM

#gpu benchmarking
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > benchmark/ldm_mnist_train_${SLURM_JOB_ID}.csv &
SMI_PID=$!
cleanup() {
    if [ -n "$SMI_PID" ]; then
        kill "$SMI_PID" 2>/dev/null
        wait "$SMI_PID" 2>/dev/null
    fi
}
trap cleanup EXIT

#job
.venv/bin/python ldm/ldm_complete_mnist.py --stage all --outdir runs/mnist_ldm

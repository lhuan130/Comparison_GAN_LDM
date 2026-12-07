#!/bin/bash

#SBATCH -N 1
#SBATCH -c 4
#SBATCH -G a100.20gb:1
#SBATCH -t 0-0:20
#SBATCH --mail-type=ALL
#SBATCH --mail-user="lhuan130@asu.edu"


cd /scratch/lhuan130/Comparison_GAN_LDM

#gpu benchmarking
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > benchmark/acgan_mnist_infer_${SLURM_JOB_ID}.csv &
SMI_PID=$!
cleanup() {
    if [ -n "$SMI_PID" ]; then
        kill "$SMI_PID" 2>/dev/null
        wait "$SMI_PID" 2>/dev/null
    fi
}
trap cleanup EXIT

#job
.venv/bin/python gan/acgan_mnist_performance_test.py --checkpoint outputs/acgan_epoch50.pt --data-root ./data --outdir outputs/acgan_perf


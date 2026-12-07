#!/bin/bash

#SBATCH -N 1
#SBATCH -c 4
#SBATCH -G a100.20gb:1
#SBATCH -t 0-0:20
#SBATCH --mail-type=ALL
#SBATCH --mail-user="lhuan130@asu.edu"


cd /scratch/lhuan130/Comparison_GAN_LDM

#gpu benchmarking
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > benchmark/ldm_mnist_infer_${SLURM_JOB_ID}.csv &
SMI_PID=$!
cleanup() {
    if [ -n "$SMI_PID" ]; then
        kill "$SMI_PID" 2>/dev/null
        wait "$SMI_PID" 2>/dev/null
    fi
}
trap cleanup EXIT

#job
.venv/bin/python ldm/ldm_mnist_performance_test.py --checkpoint runs/mnist_ldm/ldm_mnist.pt --latents runs/mnist_ldm/latents_mnist.pt --outdir runs/mnist_ldm/perf


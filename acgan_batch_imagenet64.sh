#!/bin/bash

#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 0-1:30
#SBATCH -G a100.20gb:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user="lhuan130@asu.edu"

cd /scratch/lhuan130/Comparison_GAN_LDM/PyTorch-StudioGAN/

#job
../.venv/bin/python src/main.py -t -hdf5 -l -metrics is fid prdc -ref "train" -cfg src/configs/Tiny_ImageNet/ReACGAN.yaml -data ../data_in64 -save ../results/reacgan_tiny -mpc --pre_resizer "lanczos" --post_resizer "friendly" --eval_backbone "InceptionV3_tf"

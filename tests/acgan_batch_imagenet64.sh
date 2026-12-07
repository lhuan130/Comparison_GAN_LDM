#!/bin/bash

cd /scratch/lhuan130/Comparison_GAN_LDM/PyTorch-StudioGAN/

../.venv/bin/python src/main.py -t -hdf5 -l -metrics is fid prdc -ref "train" -cfg src/configs/Tiny_ImageNet/ReACGAN.yaml -data ../data_in64/TINY_ILSVRC2012 -save ../results/reacgan_tiny -mpc --pre_resizer "lanczos" --post_resizer "friendly" --eval_backbone "InceptionV3_tf"

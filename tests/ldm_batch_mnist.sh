#!/bin/bash

cd /scratch/lhuan130/Comparison_GAN_LDM

.venv/bin/python ldm/ldm_complete_mnist.py --stage all --outdir runs/mnist_ldm

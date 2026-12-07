#!/bin/bash

cd /scratch/lhuan130/Comparison_GAN_LDM

.venv/bin/python ldm/ldm_mnist_performance_test.py --checkpoint runs/mnist_ldm/ldm_mnist.pt --latents runs/mnist_ldm/latents_mnist.pt --outdir runs/mnist_ldm/perf

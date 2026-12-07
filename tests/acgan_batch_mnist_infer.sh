#!/bin/bash

cd /scratch/lhuan130/Comparison_GAN_LDM

.venv/bin/python gan/acgan_mnist_performance_test.py --checkpoint outputs/acgan_epoch50.pt --data-root ./data --outdir outputs/acgan_perf

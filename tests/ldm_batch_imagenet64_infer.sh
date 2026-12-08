#!/bin/bash

cd /scratch/lhuan130/Comparison_GAN_LDM

.venv/bin/python ldm/ldm_imagenet64_performance_test.py \
    --checkpoint runs/imagenet64_ldm/ldm_imagenet64.pt \
    --latents runs/imagenet64_ldm/latents_imagenet64.pt \
    --data-root ./data_in64/TINY_ILSVRC2012 \
    --outdir runs/imagenet64_ldm/perf

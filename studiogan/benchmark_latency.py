"""Generator latency benchmark for a trained StudioGAN model (ReACGAN/BigGAN).

NOTE: this file belongs in the StudioGAN repository, not here. Copy it to
``PyTorch-StudioGAN/src/benchmark_latency.py`` and run it from inside that
repository::

    cd PyTorch-StudioGAN
    python src/benchmark_latency.py \
        -cfg src/configs/Tiny_ImageNet/ReACGAN.yaml \
        -ckpt ../results/reacgan_tiny/checkpoints/<run_name> \
        -data ../data_in64/TINY_ILSVRC2012 \
        -save ../results/reacgan_tiny

It mirrors the loading flow of ``src/main.py`` / ``src/loader.py`` (config ->
``models.model.load_generator_discriminator`` -> ``utils.ckpt.load_StudioGAN_ckpts``)
and then times ``utils.sample.generate_images`` at several batch sizes, matching
the LDM latency harness in ``ldm/ldm_imagenet64_performance_test.py``.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

import config
import models.model as model
import utils.ckpt as ckpt
import utils.log as log
import utils.misc as misc
import utils.sample as sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Latency benchmark for a trained StudioGAN generator.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-cfg", "--cfg_file", type=str, required=True)
    parser.add_argument("-ckpt", "--ckpt_dir", type=str, required=True,
                        help="Directory containing model=G-*-weights-step=*.pth.")
    parser.add_argument("-data", "--data_dir", type=str, default=None)
    parser.add_argument("-save", "--save_dir", type=str, default="./")
    parser.add_argument("--load_best", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch-sizes", type=str, default="1,16,64,128,256")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--truncation-factor", type=float, default=-1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def main() -> None:
    args = parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    # ---- 1. Load config (mirrors src/main.py) -------------------------------
    cfgs = config.Configurations(args.cfg_file)
    cfgs.update_cfgs(
        {
            "cfg_file": args.cfg_file,
            "data_dir": args.data_dir,
            "save_dir": args.save_dir,
            "ckpt_dir": args.ckpt_dir,
            "train": False,
            "load_best": args.load_best,
            "eval_metrics": ["none"],
            "num_workers": 0,
            "mixed_precision": False,
            "truncation_factor": args.truncation_factor,
            "seed": args.seed,
        },
        super="RUN",
    )
    cfgs.check_compatability()

    # ---- 2. Build the generator (mirrors src/loader.py) ---------------------
    logger = log.make_logger(cfgs.RUN.save_dir, "latency_benchmark", None)
    misc.fix_seed(cfgs.RUN.seed)

    (Gen, Gen_mapping, Gen_synthesis, Dis, Gen_ema,
     Gen_ema_mapping, Gen_ema_synthesis, ema) = (
        model.load_generator_discriminator(
            DATA=cfgs.DATA,
            OPTIMIZATION=cfgs.OPTIMIZATION,
            MODEL=cfgs.MODEL,
            STYLEGAN=cfgs.STYLEGAN,
            MODULES=cfgs.MODULES,
            RUN=cfgs.RUN,
            device=args.device,
            logger=logger,
        )
    )

    # ---- 3. Load the generator checkpoint -----------------------------------
    cfgs.define_optimizer(Gen, Dis)
    ckpt.load_StudioGAN_ckpts(
        ckpt_dir=cfgs.RUN.ckpt_dir,
        load_best=args.load_best,
        Gen=Gen,
        Dis=Dis,
        g_optimizer=cfgs.OPTIMIZATION.g_optimizer,
        d_optimizer=cfgs.OPTIMIZATION.d_optimizer,
        run_name="latency_benchmark",
        apply_g_ema=cfgs.MODEL.apply_g_ema,
        Gen_ema=Gen_ema,
        ema=ema,
        is_train=False,
        RUN=cfgs.RUN,
        logger=logger,
        global_rank=args.device,
        device=args.device,
        cfg_file=cfgs.RUN.cfg_file,
    )

    Gen.eval()

    # ---- 4. Benchmark generate_images ---------------------------------------
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    results = []
    for batch_size in batch_sizes:
        call = lambda: sample.generate_images(  # noqa: E731
            z_prior=cfgs.MODEL.z_prior,
            truncation_factor=args.truncation_factor,
            batch_size=batch_size,
            z_dim=cfgs.MODEL.z_dim,
            num_classes=cfgs.DATA.num_classes,
            y_sampler="totally_random",
            radius="N/A",
            generator=Gen,
            discriminator=None,
            is_train=False,
            LOSS=cfgs.LOSS,
            RUN=cfgs.RUN,
            MODEL=cfgs.MODEL,
            is_stylegan=cfgs.MODEL.backbone in ["stylegan2", "stylegan3"],
            generator_mapping=None,
            generator_synthesis=None,
            style_mixing_p=0.0,
            stylegan_update_emas=False,
            device=device,
            cal_trsp_cost=False,
        )

        for _ in range(args.warmup):
            call()
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()
        for _ in range(args.iters):
            call()
        sync(device)
        elapsed = time.perf_counter() - start

        row = {
            "batch_size": batch_size,
            "iterations": args.iters,
            "ms_per_batch": 1000.0 * elapsed / args.iters,
            "ms_per_image": 1000.0 * elapsed / (args.iters * batch_size),
            "images_per_second": args.iters * batch_size / max(elapsed, 1e-12),
        }
        if device.type == "cuda":
            row["peak_cuda_memory_mb"] = (
                torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            )
        results.append(row)
        print(
            f"batch {batch_size:4d} | {row['ms_per_image']:8.3f} ms/image | "
            f"{row['images_per_second']:10.1f} images/s"
        )

    report = {
        "model": "ReACGAN (StudioGAN BigGAN generator)",
        "cfg_file": args.cfg_file,
        "ckpt_dir": args.ckpt_dir,
        "device": str(device),
        "z_dim": int(cfgs.MODEL.z_dim),
        "num_classes": int(cfgs.DATA.num_classes),
        "truncation_factor": args.truncation_factor,
        "latency": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

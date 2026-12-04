"""Inference / performance test for a trained MNIST latent diffusion model.

This evaluates a checkpoint written by ``ldm_complete_mnist.py``. It is
self-contained: the VAE, UNet, scheduler config, and latent normalization
statistics are all read from ``ldm_mnist.pt``.

What it measures
----------------
1. Denoising loss on held-out MNIST test latents at selected timesteps
   (epsilon-prediction MSE and MAE).
2. Latent-space Fréchet distance between generated and real test latents.
   This is a lightweight distribution-distance proxy, not Inception FID.
3. Diversity of generated latents (mean pairwise L2 distance).
4. End-to-end sampling speed, plus separate UNet-step and VAE-decode latency.
5. A generated sample grid.

Example
-------
    python ldm/ldm_performance_test.py \
        --checkpoint runs/mnist_ldm/ldm_mnist.pt \
        --latents runs/mnist_ldm/latents_mnist.pt \
        --outdir runs/mnist_ldm/perf
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image
from tqdm.auto import tqdm

from diffusers import DDPMScheduler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ldm_complete_mnist import (  # noqa: E402
    LATENT_SIZE,
    NULL_CLASS,
    NUM_CLASSES,
    UNET_SIZE,
    crop_latents,
    load_ldm,
    pad_latents,
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def save_json(path: Path, payload: dict) -> None:
    def convert(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        if isinstance(value, torch.Tensor):
            return value.tolist()
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(convert(payload), fh, indent=2)


def parse_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


# ---------------------------------------------------------------------------
# Test latents
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_test_latents(
    vae,
    root: str,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    transform = transforms.ToTensor()
    dataset = datasets.MNIST(root=root, train=False, download=True, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    latents = []
    labels = []
    vae.eval()
    for images, targets in tqdm(loader, desc="encode MNIST test", leave=False):
        mu, _ = vae.encode(images.to(device, non_blocking=True))
        latents.append(((mu.cpu() - mean.cpu()) / std.cpu()))
        labels.append(targets)
    return torch.cat(latents), torch.cat(labels)


def load_test_latents(
    checkpoint: dict,
    vae,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if args.latents.exists():
        cached = torch.load(args.latents, map_location="cpu")
        z_test = cached["z_test"]
        y_test = cached["y_test"]
        if int(cached["latent_channels"]) != vae.latent_channels:
            raise ValueError(
                "Latent cache channel count does not match the VAE in the LDM "
                "checkpoint. Re-run --stage encode with this checkpoint's VAE."
            )
        print(f"[latents] loaded cache {args.latents} | {tuple(z_test.shape)}")
        return z_test, y_test

    mean = checkpoint["latent_mean"]
    std = checkpoint["latent_std"]
    print(f"[latents] cache not found; encoding test set from {args.data_root}")
    return encode_test_latents(
        vae,
        args.data_root,
        mean,
        std,
        device,
        args.batch_size,
        args.num_workers,
    )


# ---------------------------------------------------------------------------
# Denoising performance
# ---------------------------------------------------------------------------
@torch.no_grad()
def denoising_metrics(
    unet,
    scheduler: DDPMScheduler,
    latents: torch.Tensor,
    labels: torch.Tensor,
    timesteps: list[int],
    device: torch.device,
    batch_size: int,
) -> list[dict]:
    unet.eval()
    rows = []
    for timestep in timesteps:
        mse_sum = 0.0
        mae_sum = 0.0
        count = 0
        for start in range(0, latents.size(0), batch_size):
            z = pad_latents(latents[start : start + batch_size].to(device))
            y = labels[start : start + batch_size].to(device)
            noise = torch.randn_like(z)
            t = torch.full((z.size(0),), timestep, dtype=torch.long, device=device)
            noisy = scheduler.add_noise(z, noise, t)
            prediction = unet(noisy, t, class_labels=y).sample
            mse_sum += F.mse_loss(prediction, noise, reduction="sum").item()
            mae_sum += F.l1_loss(prediction, noise, reduction="sum").item()
            count += noise.numel()
        rows.append(
            {
                "timestep": int(timestep),
                "mse": mse_sum / max(count, 1),
                "mae": mae_sum / max(count, 1),
                "elements": count,
            }
        )
        print(
            f"[denoise] t={timestep:3d} | "
            f"mse {rows[-1]['mse']:.4f} | mae {rows[-1]['mae']:.4f}"
        )
    return rows


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_codes(
    unet,
    scheduler,
    vae,
    mean: torch.Tensor,
    std: torch.Tensor,
    labels: torch.Tensor,
    guidance_scale: float,
    device: torch.device,
    decode: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run DDIM sampling and return (normalized latents, decoded images)."""
    batch = labels.size(0)
    latents = (
        torch.randn(
            batch,
            vae.latent_channels,
            UNET_SIZE,
            UNET_SIZE,
            device=device,
        )
        * scheduler.init_noise_sigma
    )
    null_labels = torch.full_like(labels, NULL_CLASS)

    for timestep in scheduler.timesteps:
        if guidance_scale > 0.0:
            model_input = torch.cat([latents, latents], dim=0)
            model_labels = torch.cat([labels, null_labels], dim=0)
        else:
            model_input = latents
            model_labels = labels

        noise_pred = unet(model_input, timestep, class_labels=model_labels).sample
        if guidance_scale > 0.0:
            noise_uncond, noise_cond = noise_pred.chunk(2, dim=0)
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

        latents = scheduler.step(noise_pred, timestep, latents).prev_sample

    latents = crop_latents(latents)
    images = None
    if decode:
        images = vae.decode(latents * std + mean).clamp(0.0, 1.0)
    return latents, images


@torch.no_grad()
def generate_quality_set(
    unet,
    scheduler,
    vae,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    samples_per_class: int,
    batch_size: int,
    guidance_scale: float,
) -> torch.Tensor:
    chunks = []
    for label in range(NUM_CLASSES):
        remaining = samples_per_class
        progress = tqdm(
            total=samples_per_class,
            desc=f"sample class {label}",
            leave=False,
        )
        while remaining > 0:
            batch = min(batch_size, remaining)
            labels = torch.full((batch,), label, dtype=torch.long, device=device)
            latents, _ = sample_codes(
                unet,
                scheduler,
                vae,
                mean,
                std,
                labels,
                guidance_scale,
                device,
                decode=False,
            )
            chunks.append(latents.cpu())
            remaining -= batch
            progress.update(batch)
        progress.close()
    return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# Distribution metrics
# ---------------------------------------------------------------------------
def covariance(features: torch.Tensor) -> torch.Tensor:
    features = features.double()
    centered = features - features.mean(dim=0, keepdim=True)
    return centered.t().matmul(centered) / max(features.size(0) - 1, 1)


def frechet_distance(real: torch.Tensor, fake: torch.Tensor) -> float:
    if real.size(0) < 2 or fake.size(0) < 2:
        return float("nan")

    real = real.reshape(real.size(0), -1).double()
    fake = fake.reshape(fake.size(0), -1).double()
    mu_real = real.mean(dim=0)
    mu_fake = fake.mean(dim=0)
    cov_real = covariance(real)
    cov_fake = covariance(fake)

    eigenvalues = torch.linalg.eigvals(cov_real.matmul(cov_fake)).real.clamp_min(0)
    covmean_trace = eigenvalues.sqrt().sum()
    value = (
        (mu_real - mu_fake).pow(2).sum()
        + torch.trace(cov_real)
        + torch.trace(cov_fake)
        - 2.0 * covmean_trace
    )
    return float(value.clamp_min(0).item())


def mean_pairwise_distance(latents: torch.Tensor, max_samples: int) -> float:
    count = min(latents.size(0), max_samples)
    if count < 2:
        return float("nan")
    # Evenly spaced indices avoid measuring only the first few classes.
    indices = torch.linspace(0, latents.size(0) - 1, steps=count).long()
    flat = latents[indices].reshape(count, -1).float()
    distances = torch.cdist(flat, flat)
    upper = distances[
        torch.triu_indices(count, count, offset=1)[0],
        torch.triu_indices(count, count, offset=1)[1],
    ]
    return float(upper.mean().item())


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------
@torch.no_grad()
def benchmark_sampling(
    unet,
    scheduler,
    vae,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    batch_sizes: list[int],
    guidance_scale: float,
    warmup: int,
    iterations: int,
) -> list[dict]:
    results = []
    for batch_size in batch_sizes:
        labels = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)
        for _ in range(warmup):
            sample_codes(
                unet,
                scheduler,
                vae,
                mean,
                std,
                labels,
                guidance_scale,
                device,
                decode=True,
            )
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()
        for _ in range(iterations):
            sample_codes(
                unet,
                scheduler,
                vae,
                mean,
                std,
                labels,
                guidance_scale,
                device,
                decode=True,
            )
        sync(device)
        elapsed = time.perf_counter() - start

        result = {
            "batch_size": batch_size,
            "iterations": iterations,
            "steps": int(len(scheduler.timesteps)),
            "ms_per_batch": 1000.0 * elapsed / iterations,
            "ms_per_image": 1000.0 * elapsed / (iterations * batch_size),
            "images_per_second": iterations * batch_size / max(elapsed, 1e-12),
        }
        if device.type == "cuda":
            result["peak_cuda_memory_mb"] = (
                torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            )
        results.append(result)
    return results


@torch.no_grad()
def benchmark_unet_step(
    unet,
    device: torch.device,
    batch_size: int,
    latent_channels: int,
    warmup: int,
    iterations: int,
) -> dict:
    x = torch.randn(
        batch_size, latent_channels, UNET_SIZE, UNET_SIZE, device=device
    )
    t = torch.full((batch_size,), 500, dtype=torch.long, device=device)
    y = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)

    for _ in range(warmup):
        unet(x, t, class_labels=y)
    sync(device)
    start = time.perf_counter()
    for _ in range(iterations):
        unet(x, t, class_labels=y)
    sync(device)
    elapsed = time.perf_counter() - start
    return {
        "batch_size": batch_size,
        "iterations": iterations,
        "ms_per_batch": 1000.0 * elapsed / iterations,
        "ms_per_image": 1000.0 * elapsed / (iterations * batch_size),
        "images_per_second": iterations * batch_size / max(elapsed, 1e-12),
    }


@torch.no_grad()
def benchmark_vae_decode(
    vae, device: torch.device, batch_size: int, warmup: int, iterations: int
) -> dict:
    z = torch.randn(batch_size, vae.latent_channels, LATENT_SIZE, LATENT_SIZE, device=device)
    for _ in range(warmup):
        vae.decode(z)
    sync(device)
    start = time.perf_counter()
    for _ in range(iterations):
        vae.decode(z)
    sync(device)
    elapsed = time.perf_counter() - start
    return {
        "batch_size": batch_size,
        "iterations": iterations,
        "ms_per_batch": 1000.0 * elapsed / iterations,
        "ms_per_image": 1000.0 * elapsed / (iterations * batch_size),
        "images_per_second": iterations * batch_size / max(elapsed, 1e-12),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Performance test for a trained MNIST LDM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/mnist_ldm/ldm_mnist.pt"),
    )
    parser.add_argument(
        "--latents",
        type=Path,
        default=Path("runs/mnist_ldm/latents_mnist.pt"),
        help="Optional cached test latents; encoded on demand if absent.",
    )
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--outdir", type=Path, default=Path("runs/mnist_ldm/perf"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument(
        "--eval-samples",
        type=int,
        default=2048,
        help="Held-out test latents used for denoising loss.",
    )
    parser.add_argument(
        "--denoise-timesteps",
        type=str,
        default="0,100,200,300,400,500,600,700,800,900",
    )

    parser.add_argument("--samples-per-class", type=int, default=128)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--grid-per-class", type=int, default=8)
    parser.add_argument("--fd-samples", type=int, default=2048)
    parser.add_argument("--diversity-samples", type=int, default=512)

    parser.add_argument(
        "--benchmark-batches",
        type=str,
        default="1,16,64",
        help="Comma-separated batch sizes for end-to-end sampling.",
    )
    parser.add_argument("--benchmark-warmup", type=int, default=1)
    parser.add_argument("--benchmark-iters", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.eval_samples < 1:
        raise ValueError("--eval-samples must be >= 1")
    if args.samples_per_class < 1:
        raise ValueError("--samples-per-class must be >= 1")
    if args.fd_samples < 2:
        raise ValueError("--fd-samples must be >= 2")
    if args.grid_per_class < 1:
        raise ValueError("--grid-per-class must be >= 1")
    if args.benchmark_iters < 1:
        raise ValueError("--benchmark-iters must be >= 1")

    set_seed(args.seed)
    device = pick_device(args.device)
    args.outdir.mkdir(parents=True, exist_ok=True)
    print(f"[setup] device={device}")
    print(f"[setup] checkpoint={args.checkpoint}")
    print(f"[setup] outdir={args.outdir}")

    unet, vae, ddim_scheduler, checkpoint = load_ldm(
        args.checkpoint, device, use_ema=args.use_ema
    )
    mean = checkpoint["latent_mean"].to(device)
    std = checkpoint["latent_std"].to(device)
    epoch = checkpoint.get("epoch", "?")
    print(f"[load] epoch {epoch} | latent {tuple(mean.shape)} | EMA={args.use_ema}")

    z_test, y_test = load_test_latents(checkpoint, vae, args, device)
    z_eval = z_test[: args.eval_samples]
    y_eval = y_test[: args.eval_samples]
    print(f"[data] evaluating {z_eval.size(0)} latent test samples")

    train_scheduler = DDPMScheduler.from_config(checkpoint["scheduler_config"])
    denoise_timesteps = parse_ints(args.denoise_timesteps)
    if not denoise_timesteps:
        raise ValueError("--denoise-timesteps must contain at least one timestep")
    max_timestep = train_scheduler.config.num_train_timesteps - 1
    invalid = [t for t in denoise_timesteps if t < 0 or t > max_timestep]
    if invalid:
        raise ValueError(
            f"Timesteps {invalid} are outside [0, {max_timestep}]."
        )
    denoising = denoising_metrics(
        unet,
        train_scheduler,
        z_eval,
        y_eval,
        denoise_timesteps,
        device,
        args.batch_size,
    )

    ddim_scheduler.set_timesteps(args.num_inference_steps)
    print(
        f"[sampling] {args.samples_per_class} per class | "
        f"{args.num_inference_steps} DDIM steps | CFG {args.guidance_scale}"
    )
    generated_latents = generate_quality_set(
        unet,
        ddim_scheduler,
        vae,
        mean,
        std,
        device,
        args.samples_per_class,
        args.batch_size,
        args.guidance_scale,
    )

    # Use an equal number of real and generated latents per class so the
    # distance is not dominated by an imbalanced class mix.
    real_per_class = min(
        (y_test == cls).sum().item() for cls in range(NUM_CLASSES)
    )
    fd_per_class = min(
        args.fd_samples // NUM_CLASSES,
        args.samples_per_class,
        real_per_class,
    )
    if fd_per_class >= 2:
        real_parts = []
        fake_parts = []
        for cls in range(NUM_CLASSES):
            real_indices = torch.nonzero(y_test == cls, as_tuple=False).flatten()
            real_parts.append(z_test[real_indices[:fd_per_class]])
            start = cls * args.samples_per_class
            fake_parts.append(
                generated_latents[start : start + fd_per_class]
            )
        real_fd = torch.cat(real_parts, dim=0)
        fake_fd = torch.cat(fake_parts, dim=0)
        latent_fd = frechet_distance(real_fd, fake_fd)
        fd_count = real_fd.size(0)
    else:
        latent_fd = float("nan")
        fd_count = 0

    diversity = mean_pairwise_distance(
        generated_latents, args.diversity_samples
    )
    print(
        f"[quality] latent FD {latent_fd:.4f} | "
        f"mean pairwise L2 {diversity:.4f}"
    )

    grid_labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(
        args.grid_per_class
    )
    _, grid_images = sample_codes(
        unet,
        ddim_scheduler,
        vae,
        mean,
        std,
        grid_labels,
        args.guidance_scale,
        device,
        decode=True,
    )
    sample_path = args.outdir / "ldm_samples.png"
    save_image(
        make_grid(grid_images.cpu(), nrow=args.grid_per_class, padding=2),
        sample_path,
    )
    print(f"[sample] saved {sample_path}")

    batch_sizes = parse_ints(args.benchmark_batches)
    if not batch_sizes or any(size < 1 for size in batch_sizes):
        raise ValueError("--benchmark-batches must contain positive integers")
    sampling_latency = benchmark_sampling(
        unet,
        ddim_scheduler,
        vae,
        mean,
        std,
        device,
        batch_sizes,
        args.guidance_scale,
        args.benchmark_warmup,
        args.benchmark_iters,
    )
    unet_latency = benchmark_unet_step(
        unet,
        device,
        max(batch_sizes),
        vae.latent_channels,
        args.benchmark_warmup,
        args.benchmark_iters,
    )
    vae_latency = benchmark_vae_decode(
        vae,
        device,
        max(batch_sizes),
        args.benchmark_warmup,
        args.benchmark_iters,
    )

    print("[latency] end-to-end sampling")
    for row in sampling_latency:
        print(
            f"  batch {row['batch_size']:4d} | "
            f"{row['ms_per_image']:8.3f} ms/image | "
            f"{row['images_per_second']:10.1f} images/s"
        )
    print(
        f"[latency] UNet step (batch {unet_latency['batch_size']}): "
        f"{unet_latency['ms_per_image']:.3f} ms/image"
    )
    print(
        f"[latency] VAE decode (batch {vae_latency['batch_size']}): "
        f"{vae_latency['ms_per_image']:.3f} ms/image"
    )

    report = {
        "checkpoint": str(args.checkpoint),
        "epoch": epoch,
        "device": str(device),
        "torch_version": torch.__version__,
        "use_ema": args.use_ema,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "denoising": {
            "samples": int(z_eval.size(0)),
            "timesteps": denoising,
        },
        "quality": {
            "generated_samples": int(generated_latents.size(0)),
            "samples_per_class": args.samples_per_class,
            "latent_fd": latent_fd,
            "latent_fd_samples": int(fd_count),
            "mean_pairwise_l2": diversity,
            "mean_pairwise_samples": int(min(generated_latents.size(0), args.diversity_samples)),
            "note": (
                "latent_fd is the Fréchet distance between real and generated "
                "VAE latents, not standard Inception FID."
            ),
        },
        "latency": {
            "sampling": sampling_latency,
            "unet_step": unet_latency,
            "vae_decode": vae_latency,
        },
    }
    report_path = args.outdir / "report.json"
    save_json(report_path, report)
    print(f"[done] report: {report_path}")
    print(f"[done] sample grid: {sample_path}")


if __name__ == "__main__":
    main()

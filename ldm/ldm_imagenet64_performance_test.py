"""Inference / performance test for a trained ImageNet64 (Tiny ImageNet) LDM.

Evaluates a checkpoint written by ``ldm_complete_imagenet64.py`` and mirrors
the methodology of ``ldm_mnist_performance_test.py`` so the two datasets can be
compared. Unlike the MNIST version, the VAE is a pretrained ``AutoencoderKL``
that is *not* embedded in the checkpoint -- it is loaded from the
``vae_source.json`` sidecar (or ``--vae-model``/``--vae-ckpt``).

What it measures
----------------
1. Denoising loss on held-out ``valid`` latents at selected timesteps
   (epsilon-prediction MSE and MAE).
2. Latent-space Frechet distance between generated and real ``valid`` latents
   (a lightweight distribution-distance proxy, not Inception FID).
3. Diversity of generated latents (mean pairwise L2 distance).
4. End-to-end sampling latency, plus separate UNet-step and VAE-decode latency,
   at several batch sizes (``--benchmark-batches``, default ``1,16,64,128,256``
   so larger batches can reveal throughput differences; larger sizes may OOM on
   a 20 GB MIG).
5. Optionally, Inception FID (torch ``InceptionV3``) against the ``valid``
   split (``--compute-fid``).  NOTE: this is a *torch* InceptionV3.  For exact
   parity with StudioGAN's ``InceptionV3_tf`` numbers, run StudioGAN's own FID
   on the images written by ``--save-fake-dir`` instead.
6. A generated sample grid.

Example
-------
    python ldm/ldm_imagenet64_performance_test.py \
        --checkpoint runs/imagenet64_ldm/ldm_imagenet64.pt \
        --latents runs/imagenet64_ldm/latents_imagenet64.pt \
        --outdir runs/imagenet64_ldm/perf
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
from torchvision import transforms
from torchvision.utils import make_grid, save_image
from tqdm.auto import tqdm

from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DModel

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ldm_complete_imagenet64 import (  # noqa: E402
    DEFAULT_VAE,
    image_folder,
)

NUM_CLASSES = 200  # Tiny ImageNet has a fixed 200-class label space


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
# Model loading
# ---------------------------------------------------------------------------
def load_vae(source: str, device: torch.device) -> AutoencoderKL:
    source_path = Path(source)
    if source_path.is_file():
        vae = AutoencoderKL.from_single_file(str(source_path), torch_dtype=torch.float32)
    else:
        vae = AutoencoderKL.from_pretrained(source, torch_dtype=torch.float32)
    vae.to(device=device)
    vae.eval()
    vae.requires_grad_(False)
    return vae


def load_ldm(
    checkpoint_path: Path,
    device: torch.device,
    use_ema: bool,
    vae_model: str,
    vae_ckpt: str | None,
) -> tuple[UNet2DModel, AutoencoderKL, DDIMScheduler, dict]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"LDM checkpoint not found: {checkpoint_path}\n"
            "Run ldm/ldm_complete_imagenet64.py --stage diffusion first."
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    unet = UNet2DModel.from_config(checkpoint["unet_config"])
    state = checkpoint["unet"]
    if use_ema and "unet_ema" in checkpoint:
        state = checkpoint["unet_ema"]
    unet.load_state_dict(state)
    unet.to(device).eval()

    # The VAE is not embedded in the checkpoint; use its recorded source unless
    # explicitly overridden.
    if vae_ckpt is None:
        recorded = checkpoint.get("vae_source")
        if recorded:
            if bool(checkpoint.get("vae_is_local", False)):
                vae_ckpt = recorded
            else:
                vae_model = recorded
    vae = load_vae(vae_ckpt or vae_model, device)

    scheduler = DDIMScheduler.from_config(checkpoint["scheduler_config"])
    return unet, vae, scheduler, checkpoint


# ---------------------------------------------------------------------------
# Test latents
# ---------------------------------------------------------------------------
def encode_valid_latents(
    vae: AutoencoderKL,
    args: argparse.Namespace,
    device: torch.device,
    scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dataset = image_folder(args.data_root, "valid", args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.encode_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    latents = []
    labels = []
    vae.eval()
    for images, targets in tqdm(loader, desc="encode valid", leave=False):
        posterior = vae.encode(images.to(device, non_blocking=True)).latent_dist
        latents.append((posterior.mode() * scaling_factor).cpu())
        labels.append(targets)
    return torch.cat(latents), torch.cat(labels)


def load_test_latents(
    checkpoint: dict,
    vae: AutoencoderKL,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if args.latents.exists():
        cached = torch.load(args.latents, map_location="cpu")
        z_valid = cached["z_valid"]
        y_valid = cached["y_valid"]
        if int(cached["latent_channels"]) != vae.config.latent_channels:
            raise ValueError(
                "Latent cache channel count does not match the VAE. Re-run "
                "ldm/ldm_complete_imagenet64.py --stage encode."
            )
        print(f"[latents] loaded cache {args.latents} | {tuple(z_valid.shape)}")
        return z_valid, y_valid

    mean = checkpoint["latent_mean"]
    std = checkpoint["latent_std"]
    scaling = float(checkpoint.get("vae_scaling_factor", 0.18215))
    print(f"[latents] cache not found; encoding valid split from {args.data_root}")
    z, y = encode_valid_latents(vae, args, device, scaling)
    z = (z - mean) / std
    return z, y


# ---------------------------------------------------------------------------
# Denoising performance
# ---------------------------------------------------------------------------
@torch.no_grad()
def denoising_metrics(
    unet: UNet2DModel,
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
            z = latents[start : start + batch_size].to(device)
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
        print(f"[denoise] t={timestep:3d} | mse {rows[-1]['mse']:.4f} | mae {rows[-1]['mae']:.4f}")
    return rows


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_codes(
    unet: UNet2DModel,
    scheduler: DDIMScheduler,
    vae: AutoencoderKL,
    mean: torch.Tensor,
    std: torch.Tensor,
    scaling_factor: float,
    labels: torch.Tensor,
    guidance_scale: float,
    device: torch.device,
    decode: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run DDIM sampling and return (standardized latents, decoded images)."""
    batch = labels.size(0)
    latents = (
        torch.randn(
            batch,
            unet.config.in_channels,
            unet.config.sample_size,
            unet.config.sample_size,
            device=device,
        )
        * scheduler.init_noise_sigma
    )
    null_labels = torch.full_like(labels, unet.config.num_class_embeds - 1)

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

    images = None
    if decode:
        denorm = latents * std.to(device) + mean.to(device)
        images = vae.decode(denorm / scaling_factor).sample
        images = ((images + 1.0) / 2.0).clamp(0.0, 1.0)
    return latents, images


@torch.no_grad()
def generate_quality_set(
    unet: UNet2DModel,
    scheduler: DDIMScheduler,
    vae: AutoencoderKL,
    mean: torch.Tensor,
    std: torch.Tensor,
    scaling_factor: float,
    device: torch.device,
    samples_per_class: int,
    batch_size: int,
    guidance_scale: float,
) -> torch.Tensor:
    chunks = []
    for label in range(NUM_CLASSES):
        remaining = samples_per_class
        progress = tqdm(
            total=samples_per_class, desc=f"sample class {label}", leave=False
        )
        while remaining > 0:
            batch = min(batch_size, remaining)
            labels = torch.full((batch,), label, dtype=torch.long, device=device)
            latents, _ = sample_codes(
                unet, scheduler, vae, mean, std, scaling_factor, labels,
                guidance_scale, device, decode=False,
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
    indices = torch.linspace(0, latents.size(0) - 1, steps=count).long()
    flat = latents[indices].reshape(count, -1).float()
    distances = torch.cdist(flat, flat)
    upper = distances[torch.triu_indices(count, count, offset=1)[0],
                      torch.triu_indices(count, count, offset=1)[1]]
    return float(upper.mean().item())


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------
@torch.no_grad()
def benchmark_sampling(
    unet, scheduler, vae, mean, std, scaling_factor, device, batch_sizes,
    guidance_scale, warmup, iterations,
) -> list[dict]:
    results = []
    for batch_size in batch_sizes:
        labels = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)
        for _ in range(warmup):
            sample_codes(unet, scheduler, vae, mean, std, scaling_factor, labels,
                         guidance_scale, device, decode=True)
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()
        for _ in range(iterations):
            sample_codes(unet, scheduler, vae, mean, std, scaling_factor, labels,
                         guidance_scale, device, decode=True)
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
    unet, device, batch_size, warmup, iterations,
) -> dict:
    x = torch.randn(
        batch_size, unet.config.in_channels, unet.config.sample_size,
        unet.config.sample_size, device=device,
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
def benchmark_vae_decode(vae, device, batch_size, latent_size, warmup, iterations):
    z = torch.randn(
        batch_size, vae.config.latent_channels, latent_size, latent_size, device=device
    )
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
# Inception FID (optional)
# ---------------------------------------------------------------------------
INCEPTION_MEAN = [0.485, 0.456, 0.406]
INCEPTION_STD = [0.229, 0.224, 0.225]


def load_inception(device: torch.device):
    from torchvision.models import inception_v3, Inception_V3_Weights

    model = inception_v3(
        weights=Inception_V3_Weights.DEFAULT, transform_input=False
    )
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    return model


@torch.no_grad()
def inception_features(images: torch.Tensor, model, device, batch_size: int) -> torch.Tensor:
    normalize = transforms.Normalize(mean=INCEPTION_MEAN, std=INCEPTION_STD)
    feats = []
    for start in range(0, images.size(0), batch_size):
        batch = images[start : start + batch_size].to(device)
        batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
        batch = normalize(batch)
        feats.append(model(batch).cpu())
    return torch.cat(feats, dim=0)


@torch.no_grad()
def compute_fid(
    unet, scheduler, vae, mean, std, scaling_factor, device, args,
) -> tuple[float, torch.Tensor]:
    from torchvision import datasets
    from torchvision.transforms import functional as tvtf

    # Real features from the valid split, kept in [0, 1] to match the fake
    # images (the training ImageFolder applies a [-1, 1] 0.5-normalization, so
    # build a [0, 1] loader here instead of reusing image_folder()).
    real_transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size), antialias=True),
            transforms.ToTensor(),
        ]
    )
    dataset = datasets.ImageFolder(
        str(Path(args.data_root) / "valid"), transform=real_transform
    )
    real_images = []
    for images, _ in tqdm(
        DataLoader(dataset, batch_size=args.fid_batch_size, shuffle=False,
                   num_workers=args.num_workers),
        desc="real images", leave=False,
    ):
        real_images.append(images)
    real_images = torch.cat(real_images)

    # Fake features: generate --fid-samples images class-balanced.
    per_class = max(1, args.fid_samples // NUM_CLASSES)
    chunks = []
    for label in tqdm(range(NUM_CLASSES), desc="fake images", leave=False):
        labels = torch.full((per_class,), label, dtype=torch.long, device=device)
        for start in range(0, per_class, args.sample_batch_size):
            _, images = sample_codes(
                unet, scheduler, vae, mean, std, scaling_factor,
                labels[start : start + args.sample_batch_size],
                args.guidance_scale, device, decode=True,
            )
            chunks.append(images.cpu())
    fake_images = torch.cat(chunks)
    print(f"[fid] {real_images.size(0)} real / {fake_images.size(0)} fake images")

    model = load_inception(device)
    real_feats = inception_features(real_images, model, device, args.fid_batch_size)
    fake_feats = inception_features(fake_images, model, device, args.fid_batch_size)
    fid = frechet_distance(real_feats, fake_feats)
    print(f"[fid] FID {fid:.4f} (torch InceptionV3)")

    if args.save_fake_dir:
        save_dir = Path(args.save_fake_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        for label in range(NUM_CLASSES):
            (save_dir / str(label)).mkdir(parents=True, exist_ok=True)
        start = 0
        for label in range(NUM_CLASSES):
            for idx in range(per_class):
                tvtf.to_pil_image(fake_images[start]).save(
                    save_dir / str(label) / f"{idx:05d}.png"
                )
                start += 1
        print(f"[fid] saved fake images to {save_dir}")
    return fid, fake_images


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Performance test for a trained ImageNet64 LDM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/imagenet64_ldm/ldm_imagenet64.pt"),
    )
    parser.add_argument(
        "--latents",
        type=Path,
        default=Path("runs/imagenet64_ldm/latents_imagenet64.pt"),
        help="Optional cached valid latents; encoded on demand if absent.",
    )
    parser.add_argument("--data-root", type=str, default="./data_in64/TINY_ILSVRC2012")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--outdir", type=Path, default=Path("runs/imagenet64_ldm/perf"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--vae-model", type=str, default=DEFAULT_VAE)
    parser.add_argument("--vae-ckpt", type=str, default=None)
    parser.add_argument("--encode-batch-size", type=int, default=64)

    parser.add_argument(
        "--eval-samples", type=int, default=2048,
        help="Held-out valid latents used for denoising loss.",
    )
    parser.add_argument(
        "--denoise-timesteps", type=str,
        default="0,100,200,300,400,500,600,700,800,900",
    )

    parser.add_argument("--samples-per-class", type=int, default=4)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--grid-per-class", type=int, default=8)
    parser.add_argument("--fd-samples", type=int, default=800)
    parser.add_argument("--diversity-samples", type=int, default=512)
    parser.add_argument("--sample-batch-size", type=int, default=16)

    parser.add_argument(
        "--benchmark-batches", type=str, default="1,16,64,128,256",
        help="Comma-separated batch sizes for end-to-end sampling.",
    )
    parser.add_argument("--benchmark-warmup", type=int, default=1)
    parser.add_argument("--benchmark-iters", type=int, default=3)

    parser.add_argument("--compute-fid", action="store_true")
    parser.add_argument("--fid-samples", type=int, default=10000)
    parser.add_argument("--fid-batch-size", type=int, default=64)
    parser.add_argument("--save-fake-dir", type=str, default=None)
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
        args.checkpoint, device, args.use_ema, args.vae_model, args.vae_ckpt
    )
    mean = checkpoint["latent_mean"].to(device)
    std = checkpoint["latent_std"].to(device)
    scaling = float(checkpoint.get("vae_scaling_factor", 0.18215))
    num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))
    epoch = checkpoint.get("epoch", "?")
    print(f"[load] epoch {epoch} | {num_classes} classes | latent {tuple(mean.shape)} | EMA={args.use_ema}")

    z_valid, y_valid = load_test_latents(checkpoint, vae, args, device)
    z_eval = z_valid[: args.eval_samples]
    y_eval = y_valid[: args.eval_samples]
    print(f"[data] evaluating {z_eval.size(0)} valid latent samples")

    train_scheduler = DDPMScheduler.from_config(checkpoint["scheduler_config"])
    denoise_timesteps = parse_ints(args.denoise_timesteps)
    if not denoise_timesteps:
        raise ValueError("--denoise-timesteps must contain at least one timestep")
    max_timestep = train_scheduler.config.num_train_timesteps - 1
    invalid = [t for t in denoise_timesteps if t < 0 or t > max_timestep]
    if invalid:
        raise ValueError(f"Timesteps {invalid} are outside [0, {max_timestep}].")
    denoising = denoising_metrics(
        unet, train_scheduler, z_eval, y_eval, denoise_timesteps, device, args.sample_batch_size
    )

    ddim_scheduler.set_timesteps(args.num_inference_steps)
    print(
        f"[sampling] {args.samples_per_class} per class | "
        f"{args.num_inference_steps} DDIM steps | CFG {args.guidance_scale}"
    )
    generated_latents = generate_quality_set(
        unet, ddim_scheduler, vae, mean, std, scaling, device,
        args.samples_per_class, args.sample_batch_size, args.guidance_scale,
    )

    real_per_class = min((y_valid == cls).sum().item() for cls in range(num_classes))
    fd_per_class = min(args.fd_samples // num_classes, args.samples_per_class, real_per_class)
    if fd_per_class >= 2:
        real_parts, fake_parts = [], []
        for cls in range(num_classes):
            real_indices = torch.nonzero(y_valid == cls, as_tuple=False).flatten()
            real_parts.append(z_valid[real_indices[:fd_per_class]])
            start = cls * args.samples_per_class
            fake_parts.append(generated_latents[start : start + fd_per_class])
        real_fd = torch.cat(real_parts, dim=0)
        fake_fd = torch.cat(fake_parts, dim=0)
        latent_fd = frechet_distance(real_fd, fake_fd)
        fd_count = real_fd.size(0)
    else:
        latent_fd = float("nan")
        fd_count = 0

    diversity = mean_pairwise_distance(generated_latents, args.diversity_samples)
    print(f"[quality] latent FD {latent_fd:.4f} | mean pairwise L2 {diversity:.4f}")

    grid_labels = torch.arange(num_classes, device=device).repeat_interleave(args.grid_per_class)
    grid_chunks = []
    for start in range(0, grid_labels.size(0), args.sample_batch_size):
        _, images = sample_codes(
            unet, ddim_scheduler, vae, mean, std, scaling,
            grid_labels[start : start + args.sample_batch_size],
            args.guidance_scale, device, decode=True,
        )
        grid_chunks.append(images.cpu())
    grid_images = torch.cat(grid_chunks, dim=0)
    sample_path = args.outdir / "ldm_samples.png"
    save_image(make_grid(grid_images, nrow=args.grid_per_class, padding=2), sample_path)
    print(f"[sample] saved {sample_path}")

    batch_sizes = parse_ints(args.benchmark_batches)
    if not batch_sizes or any(size < 1 for size in batch_sizes):
        raise ValueError("--benchmark-batches must contain positive integers")
    sampling_latency = benchmark_sampling(
        unet, ddim_scheduler, vae, mean, std, scaling, device, batch_sizes,
        args.guidance_scale, args.benchmark_warmup, args.benchmark_iters,
    )
    unet_latency = benchmark_unet_step(
        unet, device, max(batch_sizes), args.benchmark_warmup, args.benchmark_iters
    )
    vae_latency = benchmark_vae_decode(
        vae, device, max(batch_sizes), unet.config.sample_size,
        args.benchmark_warmup, args.benchmark_iters,
    )

    print("[latency] end-to-end sampling")
    for row in sampling_latency:
        print(f"  batch {row['batch_size']:4d} | {row['ms_per_image']:8.3f} ms/image | {row['images_per_second']:10.1f} images/s")
    print(f"[latency] UNet step (batch {unet_latency['batch_size']}): {unet_latency['ms_per_image']:.3f} ms/image")
    print(f"[latency] VAE decode (batch {vae_latency['batch_size']}): {vae_latency['ms_per_image']:.3f} ms/image")

    fid = None
    if args.compute_fid:
        fid, _ = compute_fid(unet, ddim_scheduler, vae, mean, std, scaling, device, args)

    report = {
        "checkpoint": str(args.checkpoint),
        "epoch": epoch,
        "device": str(device),
        "torch_version": torch.__version__,
        "use_ema": args.use_ema,
        "num_classes": num_classes,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "denoising": {"samples": int(z_eval.size(0)), "timesteps": denoising},
        "quality": {
            "generated_samples": int(generated_latents.size(0)),
            "samples_per_class": args.samples_per_class,
            "latent_fd": latent_fd,
            "latent_fd_samples": int(fd_count),
            "mean_pairwise_l2": diversity,
            "mean_pairwise_samples": int(min(generated_latents.size(0), args.diversity_samples)),
            "note": (
                "latent_fd is the Frechet distance between real and generated VAE "
                "latents, not standard Inception FID."
            ),
        },
        "fid": {
            "value": fid,
            "samples": args.fid_samples if args.compute_fid else None,
            "note": (
                "torch InceptionV3 FID; for exact parity with StudioGAN's "
                "InceptionV3_tf, run StudioGAN's FID on --save-fake-dir."
            ),
        } if args.compute_fid else None,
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

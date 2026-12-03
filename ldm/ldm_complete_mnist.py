"""End-to-end Latent Diffusion Model (LDM) training on MNIST.

This script combines the two stages required for a latent diffusion model:

    1. Train (or reuse) the SpatialVAE from ``mnist_ldm_vae.py``.
    2. Encode MNIST into spatial latents and train a small class-conditional
       UNet2DModel with a DDPM objective.
    3. Sample with DDIM + classifier-free guidance and decode back to 28x28.

Examples
--------
Run everything (VAE is reused if a checkpoint already exists)::

    python ldm/ldm_complete_mnist.py --stage all

Train only the VAE::

    python ldm/ldm_complete_mnist.py --stage vae --vae-epochs 20 --vae-beta 0.1

Re-encode latents and train the diffusion model::

    python ldm/ldm_complete_mnist.py --stage diffusion --force

Sample from a trained checkpoint::

    python ldm/ldm_complete_mnist.py --stage sample --guidance-scale 2.0

Notes
-----
* The VAE is deterministic at encode time (posterior mean ``mu``).
* Latents are standardized with train-set mean/std. The statistics are stored
  in the LDM checkpoint and inverted before decoding.
* Class label 10 is reserved as the classifier-free-guidance null class.
* The VAE latent is 4x7x7. It is padded to 8x8 for the UNet (which requires
  a size divisible by two for its two down/up blocks) and cropped back to
  7x7 before decoding.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image
from tqdm.auto import tqdm

from diffusers import DDIMScheduler, DDPMScheduler, UNet2DModel

# Make ``from mnist_ldm_vae import ...`` work when this file is launched as a
# script from any working directory.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from mnist_ldm_vae import SpatialVAE, vae_loss
except ModuleNotFoundError as exc:
    # The VAE module may have been moved into ldm/deprec/ during cleanup.
    if exc.name != "mnist_ldm_vae":
        raise
    sys.path.insert(0, str(SCRIPT_DIR / "deprec"))
    from mnist_ldm_vae import SpatialVAE, vae_loss

NUM_CLASSES = 10
NULL_CLASS = 10  # 11 class embeddings: 0-9 digits + one unconditional slot
LATENT_SIZE = 7  # SpatialVAE output is 4x7x7
UNET_SIZE = 8  # UNet2DModel needs a size divisible by 2 ** (blocks - 1)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def mnist_dataset(root: str, train: bool) -> datasets.MNIST:
    return datasets.MNIST(
        root=root,
        train=train,
        download=True,
        transform=transforms.ToTensor(),  # [0, 1], shape (1, 28, 28)
    )


def pad_latents(latents: torch.Tensor, size: int = UNET_SIZE) -> torch.Tensor:
    """Pad the 7x7 VAE latent to an even size accepted by UNet2DModel.

    With two down/up blocks the UNet's spatial size must be divisible by 2.
    Padding the right/bottom edge by one row/column is the smallest fix.
    """
    height, width = latents.shape[-2:]
    if height == size and width == size:
        return latents
    if height > size or width > size:
        raise ValueError(f"Cannot pad a {height}x{width} latent to {size}x{size}.")
    return F.pad(latents, (0, size - width, 0, size - height))


def crop_latents(latents: torch.Tensor, size: int = LATENT_SIZE) -> torch.Tensor:
    return latents[..., :size, :size]


def save_json(path: Path, payload) -> None:
    def convert(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        if isinstance(value, torch.Tensor):
            return value.tolist()
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(convert(payload), fh, indent=2)


class EMA:
    """Minimal exponential moving average of a model's state dict."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for key, value in model.state_dict().items():
            shadow = self.shadow[key]
            if value.dtype.is_floating_point:
                shadow.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                shadow.copy_(value)

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        model.load_state_dict(self.shadow)


# ---------------------------------------------------------------------------
# Stage 1: VAE
# ---------------------------------------------------------------------------
def train_vae_stage(
    args: argparse.Namespace,
    device: torch.device,
    outdir: Path,
    vae_path: Path,
) -> SpatialVAE:
    train_ds = mnist_dataset(args.data_root, train=True)
    loader = DataLoader(
        train_ds,
        batch_size=args.vae_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    model = SpatialVAE(latent_channels=args.latent_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.vae_lr)
    history = []

    for epoch in range(1, args.vae_epochs + 1):
        model.train()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        seen = 0

        progress = tqdm(
            loader,
            desc=f"VAE {epoch:02d}/{args.vae_epochs:02d}",
            leave=False,
        )
        for images, _ in progress:
            images = images.to(device, non_blocking=True)
            recon, mu, logvar = model(images)
            loss, recon_loss, kl = vae_loss(
                recon, images, mu, logvar, beta=args.vae_beta
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch = images.size(0)
            total_loss += loss.item() * batch
            total_recon += recon_loss.item() * batch
            total_kl += kl.item() * batch
            seen += batch
            progress.set_postfix(loss=f"{loss.item():.3f}")

        record = {
            "epoch": epoch,
            "loss": total_loss / seen,
            "recon": total_recon / seen,
            "kl": total_kl / seen,
        }
        history.append(record)
        print(
            f"[vae] epoch {epoch:02d} | loss {record['loss']:.4f} | "
            f"recon {record['recon']:.2f} | kl {record['kl']:.2f}"
        )

    vae_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "latent_channels": args.latent_channels},
        vae_path,
    )
    save_json(outdir / "vae_history.json", history)
    save_reconstruction_grid(model, args, device, outdir / "vae_recon.png")
    print(f"[vae] saved {vae_path}")
    return model


@torch.no_grad()
def save_reconstruction_grid(
    model: SpatialVAE,
    args: argparse.Namespace,
    device: torch.device,
    path: Path,
    n: int = 8,
) -> None:
    dataset = mnist_dataset(args.data_root, train=False)
    images = torch.stack([dataset[i][0] for i in range(n)]).to(device)
    model.eval()
    mu, _ = model.encode(images)
    recon = model.decode(mu)
    grid = make_grid(torch.cat([images.cpu(), recon.cpu()]), nrow=n, padding=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, path)
    print(f"[vae] saved reconstruction grid {path}")


def load_vae(path: Path, latent_channels: int, device: torch.device) -> SpatialVAE:
    if not path.exists():
        raise FileNotFoundError(
            f"VAE checkpoint not found: {path}\n"
            "Run with --stage vae first (or point --vae-ckpt at an existing file)."
        )
    checkpoint = torch.load(path, map_location=device)
    channels = int(checkpoint.get("latent_channels", latent_channels))
    model = SpatialVAE(latent_channels=channels).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Stage 2: latent dataset
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_split(
    vae: SpatialVAE,
    root: str,
    train: bool,
    batch_size: int,
    device: torch.device,
    num_workers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    dataset = mnist_dataset(root, train=train)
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
    for images, targets in tqdm(
        loader, desc=f"encode {'train' if train else 'test'}", leave=False
    ):
        mu, _ = vae.encode(images.to(device, non_blocking=True))
        latents.append(mu.cpu())
        labels.append(targets)

    return torch.cat(latents), torch.cat(labels)


def build_latents(
    vae: SpatialVAE,
    args: argparse.Namespace,
    device: torch.device,
    path: Path,
) -> dict:
    z_train, y_train = encode_split(
        vae,
        args.data_root,
        train=True,
        batch_size=args.encode_batch_size,
        device=device,
        num_workers=args.num_workers,
    )
    z_test, y_test = encode_split(
        vae,
        args.data_root,
        train=False,
        batch_size=args.encode_batch_size,
        device=device,
        num_workers=args.num_workers,
    )

    # Standardize latents: diffusion schedulers assume roughly unit-scale data.
    mean = z_train.mean(dim=(0, 2, 3), keepdim=True)
    std = z_train.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    z_train = (z_train - mean) / std
    z_test = (z_test - mean) / std

    payload = {
        "z_train": z_train,
        "y_train": y_train,
        "z_test": z_test,
        "y_test": y_test,
        "mean": mean,
        "std": std,
        "latent_channels": int(z_train.shape[1]),
        "latent_size": int(z_train.shape[-1]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    print(
        f"[encode] saved {path} | train {tuple(z_train.shape)} | "
        f"test {tuple(z_test.shape)}"
    )
    return payload


# ---------------------------------------------------------------------------
# Stage 3: latent diffusion
# ---------------------------------------------------------------------------
def build_unet(latent_channels: int) -> UNet2DModel:
    # The VAE latent is 7x7 and gets padded to 8x8; two down blocks then do
    # 8 -> 4 (the final down block does not downsample).
    return UNet2DModel(
        sample_size=UNET_SIZE,
        in_channels=latent_channels,
        out_channels=latent_channels,
        block_out_channels=(64, 128),
        down_block_types=("DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D"),
        layers_per_block=2,
        norm_num_groups=32,
        num_class_embeds=NUM_CLASSES + 1,
    )


@torch.no_grad()
def eval_diffusion_loss(
    unet: UNet2DModel,
    scheduler: DDPMScheduler,
    z: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    num_train_timesteps: int,
    batch_size: int = 512,
) -> float:
    unet.eval()
    total = 0.0
    count = 0
    for start in range(0, z.size(0), batch_size):
        z_batch = pad_latents(z[start : start + batch_size].to(device))
        y_batch = y[start : start + batch_size].to(device)
        noise = torch.randn_like(z_batch)
        timesteps = torch.randint(
            0, num_train_timesteps, (z_batch.size(0),), device=device
        )
        noisy = scheduler.add_noise(z_batch, noise, timesteps)
        pred = unet(noisy, timesteps, class_labels=y_batch).sample
        total += F.mse_loss(pred, noise, reduction="sum").item()
        count += noise.numel()
    unet.train()
    return total / max(count, 1)


def save_ldm_checkpoint(
    path: Path,
    unet: UNet2DModel,
    scheduler: DDPMScheduler,
    vae: SpatialVAE,
    mean: torch.Tensor,
    std: torch.Tensor,
    epoch: int,
    ema: Optional[EMA],
) -> None:
    payload = {
        "unet": unet.state_dict(),
        "unet_config": dict(unet.config),
        "scheduler_config": dict(scheduler.config),
        "vae_state_dict": vae.state_dict(),
        "vae_latent_channels": vae.latent_channels,
        "latent_mean": mean,
        "latent_std": std,
        "null_class": NULL_CLASS,
        "num_classes": NUM_CLASSES,
        "epoch": epoch,
    }
    if ema is not None:
        payload["unet_ema"] = {
            key: value.detach().cpu().clone() for key, value in ema.shadow.items()
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def train_diffusion_stage(
    args: argparse.Namespace,
    device: torch.device,
    outdir: Path,
    latent_path: Path,
    ldm_path: Path,
    vae: SpatialVAE,
) -> None:
    data = torch.load(latent_path, map_location="cpu")
    z_train, y_train = data["z_train"], data["y_train"]
    z_test, y_test = data["z_test"], data["y_test"]
    mean, std = data["mean"], data["std"]
    latent_channels = int(data["latent_channels"])

    if latent_channels != vae.latent_channels:
        raise ValueError(
            f"Latent cache has {latent_channels} channels but VAE has "
            f"{vae.latent_channels}. Re-run --stage encode --force."
        )

    dataset = TensorDataset(z_train, y_train)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    unet = build_unet(latent_channels).to(device)
    scheduler = DDPMScheduler(
        num_train_timesteps=args.num_train_timesteps,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="epsilon",
    )
    optimizer = torch.optim.AdamW(
        unet.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    ema = EMA(unet, decay=args.ema_decay) if args.use_ema else None

    start_epoch = 0
    history = []
    if args.resume and ldm_path.exists():
        checkpoint = torch.load(ldm_path, map_location=device)
        unet.load_state_dict(checkpoint["unet"])
        start_epoch = int(checkpoint.get("epoch", 0))
        if ema is not None and "unet_ema" in checkpoint:
            ema.shadow = {
                key: value.to(device).clone()
                for key, value in checkpoint["unet_ema"].items()
            }
        history_path = outdir / "diffusion_history.json"
        if history_path.exists():
            with history_path.open("r", encoding="utf-8") as fh:
                history = json.load(fh)
        print(f"[diffusion] resumed from epoch {start_epoch}")

    for epoch in range(start_epoch + 1, args.diff_epochs + 1):
        unet.train()
        running_loss = 0.0
        seen = 0

        progress = tqdm(
            loader,
            desc=f"diffusion {epoch:02d}/{args.diff_epochs:02d}",
            leave=False,
        )
        for step, (z, y) in enumerate(progress):
            z = pad_latents(z.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)

            # Class dropout trains the null embedding used by CFG.
            if args.p_uncond > 0.0:
                drop = torch.rand(y.shape, device=device) < args.p_uncond
                y = torch.where(drop, torch.full_like(y, NULL_CLASS), y)

            noise = torch.randn_like(z)
            timesteps = torch.randint(
                0, args.num_train_timesteps, (z.size(0),), device=device
            )
            noisy = scheduler.add_noise(z, noise, timesteps)
            predicted = unet(noisy, timesteps, class_labels=y).sample
            loss = F.mse_loss(predicted, noise)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(unet.parameters(), args.grad_clip)
            optimizer.step()
            if ema is not None:
                ema.update(unet)

            batch = z.size(0)
            running_loss += loss.item() * batch
            seen += batch
            progress.set_postfix(loss=f"{loss.item():.4f}")

            if args.max_steps > 0 and step + 1 >= args.max_steps:
                break

        train_loss = running_loss / max(seen, 1)
        record = {"epoch": epoch, "train_loss": train_loss}

        if args.eval_every > 0 and (
            epoch % args.eval_every == 0 or epoch == args.diff_epochs
        ):
            record["test_loss"] = eval_diffusion_loss(
                unet,
                scheduler,
                z_test,
                y_test,
                device,
                args.num_train_timesteps,
            )
            print(
                f"[diffusion] epoch {epoch:02d} | train {train_loss:.4f} | "
                f"test {record['test_loss']:.4f}"
            )
        else:
            print(f"[diffusion] epoch {epoch:02d} | train {train_loss:.4f}")

        history.append(record)
        save_json(outdir / "diffusion_history.json", history)

        if args.save_every > 0 and (
            epoch % args.save_every == 0 or epoch == args.diff_epochs
        ):
            save_ldm_checkpoint(
                ldm_path, unet, scheduler, vae, mean, std, epoch, ema
            )
            print(f"[diffusion] saved {ldm_path}")

    save_ldm_checkpoint(
        ldm_path, unet, scheduler, vae, mean, std, args.diff_epochs, ema
    )
    print(f"[diffusion] final checkpoint {ldm_path}")


# ---------------------------------------------------------------------------
# Stage 4: sampling / decoding
# ---------------------------------------------------------------------------
def load_ldm(
    path: Path,
    device: torch.device,
    use_ema: bool,
) -> tuple[UNet2DModel, SpatialVAE, DDIMScheduler, dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"LDM checkpoint not found: {path}\n"
            "Run with --stage diffusion first (or point --ldm-ckpt at an existing file)."
        )

    checkpoint = torch.load(path, map_location=device)

    try:
        unet = UNet2DModel.from_config(checkpoint["unet_config"])
    except Exception:
        config = {
            key: value
            for key, value in checkpoint["unet_config"].items()
            if not key.startswith("_")
        }
        unet = UNet2DModel(**config)

    state_dict = checkpoint["unet"]
    if use_ema and "unet_ema" in checkpoint:
        state_dict = checkpoint["unet_ema"]
    unet.load_state_dict(state_dict)
    unet.to(device).eval()

    vae = SpatialVAE(latent_channels=checkpoint["vae_latent_channels"]).to(device)
    vae.load_state_dict(checkpoint["vae_state_dict"])
    vae.eval()

    scheduler = DDIMScheduler.from_config(checkpoint["scheduler_config"])
    return unet, vae, scheduler, checkpoint


@torch.no_grad()
def sample_latents(
    unet: UNet2DModel,
    scheduler: DDIMScheduler,
    vae: SpatialVAE,
    mean: torch.Tensor,
    std: torch.Tensor,
    labels: torch.Tensor,
    guidance_scale: float,
    device: torch.device,
) -> torch.Tensor:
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

        noise_pred = unet(
            model_input, timestep, class_labels=model_labels
        ).sample

        if guidance_scale > 0.0:
            noise_uncond, noise_cond = noise_pred.chunk(2, dim=0)
            noise_pred = noise_uncond + guidance_scale * (
                noise_cond - noise_uncond
            )

        latents = scheduler.step(noise_pred, timestep, latents).prev_sample

    # Undo the 7 -> 8 padding before handing the latent back to the VAE.
    latents = crop_latents(latents)
    latents = latents * std.to(device) + mean.to(device)
    return vae.decode(latents).clamp(0.0, 1.0)


def sample_stage(
    args: argparse.Namespace,
    device: torch.device,
    outdir: Path,
    ldm_path: Path,
) -> None:
    unet, vae, scheduler, checkpoint = load_ldm(
        ldm_path, device, use_ema=args.use_ema
    )
    scheduler.set_timesteps(args.num_inference_steps)
    mean = checkpoint["latent_mean"]
    std = checkpoint["latent_std"]

    labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(
        args.num_samples_per_class
    )
    chunks = []
    for start in range(0, labels.size(0), args.sample_batch_size):
        chunks.append(
            sample_latents(
                unet,
                scheduler,
                vae,
                mean,
                std,
                labels[start : start + args.sample_batch_size],
                args.guidance_scale,
                device,
            )
        )
    images = torch.cat(chunks, dim=0)

    grid_path = outdir / "ldm_samples.png"
    save_image(
        make_grid(images.cpu(), nrow=args.num_samples_per_class, padding=2),
        grid_path,
    )
    print(f"[sample] saved class-conditional grid {grid_path}")

    if args.unconditional_samples > 0:
        labels = torch.full(
            (args.unconditional_samples,), NULL_CLASS, device=device
        )
        chunks = []
        for start in range(0, labels.size(0), args.sample_batch_size):
            chunks.append(
                sample_latents(
                    unet,
                    scheduler,
                    vae,
                    mean,
                    std,
                    labels[start : start + args.sample_batch_size],
                    args.guidance_scale,
                    device,
                )
            )
        uncond_images = torch.cat(chunks, dim=0)
        uncond_path = outdir / "ldm_samples_unconditional.png"
        save_image(
            make_grid(uncond_images.cpu(), nrow=8, padding=2),
            uncond_path,
        )
        print(f"[sample] saved unconditional grid {uncond_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a latent diffusion model on MNIST with SpatialVAE.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=("all", "vae", "encode", "diffusion", "sample"),
        default="all",
        help="Which part of the pipeline to run.",
    )
    parser.add_argument("--outdir", type=Path, default=Path("runs/mnist_ldm"))
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--vae-ckpt", type=Path, default=None)
    parser.add_argument("--latent-cache", type=Path, default=None)
    parser.add_argument("--ldm-ckpt", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="Ignore existing caches/checkpoints.")
    parser.add_argument("--resume", action="store_true", help="Resume diffusion training.")

    parser.add_argument("--latent-channels", type=int, default=4)
    parser.add_argument("--vae-epochs", type=int, default=20)
    parser.add_argument("--vae-batch-size", type=int, default=128)
    parser.add_argument("--vae-lr", type=float, default=1e-3)
    parser.add_argument(
        "--vae-beta",
        type=float,
        default=0.1,
        help="KL weight. Lower values keep reconstructions sharper for LDM.",
    )
    parser.add_argument("--encode-batch-size", type=int, default=512)

    parser.add_argument("--diff-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-train-timesteps", type=int, default=1000)
    parser.add_argument("--p-uncond", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0, help="Per-epoch cap; 0 = unlimited.")
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema-decay", type=float, default=0.999)

    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--num-samples-per-class", type=int, default=8)
    parser.add_argument("--sample-batch-size", type=int, default=64)
    parser.add_argument("--unconditional-samples", type=int, default=0)
    return parser


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    vae_path = args.vae_ckpt or (outdir / "vae_mnist_spatial.pt")
    latent_path = args.latent_cache or (outdir / "latents_mnist.pt")
    ldm_path = args.ldm_ckpt or (outdir / "ldm_mnist.pt")
    return vae_path, latent_path, ldm_path


def main(argv: Optional[list] = None) -> None:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    device = pick_device(args.device)
    vae_path, latent_path, ldm_path = resolve_paths(args)

    print(f"[setup] device={device} | stage={args.stage}")
    print(f"[setup] outdir={args.outdir}")
    print(f"[setup] vae={vae_path}")
    print(f"[setup] latents={latent_path}")
    print(f"[setup] ldm={ldm_path}")

    if args.stage in ("all", "vae"):
        if args.stage == "all" and vae_path.exists() and not args.force:
            print("[vae] checkpoint exists; skipping (use --force to retrain)")
        else:
            train_vae_stage(args, device, args.outdir, vae_path)

    if args.stage == "vae":
        return

    vae: Optional[SpatialVAE] = None
    if args.stage in ("all", "encode", "diffusion"):
        vae = load_vae(vae_path, args.latent_channels, device)

        cache_is_stale = (
            latent_path.exists()
            and vae_path.exists()
            and latent_path.stat().st_mtime < vae_path.stat().st_mtime
        )
        if (
            latent_path.exists()
            and not args.force
            and args.stage != "encode"
            and not cache_is_stale
        ):
            print(f"[encode] loading cached latents {latent_path}")
            data = torch.load(latent_path, map_location="cpu")
        else:
            if cache_is_stale:
                print("[encode] latent cache is older than the VAE; rebuilding")
            data = build_latents(vae, args, device, latent_path)

        if int(data["latent_channels"]) != vae.latent_channels:
            raise ValueError(
                "Cached latents do not match the VAE latent channel count. "
                "Re-run with --stage encode --force."
            )

        if args.stage == "encode":
            return

    if args.stage in ("all", "diffusion"):
        if (
            args.stage == "all"
            and ldm_path.exists()
            and not args.force
            and not args.resume
        ):
            print("[diffusion] checkpoint exists; skipping (use --force to retrain)")
        else:
            assert vae is not None
            train_diffusion_stage(args, device, args.outdir, latent_path, ldm_path, vae)

    if args.stage in ("all", "sample"):
        sample_stage(args, device, args.outdir, ldm_path)


if __name__ == "__main__":
    main()

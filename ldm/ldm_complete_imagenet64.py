"""Latent diffusion training for ImageNet64 / Tiny ImageNet 64x64.

The MNIST script in this directory is not directly reusable for ImageNet64:
it assumes one-channel 28x28 images, a 4x7x7 custom VAE latent, 10 classes,
and a tiny 8x8 UNet.  This script keeps the same LDM structure but uses a
pretrained RGB VAE (default: ``stabilityai/sd-vae-ft-mse``), ImageFolder data
from ``data_in64/TINY_ILSVRC2012/train`` and
``data_in64/TINY_ILSVRC2012/valid``, and a 200-class conditional UNet.

Stages
------
``encode``     Load the VAE and cache train/valid latents.
``diffusion``  Train the latent UNet, optionally resuming a checkpoint.
``sample``     Generate a class grid from a checkpoint.
``all``        encode (if needed) -> diffusion -> sample.

Example
-------
    python ldm/ldm_complete_imagenet64.py \
        --stage all \
        --data-root ./data_in64/TINY_ILSVRC2012 \
        --outdir runs/imagenet64_ldm \
        --vae-model stabilityai/sd-vae-ft-mse \
        --num-classes 200 \
        --resume
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DModel
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image
from tqdm.auto import tqdm

DEFAULT_VAE = "stabilityai/sd-vae-ft-mse"


# ---------------------------------------------------------------------------
# Utilities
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
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def atomic_torch_save(payload, path: Path) -> None:
    """Write via a temp file so a killed job cannot corrupt the checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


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
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(convert(payload), fh, indent=2)


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for key, value in model.state_dict().items():
            target = self.shadow[key]
            if value.dtype.is_floating_point:
                target.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                target.copy_(value)

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        model.load_state_dict(self.shadow)


# ---------------------------------------------------------------------------
# Data / VAE
# ---------------------------------------------------------------------------
def image_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )


def image_folder(root: str, split: str, image_size: int) -> datasets.ImageFolder:
    path = Path(root) / split
    if not path.exists():
        raise FileNotFoundError(
            f"ImageFolder split not found: {path}\n"
            "Expected <data-root>/train and <data-root>/valid class folders."
        )
    return datasets.ImageFolder(str(path), transform=image_transform(image_size))


def load_vae(args: argparse.Namespace, device: torch.device) -> AutoencoderKL:
    source = args.vae_ckpt or args.vae_model
    source_path = Path(source)
    if args.vae_ckpt and source_path.is_file():
        vae = AutoencoderKL.from_single_file(
            str(source_path), torch_dtype=torch.float32
        )
    else:
        vae = AutoencoderKL.from_pretrained(
            source, torch_dtype=torch.float32
        )
    vae.to(device=device)
    vae.eval()
    vae.requires_grad_(False)
    print(f"[vae] loaded {source}")
    return vae


def vae_source(args: argparse.Namespace) -> tuple[str, bool]:
    if args.vae_ckpt:
        return str(Path(args.vae_ckpt).resolve()), True
    return args.vae_model, False


@torch.no_grad()
def encode_split(
    vae: AutoencoderKL,
    dataset: datasets.ImageFolder,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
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
    for images, targets in tqdm(loader, desc="encode", leave=False):
        images = images.to(device, non_blocking=True)
        posterior = vae.encode(images).latent_dist
        z = posterior.mode() * scaling_factor
        latents.append(z.cpu())
        labels.append(targets.cpu())
    return torch.cat(latents), torch.cat(labels)


def build_latents(
    vae: AutoencoderKL,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    train_ds = image_folder(args.data_root, args.train_subdir, args.image_size)
    valid_ds = image_folder(args.data_root, args.valid_subdir, args.image_size)
    if train_ds.classes != valid_ds.classes:
        raise ValueError("train and valid class folders do not match")
    num_classes = len(train_ds.classes)
    if args.num_classes and args.num_classes != num_classes:
        raise ValueError(
            f"Found {num_classes} classes but --num-classes={args.num_classes}"
        )

    scaling = float(getattr(vae.config, "scaling_factor", 0.18215))
    print(
        f"[latents] encoding {len(train_ds)} train and {len(valid_ds)} valid "
        f"images | classes={num_classes} | scale={scaling}"
    )
    z_train, y_train = encode_split(
        vae, train_ds, args.encode_batch_size, args.num_workers, device, scaling
    )
    z_valid, y_valid = encode_split(
        vae, valid_ds, args.encode_batch_size, args.num_workers, device, scaling
    )

    mean = z_train.mean(dim=(0, 2, 3), keepdim=True)
    std = z_train.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    z_train = (z_train - mean) / std
    z_valid = (z_valid - mean) / std

    source, is_local = vae_source(args)
    payload = {
        "z_train": z_train,
        "y_train": y_train,
        "z_valid": z_valid,
        "y_valid": y_valid,
        "mean": mean,
        "std": std,
        "latent_channels": int(z_train.shape[1]),
        "latent_size": int(z_train.shape[-1]),
        "num_classes": num_classes,
        "image_size": args.image_size,
        "vae_source": source,
        "vae_is_local": is_local,
        "vae_scaling_factor": scaling,
    }
    path = args.latent_cache
    atomic_torch_save(payload, path)
    print(
        f"[latents] saved {path} | train {tuple(z_train.shape)} | "
        f"valid {tuple(z_valid.shape)}"
    )
    return payload


def load_latents(args: argparse.Namespace) -> dict:
    if not args.latent_cache.exists():
        raise FileNotFoundError(
            f"Latent cache not found: {args.latent_cache}\n"
            "Run --stage encode first."
        )
    data = torch.load(args.latent_cache, map_location="cpu")
    if args.num_classes and int(data["num_classes"]) != args.num_classes:
        raise ValueError(
            f"Cache has {data['num_classes']} classes but --num-classes="
            f"{args.num_classes}"
        )
    if int(data.get("image_size", args.image_size)) != args.image_size:
        raise ValueError(
            f"Latent cache was built for image size {data['image_size']} "
            f"but --image-size={args.image_size}. Re-run --stage encode --force."
        )
    print(
        f"[latents] loaded {args.latent_cache} | "
        f"train {tuple(data['z_train'].shape)}"
    )
    return data


# ---------------------------------------------------------------------------
# Diffusion model / training
# ---------------------------------------------------------------------------
def build_unet(
    latent_channels: int,
    latent_size: int,
    num_classes: int,
) -> UNet2DModel:
    if latent_size % 8 == 0:
        down_types = (
            "DownBlock2D",
            "AttnDownBlock2D",
            "AttnDownBlock2D",
            "AttnDownBlock2D",
        )
        up_types = (
            "AttnUpBlock2D",
            "AttnUpBlock2D",
            "AttnUpBlock2D",
            "UpBlock2D",
        )
        channels = (128, 256, 512, 512)
    elif latent_size % 4 == 0:
        down_types = ("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D")
        up_types = ("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D")
        channels = (128, 256, 512)
    elif latent_size % 2 == 0:
        down_types = ("DownBlock2D", "AttnDownBlock2D")
        up_types = ("AttnUpBlock2D", "UpBlock2D")
        channels = (128, 256)
    else:
        raise ValueError(
            f"Latent size {latent_size} is not compatible with a UNet. "
            "Expected an even latent dimension."
        )

    return UNet2DModel(
        sample_size=latent_size,
        in_channels=latent_channels,
        out_channels=latent_channels,
        block_out_channels=channels,
        down_block_types=down_types,
        up_block_types=up_types,
        layers_per_block=2,
        norm_num_groups=32,
        num_class_embeds=num_classes + 1,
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
        z_batch = z[start : start + batch_size].to(device)
        y_batch = y[start : start + batch_size].to(device)
        noise = torch.randn_like(z_batch)
        t = torch.randint(0, num_train_timesteps, (z_batch.size(0),), device=device)
        noisy = scheduler.add_noise(z_batch, noise, t)
        pred = unet(noisy, t, class_labels=y_batch).sample
        total += F.mse_loss(pred, noise, reduction="sum").item()
        count += noise.numel()
    unet.train()
    return total / max(count, 1)


def save_checkpoint(
    path: Path,
    unet: UNet2DModel,
    scheduler: DDPMScheduler,
    optimizer: torch.optim.Optimizer,
    ema: EMA | None,
    latent_data: dict,
    args: argparse.Namespace,
    epoch: int,
    global_step: int,
) -> None:
    payload = {
        "unet": unet.state_dict(),
        "unet_config": dict(unet.config),
        "scheduler_config": dict(scheduler.config),
        "optimizer": optimizer.state_dict(),
        "latent_mean": latent_data["mean"],
        "latent_std": latent_data["std"],
        "latent_channels": latent_data["latent_channels"],
        "latent_size": latent_data["latent_size"],
        "num_classes": latent_data["num_classes"],
        "image_size": latent_data["image_size"],
        "vae_source": latent_data["vae_source"],
        "vae_is_local": latent_data["vae_is_local"],
        "vae_scaling_factor": latent_data["vae_scaling_factor"],
        "epoch": epoch,
        "global_step": global_step,
    }
    if ema is not None:
        payload["unet_ema"] = {
            key: value.detach().cpu().clone() for key, value in ema.shadow.items()
        }
    atomic_torch_save(payload, path)
    # Small sidecar so --stage sample can find the VAE without loading the
    # (potentially multi-GB) optimizer checkpoint twice.
    save_json(
        path.parent / "vae_source.json",
        {
            "vae_source": latent_data["vae_source"],
            "vae_is_local": latent_data["vae_is_local"],
            "vae_scaling_factor": latent_data["vae_scaling_factor"],
        },
    )


def train_diffusion(
    args: argparse.Namespace,
    device: torch.device,
    latent_data: dict,
    outdir: Path,
) -> None:
    z_train = latent_data["z_train"]
    y_train = latent_data["y_train"]
    z_valid = latent_data["z_valid"][: args.eval_samples]
    y_valid = latent_data["y_valid"][: args.eval_samples]
    latent_channels = int(latent_data["latent_channels"])
    latent_size = int(latent_data["latent_size"])
    num_classes = int(latent_data["num_classes"])

    dataset = TensorDataset(z_train, y_train)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        pin_memory=device.type == "cuda",
    )
    unet = build_unet(latent_channels, latent_size, num_classes).to(device)
    scheduler = DDPMScheduler(
        num_train_timesteps=args.num_train_timesteps,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="epsilon",
    )
    optimizer = torch.optim.AdamW(
        unet.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    ema = EMA(unet, decay=args.ema_decay) if args.use_ema else None

    amp = args.amp
    if amp == "auto":
        amp = "bf16" if device.type == "cuda" else "none"
    use_amp = amp in ("bf16", "fp16") and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler(
        device.type, enabled=use_amp and amp == "fp16"
    )
    autocast = torch.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=use_amp
    )

    start_epoch = 0
    last_epoch = 0
    global_step = 0
    history = []
    if args.resume and not args.force and args.ldm_ckpt.exists():
        checkpoint = torch.load(args.ldm_ckpt, map_location="cpu")
        unet.load_state_dict(checkpoint["unet"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if ema is not None and "unet_ema" in checkpoint:
            ema.shadow = {
                key: value.to(device).clone()
                for key, value in checkpoint["unet_ema"].items()
            }
        start_epoch = int(checkpoint.get("epoch", 0))
        last_epoch = start_epoch
        global_step = int(checkpoint.get("global_step", 0))
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        history_path = outdir / "diffusion_history.json"
        if history_path.exists():
            with history_path.open("r", encoding="utf-8") as fh:
                history = json.load(fh)
        print(
            f"[diffusion] resumed epoch {start_epoch}, "
            f"step {global_step}"
        )

    print(
        f"[diffusion] {len(dataset)} latents | {num_classes} classes | "
        f"latent {latent_channels}x{latent_size}x{latent_size} | amp={amp}"
    )

    for epoch in range(start_epoch + 1, args.epochs + 1):
        last_epoch = epoch
        unet.train()
        running_loss = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(
            loader,
            desc=f"diffusion {epoch:03d}/{args.epochs:03d}",
            leave=False,
        )
        last_step = -1
        for step, (z, y) in enumerate(progress):
            z = z.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if args.p_uncond > 0.0:
                drop = torch.rand(y.shape, device=device) < args.p_uncond
                y = torch.where(
                    drop, torch.full_like(y, num_classes), y
                )

            with autocast:
                noise = torch.randn_like(z)
                t = torch.randint(
                    0, args.num_train_timesteps, (z.size(0),), device=device
                )
                noisy = scheduler.add_noise(z, noise, t)
                pred = unet(noisy, t, class_labels=y).sample
                loss = F.mse_loss(pred, noise)

            scaler.scale(loss / args.grad_accum).backward()
            last_step = step
            if (step + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        unet.parameters(), args.grad_clip
                    )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(unet)
                global_step += 1

            batch = z.size(0)
            running_loss += loss.item() * batch
            seen += batch
            progress.set_postfix(loss=f"{loss.item():.4f}")

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        # Finish a partial accumulation window at the end of an epoch.
        if last_step >= 0 and (last_step + 1) % args.grad_accum != 0:
            scaler.unscale_(optimizer)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(unet.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(unet)
            global_step += 1

        train_loss = running_loss / max(seen, 1)
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
        }
        if args.eval_every > 0 and (
            epoch % args.eval_every == 0 or epoch == args.epochs
        ):
            record["valid_loss"] = eval_diffusion_loss(
                unet,
                scheduler,
                z_valid,
                y_valid,
                device,
                args.num_train_timesteps,
            )
            print(
                f"[diffusion] epoch {epoch:03d} | train {train_loss:.4f} | "
                f"valid {record['valid_loss']:.4f}"
            )
        else:
            print(f"[diffusion] epoch {epoch:03d} | train {train_loss:.4f}")

        history.append(record)
        save_json(outdir / "diffusion_history.json", history)

        if args.save_every > 0 and (
            epoch % args.save_every == 0 or epoch == args.epochs
        ):
            save_checkpoint(
                args.ldm_ckpt,
                unet,
                scheduler,
                optimizer,
                ema,
                latent_data,
                args,
                epoch,
                global_step,
            )
            print(f"[diffusion] saved {args.ldm_ckpt}")

        if args.max_steps > 0 and global_step >= args.max_steps:
            print("[diffusion] reached --max-steps")
            break

    save_checkpoint(
        args.ldm_ckpt,
        unet,
        scheduler,
        optimizer,
        ema,
        latent_data,
        args,
        last_epoch,
        global_step,
    )
    print(f"[diffusion] final checkpoint {args.ldm_ckpt}")


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_latents(
    unet: UNet2DModel,
    scheduler: DDIMScheduler,
    vae: AutoencoderKL,
    mean: torch.Tensor,
    std: torch.Tensor,
    scaling_factor: float,
    labels: torch.Tensor,
    guidance_scale: float,
    device: torch.device,
) -> torch.Tensor:
    batch = labels.size(0)
    latent_size = unet.config.sample_size
    latents = torch.randn(
        batch,
        unet.config.in_channels,
        latent_size,
        latent_size,
        device=device,
    ) * scheduler.init_noise_sigma
    null_labels = torch.full_like(labels, unet.config.num_class_embeds - 1)

    for timestep in scheduler.timesteps:
        if guidance_scale > 0:
            model_input = torch.cat([latents, latents], dim=0)
            model_labels = torch.cat([labels, null_labels], dim=0)
        else:
            model_input = latents
            model_labels = labels
        noise = unet(model_input, timestep, class_labels=model_labels).sample
        if guidance_scale > 0:
            uncond, cond = noise.chunk(2, dim=0)
            noise = uncond + guidance_scale * (cond - uncond)
        latents = scheduler.step(noise, timestep, latents).prev_sample

    latents = latents * std.to(device) + mean.to(device)
    images = vae.decode(latents / scaling_factor).sample
    return ((images + 1.0) / 2.0).clamp(0.0, 1.0)


def sample_stage(
    args: argparse.Namespace,
    device: torch.device,
    vae: AutoencoderKL,
    outdir: Path,
) -> None:
    if not args.ldm_ckpt.exists():
        raise FileNotFoundError(f"LDM checkpoint not found: {args.ldm_ckpt}")
    # Load on CPU: the optimizer state alone is ~800 MB and is not needed
    # for sampling. Only the UNet is moved to the GPU.
    checkpoint = torch.load(args.ldm_ckpt, map_location="cpu")
    checkpoint.pop("optimizer", None)  # not needed for sampling
    unet = UNet2DModel.from_config(checkpoint["unet_config"])
    state = checkpoint["unet"]
    if args.use_ema and "unet_ema" in checkpoint:
        state = checkpoint["unet_ema"]
    unet.load_state_dict(state)
    unet.to(device).eval()

    scheduler = DDIMScheduler.from_config(checkpoint["scheduler_config"])
    scheduler.set_timesteps(args.num_inference_steps)
    mean = checkpoint["latent_mean"]
    std = checkpoint["latent_std"]
    scaling = float(checkpoint["vae_scaling_factor"])
    num_classes = int(checkpoint["num_classes"])

    classes = torch.linspace(
        0, num_classes - 1, steps=min(args.sample_classes, num_classes)
    ).long()
    labels = classes.to(device).repeat_interleave(args.samples_per_class)
    images = []
    for start in range(0, labels.size(0), args.sample_batch_size):
        images.append(
            sample_latents(
                unet,
                scheduler,
                vae,
                mean,
                std,
                scaling,
                labels[start : start + args.sample_batch_size],
                args.guidance_scale,
                device,
            )
        )
    images = torch.cat(images, dim=0).cpu()
    path = outdir / "samples.png"
    save_image(
        make_grid(images, nrow=args.samples_per_class, padding=2),
        path,
    )
    print(f"[sample] saved {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a latent diffusion model on ImageNet64/Tiny ImageNet.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=("all", "encode", "diffusion", "sample"),
        default="all",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="./data_in64/TINY_ILSVRC2012",
    )
    parser.add_argument("--train-subdir", type=str, default="train")
    parser.add_argument("--valid-subdir", type=str, default="valid")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--num-classes", type=int, default=200)
    parser.add_argument("--outdir", type=Path, default=Path("runs/imagenet64_ldm"))
    parser.add_argument(
        "--latent-cache",
        type=Path,
        default=None,
        help="Defaults to <outdir>/latents_imagenet64.pt.",
    )
    parser.add_argument(
        "--ldm-ckpt",
        type=Path,
        default=None,
        help="Defaults to <outdir>/ldm_imagenet64.pt.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true")

    parser.add_argument(
        "--vae-model", type=str, default=DEFAULT_VAE
    )
    parser.add_argument(
        "--vae-ckpt",
        type=str,
        default=None,
        help="Local diffusers AutoencoderKL folder or single-file checkpoint.",
    )
    parser.add_argument("--encode-batch-size", type=int, default=64)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", choices=("auto", "none", "bf16", "fp16"), default="auto")
    parser.add_argument("--p-uncond", type=float, default=0.1)
    parser.add_argument("--num-train-timesteps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-samples", type=int, default=2048)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema-decay", type=float, default=0.9999)

    parser.add_argument("--sample-classes", type=int, default=16)
    parser.add_argument("--samples-per-class", type=int, default=4)
    parser.add_argument("--sample-batch-size", type=int, default=16)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    return parser


def adopt_checkpoint_vae(args: argparse.Namespace) -> None:
    """Use the VAE recorded beside an existing checkpoint unless overridden."""
    if args.force:
        return
    if args.vae_ckpt is not None or args.vae_model != DEFAULT_VAE:
        return
    if not args.ldm_ckpt.exists():
        return

    sidecar = args.ldm_ckpt.parent / "vae_source.json"
    if not sidecar.exists():
        return
    try:
        with sidecar.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return

    source = meta.get("vae_source")
    if not source:
        return
    if bool(meta.get("vae_is_local")):
        args.vae_ckpt = source
    else:
        args.vae_model = source
    print(f"[vae] using VAE recorded in checkpoint: {source}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.outdir is None:
        raise ValueError("--outdir is required")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.latent_cache is None:
        args.latent_cache = args.outdir / "latents_imagenet64.pt"
    if args.ldm_ckpt is None:
        args.ldm_ckpt = args.outdir / "ldm_imagenet64.pt"
    if args.num_classes < 1:
        raise ValueError("--num-classes must be >= 1")
    if args.image_size < 1:
        raise ValueError("--image-size must be >= 1")
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.encode_batch_size < 1:
        raise ValueError("--encode-batch-size must be >= 1")
    if args.eval_samples < 1:
        raise ValueError("--eval-samples must be >= 1")
    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be >= 1")
    if args.samples_per_class < 1:
        raise ValueError("--samples-per-class must be >= 1")
    if args.sample_classes < 1:
        raise ValueError("--sample-classes must be >= 1")
    if args.sample_batch_size < 1:
        raise ValueError("--sample-batch-size must be >= 1")
    if args.num_inference_steps < 1:
        raise ValueError("--num-inference-steps must be >= 1")

    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"[setup] device={device}")
    print(f"[setup] data_root={args.data_root}")
    print(f"[setup] outdir={args.outdir}")
    print(f"[setup] latents={args.latent_cache}")
    print(f"[setup] ldm={args.ldm_ckpt}")

    need_vae = (
        args.stage in ("all", "encode", "sample")
        or not args.latent_cache.exists()
        or (args.stage == "diffusion" and args.force)
    )
    if need_vae and args.stage in ("all", "diffusion", "sample"):
        adopt_checkpoint_vae(args)
    vae = load_vae(args, device) if need_vae else None

    latent_data = None
    if args.stage in ("all", "encode", "diffusion"):
        if args.latent_cache.exists() and not args.force and args.stage != "encode":
            latent_data = load_latents(args)
        else:
            if vae is None:
                raise RuntimeError("VAE is required to build the latent cache")
            latent_data = build_latents(vae, args, device)
        if args.stage == "encode":
            return

    if args.stage in ("all", "diffusion"):
        if (
            args.stage == "all"
            and args.ldm_ckpt.exists()
            and not args.force
            and not args.resume
        ):
            print("[diffusion] checkpoint exists; skipping (use --force or --resume)")
        else:
            train_diffusion(args, device, latent_data, args.outdir)

    if args.stage in ("all", "sample"):
        if vae is None:
            raise RuntimeError("VAE is required for sampling")
        sample_stage(args, device, vae, args.outdir)


if __name__ == "__main__":
    main()

"""Inference / performance evaluation for the MNIST ACGAN.

This script evaluates a checkpoint produced by ``acgan_mnist.py`` against the
MNIST test split that sits next to the training split (same ``--data-root``).

It reports:

* Discriminator accuracy on the real MNIST test set (overall, per class,
  confusion matrix, validity accuracy).
* Generator class-conditional performance measured by D's auxiliary
  classifier, plus D's real/fake validity score on generated images.
* A Fréchet distance in D's 256-d feature space (``FD-D``). This is a
  lightweight proxy for FID; it is not the standard Inception FID.
* Generator and discriminator latency / throughput at several batch sizes.

Example
-------
    python gan/acgan_mnist_test.py \
        --checkpoint outputs/acgan_epoch50.pt \
        --data-root ./data \
        --samples-per-class 1000

The training script stores checkpoints as ``outputs/acgan_epoch{N}.pt``.
Adjust ``--checkpoint`` if training was launched from ``gan/`` instead of the
repository root.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from acgan_mnist import (  # noqa: E402
    Generator,
    Discriminator,
    LATENT_DIM,
    NUM_CLASSES,
)

IMG_SIZE = 28


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(convert(payload), fh, indent=2)


# ---------------------------------------------------------------------------
# Checkpoint / data
# ---------------------------------------------------------------------------
def load_models(
    checkpoint_path: Path, device: torch.device
) -> tuple[Generator, Discriminator, dict]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Training saves checkpoints to outputs/acgan_epoch{N}.pt."
        )

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except TypeError:
        # Older PyTorch versions do not accept weights_only.
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if not isinstance(checkpoint, dict) or "G" not in checkpoint or "D" not in checkpoint:
        raise KeyError(
            "Expected a checkpoint containing both 'G' and 'D' state dicts."
        )

    generator = Generator(LATENT_DIM, NUM_CLASSES).to(device)
    discriminator = Discriminator(NUM_CLASSES).to(device)
    generator.load_state_dict(checkpoint["G"])
    discriminator.load_state_dict(checkpoint["D"])
    generator.eval()
    discriminator.eval()
    return generator, discriminator, checkpoint


def build_test_loader(args: argparse.Namespace, device: torch.device) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),  # match training: [-1, 1]
        ]
    )
    dataset = datasets.MNIST(
        root=args.data_root,
        train=False,
        download=True,
        transform=transform,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_features(discriminator: Discriminator, images: torch.Tensor) -> torch.Tensor:
    """Return the 256-d pre-classifier features used by D."""
    feats = discriminator.features(images)
    return discriminator.pool(feats).flatten(1)


def update_confusion(
    confusion: torch.Tensor, targets: torch.Tensor, predictions: torch.Tensor
) -> None:
    indices = targets.cpu() * NUM_CLASSES + predictions.cpu()
    confusion += torch.bincount(
        indices, minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def per_class_metrics(confusion: torch.Tensor) -> dict:
    result = {}
    for cls in range(NUM_CLASSES):
        tp = int(confusion[cls, cls])
        fp = int(confusion[:, cls].sum()) - tp
        fn = int(confusion[cls, :].sum()) - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        result[str(cls)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(confusion[cls, :].sum()),
        }
    return result


@torch.no_grad()
def evaluate_real(
    discriminator: Discriminator,
    loader: DataLoader,
    device: torch.device,
    fd_samples: int,
) -> tuple[dict, torch.Tensor]:
    discriminator.eval()
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64)
    correct = 0
    total = 0
    validity_correct = 0
    validity_prob_sum = 0.0
    features = []
    features_collected = 0

    progress = tqdm(loader, desc="real test set", leave=False)
    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        validity, class_logits = discriminator(images)
        predictions = class_logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
        update_confusion(confusion, labels, predictions)

        probs = torch.sigmoid(validity.squeeze(1))
        validity_correct += (probs > 0.5).sum().item()
        validity_prob_sum += probs.sum().item()

        if features_collected < fd_samples:
            take = min(images.size(0), fd_samples - features_collected)
            features.append(extract_features(discriminator, images[:take]).cpu())
            features_collected += take

    n = max(total, 1)
    metrics = {
        "n": total,
        "accuracy": correct / n,
        "validity_accuracy": validity_correct / n,
        "mean_real_probability": validity_prob_sum / n,
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class_metrics(confusion),
    }
    return metrics, torch.cat(features, dim=0) if features else torch.empty(0, 256)


@torch.no_grad()
def evaluate_generated(
    generator: Generator,
    discriminator: Discriminator,
    device: torch.device,
    samples_per_class: int,
    batch_size: int,
    fd_samples: int,
) -> tuple[dict, torch.Tensor]:
    generator.eval()
    discriminator.eval()

    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64)
    correct = 0
    total = 0
    fake_validity_correct = 0
    fake_prob_sum = 0.0
    confidence_sum = 0.0
    features = []
    features_collected = 0

    for label in range(NUM_CLASSES):
        remaining = samples_per_class
        progress = tqdm(
            total=samples_per_class,
            desc=f"generate class {label}",
            leave=False,
        )
        while remaining > 0:
            batch = min(batch_size, remaining)
            z = torch.randn(batch, LATENT_DIM, device=device)
            labels = torch.full(
                (batch,), label, dtype=torch.long, device=device
            )
            images = generator(z, labels)

            validity, class_logits = discriminator(images)
            predictions = class_logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += batch
            update_confusion(confusion, labels, predictions)

            probs = torch.sigmoid(validity.squeeze(1))
            fake_validity_correct += (probs < 0.5).sum().item()
            fake_prob_sum += probs.sum().item()
            confidence_sum += F.softmax(class_logits, dim=1).max(dim=1).values.sum().item()

            if features_collected < fd_samples:
                take = min(batch, fd_samples - features_collected)
                features.append(
                    extract_features(discriminator, images[:take]).cpu()
                )
                features_collected += take

            remaining -= batch
            progress.update(batch)
        progress.close()

    n = max(total, 1)
    metrics = {
        "n": total,
        "samples_per_class": samples_per_class,
        "class_accuracy": correct / n,
        "mean_classifier_confidence": confidence_sum / n,
        "fake_validity_accuracy": fake_validity_correct / n,
        "mean_fake_probability": fake_prob_sum / n,
        "confusion_matrix": confusion.tolist(),
        "per_class_accuracy": {
            str(cls): int(confusion[cls, cls]) / max(samples_per_class, 1)
            for cls in range(NUM_CLASSES)
        },
    }
    return metrics, torch.cat(features, dim=0) if features else torch.empty(0, 256)


def covariance(features: torch.Tensor) -> torch.Tensor:
    features = features.double()
    centered = features - features.mean(dim=0, keepdim=True)
    return centered.t().matmul(centered) / max(features.size(0) - 1, 1)


def frechet_distance(real: torch.Tensor, fake: torch.Tensor) -> float:
    """Fréchet distance between two feature sets (FD-D, not Inception FID)."""
    if real.size(0) < 2 or fake.size(0) < 2:
        return float("nan")

    real = real.double()
    fake = fake.double()
    mu_real = real.mean(dim=0)
    mu_fake = fake.mean(dim=0)
    cov_real = covariance(real)
    cov_fake = covariance(fake)

    # trace(sqrt(C1 @ C2)) without scipy.
    eigenvalues = torch.linalg.eigvals(cov_real.matmul(cov_fake)).real.clamp_min(0)
    covmean_trace = eigenvalues.sqrt().sum()

    value = (
        (mu_real - mu_fake).pow(2).sum()
        + torch.trace(cov_real)
        + torch.trace(cov_fake)
        - 2.0 * covmean_trace
    )
    return float(value.clamp_min(0).item())


# ---------------------------------------------------------------------------
# Latency benchmarks
# ---------------------------------------------------------------------------
@torch.no_grad()
def benchmark_generator(
    generator: Generator,
    device: torch.device,
    batch_sizes: list[int],
    warmup: int,
    iterations: int,
) -> list[dict]:
    generator.eval()
    results = []
    for batch_size in batch_sizes:
        z = torch.randn(batch_size, LATENT_DIM, device=device)
        labels = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)

        for _ in range(warmup):
            generator(z, labels)
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()
        for _ in range(iterations):
            generator(z, labels)
        sync(device)
        elapsed = time.perf_counter() - start

        result = {
            "batch_size": batch_size,
            "iterations": iterations,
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
def benchmark_discriminator(
    discriminator: Discriminator,
    device: torch.device,
    batch_sizes: list[int],
    warmup: int,
    iterations: int,
) -> list[dict]:
    discriminator.eval()
    results = []
    for batch_size in batch_sizes:
        images = torch.randn(batch_size, 1, IMG_SIZE, IMG_SIZE, device=device)

        for _ in range(warmup):
            discriminator(images)
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()
        for _ in range(iterations):
            discriminator(images)
        sync(device)
        elapsed = time.perf_counter() - start

        result = {
            "batch_size": batch_size,
            "iterations": iterations,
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


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_confusion(confusion: torch.Tensor, path: Path, title: str) -> None:
    normalized = confusion.float() / confusion.sum(dim=1, keepdim=True).clamp_min(1)
    array = normalized.cpu().numpy()

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(array, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xlabel("predicted label")
    ax.set_ylabel("true / requested label")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    for row in range(NUM_CLASSES):
        for col in range(NUM_CLASSES):
            value = array[row, col]
            if value > 0.01:
                ax.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if value > 0.5 else "black",
                )
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def save_sample_grid(
    generator: Generator,
    device: torch.device,
    path: Path,
    n_per_class: int,
    seed: int = 0,
) -> None:
    generator.eval()
    # Build the noise on CPU so this also works on MPS, then move it.
    generator_state = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(
        n_per_class, LATENT_DIM, generator=generator_state
    ).to(device)

    fig, axes = plt.subplots(NUM_CLASSES, n_per_class, figsize=(n_per_class, NUM_CLASSES))
    for label in range(NUM_CLASSES):
        labels = torch.full((n_per_class,), label, dtype=torch.long, device=device)
        images = generator(z, labels).cpu()
        images = ((images + 1.0) / 2.0).clamp(0.0, 1.0)
        for col in range(n_per_class):
            ax = axes[label, col]
            ax.imshow(images[col, 0], cmap="gray", vmin=0.0, vmax=1.0)
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(str(label), rotation=0, labelpad=20, va="center")
    fig.suptitle(f"Generated samples (seed={seed})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inference/performance evaluation for the MNIST ACGAN.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/acgan_epoch50.pt"),
    )
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--outdir", type=Path, default=Path("outputs/acgan_eval"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=1000,
        help="Generated samples per class for conditional metrics.",
    )
    parser.add_argument(
        "--fd-samples",
        type=int,
        default=10000,
        help="Number of real/fake feature vectors for FD-D.",
    )
    parser.add_argument("--grid-per-class", type=int, default=8)

    parser.add_argument(
        "--benchmark-batches",
        type=str,
        default="1,32,128",
        help="Comma-separated batch sizes for latency testing.",
    )
    parser.add_argument("--benchmark-warmup", type=int, default=5)
    parser.add_argument("--benchmark-iters", type=int, default=20)
    return parser


def parse_batch_sizes(value: str) -> list[int]:
    sizes = []
    for piece in value.split(","):
        piece = piece.strip()
        if piece:
            sizes.append(int(piece))
    return sizes or [1]


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.samples_per_class < 1:
        raise ValueError("--samples-per-class must be >= 1")
    if args.fd_samples < 2:
        raise ValueError("--fd-samples must be >= 2")
    if args.grid_per_class < 1:
        raise ValueError("--grid-per-class must be >= 1")
    if args.benchmark_iters < 1:
        raise ValueError("--benchmark-iters must be >= 1")
    if args.benchmark_warmup < 0:
        raise ValueError("--benchmark-warmup must be >= 0")

    set_seed(args.seed)
    device = pick_device(args.device)
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] device={device}")
    print(f"[setup] checkpoint={args.checkpoint}")
    print(f"[setup] data_root={args.data_root}")
    print(f"[setup] outdir={args.outdir}")

    generator, discriminator, checkpoint = load_models(args.checkpoint, device)
    epoch = checkpoint.get("epoch", "?")
    print(f"[load] checkpoint epoch {epoch}")

    test_loader = build_test_loader(args, device)
    print(f"[data] test images: {len(test_loader.dataset)}")

    real_metrics, real_features = evaluate_real(
        discriminator, test_loader, device, args.fd_samples
    )
    print(
        f"[real] accuracy {real_metrics['accuracy']:.4f} | "
        f"validity acc {real_metrics['validity_accuracy']:.4f} | "
        f"mean real prob {real_metrics['mean_real_probability']:.4f}"
    )

    generated_metrics, generated_features = evaluate_generated(
        generator,
        discriminator,
        device,
        args.samples_per_class,
        args.batch_size,
        args.fd_samples,
    )
    print(
        f"[generated] class accuracy {generated_metrics['class_accuracy']:.4f} | "
        f"fake validity acc {generated_metrics['fake_validity_accuracy']:.4f} | "
        f"mean fake prob {generated_metrics['mean_fake_probability']:.4f}"
    )

    fd_d = frechet_distance(real_features, generated_features)
    print(f"[quality] FD-D (D features, not Inception FID): {fd_d:.4f}")

    batch_sizes = parse_batch_sizes(args.benchmark_batches)
    generator_latency = benchmark_generator(
        generator,
        device,
        batch_sizes,
        args.benchmark_warmup,
        args.benchmark_iters,
    )
    discriminator_latency = benchmark_discriminator(
        discriminator,
        device,
        batch_sizes,
        args.benchmark_warmup,
        args.benchmark_iters,
    )

    print("[latency] generator")
    for row in generator_latency:
        print(
            f"  batch {row['batch_size']:4d} | "
            f"{row['ms_per_batch']:8.3f} ms/batch | "
            f"{row['ms_per_image']:6.3f} ms/image | "
            f"{row['images_per_second']:10.1f} images/s"
        )
    print("[latency] discriminator")
    for row in discriminator_latency:
        print(
            f"  batch {row['batch_size']:4d} | "
            f"{row['ms_per_batch']:8.3f} ms/batch | "
            f"{row['ms_per_image']:6.3f} ms/image | "
            f"{row['images_per_second']:10.1f} images/s"
        )

    report = {
        "checkpoint": str(args.checkpoint),
        "epoch": epoch,
        "device": str(device),
        "torch_version": torch.__version__,
        "data_root": args.data_root,
        "real_test": real_metrics,
        "generated": generated_metrics,
        "fd_d": fd_d,
        "fd_d_real_samples": int(real_features.size(0)),
        "fd_d_generated_samples": int(generated_features.size(0)),
        "fd_d_note": (
            "Fréchet distance in the discriminator's 256-d feature space; "
            "not standard Inception FID."
        ),
        "latency": {
            "generator": generator_latency,
            "discriminator": discriminator_latency,
        },
    }
    report_path = args.outdir / "report.json"
    save_json(report_path, report)

    plot_confusion(
        torch.tensor(real_metrics["confusion_matrix"]),
        args.outdir / "confusion_real.png",
        "D classifier on real MNIST test set",
    )
    plot_confusion(
        torch.tensor(generated_metrics["confusion_matrix"]),
        args.outdir / "confusion_generated.png",
        "D classifier on generated samples (rows = requested)",
    )
    save_sample_grid(
        generator,
        device,
        args.outdir / "samples.png",
        args.grid_per_class,
        seed=args.seed,
    )

    print(f"[done] report: {report_path}")
    print(f"[done] confusion matrices and samples written to {args.outdir}")


if __name__ == "__main__":
    main()

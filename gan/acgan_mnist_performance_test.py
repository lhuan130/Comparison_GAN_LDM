"""Performance benchmark for the MNIST ACGAN, matched to the LDM benchmark.

There is already ``acgan_mnist_test.py``, which is a broader inspection/eval
script (large sample counts, confusion plots). This file is the ACGAN analogue
of ``ldm/ldm_mnist_performance_test.py``: same default generated-image count
(128 per class), same FD sample budget (2048), same latency batch sizes and
repeat counts, and a compact JSON report.

Metrics
-------
* Real MNIST test set: discriminator accuracy, validity accuracy, per-class
  precision/recall/F1.
* Generated samples: class accuracy via D's auxiliary head, confidence,
  fake-validity accuracy, per-class accuracy.
* Quality proxy: class-balanced Fréchet distance in D's 256-d feature space
  (``FD-D``), plus mean pairwise feature distance (diversity).
* Latency: generator, discriminator, and combined G+D at several batch sizes.

Example
-------
    python gan/acgan_mnist_performance_test.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from acgan_mnist_test import (  # noqa: E402
    LATENT_DIM,
    NUM_CLASSES,
    benchmark_discriminator,
    benchmark_generator,
    build_test_loader,
    evaluate_generated,
    evaluate_real,
    extract_features,
    frechet_distance,
    load_models,
    parse_batch_sizes,
    pick_device,
    save_json,
    save_sample_grid,
    set_seed,
    sync,
)


# ---------------------------------------------------------------------------
# Class-balanced feature collection / diversity
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_balanced_real_features(
    discriminator,
    loader: DataLoader,
    device: torch.device,
    per_class: int,
) -> torch.Tensor:
    """Collect the same number of real test features for every digit."""
    parts = [[] for _ in range(NUM_CLASSES)]
    counts = [0] * NUM_CLASSES

    for images, labels in tqdm(loader, desc="real features", leave=False):
        images = images.to(device, non_blocking=True)
        features = extract_features(discriminator, images)
        for cls in range(NUM_CLASSES):
            if counts[cls] >= per_class:
                continue
            indices = (labels == cls).nonzero(as_tuple=False).flatten()
            if indices.numel() == 0:
                continue
            take = min(per_class - counts[cls], indices.numel())
            parts[cls].append(features[indices[:take]].cpu())
            counts[cls] += take
        if all(count >= per_class for count in counts):
            break

    if any(count < per_class for count in counts):
        raise RuntimeError(
            "Not enough real test samples to build class-balanced features. "
            f"counts={counts}, requested per_class={per_class}."
        )
    return torch.cat([torch.cat(part, dim=0) for part in parts], dim=0)


def mean_pairwise_distance(features: torch.Tensor, max_samples: int) -> float:
    count = min(features.size(0), max_samples)
    if count < 2:
        return float("nan")

    # Evenly spaced indices avoid measuring only the first few classes.
    indices = torch.linspace(0, features.size(0) - 1, steps=count).long()
    flat = features[indices].reshape(count, -1).float()
    distances = torch.cdist(flat, flat)
    tri = torch.triu_indices(count, count, offset=1)
    return float(distances[tri[0], tri[1]].mean().item())


# ---------------------------------------------------------------------------
# Combined generation + discrimination latency
# ---------------------------------------------------------------------------
@torch.no_grad()
def benchmark_generator_discriminator(
    generator,
    discriminator,
    device: torch.device,
    batch_sizes: list[int],
    warmup: int,
    iterations: int,
) -> list[dict]:
    results = []
    for batch_size in batch_sizes:
        z = torch.randn(batch_size, LATENT_DIM, device=device)
        labels = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)

        for _ in range(warmup):
            discriminator(generator(z, labels))
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()
        for _ in range(iterations):
            discriminator(generator(z, labels))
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
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Performance benchmark for the MNIST ACGAN.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/acgan_epoch50.pt"),
    )
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--outdir", type=Path, default=Path("outputs/acgan_perf"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=128,
        help="Generated images per digit.",
    )
    parser.add_argument(
        "--fd-samples",
        type=int,
        default=2048,
        help="Feature budget for class-balanced FD-D.",
    )
    parser.add_argument("--diversity-samples", type=int, default=512)
    parser.add_argument("--grid-per-class", type=int, default=8)

    parser.add_argument(
        "--benchmark-batches",
        type=str,
        default="1,16,64",
        help="Comma-separated batch sizes for latency testing.",
    )
    parser.add_argument("--benchmark-warmup", type=int, default=1)
    parser.add_argument("--benchmark-iters", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.samples_per_class < 1:
        raise ValueError("--samples-per-class must be >= 1")
    if args.fd_samples < 2 * NUM_CLASSES:
        raise ValueError(
            f"--fd-samples must be >= {2 * NUM_CLASSES} for 2 samples per class"
        )
    if args.diversity_samples < 2:
        raise ValueError("--diversity-samples must be >= 2")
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
    print(f"[setup] outdir={args.outdir}")

    generator, discriminator, checkpoint = load_models(args.checkpoint, device)
    epoch = checkpoint.get("epoch", "?")
    print(f"[load] epoch {epoch}")

    test_loader = build_test_loader(args, device)
    print(f"[data] test images: {len(test_loader.dataset)}")

    # Real-test metrics. Pass fd_samples=0: balanced features are collected
    # separately below so the FD comparison is class-balanced.
    real_metrics, _ = evaluate_real(
        discriminator, test_loader, device, fd_samples=0
    )
    print(
        f"[real] accuracy {real_metrics['accuracy']:.4f} | "
        f"validity acc {real_metrics['validity_accuracy']:.4f} | "
        f"mean real prob {real_metrics['mean_real_probability']:.4f}"
    )

    generated_count = args.samples_per_class * NUM_CLASSES
    generated_metrics, generated_features = evaluate_generated(
        generator,
        discriminator,
        device,
        args.samples_per_class,
        args.batch_size,
        fd_samples=generated_count,
    )
    print(
        f"[generated] class accuracy {generated_metrics['class_accuracy']:.4f} | "
        f"fake validity acc {generated_metrics['fake_validity_accuracy']:.4f} | "
        f"mean fake prob {generated_metrics['mean_fake_probability']:.4f}"
    )

    # Class-balanced FD-D: equal real/fake features per digit.
    fd_per_class = min(
        args.fd_samples // NUM_CLASSES,
        args.samples_per_class,
    )
    real_features = collect_balanced_real_features(
        discriminator, test_loader, device, fd_per_class
    )
    fake_parts = []
    for cls in range(NUM_CLASSES):
        start = cls * args.samples_per_class
        fake_parts.append(generated_features[start : start + fd_per_class])
    fake_features = torch.cat(fake_parts, dim=0)
    fd_d = frechet_distance(real_features, fake_features)
    print(
        f"[quality] FD-D {fd_d:.4f} | "
        f"samples {real_features.size(0)} real / {fake_features.size(0)} fake"
    )

    diversity = mean_pairwise_distance(
        generated_features, args.diversity_samples
    )
    print(f"[diversity] mean pairwise L2 (D features): {diversity:.4f}")

    batch_sizes = parse_batch_sizes(args.benchmark_batches)
    if not batch_sizes or any(size < 1 for size in batch_sizes):
        raise ValueError("--benchmark-batches must contain positive integers")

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
    combined_latency = benchmark_generator_discriminator(
        generator,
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
            f"{row['ms_per_image']:8.3f} ms/image | "
            f"{row['images_per_second']:10.1f} images/s"
        )
    print("[latency] discriminator")
    for row in discriminator_latency:
        print(
            f"  batch {row['batch_size']:4d} | "
            f"{row['ms_per_image']:8.3f} ms/image | "
            f"{row['images_per_second']:10.1f} images/s"
        )
    print("[latency] generator + discriminator")
    for row in combined_latency:
        print(
            f"  batch {row['batch_size']:4d} | "
            f"{row['ms_per_image']:8.3f} ms/image | "
            f"{row['images_per_second']:10.1f} images/s"
        )

    sample_path = args.outdir / "acgan_samples.png"
    save_sample_grid(
        generator,
        device,
        sample_path,
        args.grid_per_class,
        seed=args.seed,
    )
    print(f"[sample] saved {sample_path}")

    report = {
        "checkpoint": str(args.checkpoint),
        "epoch": epoch,
        "device": str(device),
        "torch_version": torch.__version__,
        "real_test": real_metrics,
        "generated": generated_metrics,
        "quality": {
            "fd_d": fd_d,
            "fd_d_samples_per_class": fd_per_class,
            "fd_d_real_samples": int(real_features.size(0)),
            "fd_d_generated_samples": int(fake_features.size(0)),
            "mean_pairwise_l2": diversity,
            "mean_pairwise_samples": int(
                min(generated_features.size(0), args.diversity_samples)
            ),
            "note": (
                "FD-D is the Fréchet distance in the discriminator's 256-d "
                "feature space, not standard Inception FID."
            ),
        },
        "latency": {
            "generator": generator_latency,
            "discriminator": discriminator_latency,
            "generator_plus_discriminator": combined_latency,
        },
    }
    report_path = args.outdir / "report.json"
    save_json(report_path, report)
    print(f"[done] report: {report_path}")
    print(f"[done] sample grid: {sample_path}")


if __name__ == "__main__":
    main()

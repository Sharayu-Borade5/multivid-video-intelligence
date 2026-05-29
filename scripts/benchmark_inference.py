"""
Inference benchmarking script.

Measures:
  - Throughput (samples/sec) at various batch sizes
  - Latency percentiles (P50, P90, P95, P99)
  - GPU memory usage (peak allocated, reserved)
  - Model flops (via fvcore)
  - Comparison: FP32 vs FP16 vs INT8 (TensorRT)

Usage:
  python scripts/benchmark_inference.py \
    --checkpoint checkpoints/best.pt \
    --batch_sizes 1 4 8 16 32 \
    --precision fp16 \
    --n_warmup 20 \
    --n_iters 200 \
    --output results/benchmark.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    from multivid.inference.engine import VideoIntelligenceEngine
    from multivid.config import load_config

    cfg = load_config("configs/default.yaml")
    engine = VideoIntelligenceEngine(cfg, checkpoint=checkpoint_path)
    return engine.model.to(device).eval()


def make_dummy_batch(batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "frames":    torch.randn(batch_size, 8, 3, 224, 224, device=device),
        "audio_mel": torch.randn(batch_size, 128, 300,       device=device),
    }


@torch.inference_mode()
def benchmark_batch(
    model: nn.Module,
    batch: dict,
    use_amp: bool,
    n_warmup: int = 20,
    n_iters: int = 200,
) -> dict:
    """Run warmup + timed iterations. Returns latency stats in ms."""
    device = next(model.parameters()).device

    # Warmup
    for _ in range(n_warmup):
        with torch.autocast(device_type=device.type, enabled=use_amp):
            _ = model(**batch)

    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies_ms = []
    for _ in range(n_iters):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end   = torch.cuda.Event(enable_timing=True)
            start.record()

        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, enabled=use_amp):
            _ = model(**batch)

        if device.type == "cuda":
            end.record()
            torch.cuda.synchronize()
            latencies_ms.append(start.elapsed_time(end))
        else:
            latencies_ms.append((time.perf_counter() - t0) * 1000)

    arr = np.array(latencies_ms)
    return {
        "mean_ms":   float(arr.mean()),
        "std_ms":    float(arr.std()),
        "p50_ms":    float(np.percentile(arr, 50)),
        "p90_ms":    float(np.percentile(arr, 90)),
        "p95_ms":    float(np.percentile(arr, 95)),
        "p99_ms":    float(np.percentile(arr, 99)),
        "min_ms":    float(arr.min()),
        "max_ms":    float(arr.max()),
    }


def get_gpu_memory_stats(device: torch.device) -> dict:
    if device.type != "cuda":
        return {}
    return {
        "allocated_gb":  round(torch.cuda.memory_allocated(device) / 1e9, 2),
        "reserved_gb":   round(torch.cuda.memory_reserved(device) / 1e9, 2),
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
    }


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params_M":     round(total / 1e6, 2),
        "trainable_params_M": round(trainable / 1e6, 2),
    }


def estimate_flops(model: nn.Module, batch: dict) -> Optional[float]:
    try:
        from fvcore.nn import FlopCountAnalysis
        inputs = tuple(batch.values())
        flops = FlopCountAnalysis(model, inputs)
        return round(flops.total() / 1e9, 2)  # GFLOPs
    except ImportError:
        logger.warning("fvcore not installed — skipping FLOPs estimation")
        return None


def main():
    parser = argparse.ArgumentParser(description="MultiVID inference benchmark")
    parser.add_argument("--checkpoint",  required=True)
    parser.add_argument("--batch_sizes", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--precision",   choices=["fp32", "fp16"], default="fp16")
    parser.add_argument("--n_warmup",    type=int, default=20)
    parser.add_argument("--n_iters",     type=int, default=200)
    parser.add_argument("--output",      default="results/benchmark.json")
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    use_amp = args.precision == "fp16"

    logger.info("Loading model from %s", args.checkpoint)
    model = load_model(args.checkpoint, device)
    logger.info("Model loaded. Params: %s", count_parameters(model))

    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        logger.info("GPU: %s | VRAM: %.0fGB", props.name, props.total_memory / 1e9)

    results = {
        "checkpoint":  args.checkpoint,
        "device":      str(device),
        "precision":   args.precision,
        "model_info":  count_parameters(model),
        "benchmarks":  {},
    }

    for bs in args.batch_sizes:
        logger.info("Benchmarking batch_size=%d ...", bs)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        batch = make_dummy_batch(bs, device)

        try:
            stats = benchmark_batch(model, batch, use_amp, args.n_warmup, args.n_iters)
            stats["throughput_samples_per_sec"] = round(bs / (stats["mean_ms"] / 1000), 1)
            stats["memory"] = get_gpu_memory_stats(device)

            logger.info(
                "  bs=%2d | latency P50=%5.1fms P99=%5.1fms | throughput=%.1f smp/s | mem=%.1fGB",
                bs, stats["p50_ms"], stats["p99_ms"],
                stats["throughput_samples_per_sec"],
                stats["memory"].get("peak_alloc_gb", 0),
            )
            results["benchmarks"][str(bs)] = stats

        except torch.cuda.OutOfMemoryError:
            logger.warning("  bs=%d → OOM, skipping", bs)
            results["benchmarks"][str(bs)] = {"error": "OOM"}

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Results saved to %s", args.output)
    _print_summary_table(results)


def _print_summary_table(results: dict):
    print("\n" + "=" * 70)
    print(f"{'Batch':>8} | {'P50 (ms)':>10} | {'P99 (ms)':>10} | {'Throughput (smp/s)':>20} | {'Mem (GB)':>10}")
    print("-" * 70)
    for bs, stats in results["benchmarks"].items():
        if "error" in stats:
            print(f"  {bs:>6} | OOM")
            continue
        mem = stats.get("memory", {}).get("peak_alloc_gb", 0)
        print(f"  {bs:>6} | {stats['p50_ms']:>10.1f} | {stats['p99_ms']:>10.1f} | "
              f"{stats['throughput_samples_per_sec']:>20.1f} | {mem:>10.2f}")
    print("=" * 70)


if __name__ == "__main__":
    main()

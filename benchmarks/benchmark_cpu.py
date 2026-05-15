#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time

import torch

from diffusion_kernel.ops import ddim_step, ddim_step_pytorch, make_ddim_coefficients


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU benchmark for DDIM fused kernel")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    return parser.parse_args()


def bench_cpu(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()

    start = time.perf_counter()
    for _ in range(iters):
        fn()
    end = time.perf_counter()
    return (end - start) * 1000.0 / iters


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    shape = (args.batch, args.channels, args.height, args.width)

    alpha_bar_t = 0.65
    alpha_bar_prev = 0.62
    sigma_t = 0.03
    coeffs = make_ddim_coefficients(alpha_bar_t, alpha_bar_prev, sigma_t)

    x_t = torch.randn(*shape, dtype=dtype)
    eps_pred = torch.randn_like(x_t)
    noise = torch.randn_like(x_t)

    def baseline():
        return ddim_step_pytorch(
            x_t,
            eps_pred,
            noise,
            coeffs.coeff_x,
            coeffs.coeff_eps,
            coeffs.coeff_noise,
        )

    def fused():
        return ddim_step(
            x_t,
            eps_pred,
            noise,
            coeffs.coeff_x,
            coeffs.coeff_eps,
            coeffs.coeff_noise,
        )

    base_ms = bench_cpu(baseline, args.warmup, args.iters)
    fused_ms = bench_cpu(fused, args.warmup, args.iters)
    speedup = base_ms / fused_ms

    print("CPU DDIM Step Benchmark")
    print(f"shape={shape} dtype={dtype} threads={torch.get_num_threads()}")
    print(f"baseline_pytorch_ms={base_ms:.6f}")
    print(f"fused_extension_ms={fused_ms:.6f}")
    print(f"speedup={speedup:.3f}x")


if __name__ == "__main__":
    main()

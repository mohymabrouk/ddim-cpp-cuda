#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time

import torch

from diffusion_kernel.ops import ddim_step, ddim_step_pytorch, make_ddim_coefficients


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CUDA benchmark for DDIM fused kernel")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument(
        "--dtype", choices=("float16", "float32", "bfloat16"), default="float16"
    )
    return parser.parse_args()


def torch_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def bench_cuda(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    end = time.perf_counter()
    return (end - start) * 1000.0 / iters


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for benchmark_colab.py")

    args = parse_args()
    dtype = torch_dtype(args.dtype)
    shape = (args.batch, args.channels, args.height, args.width)
    device = "cuda"

    alpha_bar_t = 0.65
    alpha_bar_prev = 0.62
    sigma_t = 0.03
    coeffs = make_ddim_coefficients(alpha_bar_t, alpha_bar_prev, sigma_t)

    x_t = torch.randn(*shape, device=device, dtype=dtype)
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

    base_ms = bench_cuda(baseline, args.warmup, args.iters)
    fused_ms = bench_cuda(fused, args.warmup, args.iters)
    speedup = base_ms / fused_ms

    # correctness spot-check
    ref = baseline()
    out = fused()
    atol = 5e-3 if dtype in (torch.float16, torch.bfloat16) else 1e-5
    rtol = atol
    max_abs = (out - ref).abs().max().item()
    ok = torch.allclose(out, ref, atol=atol, rtol=rtol)

    props = torch.cuda.get_device_properties(0)
    print("CUDA DDIM Step Benchmark")
    print(
        f"gpu={props.name} shape={shape} dtype={dtype} torch={torch.__version__} "
        f"cuda={torch.version.cuda}"
    )
    print(f"baseline_pytorch_ms={base_ms:.6f}")
    print(f"fused_extension_ms={fused_ms:.6f}")
    print(f"speedup={speedup:.3f}x")
    print(f"correctness_allclose={ok} max_abs_error={max_abs:.6e}")


if __name__ == "__main__":
    main()

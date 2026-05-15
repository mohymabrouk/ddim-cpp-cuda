# Custom CUDA Kernel for Diffusion Samplers

This project provides a fused C++/CUDA kernel for a DDIM reverse step:

`x_{t-1} = coeff_x * x_t + coeff_eps * eps_pred + coeff_noise * noise`

It includes:
- CPU fallback kernel using ATen + `at::parallel_for` (good for local Ryzen testing)
- CUDA kernel for GPU acceleration
- Pure PyTorch reference implementation for correctness/perf comparison
- Tests and benchmark scripts (local CPU + Google Colab CUDA)

## Files

- `csrc/bindings.cpp`: pybind bindings and dispatch
- `csrc/ddim_cpu.cpp`: CPU fused kernel
- `csrc/ddim_cuda.cu`: CUDA fused kernel
- `diffusion_kernel/ops.py`: Python wrapper + DDIM coefficient builder
- `tests/test_ddim_step.py`: correctness tests
- `benchmarks/benchmark_cpu.py`: local CPU benchmark
- `benchmarks/benchmark_colab.py`: Colab GPU benchmark

## 1) Local Ryzen CPU Flow

### Prereqs
- Linux + Python 3.10+
- C++ compiler (`g++`)
- PyTorch (CPU wheel is fine)

### Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python3 -m pip install -r requirements.txt
python3 -m pip install -e . --no-build-isolation
```

### Run correctness tests

```bash
python3 -m pytest -q
```

### CPU benchmark

```bash
python3 benchmarks/benchmark_cpu.py --batch 8 --channels 4 --height 128 --width 128 --iters 300 --threads 16
```

## 2) Google Colab CUDA Flow

Runtime:
- `Runtime -> Change runtime type -> GPU`

Then run:

```bash
!git clone <your_repo_url>
%cd diffusion
!python3 -m pip install --upgrade pip
!python3 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
!python3 -m pip install -r requirements.txt
!python3 -m pip install -e . --no-build-isolation
!python3 -m pytest -q
!python3 benchmarks/benchmark_colab.py --batch 8 --channels 4 --height 256 --width 256 --dtype float16 --iters 400
```

Or run the bundled script after cloning:

```bash
!bash benchmarks/run_colab.sh
```

## 3) Using the kernel in Python

```python
import torch
from diffusion_kernel import ddim_step, make_ddim_coefficients

alpha_bar_t = 0.65
alpha_bar_prev = 0.62
sigma_t = 0.03
coeffs = make_ddim_coefficients(alpha_bar_t, alpha_bar_prev, sigma_t)

x_t = torch.randn(8, 4, 64, 64, device="cuda")
eps_pred = torch.randn_like(x_t)
noise = torch.randn_like(x_t)

x_prev = ddim_step(
    x_t,
    eps_pred,
    noise,
    coeffs.coeff_x,
    coeffs.coeff_eps,
    coeffs.coeff_noise,
)
```

## Notes

- If CUDA is not available during build, the extension compiles CPU-only and still works.
- The kernel currently supports floating dtypes:
  - CPU: `float32`, `float64`
  - CUDA: `float16`, `bfloat16`, `float32`, `float64`

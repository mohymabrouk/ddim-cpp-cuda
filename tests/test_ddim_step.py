import pytest
import torch

from diffusion_kernel.ops import (
    ddim_step,
    ddim_step_pytorch,
    make_ddim_coefficients,
)


def explicit_ddim_formula(x_t, eps_pred, noise, alpha_bar_t, alpha_bar_prev, sigma_t):
    sqrt_alpha_t = alpha_bar_t**0.5
    sqrt_alpha_prev = alpha_bar_prev**0.5
    sqrt_one_minus_alpha_t = (1.0 - alpha_bar_t) ** 0.5
    direction = max(1.0 - alpha_bar_prev - sigma_t**2, 0.0) ** 0.5

    pred_x0 = (x_t - sqrt_one_minus_alpha_t * eps_pred) / sqrt_alpha_t
    return sqrt_alpha_prev * pred_x0 + direction * eps_pred + sigma_t * noise


def atol_rtol_for_dtype(dtype: torch.dtype):
    if dtype == torch.float64:
        return 1e-10, 1e-10
    if dtype == torch.float16 or dtype == torch.bfloat16:
        return 5e-3, 5e-3
    return 1e-5, 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_matches_reference(dtype):
    alpha_bar_t = 0.7
    alpha_bar_prev = 0.68
    sigma_t = 0.01
    coeffs = make_ddim_coefficients(alpha_bar_t, alpha_bar_prev, sigma_t)

    x_t = torch.randn(8, 4, 32, 32, dtype=dtype).transpose(0, 1)
    eps_pred = torch.randn(8, 4, 32, 32, dtype=dtype).transpose(0, 1)
    noise = torch.randn(8, 4, 32, 32, dtype=dtype).transpose(0, 1)

    ref = ddim_step_pytorch(
        x_t,
        eps_pred,
        noise,
        coeffs.coeff_x,
        coeffs.coeff_eps,
        coeffs.coeff_noise,
    )
    out = ddim_step(
        x_t,
        eps_pred,
        noise,
        coeffs.coeff_x,
        coeffs.coeff_eps,
        coeffs.coeff_noise,
    )
    atol, rtol = atol_rtol_for_dtype(dtype)
    assert torch.allclose(out, ref, atol=atol, rtol=rtol)


def test_coefficients_equivalent_to_explicit_ddim():
    dtype = torch.float32
    alpha_bar_t = 0.9
    alpha_bar_prev = 0.88
    sigma_t = 0.02
    coeffs = make_ddim_coefficients(alpha_bar_t, alpha_bar_prev, sigma_t)

    x_t = torch.randn(2, 4, 16, 16, dtype=dtype)
    eps_pred = torch.randn_like(x_t)
    noise = torch.randn_like(x_t)

    ref = explicit_ddim_formula(
        x_t, eps_pred, noise, alpha_bar_t, alpha_bar_prev, sigma_t
    )
    out = ddim_step_pytorch(
        x_t,
        eps_pred,
        noise,
        coeffs.coeff_x,
        coeffs.coeff_eps,
        coeffs.coeff_noise,
    )
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_cuda_matches_reference(dtype):
    alpha_bar_t = 0.65
    alpha_bar_prev = 0.62
    sigma_t = 0.03
    coeffs = make_ddim_coefficients(alpha_bar_t, alpha_bar_prev, sigma_t)

    x_t = torch.randn(4, 4, 64, 64, device="cuda", dtype=dtype)
    eps_pred = torch.randn_like(x_t)
    noise = torch.randn_like(x_t)

    ref = ddim_step_pytorch(
        x_t,
        eps_pred,
        noise,
        coeffs.coeff_x,
        coeffs.coeff_eps,
        coeffs.coeff_noise,
    )
    out = ddim_step(
        x_t,
        eps_pred,
        noise,
        coeffs.coeff_x,
        coeffs.coeff_eps,
        coeffs.coeff_noise,
    )
    atol, rtol = atol_rtol_for_dtype(dtype)
    assert torch.allclose(out, ref, atol=atol, rtol=rtol)

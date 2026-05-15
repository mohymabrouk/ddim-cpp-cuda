from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    import diffusion_kernel_ext as _C
except ImportError:
    _C = None


@dataclass(frozen=True)
class DDIMCoefficients:
    coeff_x: float
    coeff_eps: float
    coeff_noise: float


def make_ddim_coefficients(
    alpha_bar_t: float,
    alpha_bar_prev: float,
    sigma_t: float,
) -> DDIMCoefficients:
    """
    Returns coefficients for:
      x_{t-1} = coeff_x * x_t + coeff_eps * eps_pred + coeff_noise * noise
    Derived from the DDIM update in Eq. (12), Song et al., ICLR 2021.
    """
    if not (0.0 < alpha_bar_t <= 1.0):
        raise ValueError("alpha_bar_t must be in (0, 1]")
    if not (0.0 < alpha_bar_prev <= 1.0):
        raise ValueError("alpha_bar_prev must be in (0, 1]")
    if sigma_t < 0.0:
        raise ValueError("sigma_t must be >= 0")

    sqrt_alpha_t = alpha_bar_t**0.5
    sqrt_alpha_prev = alpha_bar_prev**0.5
    sqrt_one_minus_alpha_t = (1.0 - alpha_bar_t) ** 0.5
    inside = 1.0 - alpha_bar_prev - sigma_t**2
    if inside < -1e-7:
        raise ValueError(
            "Invalid schedule: 1 - alpha_bar_prev - sigma_t^2 must be >= 0"
        )
    inside = max(inside, 0.0)
    direction_coeff = inside**0.5

    coeff_x = sqrt_alpha_prev / sqrt_alpha_t
    coeff_eps = direction_coeff - (
        (sqrt_alpha_prev * sqrt_one_minus_alpha_t) / sqrt_alpha_t
    )
    coeff_noise = sigma_t
    return DDIMCoefficients(coeff_x, coeff_eps, coeff_noise)


def ddim_step_pytorch(
    x_t: torch.Tensor,
    eps_pred: torch.Tensor,
    noise: torch.Tensor,
    coeff_x: float,
    coeff_eps: float,
    coeff_noise: float,
) -> torch.Tensor:
    return coeff_x * x_t + coeff_eps * eps_pred + coeff_noise * noise


def ddim_step(
    x_t: torch.Tensor,
    eps_pred: torch.Tensor,
    noise: torch.Tensor,
    coeff_x: float,
    coeff_eps: float,
    coeff_noise: float,
    *,
    force_fallback: bool = False,
) -> torch.Tensor:
    if x_t.shape != eps_pred.shape or x_t.shape != noise.shape:
        raise ValueError("x_t, eps_pred, and noise must have the same shape")
    if x_t.device != eps_pred.device or x_t.device != noise.device:
        raise ValueError("x_t, eps_pred, and noise must be on the same device")

    if force_fallback or _C is None:
        return ddim_step_pytorch(
            x_t, eps_pred, noise, coeff_x, coeff_eps, coeff_noise
        )

    if x_t.is_cuda and not torch.cuda.is_available():
        return ddim_step_pytorch(
            x_t, eps_pred, noise, coeff_x, coeff_eps, coeff_noise
        )

    return _C.ddim_step(x_t, eps_pred, noise, coeff_x, coeff_eps, coeff_noise)


def extension_loaded() -> bool:
    return _C is not None

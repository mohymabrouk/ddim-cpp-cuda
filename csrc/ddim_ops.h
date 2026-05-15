#pragma once

#include <torch/extension.h>

torch::Tensor ddim_step_cpu(
    const torch::Tensor& x_t,
    const torch::Tensor& eps_pred,
    const torch::Tensor& noise,
    double coeff_x,
    double coeff_eps,
    double coeff_noise);

#ifdef WITH_CUDA
torch::Tensor ddim_step_cuda(
    const torch::Tensor& x_t,
    const torch::Tensor& eps_pred,
    const torch::Tensor& noise,
    double coeff_x,
    double coeff_eps,
    double coeff_noise);
#endif

inline void check_inputs(
    const torch::Tensor& x_t,
    const torch::Tensor& eps_pred,
    const torch::Tensor& noise) {
  TORCH_CHECK(x_t.is_floating_point(), "x_t must be a floating point tensor");
  TORCH_CHECK(
      eps_pred.is_floating_point(),
      "eps_pred must be a floating point tensor");
  TORCH_CHECK(noise.is_floating_point(), "noise must be a floating point tensor");
  TORCH_CHECK(x_t.sizes() == eps_pred.sizes(), "x_t and eps_pred size mismatch");
  TORCH_CHECK(x_t.sizes() == noise.sizes(), "x_t and noise size mismatch");
  TORCH_CHECK(
      x_t.device() == eps_pred.device(),
      "x_t and eps_pred must be on the same device");
  TORCH_CHECK(
      x_t.device() == noise.device(),
      "x_t and noise must be on the same device");
}

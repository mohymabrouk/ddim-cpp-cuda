#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include "ddim_ops.h"

template <typename scalar_t>
__global__ void ddim_step_kernel(
    const scalar_t* x_t,
    const scalar_t* eps_pred,
    const scalar_t* noise,
    scalar_t* out,
    int64_t numel,
    scalar_t coeff_x,
    scalar_t coeff_eps,
    scalar_t coeff_noise) {
  const auto idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    out[idx] = coeff_x * x_t[idx] + coeff_eps * eps_pred[idx] +
        coeff_noise * noise[idx];
  }
}

torch::Tensor ddim_step_cuda(
    const torch::Tensor& x_t,
    const torch::Tensor& eps_pred,
    const torch::Tensor& noise,
    double coeff_x,
    double coeff_eps,
    double coeff_noise) {
  TORCH_CHECK(x_t.is_cuda(), "ddim_step_cuda expected a CUDA tensor");
  c10::cuda::CUDAGuard device_guard(x_t.device());

  auto out = torch::empty_like(x_t);
  const auto numel = x_t.numel();
  constexpr int threads = 256;
  const int blocks = (static_cast<int>(numel) + threads - 1) / threads;

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf,
      at::kBFloat16,
      x_t.scalar_type(),
      "ddim_step_cuda",
      [&] {
        const auto c_x = static_cast<scalar_t>(coeff_x);
        const auto c_eps = static_cast<scalar_t>(coeff_eps);
        const auto c_noise = static_cast<scalar_t>(coeff_noise);

        ddim_step_kernel<scalar_t><<<blocks, threads>>>(
            x_t.data_ptr<scalar_t>(),
            eps_pred.data_ptr<scalar_t>(),
            noise.data_ptr<scalar_t>(),
            out.data_ptr<scalar_t>(),
            numel,
            c_x,
            c_eps,
            c_noise);
      });

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

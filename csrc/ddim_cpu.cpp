#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>

#include "ddim_ops.h"

torch::Tensor ddim_step_cpu(
    const torch::Tensor& x_t,
    const torch::Tensor& eps_pred,
    const torch::Tensor& noise,
    double coeff_x,
    double coeff_eps,
    double coeff_noise) {
  TORCH_CHECK(!x_t.is_cuda(), "ddim_step_cpu expected a CPU tensor");

  auto out = torch::empty_like(x_t);
  const auto numel = x_t.numel();

  AT_DISPATCH_FLOATING_TYPES(
      x_t.scalar_type(), "ddim_step_cpu", [&] {
        const auto* x_ptr = x_t.data_ptr<scalar_t>();
        const auto* eps_ptr = eps_pred.data_ptr<scalar_t>();
        const auto* noise_ptr = noise.data_ptr<scalar_t>();
        auto* out_ptr = out.data_ptr<scalar_t>();

        const scalar_t c_x = static_cast<scalar_t>(coeff_x);
        const scalar_t c_eps = static_cast<scalar_t>(coeff_eps);
        const scalar_t c_noise = static_cast<scalar_t>(coeff_noise);

        at::parallel_for(0, numel, 4096, [&](int64_t begin, int64_t end) {
          for (int64_t i = begin; i < end; ++i) {
            out_ptr[i] = c_x * x_ptr[i] + c_eps * eps_ptr[i] +
                c_noise * noise_ptr[i];
          }
        });
      });

  return out;
}

#include <torch/extension.h>

#include "ddim_ops.h"

torch::Tensor ddim_step(
    const torch::Tensor& x_t,
    const torch::Tensor& eps_pred,
    const torch::Tensor& noise,
    double coeff_x,
    double coeff_eps,
    double coeff_noise) {
  check_inputs(x_t, eps_pred, noise);

  auto x_t_contig = x_t.contiguous();
  auto eps_contig = eps_pred.contiguous();
  auto noise_contig = noise.contiguous();

  if (x_t_contig.is_cuda()) {
#ifdef WITH_CUDA
    return ddim_step_cuda(
        x_t_contig, eps_contig, noise_contig, coeff_x, coeff_eps, coeff_noise);
#else
    TORCH_CHECK(false, "This extension was built without CUDA support");
#endif
  }
  return ddim_step_cpu(
      x_t_contig, eps_contig, noise_contig, coeff_x, coeff_eps, coeff_noise);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "ddim_step",
      &ddim_step,
      "DDIM reverse step fused kernel (CPU/CUDA)",
      pybind11::arg("x_t"),
      pybind11::arg("eps_pred"),
      pybind11::arg("noise"),
      pybind11::arg("coeff_x"),
      pybind11::arg("coeff_eps"),
      pybind11::arg("coeff_noise"));
}

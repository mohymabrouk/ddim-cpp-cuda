from pathlib import Path

from setuptools import find_packages, setup

import torch
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension, CUDA_HOME


ROOT = Path(__file__).parent.resolve()


def get_extensions():
    sources = [
        str(ROOT / "csrc" / "bindings.cpp"),
        str(ROOT / "csrc" / "ddim_cpu.cpp"),
    ]
    define_macros = []
    extra_compile_args = {"cxx": ["-O3", "-std=c++17"]}
    extension_cls = CppExtension

    has_torch_cuda = torch.version.cuda is not None
    if CUDA_HOME is not None and has_torch_cuda:
        sources.append(str(ROOT / "csrc" / "ddim_cuda.cu"))
        define_macros.append(("WITH_CUDA", None))
        extra_compile_args["nvcc"] = ["-O3", "--use_fast_math"]
        extension_cls = CUDAExtension

    return [
        extension_cls(
            name="diffusion_kernel_ext",
            sources=sources,
            define_macros=define_macros,
            extra_compile_args=extra_compile_args,
        )
    ]


setup(
    name="diffusion-kernel",
    version="0.1.0",
    description="Custom C++/CUDA kernel for DDIM reverse diffusion step",
    packages=find_packages(exclude=("tests", "benchmarks")),
    ext_modules=get_extensions(),
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
    zip_safe=False,
)

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="hisparse_resolve_sm75",
    ext_modules=[
        CUDAExtension(
            name="hisparse_resolve_sm75",
            sources=["hisparse_resolve_sm75.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-arch=sm_75", "--use_fast_math"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

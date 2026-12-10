from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="qsa_sm75_ext",
    ext_modules=[
        CUDAExtension(
            name="qsa_sm75_ext",
            sources=["qsa_sm75_kernels.cu"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "-arch=sm_75", "--use_fast_math", "-Xptxas=-v"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

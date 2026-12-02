"""Compile native operators used by the backbones."""

from backbones.common.paths import REPO_ROOT


def build_extension(module, *, cuda, nvcc_flags=(), macros=(), static_cudart=False):
    """Compile the native sources in the given operator package."""
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension

    source_dir = REPO_ROOT.joinpath(*module.split("."), "csrc")
    sources = sorted(source_dir.glob("*.cpp"))
    compiler_args = {"cxx": ["-O3"]}
    extension = CUDAExtension if cuda else CppExtension
    if cuda:
        sources += sorted(source_dir.glob("*.cu"))
        compiler_args["nvcc"] = ["-O3", *nvcc_flags]

    operator = extension(
        name=f"{module}._C",
        sources=[str(path) for path in sources],
        define_macros=list(macros),
        extra_compile_args=compiler_args,
    )
    if static_cudart:
        operator.libraries = ["cudart_static" if lib == "cudart" else lib for lib in operator.libraries]
    setup(
        name=module.replace(".", "-"),
        packages=[],
        ext_modules=[operator],
        cmdclass={"build_ext": BuildExtension.with_options(no_python_abi_suffix=True)},
        script_args=["build_ext", "--inplace"],
    )


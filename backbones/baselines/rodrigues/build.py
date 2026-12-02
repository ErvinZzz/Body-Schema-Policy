"""Build the Rodrigues transport extension in place."""

import argparse
import os

from backbones.common.build import build_extension


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()

    import torch

    cuda = torch.cuda.is_available() or os.environ.get("FORCE_CUDA") == "1"
    macros = ("WITH_CUDA", "THRUST_IGNORE_CUB_VERSION_CHECK") if cuda else ()
    build_extension(
        "backbones.baselines.rodrigues.operator", cuda=cuda,
        nvcc_flags=[f"-D{name}" for name in macros],
        macros=[(name, None) for name in macros],
        static_cudart=True,
    )


if __name__ == "__main__":
    main()

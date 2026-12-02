"""Build the BSP screw extension in place."""

import argparse
import os

from backbones.common.build import build_extension


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator", choices=("screw",), nargs="?")
    parser.parse_args()

    flags = ["-lineinfo"]
    if os.environ.get("SCREW_FAST_MATH", "1") != "0":
        flags.append("--use_fast_math")
    build_extension("backbones.bsp.operators.screw", cuda=True, nvcc_flags=flags)


if __name__ == "__main__":
    main()

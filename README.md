<div align="center">
<h1>Body Schema Policy: Body as the Vision–Action Interface for Efficient Robot Loco-Manipulation</h1>

<a href="https://arxiv.org/abs/2611.22713"><img src="https://img.shields.io/badge/arXiv-2611.22713-b31b1b" alt="arXiv"></a>
<a href="https://www.lechen-zhang.com/BSP/"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>

Lechen Zhang, Chenyuan Chen, Muxin Zhou, Zewen He, Yoshihiko Nakamura

Mohamed bin Zayed University of Artificial Intelligence
</div>

```bibtex
@article{zhang2026bsp,
    title   = {Body Schema Policy: Body as the Vision--Action Interface for Efficient Robot Loco-Manipulation},
    author  = {Zhang, Lechen and Chen, Chenyuan and Zhou, Muxin and He, Zewen and Nakamura, Yoshihiko},
    journal = {arXiv preprint arXiv:2611.22713},
    year    = {2026}
}
```

## Overview

Reference implementation of *Body Schema Policy*. SIMPLE and ManiSkill-HAB use the same body-schema denoiser, visual encoder, and diffusion code. All commands run from the repository root. Training and evaluation are described in the [SIMPLE guide](experiments/imitation/benchmarks/simple/README.md) for the Unitree G1 and the [ManiSkill-HAB guide](experiments/imitation/benchmarks/mshab/README.md) for Fetch.

[Backbones](backbones/) contains BSP and, under [baselines](backbones/baselines/), all comparison models. [Experiments](experiments/) contains the two imitation benchmarks. Both import the same backbones and share normalization, diffusion scheduling, and EMA utilities.

```text
Body-Schema-Policy/
├── backbones/
│   ├── bsp/                  # Body-schema layers, denoiser, and screw-transport kernel
│   ├── common/               # Vision encoder, temporal blocks, and build utilities
│   └── baselines/
│       ├── rodrigues/        # Rodrigues Network (upstream layers and operator)
│       ├── diffusion_policy/
│       ├── patch_policy/
│       └── pi05/             # External OpenPI adapter
├── experiments/
│   └── imitation/
│       ├── benchmarks/
│       │   ├── simple/
│       │   └── mshab/
│       ├── policy/           # Shared diffusion, normalization, and EMA
│       └── requirements/
├── docs/
├── licenses/                 # Licenses of included third-party code
└── LICENSE
```

See the [reproduction guide](docs/reproducibility.md) for required datasets, checkpoints, and simulator assets. See the [third-party notices](docs/third-party.md) for source provenance.

## Acknowledgements

This codebase adapts code from the following projects. We thank their authors for releasing them.

- [Rodrigues Network](https://github.com/mzhmxzh/RodriguesNetwork): the Rodrigues Network baseline and its CUDA operator, in [backbones/baselines/rodrigues](backbones/baselines/rodrigues/).
- [DINOv2](https://github.com/facebookresearch/dinov2): the visual encoder, loaded through Torch Hub at a pinned revision.
- [Diffusion Policy](https://github.com/real-stanford/diffusion_policy): the FiLM-conditioned Conv1D blocks of BSP's temporal decoder and the U-Net baseline.
- [SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE): the Unitree G1 benchmark, data format and evaluator. Our SIMPLE trainer and server follow its reference diffusion-policy trainer and server.

The ManiSkill-HAB experiments build on [MS-HAB](https://github.com/arth-shukla/mshab) and [ManiSkill](https://github.com/haosulab/ManiSkill). The SIMPLE image preprocessing and the π0.5 baseline follow [Ψ0](https://github.com/physical-superintelligence-lab/Psi0), and the Patch Policy baseline ports [Patch Policy](https://arxiv.org/abs/2607.18236).

## License

Our code is released under the [MIT License](LICENSE). Code from other projects keeps its original license; see the [third-party notices](docs/third-party.md).

# Third-party provenance

## What BSP runs

BSP is our own code: the body-schema layers, denoiser, screw-transport CUDA
kernel and its PyTorch reference in `backbones/bsp/`, the DINOv2 token encoder
in `backbones/common/vision.py`, the diffusion, normalization and EMA code in
`experiments/imitation/policy/`, and the SIMPLE and ManiSkill-HAB adapters in
`experiments/imitation/benchmarks/`.

BSP borrows one component: the FiLM-conditioned Conv1D residual block of
[Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (MIT),
which its temporal decoder uses (`backbones/common/temporal_blocks.py`).
DINOv2 and the diffusers DDPM scheduler are external dependencies loaded at
run time.

A BSP policy loads no code from the Rodrigues Network repository or from the
other baselines in `backbones/baselines/`.

## Code used only for baselines

The code below comes from other repositories and runs only in baseline
experiments. The forward-kinematics study (Section 4.4) is not part of this
release.

| Component | Used by | Source |
| --- | --- | --- |
| `backbones/baselines/rodrigues/network.py` | Rodrigues Network baseline (SIMPLE, ManiSkill-HAB) | [Rodrigues Network](https://github.com/mzhmxzh/RodriguesNetwork) `src/networks/backbones/rodrigues_network.py` at commit `d867464`. Unchanged except for its two import lines. |
| `backbones/baselines/rodrigues/operator/` | Rodrigues Network baseline | The same repository's `rodrigues_transform/rodrigues_transform/` package (Python wrapper and CUDA sources), unchanged. Its `setup.py` declares the Apache License 2.0 ([licenses/Apache-2.0.txt](../licenses/Apache-2.0.txt)). `backbones/baselines/rodrigues/build.py` is our build script for it. |
| `backbones/baselines/rodrigues/mlp.py` | Rodrigues Network baseline | The same repository's `src/networks/backbones/mlp.py`, unchanged. |
| `backbones/baselines/diffusion_policy/unet.py` | Diffusion Policy baseline and its token variant | `ConditionalUnet1D` is Diffusion Policy's (MIT, [licenses/Diffusion-Policy-MIT.txt](../licenses/Diffusion-Policy-MIT.txt)). `ConditionalUnet1DXAttn` is ours. |
| `backbones/baselines/patch_policy/` | Patch Policy baseline | PyTorch port of the diffusion head described in [Patch Policy](https://arxiv.org/abs/2607.18236). Parts follow Diffusion Policy's `TransformerForDiffusion` (MIT). The module docstring lists its sources and differences. |
| `backbones/baselines/pi05/` | π0.5 baseline on ManiSkill-HAB | Adapter for the external [Ψ0 OpenPI](https://github.com/physical-superintelligence-lab/Psi0/tree/main/baselines/pi05) implementation. |

The Rodrigues Network baseline in SIMPLE and ManiSkill-HAB stacks the
upstream `RodriguesBlock` inside the same denoiser as BSP, so both models read
the same patch tokens. `backbones/baselines/rodrigues/denoising.py` is our adapter for
this. Its readout follows the upstream `RodriguesDenoiser`
(`src/networks/imitation/rodrigues_denoiser.py`).

## External benchmarks, models and assets

| Component | Source |
| --- | --- |
| DINOv2 | [Meta DINOv2](https://github.com/facebookresearch/dinov2), loaded through Torch Hub at a pinned commit. Weights are obtained upstream. |
| SIMPLE | [SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE), an external simulator and evaluator. The launcher invokes the upstream CLI. |
| ManiSkill-HAB | [MS-HAB](https://github.com/arth-shukla/mshab) and [ManiSkill](https://github.com/haosulab/ManiSkill), external simulator dependencies. |
| Fetch instructions | The fixed instruction vectors in `experiments/imitation/benchmarks/mshab/language/` use [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14). |

The [MIT License](../LICENSE) covers our code. The components listed above
keep their own licenses. The Rodrigues Network repository has no top-level
license file; only its extension package declares Apache 2.0. Confirm redistribution terms for the
copied Python files with its authors.

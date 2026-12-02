# Reproduction coverage

This code follows the [Body Schema Policy paper](https://arxiv.org/abs/2611.22713) and its supplementary material. Keep the shipped model interfaces and use the run configuration associated with each result when replaying it.

The [backbones](../backbones/) directory contains BSP, with the comparison models in [backbones/baselines](../backbones/baselines/). The [imitation experiments](../experiments/imitation/) provide SIMPLE and ManiSkill-HAB adapters around those models.

| Paper item | Included | Inputs or code still needed |
| --- | --- | --- |
| Table 1, SIMPLE | BSP trainer, checkpoint server, local DP U-Net, Rodrigues and Patch Policy heads, dataset validation, and a launcher for official SIMPLE | Per-task training and evaluation dataset revisions, the exact official evaluator commit, release-authorized checkpoints and their run configs. Foundation-model baseline training follows upstream implementations. |
| Table 2, ManiSkill-HAB | Fetch adapter, Table 2 training presets, demonstration conversion, visible-goal re-rendering, instruction embeddings, π0.5 adapter, and seeded rollouts. | Public SetTable demonstrations and simulator assets. To replay trained weights, obtain the original checkpoints. The π0.5 training and serving commands require the recorded Ψ0 OpenPI environment. |
| Table 3, real G1 | The shared screw operator | The 47-coordinate policy, HoloMotion integration, data adapter, and run configs. |
| Table 4, SIMPLE ablations | Body schema, visual pooling, ResNet and DINOv2 options, and U-Net variants | Each variant's training configuration and evaluation set identifiers. |
| Section 4.4 / supplement D.2, FK | Not part of this release | The forward-kinematics study code. |
| Supplement D.3 and D.4 | Single-frame denoising probe, final-step sensitivity implementation and serving instrument | Exact figure frame and noise manifests, analysis checkpoints, base-command map generation and intervention aggregation. |
| Supplement D.5, SONIC latent control | The shared policy and screw operator | The exact latent-motion model, controller adapter, and run configs for the reported limitation study. |

## Evaluator and training configuration

Table 1 uses [official SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE) with Isaac Sim 4.5. The launcher calls the official CLI with the installed simulator environment, the selected episode directory, and the matching AMO or decoupled WBC client. The upstream `main` branch can receive evaluation fixes. The exact Table 1 commit and episode hashes still need to accompany the released checkpoints and run configs.

The included policy trainer is single-device with optional gradient accumulation. The supplement reports one A100 40 GB GPU at batch size 128; the stored run configurations use batch 128, or batch 64 with two accumulation steps.

Policy checkpoints bind the DINOv2 source revision, the normalizer, and the model tensors. Keep those bindings when packaging checkpoints; the serving code verifies them. Checkpoints written before the release load unchanged: the BSP and Rodrigues blocks rename their earlier parameter names on load, and `experiments/imitation/benchmarks/simple/run_config.py` reads their stored configurations. Torch Hub and the simulator depend on external sources and assets.

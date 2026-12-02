# SIMPLE policy

Run the commands from the repository root. The serving and training environment uses Python 3.12, NVIDIA CUDA 12.8, a compatible compiler and `nvcc`. The SIMPLE simulator runs in its own environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install setuptools wheel
python -m pip install -r experiments/imitation/requirements/simple.txt
python -m experiments.imitation.benchmarks.simple.train --help
python -m experiments.imitation.benchmarks.simple.serve --help
```

The screw kernel builds on its first CUDA call, or can be prebuilt with `python -m backbones.bsp.operators.build`. Build the Rodrigues extension before training or serving a Rodrigues checkpoint.

```bash
python -m backbones.baselines.rodrigues.build
```

DINOv2 ViT-S/14 loads through Torch Hub at the revision pinned in the [shared vision encoder](../../../../backbones/common/vision.py). The initial download requires network access. Keep the same DINOv2 source and local weight cache when reproducing a run offline. Set `TORCH_HOME` to the prepared Torch Hub cache when running offline.

## Train BSP

`TRAIN_DATA` points to one extracted SIMPLE LeRobot task with `meta/`, `data/`, and `videos/`. The paper uses the designated demonstration revision for each task. The normalization statistics come from those same training examples.

```bash
export TRAIN_DATA=/path/to/extracted/task
export RUN_DIR="$PWD/runs/bsp"
python -m experiments.imitation.benchmarks.simple.validate_data "$TRAIN_DATA"
python -m experiments.imitation.benchmarks.simple.train \
  --data-root "$TRAIN_DATA" --out-dir "$RUN_DIR" \
  --backbone bsp --vis-tokens --vis-token-src dinov2 --encoder-tuning full \
  --max-steps 40000 --batch-size 64 --grad-accum 2 --seed 2027
```

This is the included single-device launcher with effective batch 128. Use the run configuration supplied with an original checkpoint to recover task-specific settings. The training objective is 100-step DDPM. `--smoke 2` runs two optimizer updates with the same configured schedule and is a useful local integration check.

Run configurations of checkpoints written before the release record the BSP backbone as `naive_screw`; the trainer, the server and the analysis tools read it as `bsp`.

The trainer also exposes the [Rodrigues Network](../../../../backbones/baselines/rodrigues/) with `--backbone rodrigues --kin-preset official_l6`, [Diffusion Policy](../../../../backbones/baselines/diffusion_policy/) with `--backbone unet`, and [Patch Policy](../../../../backbones/baselines/patch_policy/) with `--backbone patchpolicy --vis-tokens`. The paper's size-matched baselines use `--kin-attention-dim 192 --kin-link-channels 8` for the Rodrigues Network, `--down-dims 96 192 384` for Diffusion Policy, and `--patchpolicy-n-emb 304 --patchpolicy-raw-tokens` (eight layers, four heads) for Patch Policy. Encoder settings and the visual interface (`--vis-tokens` or the pooled feature) follow each run's configuration.

## Serve and evaluate

```bash
export CKPT="$RUN_DIR/ckpt_40000.pt"
python -m experiments.imitation.benchmarks.simple.serve --ckpt "$CKPT" --host 127.0.0.1 \
  --diffusion-iters 10 --timestep-spacing trailing
```

The server reconstructs architecture and preprocessing from the checkpoint. For a checkpoint without an embedded normalizer (the earliest Rodrigues Network runs), add `--data-root "$TRAIN_DATA"`. BSP executes the returned 16-action chunk. The paper's latency fast path uses `--fast-path` with a supported BSP checkpoint. Use the reference path for the closed-loop scores. The diffusion baselines use their recorded inference schedules.

Environment switches of the server:

| Variable | Effect |
| --- | --- |
| `SERVE_DIFFUSION_ITERS`, `SERVE_TIMESTEP_SPACING`, `SERVE_FAST_PATH` | Defaults for `--diffusion-iters`, `--timestep-spacing` and `--fast-path`. |
| `SERVE_ACT_HORIZON` | Number of actions returned per query (default: the 16-step chunk). |
| `SERVE_RNG_MODE`, `SERVE_NOISE_SEED`, `SERVE_PAIRED_ALLOW_STATE_FALLBACK` | `official_stream` (default) advances one seeded sampling stream, as the SIMPLE reference server does; `paired_request_hash` seeds each request from the seed and the client's episode and step ids, so compared policies draw the same noise. |
| `SERVE_IMAGE_OVERRIDE`, `SERVE_IMAGE_ASSET`, `SERVE_IMAGE_SEED`, `SERVE_DERIVE_PROTOCOL_IDS` | Replace the camera frame: `blank` (a fixed frame from an asset), `shuffle`, `freeze`, `shift15` or `jitter` ([image overrides](analysis/image_override.py)). |
| `SERVE_ATTN_DUMP` | Directory for per-request final-step visual sensitivity maps. |
| `SERVE_LOG_ACTIONS` | JSONL file of every served state and action. |
| `SERVE_HEALTH_TOKEN` | Value returned by `/health`, so a driver can identify the server it started. |

### Closed-loop evaluation on official SIMPLE

Install the [official SIMPLE `main` branch](https://github.com/physical-superintelligence-lab/SIMPLE#installation) with Isaac Sim 4.5 and its simulator assets. For a numerical replay, check out the exact official commit and episode revisions recorded with the Table 1 runs. In the policy terminal, keep the reference server above running on port 21000.

In a second terminal from the repository root, point the evaluator at the ten fixed episodes for one task and one level:

```bash
export SIMPLE_ROOT=/path/to/official/SIMPLE
export TASK=G1WholebodyHandoverTeleop-v0
export EPISODES=/path/to/SIMPLE-eval/$TASK/dr-level-0
bash experiments/imitation/benchmarks/simple/evaluate.sh "$SIMPLE_ROOT" "$TASK" "$EPISODES" "$PWD/runs/hand-l0"
```

Repeat for the other two levels with their own episode and output directories. The script uses SIMPLE's `eval-decoupled-wbc` and `psi0_decoupled_wbc` client for Teleop tasks, and `eval` and `psi0` for BPMP and TTG. These agents forward the observations to the running BSP server. For an explicit task success threshold from the original run, append `--success-criteria VALUE`. An alternate server port is set through `BSP_SERVE_PORT`.

## Read the implementation

| Paper concept | Implementation |
| --- | --- |
| Body graph and 31 on-tree plus 5 off-tree commands | [Action layout](action_layout.py), [G1 tree](../../../../backbones/bsp/denoiser.py) |
| Latent body schema, visual queries, and shared temporal decoder | [Body-schema denoiser](../../../../backbones/bsp/denoiser.py) |
| Screw transport and fused operator | [Screw transport](../../../../backbones/bsp/schema.py), [CUDA extension](../../../../backbones/bsp/operators/screw/) |
| DINOv2 input and task observations | [Shared vision encoder](../../../../backbones/common/vision.py), [SIMPLE policy](policy.py), [dataset adapter](data.py) |
| Normalization, DDPM, and EMA | [Shared imitation utilities](../../policy/) |
| Cached visual keys and values and CUDA graph serving | [Serving fast path](fast_path.py) |
| Final-step patch sensitivity | [Visual sensitivity](analysis/visual_sensitivity.py), through `SERVE_ATTN_DUMP` on reference-path inference. The instrument records 31 on-tree command maps. |

For a one-frame denoising curve, prepare an NPZ from a SIMPLE demonstration with `image` (360×640×3 RGB bytes), `state` (32 raw coordinates, or the 36-coordinate padded form) and `action` (the next raw 36-vector in radians and native base-command units). The probe follows the 100-step reference sampler and reports mean absolute joint-command error in degrees, matching the metric in Figure 5.

```bash
python -m experiments.imitation.benchmarks.simple.analysis.denoising --ckpt "$CKPT" --data-root "$TRAIN_DATA" \
  --frame frame.npz --out curve.json --seed 2027
```

Use the same frame and seed to compare another checkpoint. The probe verifies the capture leaves the final action bit-identical to an uninstrumented sample. Use the original frame, checkpoint and noise manifests to replay the paper's aggregate result.

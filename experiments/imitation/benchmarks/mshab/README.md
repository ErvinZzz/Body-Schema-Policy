# ManiSkill-HAB on Fetch

Table 2 covers opening the fridge, closing the fridge, and placing an object on a visible goal. Run the commands below from the release root. BSP, Rodrigues, and Diffusion Policy use the same [backbones](../../../../backbones/) and [imitation utilities](../../policy/) as SIMPLE. The [Fetch adapter](policy.py) adds the 13-joint action layout, two camera views, and a CLIP instruction.

## Environments

Use Linux with an NVIDIA GPU. Training and serving use Python 3.12 and CUDA 12.8. The simulator uses Python 3.10 with a separate Torch build. Install the packages in separate environments.

```bash
python3.12 -m venv .venv-policy
.venv-policy/bin/python -m pip install setuptools wheel
.venv-policy/bin/python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.venv-policy/bin/python -m pip install -r experiments/imitation/requirements/policy.txt

python3.10 -m venv .venv-mshab
.venv-mshab/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.venv-mshab/bin/python -m pip install -r experiments/imitation/requirements/mshab-sim.txt
for asset in ycb ReplicaCAD ReplicaCADRearrange; do
  .venv-mshab/bin/python -m mani_skill.utils.download_asset "$asset"
done
```

The BSP operator builds on its first CUDA call and requires `nvcc`. For the Rodrigues baseline, run `.venv-policy/bin/python -m backbones.baselines.rodrigues.build`. DINOv2 loads from the revision pinned in the [shared vision encoder](../../../../backbones/common/vision.py). For an offline run, set `TORCH_HOME` to the prepared cache. The [upstream MS-HAB guide](https://github.com/arth-shukla/mshab#setup-and-installation) describes simulator setup and asset placement.

## Prepare the demonstrations

Obtain the following files and their adjacent JSON metadata from [MS-HAB SetTable at the training revision](https://huggingface.co/datasets/arth-shukla/MS-HAB-SetTable/tree/3e58f01aa0fd8484de9b913fa8a1c6a099884fcf). The final column selects the evaluator's task plan.

| Task | HDF5 input | Episodes | Evaluation flags |
| --- | --- | ---: | --- |
| Open fridge | `open/fridge.h5` | 1,000 | `--task set_table/open --target fridge` |
| Close fridge | `close/fridge.h5` | 1,000 | `--task set_table/close --target fridge` |
| Place with visible goal | `place/013_apple.h5`, `place/024_bowl.h5` | 1,882 after re-rendering | `--task set_table/place --target all --lang-key obj --show-goal` |

```bash
RAW=/absolute/path/to/MS-HAB-SetTable
SIM=.venv-mshab/bin/python

"$SIM" -m experiments.imitation.benchmarks.mshab.prepare.convert_demos "$RAW/open/fridge.h5" data/mshab/open_fridge
"$SIM" -m experiments.imitation.benchmarks.mshab.prepare.convert_demos "$RAW/close/fridge.h5" data/mshab/close_fridge
"$SIM" -m experiments.imitation.benchmarks.mshab.prepare.convert_demos \
  "$RAW/place/013_apple.h5,$RAW/place/024_bowl.h5" data/mshab/place
TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 SAPIEN_NO_DISPLAY=1 \
  "$SIM" -m experiments.imitation.benchmarks.mshab.prepare.render_place_goals data/mshab/place data/mshab/placev
```

Both Place inputs must be supplied in the listed order, with their original basenames. Keep the originals available during re-rendering. Use the shipped instruction embeddings in `experiments/imitation/benchmarks/mshab/language/` for training and evaluation. Place uses `place.npz`.

To regenerate instruction embeddings, install `transformers` in the policy environment and run `python -m experiments.imitation.benchmarks.mshab.prepare.encode_instructions OUTPUT.npz "instruction"`. For multiple objects, pass one `OBJECT=INSTRUCTION` argument per object.

## Train and evaluate BSP

This example uses the first seed for opening the fridge. Repeat with seeds 2028 and 2029 and a new run directory. Choose `--operator rodrigues` or `--operator unet` to train a baseline with the same recipe. Use `--stop-at 2` for a short training check.

The Table 2 preset trains for 40,000 steps with batch 64 and two gradient accumulation steps, AdamW at `1e-4`, and a 1,000-step warmup followed by cosine decay. DINOv2 is frozen. Training uses 100 DDPM timesteps; evaluation uses the checkpoint's EMA weights and 10 trailing DDPM steps. EMA weights are copied into the live model every 5,000 steps during training.

| Backbone | Trainable parameters | Frozen DINOv2 parameters |
| --- | ---: | ---: |
| BSP | 25,336,836 | 22,056,576 |
| Rodrigues | 25,172,592 | 22,056,576 |
| Diffusion Policy | 25,421,613 | 22,056,576 |

```bash
POLICY=.venv-policy/bin/python
DATA=data/mshab/open_fridge
LANG_NPZ=experiments/imitation/benchmarks/mshab/language/open_fridge.npz
RUN=runs/mshab/open_fridge/bsp/2027
SOCKET_DIR=$(mktemp -d /tmp/bsp-mshab.XXXXXX)
SOCKET="$SOCKET_DIR/policy.sock"

"$POLICY" -m experiments.imitation.benchmarks.mshab.train --preset table2 --operator bsp --seed 2027 \
  --data "$DATA" --lang "$LANG_NPZ" --out "$RUN"
"$POLICY" -m experiments.imitation.benchmarks.mshab.serve "$RUN/ckpt_40000.pt" "$SOCKET" --lang "$LANG_NPZ"
```

After the server prints `ready`, run the following in a second terminal with the same `DATA`, `RUN`, and `SOCKET` values. Start a fresh server for each seed. The server uses the checkpoint's EMA weights and 10 DDPM steps with trailing spacing. Each split uses 8 batches of 63 environments, 200 simulator steps, and 12 actions per policy query. Run the splits in this order to preserve the server's noise sequence.

```bash
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 SAPIEN_NO_DISPLAY=1
for split in train val; do
  .venv-mshab/bin/python -m experiments.imitation.benchmarks.mshab.evaluate "$SOCKET" "$RUN/$split.json" \
    --data "$DATA" --split "$split" --task set_table/open --target fridge \
    --num-envs 63 --batches 8 --first 0 --exec 12
done

.venv-mshab/bin/python -m experiments.imitation.benchmarks.mshab.score runs/mshab/open_fridge/bsp/{2027,2028,2029}
```

The scorer summarizes the fraction of episodes that reach official success at least once, using sample standard deviation across seeds. The `val` split contains held-out apartments.

## π0.5 baseline

Set up Ψ0's Python 3.10 OpenPI environment using the [upstream π0.5 guide](https://github.com/physical-superintelligence-lab/Psi0/tree/main/baselines/pi05). The recorded trainer was Ψ0 `src/openpi` at `f4ff1313` with a frozen vision-language model. Use that trainer revision and the PyTorch `pi05_droid` initialization for a numerical replay.

```bash
PI_PY=/absolute/path/to/psi0/.venv-openpi/bin/python
PI_BASE=/absolute/path/to/pi05_droid
export HF_LEROBOT_HOME="$PWD/data/lerobot"
export WANDB_MODE=disabled
TASK=open_fridge
SEED=2027
CONFIG="pi05_mshab_$TASK"
PI_OUT="$PWD/runs/mshab/pi05"

"$PI_PY" -m backbones.baselines.pi05.convert --data "$DATA" --lang "$LANG_NPZ" --repo-id "mshab/$TASK"
"$PI_PY" -m backbones.baselines.pi05.recipe --data-root "$HF_LEROBOT_HOME/mshab" \
  --base "$PI_BASE" compute_norm_stats --config-name "$CONFIG"
"$PI_PY" -m torch.distributed.run --standalone --nproc-per-node=4 --module backbones.baselines.pi05.recipe \
  --data-root "$HF_LEROBOT_HOME/mshab" --base "$PI_BASE" --seed "$SEED" train_pytorch "$CONFIG" \
  --exp_name "s$SEED" --num_train_steps 20000 --save_interval 20000 --checkpoint_base_dir "$PI_OUT"
"$PI_PY" -m backbones.baselines.pi05.serve "$PI_OUT/$CONFIG/s$SEED/20000" "$SOCKET" \
  --task "$TASK" --data-root "$HF_LEROBOT_HOME/mshab" --lang "$LANG_NPZ" --query-offset 4
```

For Place use `TASK=placev` with the re-rendered data and keyed language file. Run the same evaluator against the π0.5 server. The recorded training used four A100-40GB GPUs, global batch 128, and bf16. Table 2 reports checkpoint 20,000 on a 40,000-step learning rate schedule; stopping at 20,000 leaves that schedule unchanged. Repeat for seeds 2028 and 2029.

The recorded π0.5 evaluations followed four diagnostic queries (252 training frames in batches of 63) on the same server. `--query-offset 4` starts sampling at the corresponding query count without repeating those diagnostics. Start a fresh server for each checkpoint, then run `train` followed by `val` once, as above. The smaller models start at query zero.

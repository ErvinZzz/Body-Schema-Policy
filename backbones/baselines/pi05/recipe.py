"""Register the Fetch π0.5 recipes with the Ψ0 PyTorch trainer.

Load the pi05_droid initialization and fine-tune the action expert per task with
the vision-language model frozen, using the pinned Ψ0 OpenPI entry points."""

import argparse
import dataclasses
import os
import pathlib
import runpy
import sys

import numpy as np

# The upstream configuration requires these roots at import time.
for _k in ('PSI_HOME', 'DATA_HOME'):
    os.environ.setdefault(_k, f'/nonexistent/{_k.lower()}_unused_by_pi05_mshab')

import openpi.models.pi0_config as pi0_config  # noqa: E402
import openpi.training.config as _config  # noqa: E402
import openpi.training.optimizer as _optimizer  # noqa: E402
import openpi.training.weight_loaders as weight_loaders  # noqa: E402
import openpi.transforms as _transforms  # noqa: E402
from openpi.policies import libero_policy  # noqa: E402

OPENPI_SRC = pathlib.Path(_config.__file__).resolve().parents[1]
TASKS = ('open_fridge', 'close_fridge', 'placev')
ACT_DIM = 13


@dataclasses.dataclass(frozen=True)
class MSHABOutputs(_transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {'actions': np.asarray(data['actions'][..., :ACT_DIM])}


@dataclasses.dataclass(frozen=True)
class LeRobotMSHABDataConfig(_config.DataConfigFactory):
    """LeRobotLiberoDataConfig with the action chunk read from the stored 'action_chunk' key."""

    def create(self, assets_dirs: pathlib.Path, model_config) -> _config.DataConfig:
        repack = _transforms.Group(inputs=[_transforms.RepackTransform({
            'observation/image': 'image', 'observation/wrist_image': 'wrist_image', 'observation/state': 'state',
            'actions': 'action_chunk', 'prompt': 'prompt'})])
        data_transforms = _transforms.Group(inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
                                            outputs=[MSHABOutputs()])
        return dataclasses.replace(self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
                                   data_transforms=data_transforms,
                                   model_transforms=_config.ModelTransformFactory()(model_config),
                                   action_sequence_keys=())


def register(data_root, base, seed=2027):
    for t in TASKS:
        name = f'pi05_mshab_{t}'
        _config._CONFIGS_DICT[name] = _config.TrainConfig(
            name=name, project_name='psi', num_workers=8, seed=seed,
            model=pi0_config.Pi0Config(pi05=True, action_dim=36, action_horizon=16, max_token_len=250),
            data=LeRobotMSHABDataConfig(repo_id=str((pathlib.Path(data_root) / t).resolve()),
                                        base_config=_config.DataConfig(prompt_from_task=True)),
            weight_loader=weight_loaders.CheckpointWeightLoader('gs://openpi-assets/checkpoints/pi05_droid/params'),
            num_train_steps=40_000, batch_size=128,
            lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=1_000, peak_lr=1e-4, decay_steps=40_000, decay_lr=1e-8),
            pytorch_weight_path=str(pathlib.Path(base).resolve()),
            policy_metadata={'dataset': f'mshab/{t}'},
            checkpoint_base_dir='.runs/openpi-05')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--seed', type=int, default=2027)
    ap.add_argument('entry', help='an entry point under <psi0>/src/openpi, without .py (train_pytorch, compute_norm_stats, ...)')
    args, rest = ap.parse_known_args()
    register(args.data_root, args.base, seed=args.seed)
    script = OPENPI_SRC / f'{args.entry}.py'
    if not script.is_file():
        ap.error(f'entry point not found in the installed Ψ0 OpenPI checkout: {script}')
    sys.argv = [str(script)] + rest
    runpy.run_path(str(script), run_name='__main__')


if __name__ == "__main__":
    main()

"""Convert Fetch examples to lossless LeRobot v2.1 frames.

Use the same action windows as the diffusion models and record the
instruction text for each example."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.imitation.benchmarks.mshab.action_window import window_actions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--lang', required=True)
    ap.add_argument('--repo-id', required=True)
    ap.add_argument('--first', type=int, default=None, help='convert only the first N episodes')
    args = ap.parse_args()

    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    conv = Path(args.data)
    index = json.loads((conv / 'index.json').read_text())
    z = np.load(conv / 'episodes.npz')
    frames = np.load(conv / 'frames.npy', mmap_mode='r')
    L = np.load(args.lang)
    texts = [str(t) for t in L['texts']]
    keys = [str(k) for k in L['keys']] if 'keys' in L.files else None

    out = HF_LEROBOT_HOME / args.repo_id
    if out.exists():
        ap.error(f'output already exists: {out}')
    ds = LeRobotDataset.create(
        repo_id=args.repo_id, robot_type='fetch', fps=20,
        features={
            'image': {'dtype': 'image', 'shape': (128, 128, 3), 'names': ['height', 'width', 'channel']},
            'wrist_image': {'dtype': 'image', 'shape': (128, 128, 3), 'names': ['height', 'width', 'channel']},
            'state': {'dtype': 'float32', 'shape': (24,), 'names': ['state']},
            'actions': {'dtype': 'float32', 'shape': (13,), 'names': ['actions']},
            'action_chunk': {'dtype': 'float32', 'shape': (16, 13), 'names': ['horizon', 'actions']},
        },
        image_writer_threads=10, image_writer_processes=5)

    eps = index['episodes'][:args.first] if args.first else index['episodes']
    for n, r in enumerate(eps):
        e, off, T = r['episode'], r['offset'], r['length']
        s, a = z[f'state_{e}'], z[f'action_{e}']
        assert len(s) == len(a) == T, (e, len(s), len(a), T)
        task = texts[0] if keys is None else texts[keys.index(r['obj'])]
        for t in range(T):
            f = np.asarray(frames[off + t])
            ds.add_frame({'image': f[0], 'wrist_image': f[1], 'state': s[t].astype(np.float32),
                          'actions': a[t].astype(np.float32), 'action_chunk': window_actions(a, t, 16).astype(np.float32),
                          'task': task})
        ds.save_episode()
        if n % 100 == 0:
            print(f'episode {n} / {len(eps)}', flush=True)
    print(f'done {len(eps)} episodes, {sum(r["length"] for r in eps)} frames -> {out}', flush=True)


if __name__ == "__main__":
    main()

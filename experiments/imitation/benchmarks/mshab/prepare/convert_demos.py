"""Convert MS-HAB HDF5 trajectories and metadata to Fetch training arrays.

Images are stored sequentially for memory-mapped reads. States concatenate
qpos and qvel, and raw demonstration actions are clipped to the simulator's
command range."""

import json
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sources', help='comma-separated HDF5 files in demonstration order')
    ap.add_argument('out', type=Path, help='new output directory')
    args = ap.parse_args()

    import h5py

    srcs, out = [Path(x) for x in args.sources.split(',')], args.out
    out.mkdir(parents=True, exist_ok=False)
    metas = [json.loads(x.with_suffix('.json').read_text()) for x in srcs]
    for m in metas[1:]:
        assert m['env_info'] == metas[0]['env_info'], 'per-object files of one subtask share the env config'
    meta = metas[0]
    H = [h5py.File(x, 'r') for x in srcs]
    eps = []
    for fi, (m, h) in enumerate(zip(metas, H)):
        E = sorted(m['episodes'], key=lambda e: e['episode_id'])
        assert len(E) == len(h.keys()), (srcs[fi], len(E), len(h.keys()))
        eps += [(fi, e) for e in E]
    L = [H[fi][f"traj_{e['episode_id']}"]['actions'].shape[0] for fi, e in eps]
    SHAPE = (sum(L), 2, 128, 128, 3)
    frames = open(out / 'frames.npy', 'wb')
    np.lib.format.write_array_header_1_0(frames, dict(descr='|u1', fortran_order=False, shape=SHAPE))
    head_len = frames.tell()
    arrs, rows, off = {}, [], 0
    for i, ((fi, e), T) in enumerate(zip(eps, L)):
        g = H[fi][f"traj_{e['episode_id']}"]
        a = g['actions'][:].astype(np.float32)
        assert a.shape == (T, 13) and g['obs/agent/qpos'].shape == (T + 1, 12), (i, a.shape)
        fr = np.empty((T, 2, 128, 128, 3), np.uint8)
        fr[:, 0] = g['obs/sensor_data/fetch_head/rgb'][:T]
        fr[:, 1] = g['obs/sensor_data/fetch_hand/rgb'][:T]
        frames.write(fr.tobytes())
        arrs[f'state_{i}'] = np.concatenate([g['obs/agent/qpos'][:T], g['obs/agent/qvel'][:T]], 1).astype(np.float32)
        arrs[f'action_{i}'] = np.clip(a, -1.0, 1.0)
        rows.append(dict(episode=i, traj=f"traj_{e['episode_id']}", offset=off, length=T,
                         clipped_frac=float((np.abs(a) > 1).mean()),
                         **{k: e.get(k) for k in ('build_config_idx', 'init_config_idx', 'spawn_selection_idx', 'task_plan_idx',
                                                  'label', 'success_once')},
                         **(dict(src=fi, obj=srcs[fi].stem) if len(srcs) > 1 else {})))
        off += T
        if i % 100 == 0:
            print(i, off, flush=True)
    frames.close()
    assert (out / 'frames.npy').stat().st_size == head_len + int(np.prod(SHAPE)), 'frames.npy size'
    np.savez(out / 'episodes.npz', **arrs)
    source = str(srcs[0]) if len(srcs) == 1 else [str(x) for x in srcs]
    (out / 'index.json').write_text(json.dumps(dict(source=source, env_info=meta['env_info'], episodes=rows), indent=1) + '\n')
    print('done', len(rows), 'episodes', off, 'frames', flush=True)


if __name__ == "__main__":
    main()

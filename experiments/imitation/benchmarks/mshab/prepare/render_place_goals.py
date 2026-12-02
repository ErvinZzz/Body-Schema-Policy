"""Replay place demonstrations with the goal marker visible.

Render both views before each recorded action. Keep successful replays and
preserve source order so the same conversion can feed every policy."""

import argparse
import json
import os
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--task', default='set_table/place')
    ap.add_argument('--batch', type=int, default=50)
    ap.add_argument('--limit', type=int, default=0, help='episodes per object for a short check; 0 = all')
    args = ap.parse_args()

    import gymnasium as gym
    import numpy as np
    import torch

    from . import show_place_goal  # noqa: F401
    import mani_skill.envs  # noqa: F401
    import mshab.envs  # noqa: F401
    from mani_skill import ASSET_DIR
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
    from mshab.envs.planner import plan_data_from_file
    from mshab.envs.wrappers import FetchActionWrapper

    S, O = Path(args.src), Path(args.out)
    O.mkdir(parents=True, exist_ok=False)
    index = json.loads((S / 'index.json').read_text())
    srcs = index['source']
    assert isinstance(srcs, list), 'multi-object dir expected'
    meta = {(k, e['episode_id']): e for k, x in enumerate(srcs) for e in json.loads(Path(x).with_suffix('.json').read_text())['episodes']}
    z = np.load(S / 'episodes.npz')
    sframes = np.load(S / 'frames.npy', mmap_mode='r')
    RA = ASSET_DIR / 'scene_datasets/replica_cad_dataset/rearrange'
    body = open(O / 'frames.body', 'wb')
    arrs, rows, off, dropped, t00 = {}, [], 0, [], time.time()
    for k, x in enumerate(srcs):
        obj = Path(x).stem
        R = [r for r in index['episodes'] if r['src'] == k]
        if args.limit:
            R = R[:args.limit]
        plan = plan_data_from_file(RA / f'task_plans/{args.task}/train/{obj}.json')
        B = min(args.batch, len(R))
        kw = dict(index['env_info']['env_kwargs']); kw.update(num_envs=B, scene_builder_cls=plan.dataset)
        env = gym.make(index['env_info']['env_id'], max_episode_steps=200, task_plans=plan.plans,
                       spawn_data_fp=str(RA / f'spawn_data/{args.task}/train/spawn_data.pt'), **kw)
        env = FetchActionWrapper(env, stationary_base=False, stationary_torso=False, stationary_head=True)
        venv = ManiSkillVectorEnv(env, max_episode_steps=200, ignore_terminations=True, auto_reset=False)
        u = venv.unwrapped
        for b0 in range(0, len(R), B):
            part = R[b0:b0 + B]
            rr = part + [part[-1]] * (B - len(part))          # pad the last batch; padded envs are discarded
            obs, _ = venv.reset(seed=0, options=dict(reconfigure=True, build_config_idxs=[r['build_config_idx'] for r in rr],
                                task_plan_idxs=torch.tensor([r['task_plan_idx'] for r in rr], dtype=torch.int),
                                spawn_selection_idxs=[r['spawn_selection_idx'] for r in rr]))
            uids = [u.task_plan[0].composite_subtask_uids[i] for i in range(B)]
            T = part[0]['length']
            assert all(r['length'] == T for r in part)
            A = torch.from_numpy(np.stack([z[f"action_{r['episode']}"] for r in rr], 1)).to(u.device)   # (T, B, 13)
            fr = np.empty((B, T, 2, 128, 128, 3), np.uint8)
            st = np.empty((B, T, 24), np.float32)
            so = torch.zeros(B, dtype=torch.bool, device=u.device)
            for t in range(T):
                fr[:, t, 0] = obs['sensor_data']['fetch_head']['rgb'].cpu().numpy()
                fr[:, t, 1] = obs['sensor_data']['fetch_hand']['rgb'].cpu().numpy()
                st[:, t] = torch.cat([obs['agent']['qpos'], obs['agent']['qvel']], 1).cpu().numpy()
                obs, _, _, _, info = venv.step(A[t].clone())
                so |= info['success'].bool()
            so = so.cpu().numpy()
            for i, r in enumerate(part):
                want = meta[(k, int(r['traj'].split('_')[1]))]['subtask_uid']
                chk = dict(uid_match=uids[i] == want,
                           start_qpos_maxdiff=float(np.abs(st[i, 0, :12] - z[f"state_{r['episode']}"][0, :12]).max()),
                           first_frame_rgb_absdiff=float(np.abs(fr[i, 0].astype(np.float32) - sframes[r['offset']].astype(np.float32)).mean()))
                assert chk['uid_match'], (r['episode'], uids[i], want)
                if not so[i]:
                    dropped.append(dict(orig_episode=r['episode'], obj=obj, **chk)); continue
                e = len(rows)
                body.write(fr[i].tobytes())
                arrs[f'state_{e}'] = st[i]
                arrs[f'action_{e}'] = z[f"action_{r['episode']}"]
                rows.append(dict(r, episode=e, offset=off, length=T, orig_episode=r['episode'], replay_success_once=True, **chk))
                off += T
            print(f'{obj} {b0 + len(part)}/{len(R)} kept {len(rows)} dropped {len(dropped)} {time.time() - t00:.0f}s', flush=True)
        venv.close()
    body.close()
    SHAPE = (off, 2, 128, 128, 3)
    with open(O / 'frames.npy', 'wb') as f, open(O / 'frames.body', 'rb') as g:
        np.lib.format.write_array_header_1_0(f, dict(descr='|u1', fortran_order=False, shape=SHAPE))
        head_len = f.tell()
        while True:
            buf = g.read(1 << 26)
            if not buf:
                break
            f.write(buf)
    assert (O / 'frames.npy').stat().st_size == head_len + int(np.prod(SHAPE)), 'frames.npy size'
    os.remove(O / 'frames.body')
    np.savez(O / 'episodes.npz', **arrs)
    (O / 'index.json').write_text(json.dumps(dict(source=srcs, env_info=index['env_info'], show_goal=True,
                                                  rerendered_from=str(S), dropped=dropped, episodes=rows), indent=1) + '\n')
    print('done', len(rows), 'episodes', off, 'frames; dropped', len(dropped), flush=True)


if __name__ == "__main__":
    main()

"""Run Fetch rollouts using the official MS-HAB success signal.

Episode indices select an apartment, task plan, and spawn state. The
evaluator records the reset identifiers, initial joint positions, and
whether official success was achieved at any step."""

import argparse
import json
import time
from multiprocessing.connection import Client
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('socket')
    ap.add_argument('out')
    ap.add_argument('--data', required=True, help='converted demonstration directory (its index.json env_info is the env config)')
    ap.add_argument('--split', default='train', choices=['train', 'val'])
    ap.add_argument('--task', default='set_table/open')
    ap.add_argument('--target', default='fridge')
    ap.add_argument('--lang-key', default='none', choices=['none', 'obj'])
    ap.add_argument('--num-envs', type=int, default=50)
    ap.add_argument('--batches', type=int, default=4)
    ap.add_argument('--first', type=int, default=0, help='first episode index of the split list')
    ap.add_argument('--exec', type=int, default=12)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--show-goal', action='store_true', help='place goal marker visible in the cameras ')
    args = ap.parse_args()

    import gymnasium as gym
    import numpy as np
    import torch

    import mani_skill.envs  # noqa: F401
    import mshab.envs  # noqa: F401
    from mani_skill import ASSET_DIR
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
    from mshab.envs.planner import plan_data_from_file
    from mshab.envs.wrappers import FetchActionWrapper

    if args.show_goal:
        from .prepare import show_place_goal  # noqa: F401
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    if min(args.num_envs, args.batches, args.exec, args.steps) < 1:
        ap.error('environment count, batches, execution horizon, and step limit must be positive')
    info0 = json.loads((Path(args.data) / 'index.json').read_text())['env_info']
    RA = ASSET_DIR / 'scene_datasets/replica_cad_dataset/rearrange'
    plan = plan_data_from_file(RA / f'task_plans/{args.task}/{args.split}/{args.target}.json')
    kw = dict(info0['env_kwargs'])
    kw.update(num_envs=args.num_envs, scene_builder_cls=plan.dataset)
    t0 = time.time()
    env = gym.make(info0['env_id'], max_episode_steps=args.steps, task_plans=plan.plans,
                   spawn_data_fp=str(RA / f'spawn_data/{args.task}/{args.split}/spawn_data.pt'), **kw)
    env = FetchActionWrapper(env, stationary_base=False, stationary_torso=False, stationary_head=True)
    venv = ManiSkillVectorEnv(env, max_episode_steps=args.steps, ignore_terminations=True, auto_reset=False)
    uenv = venv.unwrapped
    print(f'env {info0["env_id"]} {args.split}/{args.target} N {args.num_envs} built {time.time() - t0:.0f}s', flush=True)
    conn = Client(args.socket, family='AF_UNIX', authkey=b'ms_hab')
    CHK = ('articulation_open', 'articulation_closed', 'obj_at_goal', 'ee_rest', 'robot_rest', 'is_static', 'is_grasped')
    MAIN_CHK = ('articulation_open', 'articulation_closed', 'obj_at_goal', 'is_grasped')     # first one present = the print line
    BCI = sorted(uenv.build_config_idx_to_task_plans)


    def episode(j):
        bci = BCI[j % len(BCI)]
        rng = np.random.default_rng((('train', 'val').index(args.split), j))
        tps = uenv.build_config_idx_to_task_plans[bci]
        tpi = int(rng.integers(len(tps)))
        st = tps[tpi].subtasks[0]
        uid = st.uid
        obj = (getattr(st, 'obj_id', None) or '').rsplit('-', 1)[0]
        return bci, tpi, int(rng.integers(len(uenv.spawn_data[uid]['robot_pos']))), uid, tps[tpi].init_config_name, obj


    rows = []
    for b in range(args.batches):
        N = args.num_envs
        J = list(range(args.first + b * N, args.first + (b + 1) * N))
        E = [episode(j) for j in J]
        seed = J[0]
        obs, _ = venv.reset(seed=seed, options=dict(reconfigure=True, build_config_idxs=[e[0] for e in E],
                                                    task_plan_idxs=torch.tensor([e[1] for e in E], dtype=torch.int),
                                                    spawn_selection_idxs=[e[2] for e in E]))
        assert [uenv.task_plan[0].composite_subtask_uids[i] for i in range(N)] == [e[3] for e in E]
        ids = dict(build=list(map(int, uenv.build_config_idxs)), spawn=[int(uenv.spawn_selection_idxs[i]) for i in range(N)])
        q0 = obs['agent']['qpos'].cpu().numpy()
        succ_once = torch.zeros(N, dtype=torch.bool, device=uenv.device)
        ever = {k: torch.zeros(N, dtype=torch.bool, device=uenv.device) for k in CHK}
        first = torch.full((N,), -1, dtype=torch.long, device=uenv.device)
        t, tb, nq, seen = 0, time.time(), 0, set()
        key = dict(lang_key=np.array([e[5] for e in E])) if args.lang_key == 'obj' else {}
        while t < args.steps:
            img = torch.stack([obs['sensor_data']['fetch_head']['rgb'], obs['sensor_data']['fetch_hand']['rgb']], 1)
            st = torch.cat([obs['agent']['qpos'], obs['agent']['qvel']], 1)
            conn.send(dict(image=img.cpu().numpy().astype(np.uint8), state=st.cpu().numpy().astype(np.float32), **key))
            chunk = torch.from_numpy(conn.recv()['chunk']).to(uenv.device)
            nq += 1
            for k in range(min(args.exec, args.steps - t)):
                obs, rew, term, trunc, info = venv.step(chunk[:, k].clone())
                s = info['success'].bool()
                first[(first < 0) & s] = t
                succ_once |= s
                for c in CHK:
                    if c in info:
                        ever[c] |= info[c].bool()
                        seen.add(c)
                t += 1
        end = {c: info[c].bool().cpu().numpy() for c in ('success', 'cumulative_force_within_limit')}
        so, ev, fs = succ_once.cpu().numpy(), {c: v.cpu().numpy() for c, v in ever.items()}, first.cpu().numpy()
        for i in range(N):
            rows.append(dict(episode=J[i], key=f'{args.split}_{J[i]}', subtask_uid=E[i][3], task_plan_idx=E[i][1],
                             build_config_idx=ids['build'][i], init_config_name=E[i][4],   # (init idx: per-process label)
                             spawn_selection_idx=ids['spawn'][i], q0=q0[i].round(4).tolist(), success_once=bool(so[i]),
                             first_success_step=int(fs[i]), success_at_end=bool(end['success'][i]),
                             force_ok_at_end=bool(end['cumulative_force_within_limit'][i]),
                             **({'obj': E[i][5]} if args.lang_key == 'obj' else {}),
                             **{f'ever_{c}': bool(ev[c][i]) for c in CHK if c in seen}))
        mc = next(c for c in MAIN_CHK if c in seen)
        print(f'episodes {J[0]}-{J[-1]}: success_once {int(so.sum())}/{N} {mc}-ever {int(ev[mc].sum())} '
              f'{time.time() - tb:.0f}s {nq} queries', flush=True)
        output.write_text(json.dumps(dict(args=vars(args), env_id=info0['env_id'], episodes=rows), indent=1) + '\n')
    conn.send(None)
    venv.close()
    print('done', sum(r['success_once'] for r in rows), '/', len(rows), flush=True)


if __name__ == "__main__":
    main()

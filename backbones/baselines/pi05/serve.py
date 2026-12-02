"""Serve a Fetch π0.5 checkpoint to the same local rollout evaluator.

The two views map to the base and left-wrist image slots. Draw noise
for the entire batch before splitting it into model calls."""

import argparse
from multiprocessing.connection import Listener

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt_dir')
    ap.add_argument('socket')
    ap.add_argument('--task', required=True, choices=('open_fridge', 'close_fridge', 'placev'))
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--lang', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--query-offset', type=int, default=0,
                    help='number of prior requests to skip in the sampling sequence (4 for the reported MS-HAB evaluations)')
    ap.add_argument('--sub-batch', type=int, default=21, help='environments per model call')
    args = ap.parse_args()
    if args.query_offset < 0:
        ap.error('--query-offset must be nonnegative')
    from . import recipe

    import jax
    import torch
    import openpi.models.model as _model
    import openpi.training.config as _config
    from openpi.policies import policy_config

    recipe.register(args.data_root, '/nonexistent/base_unused_at_inference')
    cfg = _config.get_config(f'pi05_mshab_{args.task}')
    policy = policy_config.create_trained_policy(cfg, args.ckpt_dir, pytorch_device='cuda')
    assert policy._is_pytorch_model
    model = policy._model
    LZ = np.load(args.lang)
    texts = [str(t) for t in LZ['texts']]
    keys = [str(k) for k in LZ['keys']] if 'keys' in LZ.files else None
    H, D = cfg.model.action_horizon, cfg.model.action_dim
    listener = Listener(args.socket, family='AF_UNIX', authkey=b'ms_hab')
    print('ready', args.socket, f'pi05_mshab_{args.task}', sum(p.numel() for p in model.parameters()), flush=True)
    n_q = args.query_offset
    while True:
        conn = listener.accept()
        try:
            while True:
                msg = conn.recv()
                if msg is None:
                    break
                img, st = msg['image'], msg['state'].astype(np.float32)
                n = len(st)
                prompts = [texts[0]] * n if keys is None else [texts[keys.index(str(k))] for k in msg['lang_key']]
                per = [policy._input_transform({'observation/image': img[i, 0], 'observation/wrist_image': img[i, 1],
                                                'observation/state': st[i], 'prompt': prompts[i]}) for i in range(n)]
                batch = jax.tree.map(lambda *xs: torch.from_numpy(np.stack([np.asarray(x) for x in xs])).cuda(), *per)
                gen = torch.Generator(device='cuda').manual_seed(args.seed * 1000003 + n_q)
                noise = torch.randn((n, H, D), generator=gen, device='cuda', dtype=torch.float32)
                act = []
                with torch.no_grad():
                    for s in range(0, n, args.sub_batch):
                        sub = jax.tree.map(lambda x: x[s:s + args.sub_batch], batch)
                        act.append(model.sample_actions('cuda', _model.Observation.from_dict(sub),
                                                        noise=noise[s:s + args.sub_batch]).float().cpu().numpy())
                act = np.concatenate(act)
                chunk = np.stack([policy._output_transform({'state': np.asarray(batch['state'][i].cpu()), 'actions': act[i]})['actions']
                                  for i in range(n)]).astype(np.float32)
                assert chunk.shape == (n, H, 13), chunk.shape
                conn.send(dict(chunk=chunk))
                n_q += 1
        except EOFError:
            pass
        conn.close()


if __name__ == "__main__":
    main()

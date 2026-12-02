"""Train BSP, Rodrigues, or Diffusion Policy on converted Fetch demonstrations."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from diffusers.optimization import get_cosine_schedule_with_warmup

from experiments.imitation.policy.ema import EMA
from backbones.bsp.schema import canonical_backbone

from . import policy
from . import data


TABLE_2_ARCHITECTURES = {
    'bsp': dict(link_channels=40, joint_channels=20, lift_rank=224, num_layers=19),
    'rodrigues': dict(num_layers=6, link_channels=16, joint_channels=8,
                      attention_every=1, head='mlp',
                      global_token_dim=128, attention_dim=416, diffusion_step_embed_dim=64),
    'unet': None,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--lang', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--operator', default='bsp', type=canonical_backbone, choices=['bsp', 'rodrigues', 'unet'],
                    help='bsp, Rodrigues Network, or the Diffusion Policy U-Net')
    ap.add_argument('--film', action='store_true')
    ap.add_argument('--preset', choices=['table2'], help='use the architecture and FiLM settings from Table 2')
    ap.add_argument('--arch', type=json.loads, default=None)
    ap.add_argument('--max-steps', type=int, default=40000)
    ap.add_argument('--horizon', type=int, default=16)
    ap.add_argument('--act-horizon', type=int, default=12)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--grad-accum', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--warmup-steps', type=int, default=1000)
    ap.add_argument('--weight-decay', type=float, default=1e-6)
    ap.add_argument('--ckpt-every', type=int, default=5000)
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=2027)
    ap.add_argument('--stop-at', type=int, default=0, help='stop after this step for a short check; the lr schedule still spans --max-steps')
    args = ap.parse_args()
    if args.preset == 'table2':
        if args.arch is not None:
            ap.error('--arch cannot be combined with --preset table2')
        args.arch = TABLE_2_ARCHITECTURES[args.operator]
        args.film = args.operator != 'unet'
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device('cuda')

    index, eps = data.load(args.data)
    norm = data.fit_normalizer(eps, ph=args.horizon)
    lang, lang_idx = data.load_lang(args.lang, index)
    ds = data.MSDataset(args.data, eps, lang, norm, pred_horizon=args.horizon, lang_idx=lang_idx)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers, pin_memory=True,
                    persistent_workers=args.num_workers > 0, prefetch_factor=4 if args.num_workers else None,
                    generator=torch.Generator().manual_seed(args.seed))
    if len(dl) == 0:
        ap.error('--batch-size exceeds the number of training windows')
    if args.operator == 'unet':
        model = policy.FetchUNetPolicy(arch=args.arch, pred_horizon=args.horizon, act_horizon=args.act_horizon).to(dev)
    else:
        model = policy.FetchPolicy(operator=args.operator, film=args.film, arch=args.arch,
                           pred_horizon=args.horizon, act_horizon=args.act_horizon).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.95, 0.999), eps=1e-8, weight_decay=args.weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup_steps, args.max_steps)
    ema = EMA(model)
    cfg = dict(vars(args), source=index['source'], env_info=index['env_info'], episodes=len(eps), windows=len(ds),
               trainable_params=sum(p.numel() for p in params), joints=list(policy.FETCH_JOINT_PARENT), cams=list(policy.CAMS),
               mount_links=list(policy.MOUNT_LINKS), act_horizon=model.act_horizon, pred_horizon=model.pred_horizon)
    (out / 'config.json').write_text(json.dumps(cfg, indent=1) + '\n')
    print('[train]', json.dumps({k: cfg[k] for k in ('operator', 'film', 'episodes', 'windows', 'trainable_params')}),
          flush=True)


    def save(path, step):
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), normalizer=norm.state_dict(), cfg=cfg, step=step), path)


    def batches():
        while True:
            for b in dl:
                yield {k: v.to(dev, non_blocking=True) for k, v in b.items()}


    it = batches()
    model.train()
    t0, run = time.time(), []
    for step in range(1, args.max_steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            b = next(it)
            loss = model.compute_loss(dict(image=b['image'], state=b['state'], lang=b['lang']), b['action'].float())
            (loss / args.grad_accum).backward()
            run.append(loss.item())
        opt.step()
        sched.step()
        ema.update(model, step - 1)
        if step % args.log_every == 0 or step <= 3:
            print(f'[{step}] loss {np.mean(run):.5f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s', flush=True)
            run = []
        periodic_save = bool(args.ckpt_every and step % args.ckpt_every == 0)
        stopping = step == args.max_steps or bool(args.stop_at and step >= args.stop_at)
        if periodic_save or stopping:
            save(out / f'ckpt_{step}.pt', step)
            print(f'[{step}] saved', flush=True)
        if periodic_save:
            model.load_state_dict(ema.state_dict())  # Continue the recorded recipe from EMA weights.
        if stopping:
            break
    print('done', flush=True)


if __name__ == "__main__":
    main()

"""Serve a Fetch checkpoint to the local simulator over a Unix socket.

The evaluator sends two RGB views and proprioception. The server samples
an action chunk with trailing DDPM spacing and denormalizes it."""

import argparse
from multiprocessing.connection import Listener

import numpy as np
import torch

from experiments.imitation.policy.normalization import Normalizer
from backbones.bsp.schema import canonical_backbone

from experiments.imitation.policy.diffusion import make_ddpm
from .policy import build_from_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('socket')
    ap.add_argument('--weights', default='ema', choices=['model', 'ema'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--lang', help="local instruction NPZ, overriding the checkpoint's path")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=True)
    cfg = ck['cfg']
    model = build_from_cfg(cfg)
    model.load_state_dict(ck[args.weights])
    model = model.cuda().eval()
    norm = Normalizer.from_state_dict(ck['normalizer'])
    LZ = np.load(args.lang or cfg['lang'])
    lang_all = torch.from_numpy(LZ['text_emb']).cuda()
    keys = [str(k) for k in LZ['keys']] if 'keys' in LZ.files else None
    scheduler = make_ddpm(model.num_diffusion_iters, spacing='trailing')
    listener = Listener(args.socket, family='AF_UNIX', authkey=b'ms_hab')
    operator = canonical_backbone(cfg['operator'])
    print('ready', args.socket, operator, cfg['trainable_params'], flush=True)
    n_q = 0
    while True:
        conn = listener.accept()
        try:
            while True:
                msg = conn.recv()
                if msg is None:
                    break
                img = torch.from_numpy(msg['image']).cuda()
                st = torch.from_numpy(norm.norm_state(msg['state'].astype(np.float64)).astype(np.float32)).cuda()
                if keys is None:
                    lang = lang_all[:1].expand(len(st), -1)
                else:
                    lang = lang_all[torch.tensor([keys.index(str(k)) for k in msg['lang_key']], device='cuda')]
                gen = torch.Generator(device='cuda').manual_seed(args.seed * 1000003 + n_q)
                with torch.no_grad():
                    a = model.get_action(dict(image=img, state=st, lang=lang), generator=gen,
                                         scheduler=scheduler, steps=args.steps).float().cpu().numpy()
                a = np.stack([norm.denorm_action(r) for r in a.reshape(-1, a.shape[-1])]).reshape(a.shape).astype(np.float32)
                conn.send(dict(chunk=a))
                n_q += 1
        except EOFError:
            pass
        conn.close()


if __name__ == "__main__":
    main()

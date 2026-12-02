"""Fetch demonstration windows, including per-object language lookup.

A window starts at the current observation. Past the episode end it uses
zero motion commands and retains the last gripper command."""

import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from experiments.imitation.policy.normalization import Normalizer

from .action_window import GRIP_DIM, window_actions


def load(conv):
    conv = Path(conv)
    index = json.loads((conv / 'index.json').read_text())
    z = np.load(conv / 'episodes.npz')
    eps = {r['episode']: (z[f"state_{r['episode']}"], z[f"action_{r['episode']}"], r['offset']) for r in index['episodes']}
    return index, eps


def load_lang(path, index):
    """(emb, lang_idx): one instruction -> its (768,) vector and None; keyed per object -> (K, 768) and episode -> row."""
    z = np.load(path)
    if 'keys' not in z.files:
        return z['text_emb'][0], None
    keys = [str(k) for k in z['keys']]
    return z['text_emb'], {r['episode']: keys.index(r['obj']) for r in index['episodes']}


def fit_normalizer(eps, ph=16):
    if ph < 1:
        raise ValueError('prediction horizon must be positive')
    S = np.concatenate([s for s, _, _ in eps.values()])
    # Every action appears in a window. Repeated rows do not change extrema,
    # and padded windows add only zero motion while holding the last gripper.
    bounds = [(np.asarray(a, np.float32).min(0), np.asarray(a, np.float32).max(0))
              for _, a, _ in eps.values()]
    a_min = np.minimum.reduce([lo for lo, _ in bounds])
    a_max = np.maximum.reduce([hi for _, hi in bounds])
    if ph > 1:
        motion = np.arange(len(a_min)) != GRIP_DIM
        a_min[motion] = np.minimum(a_min[motion], 0)
        a_max[motion] = np.maximum(a_max[motion], 0)
    stats = dict(states=dict(mean=S.mean(0), std=S.std(0), min=S.min(0), max=S.max(0)),
                 action=dict(min=a_min, max=a_max))
    return Normalizer(stats, mode='official')


class MSDataset(Dataset):
    def __init__(self, conv, eps, lang_emb, normalizer, pred_horizon=16, lang_idx=None):
        self.conv, self.norm, self.ph = Path(conv), normalizer, pred_horizon
        self.lang, self.lang_idx = np.asarray(lang_emb, np.float32), lang_idx
        assert (self.lang.ndim == 1) == (lang_idx is None)
        self.eps = {e: (normalizer.norm_state(s).astype(np.float32), a, off) for e, (s, a, off) in eps.items()}
        self.windows = [(e, t) for e, (s, _, _) in self.eps.items() for t in range(len(s))]
        self.frames = None

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        if self.frames is None:                     # opened per worker
            self.frames = np.load(self.conv / 'frames.npy', mmap_mode='r')
        e, t = self.windows[i]
        s, a, off = self.eps[e]
        return dict(image=np.array(self.frames[off + t]), state=s[t],
                    action=self.norm.norm_action(window_actions(a, t, self.ph)).astype(np.float32),
                    lang=self.lang if self.lang_idx is None else self.lang[self.lang_idx[e]])

"""Rodrigues Network blocks and readout for the body-schema denoiser.

The Rodrigues baseline shares the token initialization, the visual read and
the action layout of ``backbones.bsp.denoiser.BodySchemaDenoiser``. Its blocks
are the upstream ``RodriguesBlock`` and its readout follows the upstream
RodriguesDenoiser: one linear head per joint and a linear head for the action
coordinates outside the tree.
"""
import torch.nn as nn

from backbones.baselines.rodrigues.mlp import MLPs
from backbones.baselines.rodrigues.network import RodriguesBlock

# Rodrigues Network imitation configuration (upstream RodriguesImitation_L6):
# six blocks with self-attention in every block and the per-joint MLP readout.
RODRIGUES_PRESET = dict(num_layers=6, link_channels=16, joint_channels=8, attention_every=1,
                        head='mlp', global_token_dim=128, attention_dim=256,
                        diffusion_step_embed_dim=64)

# Submodule names of checkpoints written before the release.
_PRE_RELEASE_PREFIXES = {"op.": "rodrigues_layer.", "joint.": "joint_layer.",
                         "attn.": "self_attention_layer."}


def _rename_pre_release_keys(state_dict, prefix, *_):
    for key in [k for k in state_dict if k.startswith(prefix)]:
        name = key[len(prefix):]
        for old, new in _PRE_RELEASE_PREFIXES.items():
            if name.startswith(old):
                state_dict[prefix + new + name[len(old):]] = state_dict.pop(key)
                break


def rodrigues_block(link_parent, joint_parent, link_channels, joint_channels, global_dim,
                    attention_width, num_heads, dropout, self_attention):
    """One Rodrigues block on the schema tokens, with the global token in self-attention."""
    block = RodriguesBlock(
        link_parent=link_parent, joint_parent=joint_parent, link_channels=link_channels,
        joint_channels=joint_channels, global_token_dim=global_dim, use_global_token=True,
        use_rodrigues_layer=True, use_joint_layer=True,
        use_self_attention_layer=self_attention, attention_dim=attention_width,
        num_heads=num_heads, dropout=dropout)
    block._register_load_state_dict_pre_hook(_rename_pre_release_keys)
    return block


def readout_heads(n_joints, joint_feat_dim, global_dim, n_direct, horizon):
    """Per-joint linear heads over [J_d; vec L_p(d)] and a linear head on the global token."""
    joint_heads = MLPs(num_mlp=n_joints, input_dim=joint_feat_dim, hidden_layers_dim=[],
                       output_dim=horizon)
    direct_head = nn.Linear(global_dim, n_direct * horizon)
    return joint_heads, direct_head

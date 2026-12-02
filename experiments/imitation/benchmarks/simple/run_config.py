"""Read the run configurations stored with SIMPLE checkpoints.

Checkpoints written before the release record options that the release no
longer has. Every run in the paper used their default values, which are the
behavior of the released code. ``release_config`` accepts those values, drops
the options and refuses any other value, so a checkpoint is never served with
behavior it was not trained with.
"""
from backbones.bsp.schema import canonical_backbone

# option -> values that match the released behavior (None: not recorded)
REMOVED_OPTIONS = {
    "input_routing": ("flat",),
    "routing_control": ("kinematic",),
    "routing_control_seed": None,
    "vis_link_write": ("none",),
    "vis_link_seed": None,
    "vis_link_map": (),
    "attn_frame": ("parent",),
    "dec_padding_mode": ("zeros",),
    "dec_dim_attn": (False,),
    "twist": ("none",),
    "twist_stride": (1,),
    "vis_query_mode": ("latent",),
    "vis_value_coords": (False,),
    "vis_zero_init": (False,),
    "vis_pooled_bypass": (False,),
    "vis_cond_dropout": (0.0,),
    "minsnr_gamma": (0.0,),
    "vis_joint_query": ("joint",),
    "cross_token": ("on",),
    "state_dropout": (0.0,),
    "state_null": None,
    "r9_dit_borrow": (False,),
    "r9_geometry": (),
    "mech_noprop": (False,),
    "mech_frozen_screw": (False,),
    "prev_horizon": (0,),
    "trim_idle": (False,),
    "crop_mode": ("center",),
    "loss_mask_padding": (False,),
    "kin_tree": ("full", "g1"),
    "kin_head": ("temporal",),
    "vis_xattn_every": (),
    "vis_token_mode": ("full",),
    "resize_mode": ("nearest",),
    "dino_force_sdpa": (False,),
    "encoder_lora_rank": None,
    "encoder_lora_blocks": None,
    "encoder_lora_seed": None,
    "ema_power": None,
    "freeze_encoder": (False,),
    "reproduce_corrupt_torso_contract": (False,),
    "allow_mixed_torso_contracts": (False,),
}
# Options whose pre-release default differed from the released behavior: they
# must be recorded explicitly.
REQUIRED_OPTIONS = {"resize_mode": "nearest"}
BACKBONES = ("bsp", "rodrigues", "unet", "patchpolicy")
VIS_TOKEN_SOURCES = ("dinov2", "layer4")
ENCODER_TUNING = ("none", "full")


def release_config(cfg):
    """Return a copy of ``cfg`` without removed options; raise if one was changed."""
    cfg = dict(cfg)
    problems = []
    for key, expected in REQUIRED_OPTIONS.items():
        if key not in cfg:
            problems.append(f"{key} is not recorded (the release requires {expected!r})")
    for key, allowed in REMOVED_OPTIONS.items():
        value = cfg.pop(key, None)
        if value is None or allowed is None:
            continue
        if value not in allowed:
            problems.append(f"{key}={value!r}")
    backbone = canonical_backbone(cfg.get("backbone"))
    if backbone not in BACKBONES:
        problems.append(f"backbone={cfg.get('backbone')!r}")
    cfg["backbone"] = backbone
    if cfg.get("vis_token_src", "layer4") not in VIS_TOKEN_SOURCES:
        problems.append(f"vis_token_src={cfg.get('vis_token_src')!r}")
    if (cfg.get("encoder_tuning") or "none") not in ENCODER_TUNING:
        problems.append(f"encoder_tuning={cfg.get('encoder_tuning')!r}")
    if cfg.get("kin_preset") not in (None, "official_l6"):
        problems.append(f"kin_preset={cfg.get('kin_preset')!r}")
    if cfg.get("state_norm") not in (None, "official"):
        problems.append(f"state_norm={cfg.get('state_norm')!r}")
    if problems:
        raise ValueError("checkpoint uses options that are not part of this release: "
                         + ", ".join(problems))
    return cfg

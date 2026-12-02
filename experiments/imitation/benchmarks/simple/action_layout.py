"""SIMPLE Unitree-G1 36-D whole-body action layout.

How the G1 action vector is partitioned, as in the SIMPLE diffusion-policy
trainer and its G1 agent (SIMPLE ``src/simple/baselines/dp_g1.py``). Pure
Python, no torch.

  indices  block        notes
  0:7      left hand    Dex3-1 (7 DoF)
  7:14     right hand   Dex3-1 (7 DoF)
  14:21    left arm     7 DoF
  21:28    right arm    7 DoF
  28:31    waist RPY    3 (the torso yaw is dim 30)
  31:32    base height  1
  32:36    base/nav     vx (32), vy (33), turning_flag (34), target_yaw (35)

Legs are not policy coordinates: a decoupled whole-body controller tracks the
base command. BSP's G1 tree puts the waist, arms and hands on the tree (31
joints); height and the navigation command are its five off-tree outputs
(``backbones.bsp.denoiser.G1_JOINT_TO_ACTION`` and ``G1_DIRECT_DIMS``).
"""

ACTION_DIM = 36

LEFT_HAND = slice(0, 7)
RIGHT_HAND = slice(7, 14)
HANDS = slice(0, 14)
LEFT_ARM = slice(14, 21)
RIGHT_ARM = slice(21, 28)
ARMS = slice(14, 28)
WAIST = slice(28, 31)          # roll(28), pitch(29), yaw(30)  -- yaw==torso yaw
HEIGHT = slice(31, 32)
# base / navigation command consumed by the decoupled whole-body controller:
VX = slice(32, 33)
VY = slice(33, 34)
TURNING_FLAG = slice(34, 35)   # discrete turn flag
TARGET_YAW = slice(35, 36)     # absolute navigation target yaw
NAV = slice(32, 36)            # [vx, vy, turning_flag, target_yaw]

BLOCKS = {
    "left_hand": LEFT_HAND, "right_hand": RIGHT_HAND,
    "left_arm": LEFT_ARM, "right_arm": RIGHT_ARM,
    "waist": WAIST, "height": HEIGHT, "nav": NAV,
}


def split(action):
    """Slice a 36-vector (list / numpy / torch, last-dim 36) into named blocks."""
    return {name: action[..., sl] if hasattr(action, "ndim") else action[sl]
            for name, sl in BLOCKS.items()}

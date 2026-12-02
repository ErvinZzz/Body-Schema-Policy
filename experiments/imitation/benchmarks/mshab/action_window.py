"""Action chunks shared with the LeRobot conversion."""

import numpy as np

GRIP_DIM = 7


def window_actions(a, t, ph):
    T = len(a)
    out = np.zeros((ph, a.shape[1]), np.float32)
    n = min(ph, T - t)
    out[:n] = a[t:t + n]
    out[n:, GRIP_DIM] = a[-1, GRIP_DIM]
    return out

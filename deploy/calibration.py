"""Fixed training-view camera calibration used by the G1 deployment."""

import numpy as np


K64 = np.array([[32.274845, 0, 32], [0, 32.27993, 18], [0, 0, 1]], dtype=np.float32)
K_CROP = K64.copy()
K_CROP[:2, 2] -= [16, 18]

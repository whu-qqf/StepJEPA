"""Stream simulated positions and drive terms as text to the offline C++ test."""

import argparse
from pathlib import Path
import sys

import numpy as np

from deploy.g1 import SDK_NAMES
from deploy.sim2sim import DEFAULT_DIR, scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--xml", type=Path, default=DEFAULT_DIR / "g1.xml")
    args = parser.parse_args()
    m, *_ = scene(args.xml, 0, .1, .38)
    ids = [m.joint(n).id for n in SDK_NAMES]
    motors = [m.actuator(n).id for n in SDK_NAMES]
    lo, hi = m.jnt_range[ids].T
    for trace in args.traces:
        with np.load(trace, allow_pickle=False) as arrays:
            q, bias = arrays["target_sdk"], arrays["bias_nm_sdk"]
        if q.ndim != 2 or q.shape[1] != 29 or bias.shape != q.shape:
            raise ValueError("Invalid trace shape")
        if not np.all((q >= lo) & (q <= hi) & (abs(bias) <= m.actuator_forcerange[motors, 1])):
            raise ValueError("Expected bounded simulated targets and bias")
        fields = np.broadcast_arrays(q, bias, m.actuator_gainprm[motors, 0], -m.actuator_biasprm[motors, 2])
        np.savetxt(sys.stdout, np.stack(fields, axis=-1).reshape(-1, 4), fmt="%.17g")


if __name__ == "__main__":
    main()

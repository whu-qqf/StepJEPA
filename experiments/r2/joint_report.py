"""Pool valid 5 ms samples, preserving run boundaries and censoring at terminal steps."""

import numpy as np
from collections import defaultdict

SIX = [9, 10, 13, 14, 17, 18]


class JointReport:
    def __init__(self):
        self.buffers = defaultdict(list)

    def include(self, key, d, v, row, names):
        self.names = names
        arm, guard = key["arm"], key["guard"]
        self.buffers[arm, guard, "all"].append(v)
        row.update(
            contact_ms=np.nan,
            longest_contact_ms=np.nan,
            first_contact_ms=np.nan,
            contact_events=0,
            approach=0,
            pre_hit_margin_mm=np.nan,
        )
        if key["scene"] != "up120":
            return
        self.buffers[arm, guard, "up120"].append(v)
        face = (d["hit_l"] > -0.5) | (d["hit_r"] > -0.5)
        spans = np.flatnonzero(np.diff(np.r_[False, face, False])).reshape(-1, 2)
        row.update(
            contact_ms=int(face.sum()) * 5,
            contact_events=len(spans),
            approach=int(
                face.any() or max(d["toe_x_l"].max(), d["toe_x_r"].max()) >= -0.05
            ),
        )
        if len(spans):
            at = int(spans[0, 0])
            side = "l" if d["hit_l"][at] > -0.5 else "r"
            row.update(
                longest_contact_ms=int(np.diff(spans, axis=1).max()) * 5,
                first_contact_ms=int(spans[0, 1] - at) * 5,
                pre_hit_margin_mm=float(1000 * d["clear_" + side][at - 1])
                if at
                else np.nan,
            )
            if at:
                self.buffers[arm, guard, "before_200ms"].append(
                    v[max(0, at - 40) : at, SIX]
                )
            self.buffers[arm, guard, "after_400ms"].append(v[at : at + 80, SIX])

    def write(self, tables):
        for (arm, guard, scope), batch in self.buffers.items():
            end = np.cumsum([len(x) for x in batch]) - 1
            x = np.ascontiguousarray(np.abs(np.concatenate(batch)).T)
            assert np.isfinite(x).all()
            names = self.names if len(x) == 29 else [self.names[i] for i in SIX]
            for joint, values in zip([*names, "any"], [*x, x.max(0)]):
                p99, p999 = np.percentile(values, [99, 99.9])
                for lim in (10, 14, 16, 20):
                    fast = values > lim
                    prev = np.r_[False, fast[:-1]]
                    prev[end[:-1] + 1] = False
                    nxt = np.r_[fast[1:], False]
                    nxt[end] = False
                    spans = (
                        np.flatnonzero(fast & ~nxt) + 1 - np.flatnonzero(fast & ~prev)
                    ) * 5
                    dist = (
                        np.percentile(spans, [50, 95, 99, 100])
                        if spans.size
                        else [0] * 4
                    )
                    tables["joint_speed"].append(
                        dict(
                            arm=arm,
                            guard=guard,
                            scope=scope,
                            joint=joint,
                            limit=lim,
                            samples=len(values),
                            windows=len(batch),
                            p99=p99,
                            p999=p999,
                            maximum=values.max(),
                            over_ticks=fast.sum(),
                            fraction=fast.mean(),
                            events=len(spans),
                            p50_ms=dist[0],
                            p95_ms=dist[1],
                            p99_ms=dist[2],
                            max_ms=dist[3],
                        )
                    )
        self.buffers.clear()

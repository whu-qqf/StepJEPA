"""Streaming 5 ms statistics. Keep runs across rollouts, split at real episode boundaries."""

import json
import numpy as np
import torch

LIMITS = (10, 14, 16, 20)


def run_lengths(mask, done, carry, final):
    # Time x independent series. End the run after the last valid sample of an episode.
    t, n = mask.shape
    pre = np.vstack([carry > 0, mask[:-1] & ~done[:-1]])
    post = np.vstack([mask[1:], np.full(n, not final)])
    start = np.flatnonzero((mask & ~pre).T)
    stop = np.flatnonzero((mask & (done | ~post)).T) + 1
    prev = np.flatnonzero(carry)
    open_ = mask[-1] & ~done[-1] & (not final)
    begin = np.sort(np.r_[start, prev * t])
    end = np.sort(np.r_[stop, prev[~mask[0, prev]] * t, np.flatnonzero(open_) * t + t])
    lengths = end - begin
    if len(prev):
        lengths[np.searchsorted(begin, prev * t)] += carry[prev]
    tail = np.zeros_like(carry)
    keep = np.ones(len(end), bool)
    ids = np.flatnonzero(open_)
    idx = np.searchsorted(end, ids * t + t, side="left")
    tail[ids] = lengths[idx]
    keep[idx] = False
    return lengths[keep], tail


def quant(hist, p):
    if not hist.sum():
        return 0
    return int(np.searchsorted(hist.cumsum(), hist.sum() * p))


class Meter:
    def __init__(self, n, names):
        self.names = list(names)
        self.h = np.zeros((len(names), 1024), np.int64)
        self.peak = np.zeros(len(names))
        self.tick = 0
        self.total = np.zeros((4, len(names) + 1), np.int64)
        self.tail = np.zeros((4, n, len(names) + 1), np.int64)
        self.hist = [
            [np.zeros(1, np.int64) for _ in range(len(names) + 1)] for _ in LIMITS
        ]

    def add(self, dq, done, final=False):
        x = np.abs(dq)
        assert x.ndim == 3 and x.shape[:2] == done.shape and np.isfinite(x).all()
        t, n, j = x.shape
        self.tick += t * n
        self.peak = np.maximum(self.peak, x.max((0, 1)))
        bins = np.rint(x * 100).astype(np.int32)
        if bins.max() >= self.h.shape[1]:
            self.h = np.pad(
                self.h, ((0, 0), (0, int(bins.max()) + 1 - self.h.shape[1]))
            )
        for k in range(j):
            self.h[k] += np.bincount(bins[:, :, k].ravel(), minlength=self.h.shape[1])
        for i, l in enumerate(LIMITS):
            v = x > l
            v = np.concatenate((v, v.any(2, keepdims=True)), 2)
            self.total[i] += v.sum((0, 1))
            for k in np.flatnonzero(v.any((0, 1)) | self.tail[i].any(0)):
                lens, self.tail[i, :, k] = run_lengths(
                    v[:, :, k], done, self.tail[i, :, k], final
                )
                if len(lens):
                    h = self.hist[i][k]
                    if max_len := int(lens.max()):
                        if len(h) <= max_len:
                            h = self.hist[i][k] = np.pad(h, (0, max_len + 1 - len(h)))
                        h += np.bincount(lens, minlength=len(h))

    def rows(self):
        for k, name in enumerate(self.names + ["any"]):
            for i, l in enumerate(LIMITS):
                h = self.hist[i][k]
                yield dict(
                    joint=name,
                    limit=l,
                    samples=self.tick,
                    over_ticks=int(self.total[i, k]),
                    fraction=self.total[i, k] / max(1, self.tick),
                    events=int(h.sum()),
                    p50_ms=5 * quant(h, 0.5),
                    p95_ms=5 * quant(h, 0.95),
                    p99_ms=5 * quant(h, 0.99),
                    max_ms=5 * quant(h, 1),
                    p99=quant(self.h[k], 0.99) / 100 if k < len(self.names) else "",
                    p999=quant(self.h[k], 0.999) / 100 if k < len(self.names) else "",
                    maximum=self.peak[k] if k < len(self.names) else self.peak.max(),
                )


class Windows:
    """First observed toe/riser impact per episode. Do not cross resets."""

    def __init__(self, n, names):
        self.before = Meter(1, names)
        self.after = Meter(1, names)
        self.history = np.zeros((0, n, len(names)), np.float32)
        self.age = np.zeros(n, int)
        self.seen = np.zeros(n, bool)
        self.remaining = np.zeros(n, int)
        self.hits = 0

    def add(self, x, hit, done, final=False):
        full = np.concatenate((self.history, x))
        before = []
        ends = []
        after = []
        after_end = []
        for i in range(len(x)):
            new = hit[i] & ~self.seen
            for k in np.flatnonzero(new):
                self.hits += 1
                stop = len(self.history) + i
                if self.age[k]:
                    before.append(full[stop - min(40, self.age[k]) : stop, k])
                    ends.extend([False] * (len(before[-1]) - 1) + [True])
            self.remaining[new] = 80
            self.seen |= new
            self.age += 1
            active = self.remaining > 0
            self.remaining[active] -= 1
            after.append(active)
            after_end.append(active & (done[i] | (self.remaining == 0)))
            self.age[done[i]] = 0
            self.seen[done[i]] = False
            self.remaining[done[i]] = 0
        self.history = full[-40:].copy()
        if before:
            self.before.add(
                np.concatenate(before)[:, None], np.array(ends)[:, None], True
            )
        # Keep each environment separate, including incomplete windows between rollouts.
        for k in np.flatnonzero(np.any(after, 0)):
            mask = np.asarray(after)[:, k]
            if not hasattr(self, "streams"):
                self.streams = {}
            if k not in self.streams:
                self.streams[k] = np.zeros_like(self.after.tail)
            self.after.tail = self.streams[k]
            self.after.add(
                x[mask, k : k + 1], np.asarray(after_end)[mask, k : k + 1], final
            )


class Audit:
    def __init__(self, u, mask, path):
        self.u = u
        self.mask = mask
        self.path = path
        self.names = u.scene["robot"].joint_names
        self.six = u.action_manager.get_term("joint_pos")._six_ids.tolist()
        self.meter = Meter(u.num_envs, self.names)
        self.windows = Windows(int(mask.sum()), [self.names[k] for k in self.six])
        self.steps = []
        if u.b_cycle.geometry is not None:
            u.b_cycle.geometry.exposure.zero_()

    def record(self, done):
        c = self.u.b_cycle
        self.steps.append(
            (
                c.stack(0),
                done.reshape(-1).bool().clone(),
                self.u.reward_manager._step_reward.clone(),
                torch.stack(c.geometry.hit) if c.geometry is not None else None,
            )
        )

    def flush(self, it, final):
        dq, done, reward, hits = zip(*self.steps)
        self.steps.clear()
        x = torch.cat(dq, 1).transpose(0, 1).cpu().numpy()
        ends = np.zeros(x.shape[:2], bool)
        ends[3::4] = torch.stack(done).cpu().numpy()
        self.meter.add(x, ends, final)
        mask = self.mask.cpu().numpy()
        if hits[0] is not None:
            self.windows.add(
                x[:, mask][:, :, self.six],
                torch.cat(hits).cpu().numpy(),
                ends[:, mask],
                final,
            )

        weights = {
            k: self.u.reward_manager.get_term_cfg(k).weight
            for k in self.u.reward_manager.active_terms
        }
        values = torch.stack(reward).cpu().numpy().astype(float)
        row = dict(
            stage=2, iteration=it, weights=weights, first_contacts=self.windows.hits
        )
        if hits[0] is not None:
            row["max_contacts_per_foot"] = int(
                self.u.b_cycle.geometry.max_contacts.item()
            )
            row["exposure"] = self.u.b_cycle.geometry.exposure_counts()
        for key, v in [("all", values), ("up", values[:, mask])]:
            row[key] = dict(
                mean=v.mean((0, 1)).tolist(), absolute=np.abs(v).mean((0, 1)).tolist()
            )
        with (self.path / "r2_rewards.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        if final or it in (5, 20) or it % 100 == 0:
            stats = {"all": list(self.meter.rows())}
            if hits[0] is not None:
                stats.update(
                    before=list(self.windows.before.rows()),
                    after=list(self.windows.after.rows()),
                )
            (self.path / f"speed_{it}.json").write_text(
                json.dumps(stats, allow_nan=False)
            )

"""Experiment D terrain layout and mutually exclusive velocity bins."""
from copy import deepcopy

import numpy as np
import torch


COUNTS = dict(pyramid_stairs=3, pyramid_stairs_inv=3, boxes=3, random_rough=1,
              hf_pyramid_slope=2, hf_pyramid_slope_inv=1, stepping_stones=6, pit=1, flat=2)
BINS = (
    ("flat_stop", .15, 0., 0.),
    ("flat_12_17", .10, .12, .17),
    ("flat_17_21", .15, .17, .21),
    ("flat_21_25", .10, .21, .25),
    ("flat_25_45", .30, .25, .45),
    ("flat_45_80", .10, .45, .80),
    ("flat_random", .10, 0., 1.),
    ("complex_stop", .10, 0., 0.),
    ("complex_turn", .02, 0., 0.),
    ("complex_straight", .15, .18, .60),
    ("complex_random", .73, 0., 1.),
)


def columns(cfg):
    names = list(cfg.sub_terrains)
    p = np.array([x.proportion for x in cfg.sub_terrains.values()], dtype=float)
    cdf = np.cumsum(p / p.sum())
    return [names[np.flatnonzero(i / cfg.num_cols + .001 < cdf)[0]] for i in range(cfg.num_cols)]


def training_copy(original, enabled):
    terrain = deepcopy(original)
    if enabled:
        terrain.num_cols = sum(COUNTS.values())
        terrain.sub_terrains = {k: terrain.sub_terrains[k] for k in COUNTS}
        for k, n in COUNTS.items():
            terrain.sub_terrains[k].proportion = n / terrain.num_cols
        assert columns(terrain) == columns(original) + ["flat", "flat"]
    return terrain


def check_layout(terrain, generated):
    names = [generated[i] for i in range(terrain.terrain_origins.shape[1])]
    assert names == [k for k, n in COUNTS.items() for _ in range(n)]
    types = terrain.terrain_types
    flat = types.new_tensor([k == "flat" for k in names], dtype=torch.bool)[types]
    counts = torch.bincount(types, minlength=len(names)).tolist()
    by_type = {k: sum(n for n, name in zip(counts, names) if name == k) for k in COUNTS}
    if len(types) == 1024:
        assert by_type["flat"] == 93
    print("[COLUMNS]", " ".join(f"{i}:{name}({counts[i]})" for i, name in enumerate(names)), flush=True)
    print("[ENV COUNTS]", by_type, flush=True)
    return flat, dict(columns=names, column_envs=counts, environment_counts=by_type)


class CoverageSampler:
    def __init__(self, flat):
        self.flat = flat
        self.category = torch.zeros_like(flat, dtype=torch.long)
        self.edges = [torch.tensor([b[1] for b in group], device=flat.device).cumsum(0)
                      for group in (BINS[:6], BINS[7:10])]
        self.bounds = torch.tensor([b[2:] for b in BINS], device=flat.device)
        self.last_category = torch.full_like(self.category, -1)

    def resample(self, term, ids, *, transition=False):
        if not len(ids):
            return
        random_values = torch.rand((5 if transition else 4, len(ids)), device=self.flat.device)
        p, x, y, w = random_values[:4]
        flat = self.flat[ids]
        previous = self.last_category[ids]
        base_flat = torch.bucketize(p, self.edges[0], right=True)
        complex_cat = 7 + torch.bucketize(p, self.edges[1], right=True)
        cat = torch.where(flat, base_flat, complex_cat)
        if transition:
            use_transition = flat & (random_values[4] < .5) & (previous >= 0)
            prev_low = (previous >= 1) & (previous <= 3)
            low = 1 + (y >= 2/7).long() + (y >= 5/7).long()
            other = 1 + (y >= .5).long()
            other += (other >= previous).long()
            fast = torch.where(y < .75, 4, 5)
            from_stop = torch.where(p < .70, low, 4)
            from_low = torch.where(p < .40, 0, torch.where(p < .80, fast, other))
            from_walk = torch.where(p < .35, 0, torch.where(p < .85, low, fast))
            chosen = torch.where(previous == 0, from_stop, torch.where(prev_low, from_low, from_walk))
            cat = torch.where(use_transition, chosen, cat)
            lo_s, span_s = (5., 5.) if getattr(term, "full_segment", False) else (3., 4.)
            term.time_left[ids] = torch.where(flat, lo_s + span_s * torch.rand_like(p), term.time_left[ids])
        self.last_category[ids] = cat
        self.category[ids] = cat
        stop = (cat == 0) | (cat == 7)
        turn = cat == 8
        random = (cat == 6) | (cat == 10)
        lo, hi = self.bounds[cat].unbind(1)
        if transition:
            hi = torch.where(use_transition & prev_low & (cat == 5), .65, hi)
        vx = lo + x * (hi - lo)
        term.vel_command_b[ids] = torch.stack((vx, torch.where(random, .4*y - .2, 0.),
                                              torch.where(random | turn, 2*w - 1, 0.)), dim=1)
        term.is_heading_env[ids] = False
        term.is_standing_env[ids] = stop
        term.is_turning_env[ids] = turn

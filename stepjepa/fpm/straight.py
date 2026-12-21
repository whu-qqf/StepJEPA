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

    def resample(self, term, ids):
        p, x, y, w = torch.rand((4, len(ids)), device=self.flat.device)
        cat = torch.where(self.flat[ids], torch.bucketize(p, self.edges[0], right=True),
                          7 + torch.bucketize(p, self.edges[1], right=True))
        self.category[ids] = cat
        stop = (cat == 0) | (cat == 7)
        turn = cat == 8
        random = (cat == 6) | (cat == 10)
        lo, hi = self.bounds[cat].unbind(1)
        term.vel_command_b[ids] = torch.stack((lo + x * (hi - lo), torch.where(random, .4*y - .2, 0.),
                                              torch.where(random | turn, 2*w - 1, 0.)), dim=1)
        term.is_heading_env[ids] = False
        term.is_standing_env[ids] = stop
        term.is_turning_env[ids] = turn

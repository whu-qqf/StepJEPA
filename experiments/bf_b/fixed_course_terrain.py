"""CPU-only geometry preview for the fixed platform-to-platform course.

This module builds deterministic height/support grids and review figures.  It
does not import Isaac Lab, create a simulator, load a policy, or use a GPU.
Run it with the Python environment that has NumPy, SciPy, and Matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy.interpolate import RectBivariateSpline


SEED = 611
DIFFICULTY_PREVIEW = 0.5
DIFFICULTY_RANGE = (0.25, 0.75)
DIFFICULTY_ROWS = 4
COURSE_X = (-6.0, 6.0)
COURSE_Y = (-4.0, 4.0)
COURSE_LENGTH_M = 12.0
COURSE_WIDTH_M = 8.0
STANDARD_TERRAIN_X = (-4.0, 4.0)
STANDARD_START_X = -4.90
STANDARD_GOAL_X = 4.90
NARROW_TERRAIN_X = (-2.25, 2.25)
NARROW_START_X = -2.90
NARROW_GOAL_X = 2.90
GOAL_RADIUS_M = 0.40
RESOLUTION_M = 0.05
TERRAIN_VERTICAL_SCALE_M = 0.005

# Parameters copied from LOCOMOTION_VALIDATION_TERRAINS_CFG in
# StepJEPA/stepjepa/fpm/terrains/__init__.py.  The course-length and edge
# platform coupling are applied by this module around these terrain kernels.
OFFICIAL_PARAMETERS = {
    "pyramid_stairs": {
        "step_height_range_m": [0.10, 0.25], "step_width_range_m": [0.25, 0.30],
        "platform_width_m": 2.0, "source_border_width_m": 12.0,
    },
    "pyramid_stairs_inv": {
        "step_height_range_m": [0.10, 0.25], "step_width_range_m": [0.25, 0.30],
        "platform_width_m": 2.0, "source_border_width_m": 12.0,
    },
    "boxes": {"grid_width_m": 0.45, "grid_height_range_m": [0.05, 0.20], "platform_width_m": 0.0},
    "random_rough": {"noise_range_m": [0.02, 0.10], "noise_step_m": 0.02, "sample_scale_m": 0.10},
    "hf_pyramid_slope": {"slope_range": [0.0, 0.30], "platform_width_m": 2.0},
    "hf_pyramid_slope_inv": {"slope_range": [0.0, 0.30], "platform_width_m": 2.0},
    "stepping_stones": {
        "stone_width_range_m": [0.50, 0.30], "stone_gap_range_m": [0.10, 0.20],
        "stone_height_limit_m": [0.0, 0.0], "hole_depth_range_m": [-0.75, -3.0],
        "platform_width_m": 0.0,
    },
    "pallets": {
        "pallet_width_range_m": [0.25, 0.50], "pallet_length_range_m": [0.25, 0.50],
        "pallet_height_range_m": [-0.05, 0.05], "pallet_thickness_m": 0.10,
        "density": 0.80, "gap_m": 0.05, "hole_depth_m": -1.0, "platform_width_m": 0.0,
    },
    "wave": {"amplitude_range_m": [0.05, 0.25], "num_waves": 4},
    "discrete_obstacles": {
        "obstacle_width_range_m": [0.50, 1.0], "obstacle_height_range_m": [0.10, 0.20],
        "num_obstacles": 20, "platform_width_m": 0.0, "height_mode": "choice",
    },
    "random_uniform": {"noise_range_m": [0.05, 0.15], "noise_step_m": 0.02, "sample_scale_m": 0.10},
    "concentric_gaps": {
        "gap_width_range_m": [0.20, 0.35], "ground_width_range_m": [0.30, 0.60],
        "ground_height_max_m": 0.05, "hole_depth_m": -2.0, "platform_width_m": 0.8,
    },
    "flat": {},
}

NARROW_PARAMETERS = {
    "source": "confirmed WYS stepping-stone platform course",
    "stone_width_range_m": [0.50, 0.30], "gap_distance_range_m": [0.10, 0.20],
    "stone_height_limit_m": [-0.05, 0.05], "holes_depth_range_m": [-0.30, -3.0],
    "difficulty_range": [0.0, 0.65], "top_shrink_per_positive_edge_m": 0.05,
    "stone_section_x_m": [-2.25, 2.25], "outside_platform_z_m": 0.0,
}

TERRAIN_ORDER = [
    "pyramid_stairs", "pyramid_stairs_inv", "boxes", "random_rough",
    "hf_pyramid_slope", "hf_pyramid_slope_inv", "stepping_stones", "pallets",
    "wave", "discrete_obstacles", "random_uniform", "concentric_gaps", "flat",
    "narrow_stepping_stones",
]

EVALUATION_PROTOCOL_PRESET = {
    "command_class": "RouteVelocityCommand",
    "sample_footprint": True,
    "start_speed_range_m_s": [0.0, 0.60],
    "lateral_speed_range_m_s": [0.0, 0.0],
    "yaw_rate_range_rad_s": [-1.0, 1.0],
    "timeout_s": None,
    "safety_max_steps": 6000,
    "terminal_classes": ["success", "fall", "stalled"],
    "exclude_early_falls": False,
    "early_fall_exclusion_s": 0.0,
    "seed": SEED,
    "standard_difficulty_range": list(DIFFICULTY_RANGE),
    "standard_difficulty_rows": DIFFICULTY_ROWS,
    "narrow_difficulty_range": NARROW_PARAMETERS["difficulty_range"],
}


@dataclass
class Course:
    name: str
    x: np.ndarray
    y: np.ndarray
    height: np.ndarray
    support: np.ndarray
    start_x: float
    goal_x: float
    start_platform_height: float
    goal_platform_height: float
    terrain_x: tuple[float, float]
    key_features: str
    parameters: dict


def _meshgrid():
    x = np.linspace(*COURSE_X, int(round(COURSE_LENGTH_M / RESOLUTION_M)) + 1)
    y = np.linspace(*COURSE_Y, int(round(COURSE_WIDTH_M / RESOLUTION_M)) + 1)
    return x, y, np.meshgrid(x, y, indexing="ij")


def _rng_for(name: str, seed: int = SEED) -> np.random.Generator:
    index = TERRAIN_ORDER.index(name)
    return np.random.default_rng(np.random.SeedSequence([seed, index, 20261218]))


def _smooth_edge_coupling(x, y, raw, terrain_x, start_h, end_h, taper_m=0.40):
    """Blend the first/last 40 cm into flat, level-matched platform seams."""
    left, right = terrain_x
    local = (x >= left - 1e-9) & (x <= right + 1e-9)
    xx = x[local]
    if len(xx) == 0:
        raise ValueError("Course grid does not include the terrain boundaries")
    span = max(right - left, 1e-9)
    base_line = start_h + (end_h - start_h) * ((xx - left) / span)
    distance = np.minimum(xx - left, right - xx)
    phase = np.clip(distance / taper_m, 0.0, 1.0)
    weight = phase * phase * (3.0 - 2.0 * phase)
    coupled = base_line[:, None] + weight[:, None] * (raw[local] - base_line[:, None])
    result = np.zeros_like(raw)
    result[x < left] = start_h
    result[x > right] = end_h
    result[local] = coupled
    # Pin the boundary nodes exactly to the adjoining platform elevations.
    result[np.argmin(np.abs(x - left))] = start_h
    result[np.argmin(np.abs(x - right))] = end_h
    return result


def _interpolated_noise(x, y, rng, value_range, step_m, sample_scale_m=0.10, positive=False,
                        x_bounds=STANDARD_TERRAIN_X, y_bounds=COURSE_Y):
    nx = int(round((x_bounds[1] - x_bounds[0]) / sample_scale_m)) + 1
    ny = int(round((y_bounds[1] - y_bounds[0]) / sample_scale_m)) + 1
    levels = np.arange(value_range[0], value_range[1] + step_m * 0.5, step_m)
    values = rng.choice(levels, size=(nx, ny))
    xs = np.linspace(*x_bounds, nx)
    ys = np.linspace(*y_bounds, ny)
    spline = RectBivariateSpline(xs, ys, values, kx=min(3, nx - 1), ky=min(3, ny - 1), s=0)
    gx, gy = np.meshgrid(np.clip(x, *x_bounds), np.clip(y, *y_bounds), indexing="ij")
    field = spline.ev(gx.ravel(), gy.ravel()).reshape(gx.shape)
    return np.maximum(field, 0.0) if positive else field


def _stair_field(x, y, difficulty, rng, inverted=False):
    cfg = OFFICIAL_PARAMETERS["pyramid_stairs_inv" if inverted else "pyramid_stairs"]
    step_h = cfg["step_height_range_m"][0] + difficulty * np.ptp(cfg["step_height_range_m"])
    # The native mesh generator samples tread width independently from
    # difficulty, so use the fixed terrain RNG for that choice.
    step_w = float(rng.uniform(*cfg["step_width_range_m"]))
    xx, yy = np.meshgrid(x, y, indexing="ij")
    # Official 30 m validation tiles use a 12 m border around a 6 m active
    # stair core. The fixed 8 m section retains that core and adds 1 m flat
    # lead-in/out strips so it meets the end decks cleanly.
    edge_depth = np.minimum(3.0 - np.abs(xx), 3.0 - np.abs(yy))
    n_steps = int((6.0 - 2.0) // (2 * step_w) + 1)
    ring = np.floor(np.maximum(edge_depth, 0.0) / step_w).astype(int)
    ring = np.clip(ring, 0, n_steps)
    field = ring.astype(float) * step_h * (-1.0 if inverted else 1.0)
    return field, step_h, step_w, n_steps


def _slope_field(x, y, difficulty, inverted=False):
    cfg = OFFICIAL_PARAMETERS["hf_pyramid_slope_inv" if inverted else "hf_pyramid_slope"]
    slope = cfg["slope_range"][0] + difficulty * np.ptp(cfg["slope_range"])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    fx = np.clip(1.0 - np.abs(xx) / 4.0, 0.0, 1.0)
    fy = np.clip(1.0 - np.abs(yy) / 4.0, 0.0, 1.0)
    # Isaac Lab's pyramid height is slope * half-width, quantized by 5 mm.
    peak = np.floor((slope * 4.0) / TERRAIN_VERTICAL_SCALE_M) * TERRAIN_VERTICAL_SCALE_M
    field = peak * fx * fy * (-1.0 if inverted else 1.0)
    # Match the source generator's flat 1 m central patch and its corner height.
    platform_px_half = int(2.0 / 0.1 / 2)
    center_x_px = int(8.0 / 0.1 / 2)
    center_y_px = center_x_px
    xpf = (center_x_px - platform_px_half) / center_x_px
    z_platform = peak * xpf * xpf * (-1.0 if inverted else 1.0)
    central = (np.abs(xx) < 0.5) & (np.abs(yy) < 0.5)
    field[central] = z_platform
    return field, slope, peak, z_platform


def _box_field(x, y, rng, difficulty):
    cfg = OFFICIAL_PARAMETERS["boxes"]
    width = cfg["grid_width_m"]
    half_height = cfg["grid_height_range_m"][0] + difficulty * np.ptp(cfg["grid_height_range_m"])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    ix = np.floor((xx - STANDARD_TERRAIN_X[0]) / width).astype(int)
    iy = np.floor((yy - COURSE_Y[0]) / width).astype(int)
    nx = int(np.ceil((STANDARD_TERRAIN_X[1] - STANDARD_TERRAIN_X[0]) / width)) + 1
    ny = int(np.ceil(COURSE_WIDTH_M / width)) + 1
    h = rng.uniform(-half_height, half_height, size=(nx, ny))
    field = h[np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1)]
    return field, half_height


def _stepping_field(x, y, rng, difficulty, *, narrow=False):
    if narrow:
        cfg = {
            "stone_width_range_m": NARROW_PARAMETERS["stone_width_range_m"],
            "stone_gap_range_m": NARROW_PARAMETERS["gap_distance_range_m"],
            "stone_height_limit_m": NARROW_PARAMETERS["stone_height_limit_m"],
            "hole_depth_range_m": NARROW_PARAMETERS["holes_depth_range_m"],
        }
        terrain_x = NARROW_TERRAIN_X
        platform_width = 0.0
    else:
        cfg = OFFICIAL_PARAMETERS["stepping_stones"]
        terrain_x = STANDARD_TERRAIN_X
        platform_width = cfg["platform_width_m"]
    stone_w = cfg["stone_width_range_m"][0] + difficulty * (cfg["stone_width_range_m"][1] - cfg["stone_width_range_m"][0])
    gap = cfg["stone_gap_range_m"][0] + difficulty * np.ptp(cfg["stone_gap_range_m"])
    hole = cfg["hole_depth_range_m"][0] + difficulty * (cfg["hole_depth_range_m"][1] - cfg["hole_depth_range_m"][0])
    # Reproduce the native 8 m height-field tile at its own centered origin.
    # The 12 m route then adds end decks around this tile.
    x_gen = np.linspace(-4.0, 4.0, int(round(8.0 / RESOLUTION_M)) + 1)
    y_gen = np.linspace(-4.0, 4.0, int(round(8.0 / RESOLUTION_M)) + 1)
    nx, ny = len(x_gen), len(y_gen)
    h = np.full((nx, ny), hole, dtype=float)
    support = np.zeros((nx, ny), dtype=bool)
    stone_px = max(1, int(stone_w / RESOLUTION_M))
    gap_px = max(1, int(gap / RESOLUTION_M))
    if ny >= nx:
        start_y = 0
        while start_y < ny:
            stop_y = min(ny, start_y + stone_px)
            start_x = int(rng.integers(0, stone_px))
            stop_x = max(0, start_x - gap_px)
            if stop_x > 0:
                support[0:stop_x, start_y:stop_y] = True
                h[0:stop_x, start_y:stop_y] = 0.0
            while start_x < nx:
                stop_x = min(nx, start_x + stone_px)
                support[start_x:stop_x, start_y:stop_y] = True
                h[start_x:stop_x, start_y:stop_y] = 0.0
                start_x += stone_px + gap_px
            start_y += stone_px + gap_px
    else:
        start_x = 0
        while start_x < nx:
            stop_x = min(nx, start_x + stone_px)
            start_y = int(rng.integers(0, stone_px))
            stop_y = max(0, start_y - gap_px)
            if stop_y > 0:
                support[start_x:stop_x, 0:stop_y] = True
                h[start_x:stop_x, 0:stop_y] = 0.0
            while start_y < ny:
                stop_y = min(ny, start_y + stone_px)
                support[start_x:stop_x, start_y:stop_y] = True
                h[start_x:stop_x, start_y:stop_y] = 0.0
                start_y += stone_px + gap_px
            start_x += stone_px + gap_px
    if platform_width > 0:
        central = (np.abs(x_gen[:, None]) < platform_width / 2) & (np.abs(y_gen[None, :]) < platform_width / 2)
        h[central] = 0.0
        support[central] = True
    if narrow:
        # Match platform_course(): shave one 5 cm cell from each exposed
        # positive-X/positive-Y stone edge before restoring the two end decks.
        next_x = np.pad(support[1:, :], ((0, 1), (0, 0)))
        next_y = np.pad(support[:, 1:], ((0, 0), (0, 1)))
        exposed = support & ~(next_x & next_y)
        h[exposed] = hole
        support[exposed] = False
        outside = np.broadcast_to(np.abs(x_gen[:, None]) >= 2.25 - 1e-6, h.shape)
        h[outside] = 0.0
        support[outside] = True
    # Paste this tile into the route's central section.
    result = np.zeros((len(x), len(y)), dtype=float)
    result_support = np.zeros((len(x), len(y)), dtype=bool)
    ix = np.flatnonzero((x >= -4.0 - 1e-8) & (x <= 4.0 + 1e-8))
    iy = np.flatnonzero((y >= -4.0 - 1e-8) & (y <= 4.0 + 1e-8))
    result[np.ix_(ix, iy)] = h
    result_support[np.ix_(ix, iy)] = support
    if narrow:
        deck = np.broadcast_to(np.abs(x[:, None]) >= 2.25 - 1e-6, result.shape)
    else:
        deck = np.broadcast_to((x[:, None] <= -3.75) | (x[:, None] >= 3.75), result.shape)
    result[deck] = 0.0
    result_support[deck] = True
    return result, result_support, stone_w, gap, hole, terrain_x


def _pallet_field(x, y, rng):
    cfg = OFFICIAL_PARAMETERS["pallets"]
    h = np.full((len(x), len(y)), cfg["hole_depth_m"], dtype=float)
    support = np.zeros_like(h, dtype=bool)
    cell = RESOLUTION_M
    cursor_y = 0.0
    covered = 0.0
    target = cfg["density"] * (8.0 * 8.0 - cfg["platform_width_m"] ** 2)
    slabs = 0
    while cursor_y < 8.0 and covered < target:
        l = float(rng.uniform(*cfg["pallet_length_range_m"]))
        if cursor_y + l > COURSE_WIDTH_M:
            break
        cursor_x = 0.0
        while cursor_x < 8.0 and covered < target:
            w = float(rng.uniform(*cfg["pallet_width_range_m"]))
            if cursor_x + w > COURSE_LENGTH_M:
                break
            cx = cursor_x + w / 2
            cy = cursor_y + l / 2
            safe = cfg["platform_width_m"] / 2
            if safe == 0.0 or not (abs(cx - 4.0) < safe + w / 2 + cfg["gap_m"] and
                                   abs(cy - 4.0) < safe + l / 2 + cfg["gap_m"]):
                shrink = float(rng.uniform(0.85, 1.0))
                ww, ll = w * shrink, l * shrink
                cx += float(rng.uniform(0.0, max(w - ww, 0.0)))
                cy += float(rng.uniform(0.0, max(l - ll, 0.0)))
                xmin, xmax = cx - ww / 2, cx + ww / 2
                ymin, ymax = cy - ll / 2, cy + ll / 2
                mx = (x >= xmin - 4.0) & (x < xmax - 4.0)
                my = (y >= ymin - 4.0) & (y < ymax - 4.0)
                slab_h = float(rng.uniform(*cfg["pallet_height_range_m"]))
                h[np.ix_(mx, my)] = slab_h
                support[np.ix_(mx, my)] = True
                covered += ww * ll
                slabs += 1
            cursor_x += w + cfg["gap_m"]
        cursor_y += l + cfg["gap_m"]
    if cfg["platform_width_m"] > 0:
        central = (np.abs(x[:, None]) <= cfg["platform_width_m"] / 2) & (np.abs(y[None, :]) <= cfg["platform_width_m"] / 2)
        h[central] = 0.0
        support[central] = True
    edge_strip = np.broadcast_to((x[:, None] <= -3.75) | (x[:, None] >= 3.75), h.shape)
    h[edge_strip] = 0.0
    support[edge_strip] = True
    return h, support, slabs


def _concentric_field(x, y, difficulty, rng):
    cfg = OFFICIAL_PARAMETERS["concentric_gaps"]
    gap = cfg["gap_width_range_m"][0] + difficulty * np.ptp(cfg["gap_width_range_m"])
    # The source generator narrows the ground ring as difficulty rises.
    gw = cfg["ground_width_range_m"][0] + (1.0 - difficulty) * np.ptp(cfg["ground_width_range_m"])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    radius = np.maximum(np.abs(xx), np.abs(yy))
    h = np.zeros_like(radius)
    support = np.ones_like(radius, dtype=bool)

    # Concentric square rings are centered at (0, 0), so both halves of the
    # route cross identical gap and support bands.
    outer = max(abs(STANDARD_TERRAIN_X[0]), abs(STANDARD_TERRAIN_X[1]))
    inner = cfg["platform_width_m"] / 2
    edge = outer
    is_gap = True
    while edge > inner + 1e-9:
        width = gap if is_gap else gw
        next_edge = max(inner, edge - width)
        ring = (radius > next_edge + 1e-9) & (radius <= edge + 1e-9)
        if is_gap:
            h[ring] = cfg["hole_depth_m"]
            support[ring] = False
        else:
            # One sampled height per ring preserves the concentric symmetry.
            h[ring] = rng.uniform(-cfg["ground_height_max_m"], cfg["ground_height_max_m"])
            support[ring] = True
        edge = next_edge
        is_gap = not is_gap
    central = radius <= inner + 1e-9
    h[central] = 0.0
    support[central] = True
    edge_strip = (xx <= -3.75) | (xx >= 3.75)
    h[edge_strip] = 0.0
    support[edge_strip] = True
    return h, support, gap, gw


def _pallet_course(x, y, difficulty, seed):
    rng = _rng_for("pallets", seed)
    h, support, count = _pallet_field(x, y, rng)
    h = _smooth_edge_coupling(x, y, h, STANDARD_TERRAIN_X, 0.0, 0.0)
    return h, support, f"{count} randomized pallets; nominal size 0.25–0.50 m, 0.05 m gaps, 1.0 m pits", 0.0, 0.0


def build_course(name: str, difficulty: float = DIFFICULTY_PREVIEW, seed: int = SEED) -> Course:
    if name not in TERRAIN_ORDER:
        raise KeyError(f"Unknown terrain {name!r}")
    x, y, (xx, yy) = _meshgrid()
    rng = _rng_for(name, seed)
    support = np.ones((len(x), len(y)), dtype=bool)
    terrain_x = NARROW_TERRAIN_X if name == "narrow_stepping_stones" else STANDARD_TERRAIN_X
    start_x = NARROW_START_X if name == "narrow_stepping_stones" else STANDARD_START_X
    goal_x = NARROW_GOAL_X if name == "narrow_stepping_stones" else STANDARD_GOAL_X
    start_h = goal_h = 0.0
    feature = "flat 8 m course segment"
    params = dict(NARROW_PARAMETERS if name == "narrow_stepping_stones" else OFFICIAL_PARAMETERS.get(name, {}))

    if name in ("pyramid_stairs", "pyramid_stairs_inv"):
        raw, rise, tread, n_steps = _stair_field(x, y, difficulty, rng, inverted=name.endswith("_inv"))
        start_h = goal_h = 0.0
        z = _smooth_edge_coupling(x, y, raw, terrain_x, start_h, goal_h, taper_m=0.15)
        feature = f"{n_steps} concentric terraces; rise {rise:.3f} m; tread {tread:.3f} m; center height {raw.max() if not name.endswith('_inv') else raw.min():.3f} m relative to decks"
        params.update(preview_step_rise_m=rise, preview_step_tread_m=tread, terrace_count=n_steps)
    elif name == "boxes":
        raw, half_h = _box_field(x, y, rng, difficulty)
        z = _smooth_edge_coupling(x, y, raw, terrain_x, 0.0, 0.0)
        feature = f"0.45 m random grid; cell top offsets ±{half_h:.3f} m; no center platform; 0.40 m edge blend"
        params.update(preview_cell_height_abs_max_m=half_h, edge_blend_m=0.40)
    elif name == "random_rough":
        noise_range = OFFICIAL_PARAMETERS["random_rough"]["noise_range_m"]
        raw = _interpolated_noise(x, y, rng, noise_range, 0.02, positive=True)
        z = _smooth_edge_coupling(x, y, raw, terrain_x, 0.0, 0.0)
        feature = f"quantized {noise_range[0]:.2f}–{noise_range[1]:.2f} m roughness sampled on a 0.10 m lattice; 0.40 m edge blend"
        params.update(preview_noise_range_m=noise_range)
    elif name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
        raw, slope, peak, z_platform = _slope_field(x, y, difficulty, inverted=name.endswith("_inv"))
        z = _smooth_edge_coupling(x, y, raw, terrain_x, 0.0, 0.0, taper_m=0.15)
        feature = f"truncated pyramid slope {slope:.3f}; peak envelope {peak:.3f} m; center plateau about {z_platform:.3f} m"
        params.update(preview_slope=slope, preview_slope_angle_deg=float(np.degrees(np.arctan(slope))),
                      preview_peak_envelope_m=peak, center_plateau_height_m=z_platform)
    elif name == "stepping_stones":
        raw, support, sw, gap, hole, terrain_x = _stepping_field(x, y, rng, difficulty)
        z = raw.copy()
        start_h = goal_h = 0.0
        feature = f"{sw:.2f} m square stones; {gap:.2f} m gaps; {hole:.2f} m unsupported cells; no center platform; 0.25 m end strips"
        params.update(preview_stone_width_m=sw, preview_gap_m=gap, preview_hole_elevation_m=hole, boundary_support_strip_m=0.25)
    elif name == "pallets":
        z, support, feature, start_h, goal_h = _pallet_course(x, y, difficulty, seed)
        params.update(boundary_support_strip_m=0.25)
    elif name == "wave":
        cfg = OFFICIAL_PARAMETERS[name]
        amp = cfg["amplitude_range_m"][0] + difficulty * np.ptp(cfg["amplitude_range_m"])
        px = int(round((terrain_x[1] - terrain_x[0]) / 0.05))
        py = int(round(COURSE_WIDTH_M / 0.05))
        amp_pixels = int(0.5 * amp / TERRAIN_VERTICAL_SCALE_M)
        wx = 2 * np.pi / (px / cfg["num_waves"])
        gx = np.arange(len(x))[:, None]
        gy = np.arange(len(y))[None, :]
        raw = amp_pixels * TERRAIN_VERTICAL_SCALE_M * (np.cos(gy * wx) + np.sin(gx * wx))
        cy = int(np.argmin(np.abs(y)))
        ix_start = int(np.argmin(np.abs(x - terrain_x[0])))
        ix_goal = int(np.argmin(np.abs(x - terrain_x[1])))
        start_h, goal_h = float(raw[ix_start, cy]), float(raw[ix_goal, cy])
        z = _smooth_edge_coupling(x, y, raw, terrain_x, start_h, goal_h)
        feature = f"{cfg['num_waves']} waves; amplitude parameter {amp:.3f} m; centerline deck heights {start_h:.3f}/{goal_h:.3f} m; 0.40 m edge blend"
        params.update(preview_amplitude_m=amp, preview_start_height_m=start_h, preview_goal_height_m=goal_h, edge_blend_m=0.40)
    elif name == "discrete_obstacles":
        cfg = OFFICIAL_PARAMETERS[name]
        obstacle_h = cfg["obstacle_height_range_m"][0] + difficulty * np.ptp(cfg["obstacle_height_range_m"])
        raw = np.zeros((len(x), len(y)), dtype=float)
        for _ in range(cfg["num_obstacles"]):
            w = float(rng.choice([0.5, 0.9]))
            l = float(rng.choice([0.5, 0.9]))
            ix0 = int(rng.integers(0, int((terrain_x[1] - terrain_x[0]) / 0.1))) * 0.1
            iy0 = int(rng.integers(0, int(COURSE_WIDTH_M / 0.1))) * 0.1
            h = float(rng.choice([-obstacle_h, -obstacle_h / 2, obstacle_h / 2, obstacle_h]))
            mx = (x >= -4.0 + ix0) & (x < min(-4.0 + ix0 + w, 4.0))
            my = (y >= -4.0 + iy0) & (y < min(-4.0 + iy0 + l, 4.0))
            raw[np.ix_(mx, my)] = h
        z = _smooth_edge_coupling(x, y, raw, terrain_x, 0.0, 0.0)
        feature = f"20 cuboid obstacles; widths 0.50/0.90 m; heights ±{obstacle_h:.3f} or ±{obstacle_h/2:.3f} m; no center platform"
        params.update(preview_obstacle_height_m=obstacle_h, edge_blend_m=0.40)
    elif name == "random_uniform":
        raw = _interpolated_noise(x, y, rng, [0.05, 0.15], 0.02, positive=True)
        z = _smooth_edge_coupling(x, y, raw, terrain_x, 0.0, 0.0)
        feature = "quantized 0.05–0.15 m uniform height field sampled on a 0.10 m lattice; 0.40 m edge blend"
    elif name == "concentric_gaps":
        raw, support, gap, ground = _concentric_field(x, y, difficulty, rng)
        z = raw.copy()
        start_h = goal_h = 0.0
        center_width = OFFICIAL_PARAMETERS["concentric_gaps"]["platform_width_m"]
        feature = f"centered square rings; gaps {gap:.3f} m × 2.0 m depth; support rings {ground:.3f} m; {center_width:.1f} m center platform; 0.25 m end strips"
        params.update(preview_gap_width_m=gap, preview_support_ring_width_m=ground, boundary_support_strip_m=0.25)
    elif name == "flat":
        z = np.zeros((len(x), len(y)), dtype=float)
    elif name == "narrow_stepping_stones":
        # The confirmed scene seeds each generated course tile from the
        # generator seed and terrain row. Keep a stable seed for this preview.
        row_seed = (int(seed) * 6364136223846793005 + 2 * 10007) % (2**32)
        narrow_rng = np.random.default_rng(row_seed)
        difficulty = min(max(difficulty, 0.0), 0.65)
        raw, support, sw, gap, hole, terrain_x = _stepping_field(x, y, narrow_rng, difficulty, narrow=True)
        z = raw.copy()
        start_h = goal_h = 0.0
        feature = f"4.50 m stone section; {sw:.2f} m generated stones trimmed by 0.05 m on exposed +x/+y edges; {gap:.2f} m nominal gaps; {hole:.2f} m holes; 3.75 m end platforms"
        params.update(preview_difficulty=difficulty, preview_stone_width_m=sw, preview_gap_m=gap,
                      preview_hole_elevation_m=hole, start_platform_length_m=3.75,
                      goal_platform_length_m=3.75)
    else:
        raise AssertionError(name)

    if name in ("stepping_stones", "pallets", "concentric_gaps", "narrow_stepping_stones"):
        # Sparse top surfaces and the adjoining landing platforms share z=0.
        start_h = goal_h = 0.0
    if name not in ("stepping_stones", "pallets", "concentric_gaps", "narrow_stepping_stones"):
        support = np.ones_like(z, dtype=bool)

    return Course(
        name=name, x=x, y=y, height=np.asarray(z, dtype=float), support=np.asarray(support, dtype=bool),
        start_x=start_x, goal_x=goal_x,
        start_platform_height=float(start_h), goal_platform_height=float(goal_h),
        terrain_x=terrain_x, key_features=feature, parameters=params,
    )


def _summary(course: Course):
    iy = int(np.argmin(np.abs(course.y)))
    ix0 = int(np.argmin(np.abs(course.x - course.terrain_x[0])))
    ix1 = int(np.argmin(np.abs(course.x - course.terrain_x[1])))
    start_edge_profile = course.height[ix0]
    goal_edge_profile = course.height[ix1]
    seam_start_error = float(np.max(np.abs(start_edge_profile - course.start_platform_height)))
    seam_goal_error = float(np.max(np.abs(goal_edge_profile - course.goal_platform_height)))
    return {
        "terrain": course.name,
        "layout_x_m": list(COURSE_X), "course_width_m": COURSE_WIDTH_M,
        "terrain_section_x_m": list(course.terrain_x),
        "terrain_net_length_m": course.terrain_x[1] - course.terrain_x[0],
        "start_platform_length_m": course.terrain_x[0] - COURSE_X[0],
        "goal_platform_length_m": COURSE_X[1] - course.terrain_x[1],
        "platform_width_y_m": COURSE_WIDTH_M,
        "start_x_m": course.start_x, "goal_x_m": course.goal_x,
        "goal_radius_m": GOAL_RADIUS_M,
        "start_platform_height_m": course.start_platform_height,
        "goal_platform_height_m": course.goal_platform_height,
        "centerline_start_edge_height_m": float(course.height[ix0, iy]),
        "centerline_goal_edge_height_m": float(course.height[ix1, iy]),
        "max_start_seam_mismatch_m": seam_start_error,
        "max_goal_seam_mismatch_m": seam_goal_error,
        "centerline_min_m": float(course.height[:, iy].min()),
        "centerline_max_m": float(course.height[:, iy].max()),
        "unsupported_fraction_terrain_pct": float(100.0 * (~course.support[
            np.broadcast_to(((course.x >= course.terrain_x[0]) & (course.x <= course.terrain_x[1]))[:, None],
                            course.support.shape)
        ]).mean()),
        "key_features": course.key_features,
        "parameters": course.parameters,
    }


def _plot_topdown(courses, path: Path):
    fig, axes = plt.subplots(4, 4, figsize=(19, 14), constrained_layout=True)
    axes = axes.ravel()
    vmin, vmax = -2.2, 2.2
    cmap = plt.get_cmap("terrain").copy()
    cmap.set_bad("#30343b")
    for ax, course in zip(axes, courses):
        masked = np.ma.array(course.height, mask=~course.support)
        mesh = ax.pcolormesh(course.x, course.y, masked.T, cmap=cmap,
                             norm=Normalize(vmin=vmin, vmax=vmax), shading="auto", rasterized=True)
        left, right = course.terrain_x
        ax.axvline(left, color="white", linestyle="--", linewidth=1.15, alpha=0.95)
        ax.axvline(right, color="white", linestyle="--", linewidth=1.15, alpha=0.95)
        ax.scatter([course.start_x], [0], marker="o", s=42, c="#14b86e", edgecolors="white", linewidths=.8, zorder=5)
        ax.scatter([course.goal_x], [0], marker="*", s=105, c="#f52248", edgecolors="white", linewidths=.65, zorder=5)
        goal = plt.Circle((course.goal_x, 0), GOAL_RADIUS_M, fill=False, color="#f52248", linewidth=1.2)
        ax.add_patch(goal)
        ax.set_title(course.name.replace("_", " "), fontsize=10, fontweight="semibold", pad=5)
        ax.set_xlim(*COURSE_X)
        ax.set_ylim(*COURSE_Y)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([-6, -4, -2, 0, 2, 4, 6])
        ax.set_yticks([-4, -2, 0, 2, 4])
        ax.tick_params(labelsize=7, length=2)
        ax.set_xlabel("x (m)", fontsize=8)
        ax.set_ylabel("y (m)", fontsize=8)
        ax.grid(color="white", alpha=.18, linewidth=.35)
    for ax in axes[len(courses):]:
        ax.axis("off")
    cbar = fig.colorbar(mesh, ax=axes[:len(courses)], shrink=.84, pad=.018, aspect=35)
    cbar.set_label("Height above platform datum (m); dark cells indicate unsupported holes", fontsize=9)
    fig.suptitle("Fixed platform-to-platform course preview · 14 terrains · difficulty 0.50 · seed 611",
                 fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def _plot_profiles(courses, path: Path):
    fig, axes = plt.subplots(7, 2, figsize=(16, 19), constrained_layout=True)
    axes = axes.ravel()
    for ax, course in zip(axes, courses):
        iy = int(np.argmin(np.abs(course.y)))
        profile = course.height[:, iy]
        support = course.support[:, iy]
        ax.plot(course.x, profile, color="#1b5e80", linewidth=1.25)
        ax.fill_between(course.x, profile, 0, where=support, color="#68a7b8", alpha=.24, interpolate=True)
        ax.fill_between(course.x, profile, -2.25, where=~support, color="#333944", alpha=.82, interpolate=True,
                        label="unsupported gap")
        ax.axvline(course.terrain_x[0], color="#333333", linestyle="--", linewidth=1)
        ax.axvline(course.terrain_x[1], color="#333333", linestyle="--", linewidth=1)
        ax.axvline(course.start_x, color="#1aa56e", linestyle=":", linewidth=1)
        ax.scatter([course.start_x], [course.start_platform_height], color="#14b86e", edgecolors="white", s=28, zorder=4)
        ax.scatter([course.goal_x], [course.goal_platform_height], color="#f52248", marker="*", edgecolors="white", s=70, zorder=4)
        ax.axhline(course.start_platform_height, color="#14b86e", alpha=.38, linewidth=.8)
        ax.axhline(course.goal_platform_height, color="#f52248", alpha=.32, linewidth=.8)
        ax.set_xlim(*COURSE_X)
        ax.set_ylim(-2.25, max(2.25, float(np.nanmax(profile)) + .18))
        ax.set_xticks([-6, -4, -2, 0, 2, 4, 6])
        ax.set_ylabel("z (m)", fontsize=8)
        ax.set_title(course.name.replace("_", " "), loc="left", fontsize=10, fontweight="semibold")
        ax.grid(alpha=.20, linewidth=.5)
        ax.tick_params(labelsize=8)
    fig.supxlabel("x along the route (m)", fontsize=10)
    fig.suptitle("Centerline elevation profiles at y = 0 · platform seam and support check",
                 fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def generate(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    courses = [build_course(name, DIFFICULTY_PREVIEW, SEED) for name in TERRAIN_ORDER]
    summaries = [_summary(course) for course in courses]
    for summary in summaries:
        if summary["max_start_seam_mismatch_m"] > 1e-8 or summary["max_goal_seam_mismatch_m"] > 1e-8:
            raise RuntimeError(f"Platform seam height mismatch in {summary['terrain']}: {summary}")
    _plot_topdown(courses, output_dir / "terrain_topdown_overview.png")
    _plot_profiles(courses, output_dir / "terrain_centerline_profiles.png")
    (output_dir / "geometry_summary.json").write_text(json.dumps({
        "seed": SEED,
        "preview_difficulty": DIFFICULTY_PREVIEW,
        "standard_difficulty_range": list(DIFFICULTY_RANGE),
        "standard_difficulty_rows": DIFFICULTY_ROWS,
        "horizontal_resolution_m": RESOLUTION_M,
        "vertical_quantization_m": TERRAIN_VERTICAL_SCALE_M,
        "evaluation_protocol_preset": EVALUATION_PROTOCOL_PRESET,
        "courses": summaries,
    }, indent=2) + "\n")
    with (output_dir / "geometry_summary.csv").open("w", newline="") as stream:
        columns = [
            "terrain", "start_x_m", "goal_x_m", "start_platform_height_m", "goal_platform_height_m",
            "terrain_section_x_m", "terrain_net_length_m", "start_platform_length_m", "goal_platform_length_m",
            "centerline_min_m", "centerline_max_m",
            "unsupported_fraction_terrain_pct", "key_features", "max_start_seam_mismatch_m", "max_goal_seam_mismatch_m",
        ]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in summaries:
            writer.writerow({k: row[k] for k in columns})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    rows = generate(args.output_dir)
    print(f"Wrote {len(rows)} CPU-only terrain previews to {args.output_dir.resolve()}")
    for row in rows:
        print(f"{row['terrain']:<24} start={row['start_x_m']:+.2f} m z={row['start_platform_height_m']:+.3f} m  "
              f"goal={row['goal_x_m']:+.2f} m z={row['goal_platform_height_m']:+.3f} m  "
              f"terrain={row['terrain_section_x_m']} ({row['terrain_net_length_m']:.2f} m)  "
              f"seam_err={row['max_start_seam_mismatch_m']:.3g}/{row['max_goal_seam_mismatch_m']:.3g} m  "
              f"{row['key_features']}")


if __name__ == "__main__":
    main()

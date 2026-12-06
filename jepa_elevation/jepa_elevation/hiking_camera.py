"""Load the pinned Hiking camera and image processing without task registration.

Call the sensor helpers only after Isaac Sim's AppLauncher. The package namespace
bootstrap skips upstream's unrelated task/UI imports; sensor implementations,
noise functions, history buffers and delayed-image observation remain upstream.
"""

import ast
import __future__
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "external/hiking_camera_source"
PACKAGE = SNAPSHOT / "source/instinctlab/instinctlab"
COMMIT = "de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057"


def verify_source():
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
    if manifest["commit"] != COMMIT:
        raise RuntimeError("Unexpected Hiking source")
    for relative, digest in manifest["files_sha256"].items():
        if hashlib.sha256((SNAPSHOT / relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Hiking source changed: {relative}")
    return manifest


def preprocess_raw_depth(raw):
    """Run the three upstream pure image functions without loading the simulator.

    Input has shape [...,36,64], in metres. Output is [...,18,32], normalized.
    This also verifies offline preprocessing against actual collected images.
    """
    verify_source()
    import torch
    import torch.nn.functional as F
    from torchvision.transforms import GaussianBlur

    path = PACKAGE / "utils/noise/noise_model.py"
    names = ("crop_and_resize", "gaussian_blur_noise", "depth_normalization")
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(functions) != 3:
        raise RuntimeError("Upstream image functions are missing")
    namespace = dict(torch=torch, F=F, GaussianBlur=GaussianBlur)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    shape = raw.shape
    if shape[-2:] != (36, 64):
        raise ValueError("Expected raw 36x64 depth")
    value = raw.reshape(-1, 36, 64, 1)
    configs = (types.SimpleNamespace(crop_region=(18, 0, 16, 16), resize_shape=None),
               types.SimpleNamespace(kernel_size=3, sigma=1),
               types.SimpleNamespace(depth_range=(0., 2.5), normalize=True, output_range=(0., 1.)))
    for name, cfg in zip(names, configs):
        value = namespace[name](value, cfg, slice(None))
    return value[..., 0].reshape(*shape[:-2], 18, 32)


def bootstrap_namespace():
    verify_source()
    for name, relative in (("instinctlab", ""), ("instinctlab.sensors", "sensors"), ("instinctlab.utils", "utils")):
        if name in sys.modules:
            if list(getattr(sys.modules[name], "__path__", [])) != [str(PACKAGE / relative)]:
                raise RuntimeError(f"Another InstinctLab package is already loaded: {name}")
            continue
        module = types.ModuleType(name)
        module.__path__ = [str(PACKAGE / relative)]
        module.__package__ = name
        sys.modules[name] = module


def camera_cfg():
    """Instantiate the exact upstream camera expression, including robot meshes."""
    bootstrap_namespace()
    from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
    from instinctlab.sensors.noisy_camera import NoisyGroupedRayCasterCameraCfg
    from instinctlab.sensors.grouped_ray_caster import get_link_prim_targets
    from instinctlab.utils.noise import CropAndResizeCfg, DepthNormalizationCfg, GaussianBlurNoiseCfg

    path = PACKAGE / "tasks/parkour/config/parkour_env_cfg.py"
    assignments = [node for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "camera" for target in node.targets)]
    if len(assignments) != 1:
        raise RuntimeError("Ambiguous Hiking camera expression")
    namespace = dict(math=math, NoisyGroupedRayCasterCameraCfg=NoisyGroupedRayCasterCameraCfg,
        PinholeCameraPatternCfg=PinholeCameraPatternCfg, CropAndResizeCfg=CropAndResizeCfg,
        GaussianBlurNoiseCfg=GaussianBlurNoiseCfg, DepthNormalizationCfg=DepthNormalizationCfg)
    cfg = eval(compile(ast.Expression(assignments[0].value), str(path), "eval"), namespace)
    link_source = ast.parse((PACKAGE / "assets/unitree_g1.py").read_text())
    links = next(ast.literal_eval(node.value) for node in link_source.body if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "G1_29DOF_LINKS" for target in node.targets))
    cfg.mesh_prim_paths.extend(get_link_prim_targets(links))
    return cfg


def delayed_observation(env):
    """Use the author's history indices and per-episode delay sampling verbatim."""
    from isaaclab.managers import ObservationTermCfg, SceneEntityCfg

    path = PACKAGE / "envs/mdp/observations/exteroception.py"
    spec = importlib.util.spec_from_file_location("jepa_hiking_exteroception", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    params = dict(data_type="distance_to_image_plane_noised_history", sensor_cfg=SceneEntityCfg("depth_camera"),
                  history_skip_frames=5, num_output_frames=8, delayed_frame_ranges=(0, 1), debug_vis=False)
    cfg = ObservationTermCfg(func=module.delayed_visualizable_image, params=params)
    term = module.delayed_visualizable_image(cfg, env)
    term.reset()
    return term, params


def profile_dict(cfg, legacy):
    return {**legacy, "profile_id": "hiking_in_the_wild_upstream_camera_v1", "source_commit": COMMIT,
            "source": "Pinned upstream Hiking camera expression, image functions, sensor and delayed observation",
            "source_repo": "https://github.com/project-instinct/InstinctLab", "processed_resolution_wh": [32, 18],
            "image_pipeline": "upstream crop(top18,bottom0,left16,right16) -> GaussianBlur(3,sigma1) -> clip(0,2.5)/2.5",
            "self_occlusion": True, "min_ray_distance_m": cfg.min_distance, "max_distance_m": cfg.max_distance,
            "history_buffer_frames": 37, "history_offsets": [35, 30, 25, 20, 15, 10, 5, 0],
            "ray_alignment_actual": cfg.ray_alignment,
            "delay_semantics": "upstream samples float Uniform(0,1) per episode, then floors history indices; usually selects one older raw frame",
            "depth_source": "single simulated optical-Z depth camera; no RGB-to-depth estimator"}

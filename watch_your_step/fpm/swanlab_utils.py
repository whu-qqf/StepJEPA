"""SwanLab logger backend for rsl-rl 3.3."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from torch.utils.tensorboard import SummaryWriter

_VENDOR_SWANLAB = Path(__file__).resolve().parents[1] / "vendor/swanlab_0_9_8"
if _VENDOR_SWANLAB.is_dir() and str(_VENDOR_SWANLAB) not in sys.path:
    sys.path.insert(0, str(_VENDOR_SWANLAB))

try:
    import swanlab
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "SwanLab is missing. Install it in vendor/swanlab_0_9_8 or on PYTHONPATH."
    ) from exc


def _plain(value: Any) -> Any:
    """Convert config-like objects to values accepted by SwanLab."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "to_dict"):
        try:
            return _plain(value.to_dict())
        except Exception:
            pass
    return str(value)


class SwanlabSummaryWriter(SummaryWriter):
    """Write scalars to both TensorBoard and a local/cloud SwanLab run."""

    def __init__(self, log_dir: str, flush_secs: int, cfg: dict) -> None:
        super().__init__(log_dir, flush_secs)
        run_name = os.path.basename(os.path.normpath(log_dir))
        mode = os.environ.get("SWANLAB_MODE", "local")
        project = os.environ.get("WYS_SWANLAB_PROJECT", "watch-your-step")
        swanlog_dir = os.environ.get(
            "SWANLAB_LOGDIR",
            os.path.join(log_dir, "swanlab"),
        )
        os.makedirs(swanlog_dir, exist_ok=True)
        self.run = swanlab.init(
            project=project,
            experiment_name=run_name,
            description="Watch Your Step G1 PPO/FPM training",
            mode=mode,
            logdir=swanlog_dir,
            config={
                "log_dir": log_dir,
                "num_envs": int(cfg.get("num_envs", 0)),
                "num_steps_per_env": int(cfg.get("num_steps_per_env", 0)),
                "run_name": str(cfg.get("run_name", "")),
            },
        )
        self._pending_step: int | None = None
        self._pending_scalars: dict[str, float] = {}
        print(f"[SwanLab] mode={mode} project={project} run={run_name} logdir={swanlog_dir}")

    def store_config(self, env_cfg: dict | object, train_cfg: dict) -> None:
        swanlab.config.update(
            {
                "runner_cfg": _plain(train_cfg),
                "policy_cfg": _plain(train_cfg.get("policy", {})),
                "algorithm_cfg": _plain(train_cfg.get("algorithm", {})),
                "env_cfg": _plain(env_cfg),
            }
        )

    def add_scalar(
        self,
        tag: str,
        scalar_value: float,
        global_step: int | None = None,
        walltime: float | None = None,
        new_style: bool = False,
    ) -> None:
        super().add_scalar(
            tag,
            scalar_value,
            global_step=global_step,
            walltime=walltime,
            new_style=new_style,
        )
        # Batch the many scalar calls from one PPO iteration into one write.
        if tag.endswith("/time"):
            return
        step = int(global_step or 0)
        if self._pending_step is None:
            self._pending_step = step
        elif step != self._pending_step:
            self._flush_scalars()
            self._pending_step = step
        self._pending_scalars[tag] = float(scalar_value)

    def _flush_scalars(self) -> None:
        if self._pending_scalars:
            swanlab.log(self._pending_scalars, step=self._pending_step)
            self._pending_scalars.clear()

    def save_model(self, model_path: str, it: int) -> None:
        # Checkpoints already live in the run directory. Keep the remote log
        # lightweight instead of uploading a new 10 MB model every 500 steps.
        self._flush_scalars()
        swanlab.log({"artifacts/model_path": swanlab.Text(model_path)}, step=it)

    def save_file(self, path: str) -> None:
        self._flush_scalars()
        swanlab.log({"artifacts/file_path": swanlab.Text(path)})

    def stop(self) -> None:
        self._flush_scalars()
        swanlab.finish()


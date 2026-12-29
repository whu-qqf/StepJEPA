"""Verified dataset wrapper with trajectory-split leakage checks and fast tensor caching."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset as TorchDataset

for p in ("/workspace/jepa_elevation", "/workspace/jepa_supplement/bev_sru_jepa"):
    if p not in sys.path:
        sys.path.insert(0, p)

from data import Dataset as RawBEVDataset, SOURCE, bev_for  # noqa: E402
from jepa_elevation.wmp_data import mask_random_half  # noqa: E402

CACHE_DIR = Path("/workspace/superlocomotion/migrated_workspace/sf_jepa/cache")


def verify_split_isolation(manifest_path: Path | None = None) -> dict:
    """Verify train/val/test splits are strictly isolated by trajectory run and terrain seed."""
    mpath = manifest_path or (SOURCE / "ready" / "manifest.json")
    manifest = json.loads(mpath.read_text())
    runs = manifest["runs"]
    train_runs = set(runs["train"])
    val_runs = set(runs["val"])
    test_runs = set(runs["test"])

    assert train_runs.isdisjoint(val_runs), f"Train/Val run overlap: {train_runs & val_runs}"
    assert train_runs.isdisjoint(test_runs), f"Train/Test run overlap: {train_runs & test_runs}"
    assert val_runs.isdisjoint(test_runs), f"Val/Test run overlap: {val_runs & test_runs}"

    def seeds_of(names: set[str]) -> set[str]:
        return {n.rsplit("_s", 1)[1] for n in names}

    train_seeds = seeds_of(train_runs)
    val_seeds = seeds_of(val_runs)
    test_seeds = seeds_of(test_runs)
    assert train_seeds.isdisjoint(val_seeds), f"Train/Val seed overlap: {train_seeds & val_seeds}"
    assert train_seeds.isdisjoint(test_seeds), f"Train/Test seed overlap: {train_seeds & test_seeds}"
    assert val_seeds.isdisjoint(test_seeds), f"Val/Test seed overlap: {val_seeds & test_seeds}"

    return {
        "split_sha256": manifest["split_sha256"],
        "train_runs": len(train_runs),
        "val_runs": len(val_runs),
        "test_runs": len(test_runs),
        "train_seeds": sorted(train_seeds),
        "val_seeds": sorted(val_seeds),
        "test_seeds": sorted(test_seeds),
    }


class CachedSFDataset(TorchDataset):
    """Fast pre-packed tensor dataset preserving exact sample order and values of RawBEVDataset."""

    FIELDS = (
        "depth",
        "state",
        "height",
        "valid",
        "current",
        "historical",
        "unseen",
        "height_sequence",
        "valid_sequence",
        "k",
        "cq",
        "mq",
        "shift",
        "run_id",
        "time",
        "env",
    )

    def __init__(self, split: str, cache_dir: Path = CACHE_DIR, use_cache: bool = True) -> None:
        self.split = split
        info = verify_split_isolation()
        self.split_sha256 = info["split_sha256"]
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{split}_{self.split_sha256[:12]}.pt"

        if use_cache and cache_file.is_file():
            payload = torch.load(cache_file, map_location="cpu", weights_only=False)
            self.tensors = payload["tensors"]
            self.runs = payload["runs"]
            self.length = int(payload["length"])
            return

        raw = RawBEVDataset(split)
        n = len(raw)
        first = raw[0]
        tensors: dict[str, torch.Tensor] = {}
        for k in self.FIELDS:
            v = first[k]
            vt = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
            tensors[k] = torch.empty((n, *vt.shape), dtype=vt.dtype)

        for i in range(n):
            s = raw[i]
            for k in self.FIELDS:
                val = s[k]
                tensors[k][i] = val if isinstance(val, torch.Tensor) else torch.as_tensor(val)

        run_meta = [{"name": r["name"]} for r in raw.runs]
        self.tensors = tensors
        self.runs = run_meta
        self.length = n

        if use_cache:
            tmp = cache_file.with_suffix(".tmp")
            torch.save({"tensors": tensors, "runs": run_meta, "length": n}, tmp)
            tmp.replace(cache_file)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {k: v[index] for k, v in self.tensors.items()}


__all__ = ["CACHE_DIR", "CachedSFDataset", "RawBEVDataset", "bev_for", "mask_random_half", "verify_split_isolation"]

"""Fit the small LowState-only estimator on independent MuJoCo episodes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .g1 import DT, Q0
from .velocity import FORMAT, VelocityNet
from .stand import DEFAULT


def load(directory, device):
    rows = json.loads((directory / "episodes.json").read_text())
    xs, ys, seeds = [], [], set()
    for episode in rows:
        if episode["mode"] != "truth" or episode["seed"] in seeds:
            raise ValueError("Expected distinct teacher episodes")
        seeds.add(episode["seed"])
        with np.load(directory / episode["file"], allow_pickle=False) as f:
            x, y = f["x"], f["y"]
            if (
                f["format"] != FORMAT
                or f["dt"] != DT
                or x.shape != (episode["steps"], 67)
                or y.shape != (len(x), 3)
                or not np.isfinite(x).all()
                or not np.isfinite(y).all()
            ):
                raise ValueError(f"Invalid rollout {episode['file']}")
        xs.append(torch.from_numpy(x))
        ys.append(torch.from_numpy(y))
    valid = pad_sequence([torch.ones(len(x), dtype=torch.bool) for x in xs], batch_first=True)
    return (
        pad_sequence(xs, batch_first=True).to(device),
        pad_sequence(ys, batch_first=True).to(device),
        valid.to(device),
        seeds,
    )


def perturb(x):
    # Per-episode calibration bias plus sensor noise. All perturbations use SI units.
    bias = x.new_tensor([0.012] * 3 + [0.006] * 3 + [0.16] * 3 + [0.003] * 29 + [0.015] * 29)
    noise = x.new_tensor([0.015] * 3 + [0.002] * 3 + [0.35] * 3 + [0.001] * 29 + [0.08] * 29)
    z = x + bias * torch.randn_like(x[:, :1]) + noise * torch.randn_like(x)
    z[:, :, 3:6] = torch.nn.functional.normalize(z[:, :, 3:6], dim=-1)
    # A minority of sequences have one sample of extra IMU or joint latency.
    lag = torch.rand(len(z), 1, 1, device=z.device)
    mask = torch.cat([(lag < 0.10).expand(-1, 1, 9), (lag > 0.9).expand(-1, 1, 58)], dim=2)
    return torch.where(mask, torch.cat([z[:, :1], z[:, :-1]], dim=1), z)


def resting(x, count):
    # Synthetic stationary constraints, including straight knees and bent stance.
    z = x.new_zeros(count, 1, x.size(-1))
    z[..., 3:5].normal_(0, 0.06)
    z[..., 5] = -1.0
    z[..., 3:6] = torch.nn.functional.normalize(z[..., 3:6], dim=-1)
    z[..., 6:9] = -9.81 * z[..., 3:6]
    q0 = x.new_tensor(Q0)
    bend = x.new_empty(count, 1, 1).uniform_(-0.1, 1.2)
    arms = x.new_empty(count, 1, 1).uniform_(0, 1)
    q = x.new_tensor(DEFAULT)
    legs = q != q0
    z[..., 9:38] = torch.where(legs, bend * q, arms * q) - q0
    z[..., 9:38] += 0.035 * torch.randn_like(z[..., 9:38])
    return z.expand(-1, x.size(1), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=72)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    x, y, valid, seeds = load(args.root / "train", args.device)
    vx, vy, mask, val_seeds = load(args.root / "val", args.device)
    if seeds & val_seeds or args.epochs < 1:
        p.error("Check split independence and epoch count")
    net = VelocityNet().to(args.device)
    floor = x.new_tensor([0.1] * 3 + [0.04] * 3 + [1.0] * 3 + [0.05] * 29 + [0.4] * 29)
    net.mean.copy_(x[valid].mean(0))
    net.scale.copy_(torch.maximum(x[valid].std(0), floor))
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1e-4)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs, eta_min=0.00015)
    noisy = perturb(vx)
    rest = perturb(resting(vx, 16))
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        net.train()
        for idx in torch.randperm(len(x), device=x.device).split(16):
            z = perturb(torch.cat((x[idx], resting(x, 2))))
            pred = net(z)[0]
            loss = torch.nn.functional.smooth_l1_loss(pred[:-2], y[idx], beta=0.04, reduction="none")
            loss = (loss.mean(-1) * valid[idx]).sum() / valid[idx].sum()
            loss += 0.125 * torch.nn.functional.smooth_l1_loss(
                pred[-2:], torch.zeros_like(pred[-2:]), beta=0.04
            )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
        decay.step()
        net.eval()
        with torch.inference_mode():
            errors = [(net(a)[0] - vy)[mask].abs().mean(0) for a in (vx, noisy)]
            static = net(rest)[0].abs().mean()
            score = float(torch.stack(errors).mean() + 0.125 * static)
            record = dict(
                epoch=epoch,
                score=score,
                rest_mae=float(static),
                clean_mae=errors[0].tolist(),
                noisy_mae=errors[1].tolist(),
            )
            history.append(record)
            if score < best:
                best = score
                best_record = record
                torch.save(
                    dict(format=FORMAT, dt=DT, model=net.state_dict(), epoch=epoch),
                    args.root / "velocity.pt",
                )
        if epoch % 10 == 0 or epoch == 1:
            print(record, flush=True)
    report = dict(
        best=best_record,
        train_frames=int(valid.sum()),
        validation_frames=int(mask.sum()),
        seed=args.seed,
        parameters=sum(p.numel() for p in net.parameters()),
        history=history,
    )
    (args.root / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Selected", best_record)


if __name__ == "__main__":
    main()

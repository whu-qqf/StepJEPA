"""Train the IIT reconstructor with its original sequence-level recipe on Hiking data."""
import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
UPSTREAM=ROOT/'external/sensors2heightmap-isaaclab_source'
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(UPSTREAM/'train'),str(UPSTREAM)]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np, torch
from torch.utils.data import Dataset,DataLoader,RandomSampler
import terrain_reconstruction_mlp as iit
from jepa_elevation.iit_baseline import verify_upstream
from jepa_elevation.hiking_data import HikingDataset, OFFSETS
from train_jepa import boundary_mask,to_device
from jepa_elevation.wmp_data import mask_random_half

def write_json(path,v):
 t=path.with_suffix('.tmp'); t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n'); t.replace(path)

def default_joint_pos(ready):
 raw=Path(ready).parent/'dreamer_hiking_raw_v2'; names=json.loads((raw/'slope_s411/manifest.json').read_text())['joint_names']
 import re
 patterns=((r'.*_hip_pitch_joint',-.18),(r'.*_knee_joint',.4),(r'.*_ankle_pitch_joint',-.22),(r'.*_elbow_joint',.6),(r'left_shoulder_roll_joint',.2),(r'right_shoulder_roll_joint',-.2),(r'.*_shoulder_pitch_joint',.2))
 return np.asarray([next((v for p,v in patterns if re.fullmatch(p,n)),0.) for n in names],np.float32)

class IITAuthorSequence(Dataset):
 def __init__(self,ready,split,length=32, map_width=33, match_hiking=False):
  self.map_width = map_width
  self.base=HikingDataset(ready,split); self.runs=self.base.runs; self.length=length; self.index=[]
  self.match_hiking = match_hiking
  self.occlude_percent = 0
  if match_hiking:
   self.length = len(OFFSETS)
   for rid, end, env in self.base.index:
    times = end - OFFSETS
    history = times[:, None] - np.arange(4, -1, -1)
    run = self.runs[rid]
    if (history.min() >= 0 and run["sample_valid"][history, env].all()
        and (run["episode_id"][history, env] == run["episode_id"][end, env]).all()
        and run["height_valid"][times, env, :, -map_width:].all()):
     self.index.append((rid, end, env))
   if not self.index:
    raise ValueError("No matched Hiking windows")
   return
  for rid,run in enumerate(self.runs):
   valid=run['sample_valid'] & run['hiking_history_valid'] & run['height_valid'].all(axis=(-2,-1))
   for env in range(valid.shape[1]):
    for start in range(valid.shape[0]-length+1):
     times=np.arange(start,start+length)
     if valid[times,env].all() and not run['done'][times[:-1],env].any() and np.all(run['episode_id'][times,env] == run['episode_id'][start,env]): self.index.append((rid,start,env))
  if not self.index: raise ValueError('No sequences')
 def __len__(self): return len(self.index)
 def endpoint(self, time):
  return time if self.match_hiking else time + self.length - 1
 def __getitem__(self,i):
  rid,start,env=self.index[i]; run=self.runs[rid]
  times = start - OFFSETS if self.match_hiking else np.arange(start, start + self.length)
  hist=times[:,None]-np.arange(4,-1,-1)[None]
  state=run['state'][hist,env][...,3:67].copy(); state[...,6:35]-=self.default_joint_pos
  depth = (run["depth"][start, env, :, None] if self.match_hiking else run["depth"][times, env, -1:]).copy()
  if self.occlude_percent:
   height, width = depth.shape[-2:]
   scale = (self.occlude_percent / 100) ** .5
   rows, cols = round(height * scale), round(width * scale)
   top, left = (height - rows) // 2, (width - cols) // 2
   depth[..., top:top + rows, left:left + cols] = 0
  return (torch.from_numpy(depth), torch.from_numpy(state.reshape(self.length, -1)),
          torch.from_numpy(run["height"][times, env, None, :, -self.map_width:].copy()), torch.arange(self.length))

 def set_default_joint_pos(self, value):
  self.default_joint_pos = value


class VisibilityLoader:
    def __init__(self, loader, training):
        self.loader = loader
        self.training = training

    def __len__(self):
        return len(self.loader) * (1 if self.training else 2)

    def __iter__(self):
        generator = None if self.training else torch.Generator().manual_seed(611)
        for index, (depth, *rest) in enumerate(self.loader):
            if not self.training or index % 2:
                yield depth, *rest
            if not self.training or index % 2 == 0:
                yield mask_random_half(depth, generator=generator), *rest


@torch.inference_mode()
def evaluate_endpoints(model, dataset, device, mean, scale, limit=None, masked=False):
    model.eval()
    sums = {key: [0., 0., 0] for key in ("all", "current", "historical", "unseen", "boundary")}
    loader = DataLoader(dataset if limit is None else torch.utils.data.Subset(dataset, range(limit)), batch_size=32)
    generator = torch.Generator().manual_seed(611)
    cursor = 0
    for depth, state, target, _ in loader:
        if masked:
            depth = mask_random_half(depth, generator=generator)
        prediction = model(depth.to(device), state.to(device)).refined_heightmap[:, -1, 0]
        prediction = prediction * scale + mean
        height = target[:, -1, 0].to(device)
        entries = dataset.index[cursor:cursor + len(depth)]
        cursor += len(depth)
        masks = {}
        for key in ("height_valid", "current", "historical", "unseen"):
            masks[key] = torch.from_numpy(np.stack([
                dataset.runs[rid][key][dataset.endpoint(start), env]
                for rid, start, env in entries
            ])).to(device)
        masks["all"] = masks.pop("height_valid")
        full_height = torch.from_numpy(np.stack([
            dataset.runs[rid]["height"][dataset.endpoint(start), env]
            for rid, start, env in entries
        ])).to(device)
        masks["boundary"] = boundary_mask(full_height, masks["all"])
        masks = {key: mask[..., -dataset.map_width:] for key, mask in masks.items()}
        for key, mask in masks.items():
            error = (prediction - height)[mask]
            sums[key][0] += float(error.abs().sum())
            sums[key][1] += float(error.square().sum())
            sums[key][2] += error.numel()
    return {key: dict(mae_m=a/n if n else None, rmse_m=(b/n)**.5 if n else None, cells=n)
            for key, (a,b,n) in sums.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--train-occlude-percent", type=int, choices=(0, 25, 50, 100), default=0)
    parser.add_argument("--match-hiking", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--map-width", type=int, choices=(23, 33), default=33)
    parser.add_argument("--joint-visibility", action="store_true")
    parser.add_argument("--joint-manifest-ready", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    status = args.output / "status.json"
    try:
        torch.set_num_threads(4)
        torch.manual_seed(0)
        commit = verify_upstream()
        train, val, test = [IITAuthorSequence(args.ready, split, map_width=args.map_width, match_hiking=args.match_hiking)
                            for split in ("train", "val", "test")]
        defaults = default_joint_pos(args.joint_manifest_ready or args.ready)
        for dataset in (train, val, test):
            dataset.set_default_joint_pos(defaults)
        train.occlude_percent = args.train_occlude_percent
        targets = torch.from_numpy(np.stack([
            train.runs[rid]["height"][train.endpoint(start), env, :, -args.map_width:] for rid, start, env in train.index
        ]))
        mean, scale = float(targets.mean()), max(float(targets.std()), 1e-6)
        sample = train[0]
        assert [tuple(value.shape) for value in sample] == [(train.length, 1, 18, 32), (train.length, 320), (train.length, 1, 21, args.map_width), (train.length,)]
        assert all(torch.isfinite(value).all() for value in sample)
        iit.BODY_CELLS = (slice(9, 12), slice(args.map_width - 19, args.map_width - 14))
        # Use the G1 sensor ranges, converted to equivalent Gaussian standard deviations.
        noise = iit.ProprioNoise(dict(zip(iit.PROPRIO_NOISE_TERMS, [
            (float(amplitude / np.sqrt(3)), 0.) for amplitude in (.2, .05, .01, 1.5)
        ])), num_joints=29, history=5)
        model_config = dict(proprio_dim=320, depth_channels=1, heightmap_size=(21, args.map_width), sensor="depth")
        model = iit.build_terrain_reconstructor(model_config)
        val_count = 32 if args.smoke else 400
        if len(val) > val_count:
            indices = torch.randperm(len(val), generator=torch.Generator().manual_seed(0))[:val_count]
            val_subset = torch.utils.data.Subset(val, indices.sort().values.tolist())
        else:
            val_subset = val
        settings = dict(num_epochs=1 if args.smoke else 200, learning_rate=3e-4,
                        target_mean=mean, target_std=scale, rough_loss_type="l1",
                        lr_schedule="cosine", restore_best=True, burn_in=0,
                        max_grad_norm=1., relief_weight=3., relief_threshold=.04)
        config = dict(commit=commit, model=model_config, batch_size=32, segment_length=train.length, match_hiking=args.match_hiking,
                      samples_per_epoch=32 if args.smoke else 4000, validation_segments=len(val_subset),
                      train_segments=len(train), test_segments=len(test), seed=0,
                      ready=str(args.ready.resolve()), default_joint_pos_rad=defaults.tolist(),
                      train_occlude_percent=args.train_occlude_percent, joint_visibility=args.joint_visibility,
                      validation_split="Hiking seed 511", proprio_noise="IIT Gaussian, G1 ranges converted to SD, zero bias",
                      **settings)
        write_json(args.output / "config.json", config)
        (args.output / "entrypoint.py").write_bytes(Path(__file__).read_bytes())
        loader = DataLoader(train, batch_size=32, sampler=RandomSampler(train, num_samples=config["samples_per_epoch"]))
        validation = DataLoader(val_subset, batch_size=32)
        if args.joint_visibility:
            loader = VisibilityLoader(loader, training=True)
            validation = VisibilityLoader(validation, training=False)
        def progress(metrics):
            write_json(status, dict(status="running", phase="training", pid=os.getpid(), **metrics))
        write_json(status, dict(status="running", phase="training", pid=os.getpid(), epoch=0))
        history = iit.train_terrain_reconstructor(
            model, loader, validation, device=args.device, epoch_callback=progress,
            resume_path=str(args.output / "resume.pt"), resume_info=config, proprio_noise=noise, **settings)
        best = min(history, key=lambda row: row["val_refined_loss"])
        saved = torch.load(args.output / "resume.pt", map_location="cpu", weights_only=True)
        assert all(torch.equal(value.cpu(), saved["best_state"][key]) for key, value in model.state_dict().items())
        torch.save(dict(model=model.state_dict(), config=config, epoch=int(best["epoch"])), args.output / "best.pt")
        write_json(status, dict(status="running", phase="testing", pid=os.getpid()))
        scores = evaluate_endpoints(model, test, args.device, mean, scale, limit=32 if args.smoke else None)
        results = dict(selected_validation=best, history=history, test=scores, test_windows=len(test))
        if args.joint_visibility:
            results["test_occluded"] = evaluate_endpoints(
                model, test, args.device, mean, scale, limit=32 if args.smoke else None, masked=True)
        write_json(args.output / "results.json", results)
        write_json(status, dict(status="complete", epoch=len(history)))
    except BaseException as error:
        write_json(status, dict(status="failed", error=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()

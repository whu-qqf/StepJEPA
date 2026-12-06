"""Evaluate a validation-selected WMP checkpoint on an independent split."""
import argparse
import json
from pathlib import Path

from train_wmp_height import DataLoader, WMPHeight, WMPHikingDataset, evaluate, torch


from jepa_elevation.wmp_data import mask_depth


class IITAdapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, depth, state, actions):
        return {"height": self.model(depth, state)}


def freeze_depth(loader, slots):
    for batch in loader:
        depth = batch["depth"].clone()
        depth[:, -slots:] = depth[:, -slots - 1:-slots]
        yield {**batch, "depth": depth}


def occlude_depth(loader, percent, slots=3):
    """Mask a centered rectangle in the final camera observations."""
    for batch in loader:
        yield {**batch, "depth": mask_depth(batch["depth"], percent, slots)}


class PriorRollout(torch.nn.Module):
    def __init__(self, model, slots):
        super().__init__()
        self.model = model
        self.slots = slots

    def forward(self, depth, state, actions):
        skip = [False] * (depth.shape[1] - self.slots) + [True] * self.slots
        return self.model.forward_skip_observation(depth, state, actions, skip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--freeze-slots", type=int, choices=range(8), default=0)
    parser.add_argument("--occlude-percent", type=int, choices=(0, 25, 50, 100), default=0)
    parser.add_argument("--occlude-slots", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--skip-observation-slots", type=int, choices=range(1, 8), default=0)
    parser.add_argument("--map-width", type=int, choices=(23, 33))
    args = parser.parse_args()
    if sum(bool(value) for value in (args.freeze_slots, args.occlude_percent, args.skip_observation_slots)) > 1:
        parser.error("Select one depth perturbation")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config, state = checkpoint["config"], checkpoint["model"]
    if checkpoint.get("name") == "iit":
        from train_hiking_models import ActionMatchedDataset, HikingDataset, HikingIIT, IITProprioDataset, np
        prior = state["prior"]
        iit = HikingIIT(state["state_mean"], state["state_std"], prior)
        iit.load_state_dict(state)
        model = IITAdapter(iit).to(args.device)
        dataset = ActionMatchedDataset if config.get("match_actions") else HikingDataset
        if config.get("iit_author_inputs"):
            iit.output_scale = config["target_std_m"]
            data = IITProprioDataset(args.ready, "test", np.asarray(config["default_joint_pos_rad"], dtype=np.float32))
        else:
            data = dataset(args.ready, "test")
        def batches():
            for batch in DataLoader(data, batch_size=config["batch_size"]):
                batch.setdefault("incoming_actions", None)
                yield batch
        loader = batches()
    else:
        prior = state["prior"] if config.get("dpl") else state["prior_map"]
        if config.get("dpl"):
            from jepa_elevation.dpl_baseline import HikingDPL
            model = HikingDPL(state["state_mean"], state["state_std"], state["prior"])
        elif config.get("latent_jepa"):
            from jepa_elevation.sadl_height import SADLHeight
            model = SADLHeight(state["state_mean"], state["state_std"], prior,
                               float(state["height_scale"]), config["sadl_weight"],
                               recurrent=config.get("recurrent", "gru"), align_height=config.get("align_height", False), height_encoder=config.get("height_encoder", "mlp"), unet_refine=config.get("unet_refine", False), depth_edges=config.get("depth_edges", False))
        else:
            model = WMPHeight(state["state_mean"], state["state_std"], prior,
                              state["action_scale"], float(state["height_scale"]), device=args.device,
                              edge_head=bool(config.get("edge_weight")),
                              rear_from_prior=config.get("rear_from_prior", False))
        model.to(args.device).load_state_dict(state)
        data = WMPHikingDataset(args.ready, "test", include_action_blocks=not config.get("latent_jepa", False))
        loader = DataLoader(data, batch_size=config["batch_size"])
    if args.freeze_slots:
        loader = freeze_depth(loader, args.freeze_slots)
    if args.occlude_percent:
        loader = occlude_depth(loader, args.occlude_percent, args.occlude_slots)
    if args.skip_observation_slots:
        if checkpoint.get("name") == "iit" or config.get("latest_only"):
            parser.error("Prior rollout requires a multi-frame RSSM checkpoint")
        model = PriorRollout(model, args.skip_observation_slots)
    scores = evaluate(model, loader, prior, config.get("zero_action_block", False),
                      config.get("latest_only", False), map_width=args.map_width)
    result = dict(map_width=args.map_width or prior.shape[-1], checkpoint=str(args.checkpoint), selected_epoch=checkpoint["epoch"],
                  seed=config["seed"], freeze_slots=args.freeze_slots, skip_observation_slots=args.skip_observation_slots,
                  occlude_percent=args.occlude_percent, occlude_slots=args.occlude_slots if args.occlude_percent else 0, test_windows=len(data), test=scores["model"],
                  test_prior=scores["prior"],
                  test_per_run={run["name"]: scores[f"run_{i}"] for i, run in enumerate(data.runs)})
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()

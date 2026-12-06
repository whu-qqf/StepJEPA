"""Fit height-to-height JEPA, then train a depth student with a frozen teacher."""
import argparse
import itertools
from pathlib import Path

from train_wmp_height import DataLoader, WMPHikingDataset, evaluate, mask_depth, torch, to_device, write_json
from jepa_elevation.terrain_jepa import TerrainJEPA, TerrainVision


def fit(model, step, validation, train, args, name):
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    best = float("inf")
    history = []
    for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
        model.train()
        sums = {}
        for update, batch in enumerate(itertools.islice(train, 2) if args.smoke else train, 1):
            loss, terms = step(to_device(batch, args.device), update)
            if not loss.isfinite():
                raise RuntimeError(f"Nonfinite {name} loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100., error_if_nonfinite=True)
            optimizer.step()
            for key, value in terms.items():
                sums[key] = sums.get(key, 0.) + float(value.detach())
        model.eval()
        with torch.inference_mode():
            score = validation()
        history.append(dict(epoch=epoch, validation=score, train={k: v / update for k, v in sums.items()}))
        write_json(args.output / f"{name}_history.json", history)
        if score < best:
            best = score
            torch.save(dict(model=model.state_dict(), epoch=epoch), args.output / f"{name}.pt")
        print(f"{name} epoch={epoch} validation={score:.6f}", flush=True)
    model.load_state_dict(torch.load(args.output / f"{name}.pt", weights_only=True, map_location=args.device)["model"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(7)
    torch.set_num_threads(4)
    train_data = WMPHikingDataset(args.ready, "train", supervise_all_steps=True)
    val_data = WMPHikingDataset(args.ready, "val", supervise_all_steps=True)
    mean, std, prior = train_data.training_statistics()
    prior = prior[:, -23:].contiguous()
    train = DataLoader(train_data, batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(7))
    val = DataLoader(val_data, batch_size=16)
    teacher = TerrainJEPA(prior, .14).to(args.device)

    def validate_teacher():
        total, count = 0., 0
        for batch in itertools.islice(val, 2) if args.smoke else val:
            batch = to_device(batch, args.device)
            _, target, latent = teacher.encode(batch["height_sequence"], batch["valid_sequence"])
            error = (teacher.predictor(latent[:, :-1]) - target[:, 1:]).square()
            total += float(error.sum())
            count += error.numel()
        return total / count

    write_json(args.output / "config.json", dict(ready=str(args.ready), device=args.device, seed=7,
               epochs_per_stage=1 if args.smoke else args.epochs, map_shape=[21, 23],
               sigreg_weight=.015, sadl_weight=.01, teacher_input="eight ground-truth elevation maps",
               student_input="eight depth and proprioception observations", height_scale_m=.14))
    fit(teacher, lambda batch, _: teacher.loss(batch), validate_teacher, train, args, "teacher")
    frozen = {key: value.clone() for key, value in teacher.state_dict().items()}
    student = TerrainVision(teacher, mean, std).to(args.device)
    fit(student, lambda batch, step: student.loss(mask_depth(batch["depth"], 50) if step % 2 else batch["depth"], batch),
        lambda: evaluate(student, itertools.islice(val, 2) if args.smoke else val, prior)["model"]["all"]["mae_m"],
        train, args, "student")
    for key, value in teacher.state_dict().items():
        torch.testing.assert_close(value, frozen[key], rtol=0, atol=0, equal_nan=True)
    if not args.smoke:
        test = WMPHikingDataset(args.ready, "test")
        loader = DataLoader(test, batch_size=16)
        results = dict(windows=len(test), scenes=[r["name"] for r in test.runs])
        for percent in (0, 50):
            batches = ({**b, "depth": mask_depth(b["depth"], percent)} for b in loader) if percent else loader
            results[str(percent)] = evaluate(student, batches, prior)
        write_json(args.output / "results.json", results)


if __name__ == "__main__":
    main()

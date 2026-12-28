"""Validate both training runs and aggregate means over all sampled rollout frames."""

import ast, csv, json, re, statistics, sys
from pathlib import Path
import torch

D = Path(__file__).resolve().parents[3]
end = int(sys.argv[1])
smoke = end == 5
probe = end == 100
import numpy as np

configs, first, output = [], [], []
for bc in (2,) if probe else (2, 0):
    folder = D / (
        "probe_r1_sw1416"
        if probe
        else "smoke" + str(bc)
        if smoke
        else "BF-R2-BC2"
        if bc
        else "BF-R2-BC0-Stair"
    )
    config = json.loads((folder / "config.json").read_text())
    assert config["stage2"]["bc_weight"] == config["stage2"]["complex_bc_weight"] == 2
    assert config["warm_start_stage2"] == str(
        D.parent / "bev_full_no_fpm_3000_3000/bev_full/stage2_final.pt"
    )
    assert config["b_probe"]["wall"] == dict(
        warn_knee=14.0, warn_other=16.0, red_offset=1.5, red_gain=4.0
    )
    if probe:
        base = D.parent / "bev_full_b_clearance_600"
        old = json.loads(
            (base / "BF-B-BC2/config.json").read_text().replace(str(base), str(D))
        )
        old["stage2_iterations"] = 100
        old["b_probe"]["wall"] = config["b_probe"]["wall"]
        assert old == config, [
            (k, old.get(k), config.get(k))
            for k in set(old) | set(config)
            if old.get(k) != config.get(k)
        ]
    else:
        assert config["stage2"].pop("up_stairs_bc_weight") == bc
    configs.append(config)
    assert all(
        config[k]
        for k in (
            "field_plant_pd",
            "field_position",
            "field_effort",
            "equivariant_actor",
            "deployment_actuator_emulation",
            "substep_action_delay",
            "student_symmetry_augmentation",
        )
    )
    assert not any(
        config[k] for k in ("field_rate", "field_envelope", "equivariant_fpm")
    )
    if not smoke and not probe:
        reference = json.loads((D / f"smoke{bc}" / "config.json").read_text())
        reference["stage2_iterations"] = 600
        reference["stage2_restart_after"] = 0
        assert reference["stage2"].pop("up_stairs_bc_weight") == bc
        assert reference == config, [
            k for k in set(reference) | set(config) if reference.get(k) != config.get(k)
        ]
    assert config["stage2_iterations"] == (5 if smoke else 100 if probe else 600)
    assert (
        config["num_envs"] == 1024
        and config["seed"] == 411
        and config["mode"] == "bev_full"
    )
    assert (
        config["stage2"]["flat_bc_weight"] == 0.5
        and config["stage2"]["approx_kl_early_stop"] == 0.03
    )
    layout = json.loads((folder / "layout_warm_start.json").read_text())
    assert len(layout["columns"]) == 22 and layout["environment_counts"]["flat"] == 93

    for terrain in ("pyramid_stairs", "pyramid_stairs_inv"):
        assert layout["environment_counts"][terrain] == 140

    def read(name):
        data = []
        with (folder / (name + ".jsonl")).open() as f:
            for line in f:
                row = json.loads(line)
                if row["stage"] == 2 and 0 < row["iteration"] <= end:
                    data.append(row)
                if row["iteration"] >= end:
                    break
        assert data[-1]["iteration"] == end
        json.dumps(data, allow_nan=False)
        return data

    rows = read("training")
    assert [x["iteration"] for x in rows] == list(range(1, end + 1))
    first.append(rows[0])
    for x in rows:
        for bucket, w in (
            {"flat": 0.5, "complex": 2}
            if probe
            else {"flat": 0.5, "other_complex": 2, "up_stairs": bc}
        ).items():
            assert x[f"bc_weight_{bucket}_actual"] == w and x[f"bc_loss_{bucket}"] > 0
            assert x[f"bc_term_{bucket}"] > 0 if w else x[f"bc_term_{bucket}"] == 0
        assert (
            x["gradient_norm"] > 0
            and x["sym_loss"] == 0
            and x.get("sym_probe_mse", 0) == 0
        )
    field = read("field")
    assert sum(x["ticks"] for x in field) == 96 * end
    assert all(x["rate_clip"] == x["sym_probe_mse"] == 0 for x in field)
    assert not any(x["reset_queue_errors"] for x in read("delay_diagnostics"))
    log = (D / "logs" / (folder.name + ".log")).read_text(errors="replace")
    assert log.count("[F1 PD readback]") == 2 and "[BEV FULL] 1065D student" in log
    assert "source_action_std 0.158364" in log and "with action_std=0.150000" in log
    assert f"[frozen PASS] Teacher BEV {end}" in log
    mae = float(re.search(r"predicted_height_mae_cm=([0-9.]+)", log)[1])
    assert 3 <= mae <= 5
    if smoke:
        mx = max(ast.literal_eval(re.search(r"max errors by substep (\[.*\])", log)[1]))
        assert mx < 1e-6 and 3.8 <= mae <= 4.5
        print("PhysX", mx)
    print(
        folder.name,
        end,
        "MAE_cm",
        mae,
        {
            k: statistics.mean(r[k] for r in rows)
            for k in (
                "bc_term_flat",
                *(
                    ["bc_term_complex"]
                    if probe
                    else ["bc_term_up_stairs", "bc_term_other_complex"]
                ),
                "approx_kl",
                "iteration_seconds",
                "mean_reward",
                "action_std",
            )
        },
    )
    stats = json.loads((folder / f"speed_{end}.json").read_text())
    assert len(stats["all"]) == 120 and all(
        x["samples"] == end * 1024 * 96 for x in stats["all"]
    )
    rs = read("r2_rewards")
    assert len(rs) == end
    weights = rs[0]["weights"]
    if not probe:
        print(
            "Terrain exposure",
            {
                terrain: {k: sum(r["exposure"][terrain][k] for r in rs) for k in counts}
                for terrain, counts in rs[0]["exposure"].items()
            },
        )
        assert config["geometry"]["terrain"] == config["stage2"]["up_stairs_terrain"]
        if not smoke:
            assert rs[-1]["first_contacts"] > 0
    for scope in ("all", "up"):
        signed = np.mean([x[scope]["mean"] for x in rs], axis=0)
        amounts = np.mean([x[scope]["absolute"] for x in rs], axis=0)
        shares = 100 * amounts / amounts.sum()
        assert np.isfinite(shares).all()
        for i, (key, w) in enumerate(weights.items()):
            output.append(
                dict(
                    group=folder.name,
                    scope=scope,
                    term=key,
                    weight=w,
                    raw=signed[i] / w if w else "",
                    weighted=signed[i],
                    absolute_percent=shares[i],
                )
            )
            if key in config["b_probe"]["weights"]:
                print(scope, key, w, signed[i], shares[i])
    if smoke or probe or end == 600:
        for i in [5] if smoke else range(100, end + 1, 100):
            saved = torch.load(
                folder / ("stage2_final.pt" if smoke else f"stage2_{i}.pt"),
                map_location="cpu",
                weights_only=True,
            )
            assert (
                saved["iteration"] == i
                and saved["mode"] == "bev_full"
                and saved["field_plant_pd"]
                and not saved["field_rate"]
            )
            assert all(torch.isfinite(t).all() for t in saved["model"].values())
        final = torch.load(
            folder / "stage2_final.pt", map_location="cpu", weights_only=True
        )
        assert all(torch.equal(t, final["model"][k]) for k, t in saved["model"].items())
if not probe:
    assert configs[0] == configs[1]
if smoke:
    # Compare common contributions relatively. An absolute 1e-3
    # allowance would exceed the entire flat BC term.
    for key in ("bc_term_flat", "bc_term_other_complex", "bc_loss_up_stairs"):
        a, b = (r[key] for r in first)
        print("First rollout", key, a, b, "relative difference", abs(a - b) / max(a, b))
        assert np.isclose(a, b, rtol=0.01, atol=0), (key, a, b)
with (D / "logs" / f"rewards_{end}.csv").open("w") as f:
    writer = csv.DictWriter(f, list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)
if smoke:
    assert all(
        json.loads(
            (D / f"smoke{bc}" / "r2_rewards.jsonl").read_text().splitlines()[-1]
        )["first_contacts"]
        > 0
        for bc in (2, 0)
    )
    for x in output:
        if x["term"] in configs[0]["b_probe"]["weights"]:
            assert x["absolute_percent"] > 0, x
        if x["term"] == "speed_wall" and x["scope"] == "all":
            assert 0.5 <= x["absolute_percent"] <= 1.5, x
print("PAIR PASS", end)

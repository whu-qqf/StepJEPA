"""Validate both training runs and aggregate means over all sampled rollout frames."""

import ast, csv, json, re, statistics, sys
from pathlib import Path
import torch

D = Path(__file__).resolve().parents[3]
end = int(sys.argv[1])
smoke = end == 5
configs, first, output = [], [], []
for bc in (2, 0):
    folder = D / (("smoke" if smoke else "BF-B-BC") + str(bc))
    config = json.loads((folder / "config.json").read_text())
    for key in ["bc_weight", "complex_bc_weight"]:
        assert config["stage2"].pop(key) == bc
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
    assert config["stage2_iterations"] == (5 if smoke else 600)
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
        assert x["bc_weight_flat_actual"] == 0.5 and x["bc_weight_complex_actual"] == bc
        assert x["bc_term_flat"] > 0 and x["bc_loss_complex"] > 0
        assert x["bc_term_complex"] > 0 if bc else x["bc_term_complex"] == 0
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
                "bc_term_complex",
                "approx_kl",
                "iteration_seconds",
                "mean_reward",
                "action_std",
            )
        },
    )
    rs = read("joint_speed_diagnostics")
    total = sum(x["samples_per_joint"] for x in rs)

    def mean(key, name):
        return sum(x[key][name] * x["samples_per_joint"] for x in rs) / total

    weights = rs[0]["reward_weights"]
    den = sum(mean("reward_abs_means", k) for k in weights)
    for key, w in weights.items():
        signed = mean("reward_means", key)
        share = 100 * mean("reward_abs_means", key) / den
        output.append(
            dict(
                group=folder.name,
                term=key,
                weight=w,
                raw=signed / w if w else "",
                weighted=signed,
                absolute_percent=share,
            )
        )
        if smoke and key in config["b_probe"]["weights"]:
            assert (
                0.05
                < share
                < 100 * mean("reward_abs_means", "track_lin_vel_xy_exp") / den
            )
    if smoke or end == 600:
        for i in [5] if smoke else range(100, 601, 100):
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
assert configs[0] == configs[1]
if smoke:
    assert first[0]["bc_term_flat"] == first[1]["bc_term_flat"]
with (D / "logs" / f"rewards_{end}.csv").open("w") as f:
    writer = csv.DictWriter(f, list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)
print("PAIR PASS", end)

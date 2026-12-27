"""Cross-check joint order, active plant parameters and the published SDK layout."""

import json
import numpy as np
from summarize import write, OUT, ROOT

from test_field import discretization

doc = json.loads((ROOT / "inputs/eval-inputs.json").read_text())
plant = json.loads((ROOT / "raw/flat/plant.json").read_text())
for suite in ("stairs", "sparse"):
    assert json.loads((ROOT / "raw" / suite / "plant.json").read_text()) == plant
assert plant["names"] == doc["wys_names"]
assert np.allclose(plant["q0"], doc["poses"]["Q0"]["wys_rad"], atol=1e-7, rtol=0)
rows = []
for i, j in enumerate(doc["wys_from_sdk"]):
    name = doc["sdk_names"][j]
    assert name == plant["names"][i]
    p = doc["profile"]["joints"][name]
    assert np.allclose([p["lo"], p["hi"]], plant["hard"][i], rtol=0, atol=1e-5)
    assert np.allclose(
        [p["kp"], p["kd"]],
        [plant["field_kp"][i], plant["field_kd"][i]],
        rtol=0,
        atol=1e-5,
    )
    rows.append(
        dict(
            wys=i,
            sdk=j,
            joint=name,
            q0=plant["q0"][i],
            hard_lo=plant["hard"][i][0],
            hard_hi=plant["hard"][i][1],
            soft_lo=plant["soft"][i][0],
            soft_hi=plant["soft"][i][1],
            kp_sim=plant["kp"][i],
            kd_sim=plant["kd"][i],
            effort_sim=plant["effort"][i],
            d_kp=p["kp"] - plant["kp"][i],
            d_kd=p["kd"] - plant["kd"][i],
            d_effort=p["effort"] - plant["effort"][i],
        )
    )
write(OUT / "mapping.csv", rows)
(OUT / "discrete.json").write_text(json.dumps(discretization(), indent=2) + "\n")

import torch
import pytest
import numpy as np
from fpm.r2_stair import (
    buckets,
    parts,
    edge,
    landing,
    clearance,
    face_force,
    History,
    FRONT,
    extreme,
)
from fpm.r2_stats import Meter, Windows, run_lengths
from fpm.guidewalk_policy import GuideWalkActorCritic
from fpm.student_symmetry import mirror_actions
from fpm.straight import COUNTS


@pytest.mark.parametrize("target", ["pyramid_stairs", "pyramid_stairs_inv"])
def test_gradient(target):
    torch.manual_seed(411)
    types = torch.arange(1024) * 22 // 1024
    flat, up = buckets(types, [s for s, n in COUNTS.items() for _ in range(n)], target)
    assert [int(m.sum()) for m in (flat, up, ~(flat | up))] == [93, 140, 791]
    model = GuideWalkActorCritic("bev_full", 1065, 894, 29, equivariant_actor=True)
    x, y = torch.randn(1024, 1065), torch.randn(1024, 29)
    e = model.mean({"student": x}) - y
    m = model.mean({"student": model.mirror.student(x)}) - mirror_actions(y)
    assert torch.equal(m, mirror_actions(e))
    for w in (0.0, 2.0, None):
        r = parts(flat, up, 0.5, 2.0, w, e, m)
        g = []
        for k in ("flat", "up_stairs", "other_complex"):
            p = [*model.actor.parameters(), *model.bev_encoder.parameters()]
            grad = torch.autograd.grad(r["bc_term_" + k], p, retain_graph=True)
            g.append(torch.cat([t.flatten() for t in grad]).norm().item())
        print("R2 gradient", target, w, g)
        assert g[0] > 0 and g[2] > 0 and (g[1] == 0 if w == 0 else g[1] > 0)
        total = sum(v for k, v in r.items() if k.startswith("bc_term_"))
        assert (torch.autograd.grad(total, e, retain_graph=True)[0][up] == 0).all() == (
            w == 0
        )


def test_toe():
    x = torch.arange(-6, 32) * 0.01
    d = 0.12 - FRONT
    assert abs(d + 0.022) < 1e-7
    z = (x[None] > d).float() * 0.1
    found, dist, top = edge(z, x)
    assert found and abs(dist - d) < 0.0051
    assert (
        landing(found, found, dist, -top) == -1
        and landing(~found, found, dist, -top) == 0
    )
    assert landing(found, found, dist, top) == 0
    assert not edge(-z, x)[0] and not edge(z * 0, x)[0]
    yes = found
    assert clearance(yes, top, top, ~yes, top, top * 2) == 1
    for args in [
        (~yes, top, top, ~yes, top, top * 2),
        (yes, top, top, yes, top, top * 2),
        (yes, top, top, ~yes, top * 0, top * 2),
        (yes, top, top, ~yes, top, -top * 2),
    ]:
        assert clearance(*args) == 0


def test_face_history():
    f = torch.tensor([[393.0, 100.0, 90.0, 80.0]])
    a = torch.tensor([[-1.0, 0.0, 1.0, -1.0]])
    z = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    local = torch.tensor([[0.1, 0.1, 0.1, 0.0]])
    assert face_force(a, z, local, f, f > 0) == 393
    assert face_force(a * 0, z * 0 + 1, local, f, f > 0) == 0
    b = torch.zeros(2, dtype=torch.bool)
    h = History(b)
    t = torch.zeros(2, 2, dtype=torch.bool)
    v = t.float()
    for _ in range(3):
        td, imp, block = h.advance(b, t, v + 393, v, v + 0.5)
    assert not td.any() and (imp > 1.8).all()
    td, _, new = h.advance(torch.tensor([True, False]), ~t, v + 393, v, v + 0.5)
    assert (
        not td[0].any()
        and td[1].all()
        and (new[0] < block[0]).all()
        and (new[1] > block[1]).all()
    )


def test_wall():
    dq = torch.zeros(3, 4, 29)
    dq[0, 0, 9] = 15
    dq[1, :, 13] = 16
    dq[2, :, 25] = 17
    assert extreme(dq, [9, 10, 13, 14, 17, 18]).tolist() == [0.625, 0.0, 0.5]


def test_runs():
    rng = np.random.default_rng(411)
    for _ in range(20):
        x = rng.random((210, 12)) > 0.4
        done = rng.random(x.shape) < 0.1
        lens = []
        tail = np.zeros(12, int)
        for i in range(0, 210, 7):
            lengths, tail = run_lengths(x[i : i + 7], done[i : i + 7], tail, i == 203)
            lens.extend(lengths)
        expected = []
        for a, b in zip(x.T, done.T):
            n = 0
            for v, d in zip(a, b):
                n += int(v)
                if n and (d or not v):
                    expected.append(n)
                    n = 0
            if n:
                expected.append(n)
        assert sorted(lens) == sorted(expected)
    meter = Meter(1, ["knee"])
    v = np.array([10, 14, 16, 20, 21])[:, None, None]
    meter.add(v, np.zeros((5, 1), bool), True)
    rows = list(meter.rows())[:4]
    assert [r["over_ticks"] for r in rows] == [4, 3, 2, 1] and [
        r["max_ms"] for r in rows
    ] == [20, 15, 10, 5]
    w = Windows(1, ["knee"])
    done = np.zeros((100, 1), bool)
    hit = done.copy()
    hit[42] = True
    hit[72] = True
    done[59] = True
    w.add(np.ones((100, 1, 1)) * 15, hit, done, True)
    assert w.before.tick == 52 and w.after.tick == 46 and w.hits == 2


def test_terrain_separation():
    types = torch.arange(1024) * 22 // 1024
    cols = [s for s, n in COUNTS.items() for _ in range(n)]
    flat, normal = buckets(types, cols)
    _, inverted = buckets(types, cols, "pyramid_stairs_inv")
    assert not (inverted & normal).any() and not (flat & inverted).any()
    assert normal.sum() == inverted.sum() == 140
    assert (types[normal] < 3).all() and (
        (types[inverted] >= 3) & (types[inverted] < 6)
    ).all()


def test_report_boundaries():
    from joint_report import JointReport
    from collections import defaultdict

    collector = JointReport()
    for _ in range(2):
        row = {}
        trace = dict(
            hit_l=np.array([-1.0, 0.08, 0.08, -1]),
            hit_r=np.full(4, -1.0),
            clear_l=np.array([-0.06, 0, 0, 0]),
        )
        collector.include(
            dict(arm="test", guard="shadow", scene="up120"),
            trace,
            np.full((4, 29), 21.0),
            row,
            list(map(str, range(29))),
        )
        assert row["first_contact_ms"] == 10 and row["pre_hit_margin_mm"] == -60
    tables = defaultdict(list)
    collector.write(tables)
    for r in tables["joint_speed"]:
        assert (
            r["events"] == 2
            and r["max_ms"]
            == {"all": 20, "up120": 20, "before_200ms": 5, "after_400ms": 15}[
                r["scope"]
            ]
        )


def test_idle_filter():
    from schedule_r2 import BAN, eligible

    rows = [
        f"0, {BAN}, 0, 30000, 0",
        "5, bad, 0, 40000, 0",
        "1, busy, 5000, 40000, 0",
        "3, loaded, 0, 30000, 70",
        "2, idle, 10, 42000, 0",
    ]
    assert eligible(rows) == ["idle"]
    assert set(eligible(rows, shared=True)) == {"idle", "busy", "loaded"}


def test_contact_spans():
    for counts in ([0, 88, 2, 0], [0, 0, 0, 0]):
        n = torch.tensor(counts)
        starts = torch.tensor([0, 4, 97, -1])
        owner = torch.repeat_interleave(n)
        idx = starts[owner] + torch.arange(owner.numel()) - (n.cumsum(0) - n)[owner]
        loads = torch.segment_reduce(
            torch.arange(100, dtype=torch.float32)[idx], "sum", lengths=n
        )
        assert loads.tolist() == [
            sum(range(i, i + k)) for i, k in zip(starts.tolist(), counts)
        ]

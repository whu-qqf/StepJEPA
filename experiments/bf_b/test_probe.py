import torch
from fpm.b_clearance import bc_parts, Cycle, grid, clearance, stumble, wall
from fpm.guidewalk_policy import GuideWalkActorCritic
from fpm.student_symmetry import mirror_actions
from test_field import drive, Q0


def test_grad():
    torch.manual_seed(411)
    model = GuideWalkActorCritic("bev_full", 1065, 894, 29, equivariant_actor=True)
    x = torch.randn(16, 1065).repeat(2, 1)
    y = torch.randn(16, 29).repeat(2, 1)
    mask = torch.arange(32) < 16
    err = model.mean({"student": x}) - y
    merr = model.mean({"student": model.mirror.student(x)}) - mirror_actions(y)
    assert torch.equal(merr, mirror_actions(err))
    params = [*model.actor.parameters(), *model.bev_encoder.parameters()]
    for weight in (0.0, 2.0):
        terms = bc_parts(mask, 0.5, weight, err, merr)
        norms = []
        for kind in ("flat", "complex"):
            gradients = torch.autograd.grad(
                terms["bc_term_" + kind], params, retain_graph=True
            )
            norms.append(torch.cat([g.flatten() for g in gradients]).norm().item())
        print("BC", weight, "grad_flat,grad_complex", norms)
        assert norms[0] > 0 and norms[1] == norms[0] * weight * 2


def test_cycles():
    c = Cycle()
    dq = torch.zeros(2, 29)
    f = torch.zeros(2, 2, 3)
    f[:, :, 2] = 100.0
    f[:, :, 0] = 60.0
    for i in range(1, 5):
        dq[0, 9] = 11 if i == 2 else 0
        dq[1, 27] = 11
        f[0, 0, 0] = 251 if i == 2 else 60
        c.record(i, dq, f)
    ids = [9, 10, 13, 14, 17, 18]
    assert torch.equal(
        wall(c.stack(0), ids), torch.tensor([10.25 * 0.625, 10.25 * 0.5])
    )
    assert stumble(c.stack(1)).tolist() == [1.0, 0.0]
    dq[0] = 0
    for i in range(1, 5):
        c.record(i, dq, f)
    assert wall(c.stack(0), ids).tolist() == [0.0, 5.125]
    assert not stumble(c.stack(1)).any()


def test_clearance():
    xy = grid("cpu")
    z = torch.zeros(6, 693)
    z[:, xy[:, 0] == 0.15] = 0.10
    z[:, xy[:, 0] > 0.22] = 1.0
    toe = torch.zeros(6, 2, 3)
    toe[:, 0, 2] = torch.tensor([0.18, 0.22, 0.5, 0.5, 0.5, 0.5])
    touch = torch.ones(6, 2, dtype=torch.bool)
    touch[:5, 0] = False
    vx = torch.ones(6)
    vx[3] = 0.05
    speed = torch.ones(6, 2)
    speed[4] = 0.10
    torch.testing.assert_close(
        clearance(toe, z, xy, touch, vx, speed),
        torch.tensor([0.36787944, 1.0, 1.0, 0.0, 0.0, 0.0]),
    )


def test_field_b():
    d = drive(rate=False, envelope=False)
    q = Q0.repeat(4, 1)
    out = d.step(q + 5, q, q * 0)
    assert d.position_hit.any() and d.effort_hit.any() and not d.rate_hit.any()
    assert (out - q).abs().max() > 0.06
    assert ((out - q).abs() * d.kp <= d.effort + 1e-4).all()

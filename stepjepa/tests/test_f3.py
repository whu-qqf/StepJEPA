from pathlib import Path
import json
import sys
import torch
from deploy.stepjepa import export_bundle
from fpm.guidewalk_policy import GuideWalkActorCritic, load_guidewalk_student
from fpm.student_symmetry import (_JOINT_PERM, mirror_actions, mirror_student_observation,
                                   symmetric_flat_probe)

ROOT = Path(__file__).resolve().parents[2]
D = Path('/workspace/jepa_supplement/bev_sru_closed_loop/wys_full_dr_sym_straight_3000_3000/elev_support/stage2_final.pt')


def test_off_and_strict():
    obs = {"student": torch.randn(16, 299), "critic": torch.randn(16, 894)}
    policy = load_guidewalk_student("elev_support", D, obs, 29, "cpu")
    assert not policy.equivariant_actor
    assert torch.equal(policy.mean(obs), policy.actor(obs["student"]))
    assert torch.equal(policy.distribution(obs).stddev, policy.log_std.exp().expand(16,29))
    eq = GuideWalkActorCritic("elev_support",299,894,29,equivariant_actor=True)
    saved = torch.load(D, weights_only=True, map_location="cpu")["model"]
    eq.load_state_dict(saved, strict=True)
    assert all(torch.equal(v,saved[k]) for k,v in eq.state_dict().items())
    assert torch.equal(eq.value(obs),policy.value(obs))


def test_equivariance_and_grad():
    torch.manual_seed(611)
    policy = GuideWalkActorCritic("elev_support",299,894,29,equivariant_actor=True)
    policy.load_state_dict(torch.load(D, map_location="cpu", weights_only=True)["model"], strict=True)
    with torch.no_grad():
        policy.log_std.copy_(torch.linspace(-2.3,-1.7,29))
    x = torch.randn(97,299)
    mx = mirror_student_observation(x,"elev_support")
    out = policy.distribution({"student":x})
    other = policy.mean({"student":mx})
    assert (mirror_actions(out.mean)-other).abs().max()<1e-6
    assert (out.stddev-out.stddev[:,_JOINT_PERM]).abs().max()<1e-6
    ref = .5*(policy.actor(x)+mirror_actions(policy.actor(mx)))
    torch.testing.assert_close(out.mean,ref,rtol=0,atol=0)
    params = tuple(policy.actor.parameters())
    grads = torch.autograd.grad(out.mean.square().mean(),params)
    expected = torch.autograd.grad(ref.square().mean(),params)
    for a,b in zip(grads,expected):
        assert torch.isfinite(a).all() and a.abs().max()>0
        torch.testing.assert_close(a,b)
    probe = symmetric_flat_probe(lambda x:policy.mean({"student":x}),"cpu")
    print(probe)
    assert probe['sym_probe_mse'] < 1e-12 and max(map(abs,probe.values()))<1e-6


def test_export(tmp_path,monkeypatch):
    student = torch.load(D,map_location="cpu",weights_only=True)
    student["equivariant_actor"] = True
    path = tmp_path/"input.pt"
    torch.save(student,path)
    weights = ROOT/"deploy/stepjepa/weights"
    monkeypatch.setattr(sys,"argv",["export_bundle","--student",str(path),
        "--reconstructor",str(weights/"bev_sru_checkpoint.pt"),
        "--foothold-model",str(weights/"foothold_predictor.ts"),"--output",str(tmp_path)])
    export_bundle.main()
    doc=json.loads((tmp_path/"manifest.json").read_text())
    assert doc["equivariant_actor"] and doc["actor_verification"]["max_mirror_error"]<1e-6
    obs={"student":torch.randn(1,299),"critic":torch.zeros(1,894)}
    model=load_guidewalk_student("elev_support",path,obs,29,"cpu")
    assert model.equivariant_actor
    from deploy.g1 import Q0
    x=obs["student"].clone()
    x[:,3:6]*=.2
    x[:,9:38]-=torch.from_numpy(Q0)
    x[:,38:67]*=.05
    x[:,67:96].clamp_(-10,10)
    actor=torch.jit.load(str(tmp_path/"actor.ts"))
    assert (model.mean({"student":x})-actor(obs["student"])).abs().max()<1e-5

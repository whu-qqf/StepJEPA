import ast
from types import SimpleNamespace as NS

import torch
from fpm.student_symmetry import EquivariantFoothold, mirror_feet, mirror_fpm_state, mirror_joints
from test_f2 import extract, root, trainer


def test_limit_penalties():
    terms = extract(root/'fpm/mdp/rewards.py', ['dof_pos_limits', 'action_target_pos_limits'],
                    SceneEntityCfg=lambda name: NS(name=name))
    limits = torch.tensor([-0.875, 0.875]).expand(4, 29, 2)
    default = torch.zeros(4, 29)
    default[:, :2] = 0.25
    actual = torch.zeros_like(default)
    actual[1, :2] = torch.tensor([0.875, -0.875])
    actual[2, 13] = 0.9375
    actual[3, [3, 14]] = torch.tensor([-1.125, 1.375])
    target = actual.flip(0)
    for transform in (lambda x: x, mirror_joints):
        data = NS(soft_joint_pos_limits=limits, joint_pos=transform(actual),
                  default_joint_pos=transform(default))
        env = NS(scene={'robot': NS(data=data)}, cfg=NS(actions=NS(joint_pos=NS(scale=0.25))),
                 action_manager=NS(action=transform(4*(target-default))))
        assert torch.equal(terms.dof_pos_limits(env), torch.tensor([0., 0., 0.0625, 0.75]))
        assert torch.equal(terms.action_target_pos_limits(env), torch.tensor([0.3125, 0.0625**2, 0., 0.]))


def test_disabled_rewards():
    tree = ast.parse(trainer.read_text())
    gate, = [node for node in ast.walk(tree) if isinstance(node, ast.If)
             and ast.unparse(node.test) == 'args.joint_limit_rewards']
    cfg = NS(rewards=NS(action_rate_l2=-0.01))
    exec(compile(ast.Module([gate],type_ignores=[]), str(trainer), 'exec'),
         dict(args=NS(joint_limit_rewards=False),cfg=cfg))
    assert vars(cfg.rewards) == {'action_rate_l2': -0.01}


@torch.no_grad()
def test_fpm_symmetry():
    base = torch.jit.load(str(root.parent/'deploy/stepjepa/weights/foothold_predictor.ts'), map_location='cpu')
    model = EquivariantFoothold(base.eval())
    x = torch.randn(64,70)
    assert torch.equal(mirror_fpm_state(mirror_fpm_state(x)), x)
    assert (model(mirror_fpm_state(x))-mirror_feet(model(x))).abs().max() < 1e-6
    q = torch.zeros(5,70)
    q[:,8] = -1
    q[:,9] = torch.tensor([.16,.18,.20,.25,.30])
    feet = model(q)
    assert (feet-mirror_feet(feet)).abs().max() < 1e-6

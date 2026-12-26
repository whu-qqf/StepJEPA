"""Left-right symmetry transforms for closed-loop student observations.

The WYS teacher symmetry hook operates on Isaac Lab observation groups.  The
closed-loop students receive a packed tensor instead, so their visual patches
and depth history need an explicit transform before they can be augmented.
"""

import torch


# Keep this pure-torch module importable by deployment and unit-test tooling
# that does not load the full Isaac Lab package.  The entries mirror
# ``fpm.mdp.symmetry`` and are checked against it by the training smoke test.
_JOINT_PAIRS = [
    (0, 1, 1.0), (3, 4, -1.0), (6, 7, -1.0), (9, 10, 1.0),
    (11, 12, 1.0), (13, 14, 1.0), (15, 16, -1.0), (17, 18, -1.0),
    (19, 20, -1.0), (21, 22, 1.0), (23, 24, -1.0), (25, 26, 1.0),
    (27, 28, -1.0),
]
_JOINT_SINGLES = [(2, -1.0), (5, -1.0), (8, 1.0)]
_JOINT_PERM = list(range(29))
_JOINT_SIGN = [1.0] * 29
for _left, _right, _sign in _JOINT_PAIRS:
    _JOINT_PERM[_left], _JOINT_PERM[_right] = _right, _left
    _JOINT_SIGN[_left] = _JOINT_SIGN[_right] = _sign
for _index, _sign in _JOINT_SINGLES:
    _JOINT_SIGN[_index] = _sign


def mirror_joints(x: torch.Tensor) -> torch.Tensor:
    sign = x.new_tensor(_JOINT_SIGN)
    return x[..., _JOINT_PERM] * sign


_VECTOR_SIGNS = {
    "linear": (1.0, -1.0, 1.0),
    "angular": (-1.0, 1.0, -1.0),
    "gravity": (1.0, -1.0, 1.0),
    "command": (1.0, -1.0, -1.0),
}


def _signed(values: torch.Tensor, signs: tuple[float, float, float]) -> torch.Tensor:
    return values * values.new_tensor(signs)


def mirror_student_state(state: torch.Tensor) -> torch.Tensor:
    """Mirror the 99D WYS-encoded state used by all student modes."""
    if state.ndim != 2 or state.shape[-1] != 99:
        raise ValueError(f"Expected [batch, 99] student state, got {tuple(state.shape)}")
    out = state.clone()
    out[:, 0:3] = _signed(state[:, 0:3], _VECTOR_SIGNS["linear"])
    out[:, 3:6] = _signed(state[:, 3:6], _VECTOR_SIGNS["angular"])
    out[:, 6:9] = _signed(state[:, 6:9], _VECTOR_SIGNS["gravity"])
    out[:, 9:38] = mirror_joints(state[:, 9:38])
    out[:, 38:67] = mirror_joints(state[:, 38:67])
    out[:, 67:96] = mirror_joints(state[:, 67:96])
    out[:, 96:99] = _signed(state[:, 96:99], _VECTOR_SIGNS["command"])
    return out


def _mirror_foothold_features(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 2 or features.shape[-1] != 102:
        raise ValueError(f"Expected [batch, 102] foothold features, got {tuple(features.shape)}")
    patches = features.reshape(-1, 2, 51)
    out = patches[:, [1, 0]].clone()
    out[:, :, 1] *= -1
    out[:, :, 2:] = patches[:, [1, 0], 2:].reshape(-1, 2, 7, 7).flip(-1).reshape(-1, 2, 49)
    return out.reshape(-1, 102)


def _mirror_support_features(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 2 or features.shape[-1] != 98:
        raise ValueError(f"Expected [batch, 98] support features, got {tuple(features.shape)}")
    patches = features.reshape(-1, 2, 7, 7)
    return patches[:, [1, 0]].flip(-1).reshape(-1, 98)


def mirror_student_observation(student: torch.Tensor, mode: str) -> torch.Tensor:
    """Mirror a packed closed-loop student observation."""
    if mode not in ("elev_support", "elev_only", "depth8_only", "bev_full"):
        raise ValueError(f"Unsupported student mode {mode!r}")
    if student.ndim != 2:
        raise ValueError(f"Expected [batch, features], got {tuple(student.shape)}")
    state = mirror_student_state(student[:, :99])
    if mode == "bev_full":
        if student.shape[1] != 1065:
            raise ValueError("bev_full requires 1065 features")
        bev = student[:, 99:].reshape(-1, 2, 21, 23)
        return torch.cat((state, bev.flip(-2).flatten(1)), dim=-1)
    if mode == "depth8_only":
        if student.shape[-1] != 99 + 8 * 18 * 32:
            raise ValueError(f"Unexpected depth8-only size {student.shape[-1]}")
        depth = student[:, 99:].reshape(-1, 8, 18, 32).flip(-1)
        return torch.cat((state, depth.reshape(-1, 8 * 18 * 32)), dim=-1)
    expected = 299 if mode == "elev_support" else 201
    if student.shape[-1] != expected:
        raise ValueError(f"Unexpected {mode} size {student.shape[-1]}")
    foothold = _mirror_foothold_features(student[:, 99:201])
    if mode == "elev_only":
        return torch.cat((state, foothold), dim=-1)
    support = _mirror_support_features(student[:, 201:299])
    return torch.cat((state, foothold, support), dim=-1)


def mirror_critic_observation(critic: torch.Tensor) -> torch.Tensor:
    """Mirror the fixed 894D privileged critic observation layout."""
    if critic.ndim != 2 or critic.shape[-1] != 894:
        raise ValueError(f"Expected [batch, 894] critic observation, got {tuple(critic.shape)}")
    out = critic.clone()
    out[:, 0:3] = _signed(critic[:, 0:3], _VECTOR_SIGNS["linear"])
    out[:, 3:6] = _signed(critic[:, 3:6], _VECTOR_SIGNS["angular"])
    out[:, 6:9] = _signed(critic[:, 6:9], _VECTOR_SIGNS["gravity"])
    out[:, 9:12] = _signed(critic[:, 9:12], _VECTOR_SIGNS["command"])
    out[:, 12:41] = mirror_joints(critic[:, 12:41])
    out[:, 41:70] = mirror_joints(critic[:, 41:70])
    out[:, 70:99] = mirror_joints(critic[:, 70:99])
    out[:, 99:792] = critic[:, 99:792].reshape(-1, 21, 33).flip(1).reshape(-1, 693)
    out[:, 792:894] = _mirror_foothold_features(critic[:, 792:894])
    return out


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    if actions.ndim != 2 or actions.shape[-1] != 29:
        raise ValueError(f"Expected [batch, 29] actions, got {tuple(actions.shape)}")
    return mirror_joints(actions)


@torch.no_grad()
def symmetric_flat_probe(actor, device, mode="elev_support"):
    obs = torch.zeros((1, 1065 if mode == "bev_full" else 299), device=device)
    obs[:, 0] = obs[:, 96] = .30
    obs[:, 8] = -1.
    if mode == "bev_full":
        obs[:, 99 + 483:] = 1.
    else:
        obs[:, 100], obs[:, 151] = .10, -.10
        obs[:, 201:] = 1.
    assert torch.equal(obs, mirror_student_observation(obs, mode))
    a = actor(obs)
    diff = a - mirror_actions(a)
    return dict(sym_probe_mse=diff.square().mean().item(), sym_probe_max_diff=diff.abs().max().item(),
                sym_probe_ankle_diff=diff[0, 13].abs().item(), sym_probe_waist_yaw=a[0, 2].abs().item(),
                sym_probe_hip_yaw_sum=(a[0, 6] + a[0, 7]).item())


class ActorMirror(torch.nn.Module):
    """Compile the packed reflection into two signed permutations once."""
    def __init__(self, mode, width):
        super().__init__()
        tags = torch.arange(1, width + 1, dtype=torch.float32)[None]
        reflected = mirror_student_observation(tags, mode)[0]
        self.register_buffer("obs_perm", reflected.abs().long() - 1, persistent=False)
        self.register_buffer("obs_sign", reflected.sign(), persistent=False)
        self.register_buffer("joint_perm", torch.tensor(_JOINT_PERM), persistent=False)
        self.register_buffer("joint_sign", torch.tensor(_JOINT_SIGN), persistent=False)

    def student(self, x):
        return x.index_select(-1, self.obs_perm) * self.obs_sign

    def actions(self, x):
        return x.index_select(-1, self.joint_perm) * self.joint_sign


def mirror_fpm_state(state: torch.Tensor) -> torch.Tensor:
    if state.ndim != 2 or state.shape[-1] != 70:
        raise ValueError(f"Expected [batch, 70] FPM state, got {tuple(state.shape)}")
    out = state.clone()
    out[:, 0:3] = _signed(state[:, 0:3], _VECTOR_SIGNS["linear"])
    out[:, 3:6] = _signed(state[:, 3:6], _VECTOR_SIGNS["angular"])
    out[:, 6:9] = _signed(state[:, 6:9], _VECTOR_SIGNS["gravity"])
    out[:, 9:12] = _signed(state[:, 9:12], _VECTOR_SIGNS["command"])
    out[:, 12:41] = mirror_joints(state[:, 12:41])
    out[:, 41:70] = mirror_joints(state[:, 41:70])
    return out


def mirror_feet(feet: torch.Tensor) -> torch.Tensor:
    if feet.ndim != 2 or feet.shape[-1] != 4:
        raise ValueError(f"Expected [batch, 4] footholds, got {tuple(feet.shape)}")
    out = feet.reshape(-1, 2, 2)[:, [1, 0]].clone()
    out[:, :, 1] *= -1
    return out.reshape(-1, 4)


class EquivariantFoothold(torch.nn.Module):
    def __init__(self, base_fpm: torch.nn.Module):
        super().__init__()
        self.base_fpm = base_fpm

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return .5 * (self.base_fpm(state) + mirror_feet(self.base_fpm(mirror_fpm_state(state))))

import torch

from fpm.student_symmetry import (
    mirror_actions,
    mirror_critic_observation,
    mirror_student_observation,
)


def test_student_mirror_is_an_involution_for_all_modes():
    torch.manual_seed(3)
    for mode, size in (
        ("elev_support", 299),
        ("elev_only", 201),
        ("depth8_only", 99 + 8 * 18 * 32),
    ):
        observation = torch.randn(4, size)
        mirrored = mirror_student_observation(observation, mode)
        assert torch.equal(mirror_student_observation(mirrored, mode), observation)


def test_foothold_mirror_swaps_feet_and_flips_lateral_patch_axis():
    observation = torch.zeros(1, 299)
    observation[0, 99:201] = torch.arange(102, dtype=torch.float32)
    observation[0, 201:299] = torch.arange(98, dtype=torch.float32)
    mirrored = mirror_student_observation(observation, "elev_support")

    original_feet = observation[:, 99:201].reshape(1, 2, 51)
    mirrored_feet = mirrored[:, 99:201].reshape(1, 2, 51)
    assert torch.equal(mirrored_feet[:, 0, 0], original_feet[:, 1, 0])
    assert torch.equal(mirrored_feet[:, 0, 1], -original_feet[:, 1, 1])
    assert torch.equal(mirrored_feet[:, 0, 2:].reshape(1, 7, 7),
                       original_feet[:, 1, 2:].reshape(1, 7, 7).flip(-1))

    original_support = observation[:, 201:299].reshape(1, 2, 7, 7)
    mirrored_support = mirrored[:, 201:299].reshape(1, 2, 7, 7)
    assert torch.equal(mirrored_support[:, 0], original_support[:, 1].flip(-1))


def test_depth_mirror_flips_image_width_only():
    observation = torch.zeros(1, 99 + 8 * 18 * 32)
    depth = torch.arange(8 * 18 * 32, dtype=torch.float32).reshape(1, 8, 18, 32)
    observation[:, 99:] = depth.flatten(1)
    mirrored = mirror_student_observation(observation, "depth8_only")
    actual = mirrored[:, 99:].reshape(1, 8, 18, 32)
    assert torch.equal(actual, depth.flip(-1))
    assert torch.equal(mirror_student_observation(mirrored, "depth8_only"), observation)


def test_critic_and_action_mirrors_are_involutions():
    torch.manual_seed(4)
    critic = torch.randn(5, 894)
    action = torch.randn(5, 29)
    assert torch.equal(mirror_critic_observation(mirror_critic_observation(critic)), critic)
    assert torch.equal(mirror_actions(mirror_actions(action)), action)

import torch

from fpm.substep_delay import DelayedTargetQueue, SubstepVelocityMonitor, speed_limit_penalty


def test_all_supported_delay_sequences():
    for delay in range(7):
        queue = DelayedTargetQueue(torch.zeros(2, 1), max_substeps=6)
        queue.enqueue(torch.ones(2, 1), torch.full((2,), delay))
        applied = [queue.advance().clone() for _ in range(4)]
        assert all(torch.equal(value, torch.ones(2, 1) if i >= delay else torch.zeros(2, 1))
                   for i, value in enumerate(applied))


def test_queue_cross_period_latest_wins_and_partial_reset():
    queue = DelayedTargetQueue(torch.zeros(2, 1), max_substeps=6)
    queue.enqueue(torch.full((2, 1), 1.), torch.full((2,), 6))
    assert torch.equal(queue.advance(), torch.zeros(2, 1))
    queue.enqueue(torch.full((2, 1), 2.), torch.zeros(2, dtype=torch.long))
    assert torch.equal(queue.advance(), torch.full((2, 1), 2.))
    queue.reset(torch.tensor([0]), torch.zeros(1, 1))
    assert queue.reset_queue_errors.tolist() == [0, 0]
    queue.enqueue(torch.full((2, 1), 3.), torch.zeros(2, dtype=torch.long))
    assert torch.equal(queue.advance(), torch.full((2, 1), 3.))
    assert queue.pending_count.tolist() == [0, 0]


def test_substep_monitor_captures_all_four_and_peak_streak():
    monitor = SubstepVelocityMonitor(1, "cpu")
    monitor.begin()
    for index in range(4):
        monitor.before_substep(index, torch.full((1, 6), 11. if index <= 2 else 0.))
    samples = monitor.finish(torch.full((1, 6), 12.))
    assert samples[0, :, 0].tolist() == [11., 11., 0., 12.]
    assert monitor.longest.tolist() == [2] * 6


def test_speed_penalty_is_sum_then_four_sample_mean():
    x = torch.tensor([[[9., 9., 8.5, 8.5, 8.5, 8.5],
                      [10., 9., 8.5, 9.5, 8.5, 8.5],
                      [9., 11., 8.5, 8.5, 10.5, 8.5],
                      [9., 9., 9.5, 8.5, 8.5, 8.5]]])
    expected = (1.0 + 8.0 + 1.0 + 1.0) / 4
    assert torch.allclose(speed_limit_penalty(x), torch.tensor([expected]))


def test_speed_penalty_mirror_invariant():
    x = torch.rand(3, 4, 6) * 15
    mirror = x[..., [1, 0, 3, 2, 5, 4]]
    assert torch.equal(speed_limit_penalty(x), speed_limit_penalty(mirror))

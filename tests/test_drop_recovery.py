import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import drop_recovery as drop
import drop_review
from libero_run import StopEpisode


def view(z=1.10, gap=0.03, radius=45, center=(100, 170), request=1):
    return dict(task="test", state=[0, 0, z, 0, 0, 0, gap, 0],
                wrist=radius, front=center, last_grip_request=request)


class DropTests(unittest.TestCase):
    def setUp(self):
        self.monitor = drop.DropMonitor(lambda x: x, lambda x: x)
        self.pick = [view(1.2, 0.078, center=(122, 176), request=None),
                     view(1, 0.005, 75), view(1.04, 0.005, 80)]

    def observe(self, views):
        return [self.monitor.observe(v, i) for i, v in enumerate(views)]

    def test_wait_for_stability_and_move_relative_to_pick(self):
        signals = self.observe(self.pick + [view(center=(104, 170))] + [view()] * 5)
        self.assertEqual([i for i, signal in enumerate(signals) if signal], [7])
        self.assertEqual(signals[7]["cause"], "drop")
        self.assertEqual(self.monitor.target, [-0.02, 0.05, 1.15])

    def test_explicit_release_disarms_even_if_later_reclosed(self):
        self.assertFalse(any(self.observe(self.pick + [view(request=-1)] + [view()] * 8)))
        self.assertEqual(self.monitor.release, 3)

    def test_require_initial_localization_and_lift(self):
        self.assertFalse(any(self.observe(self.pick[:2] + [view()] * 5)))
        self.assertIsNone(self.monitor.held)
        self.pick[0]["front"] = None
        self.assertFalse(any(self.observe(self.pick + [view()] * 5)))
        self.assertIsNone(self.monitor.origin)

    def test_partial_or_missing_evidence_breaks_consecutive_observations(self):
        seq = self.pick.copy()
        for missing in [view(radius=60), view(center=None), view(radius=None), view(gap=0.018)]:
            seq += [view()] * 3 + [missing]
        self.assertFalse(any(self.observe(seq + [view()] * 3)))

    def test_reject_large_displacement(self):
        self.assertFalse(any(self.observe(self.pick + [view(center=(210, 170))] * 4)))
        self.assertIsNone(self.monitor.target)

    def test_transport_excludes_first_lift_and_uses_intended_release(self):
        record = dict(frames=[dict(bowl=[x, 0, 1], plate=[0, 0, 0]) for x in (0, 2, 1, 3)],
                      steps=[dict(requested=[g], action=[-1]) for g in (-1, 1, -1)])
        self.assertEqual(drop_review.transport(record, 1),
                         dict(closest_step=2, closest_xy_m=1, release_request=3))
        self.assertIsNone(drop_review.transport(record, None)["closest_step"])

    @patch("regrasp.track_plate.TrackingRetry")
    def test_one_reset_after_ten_open_moves_then_stop_on_empty_grasp(self, tracking):
        reset = Mock()
        tracking.return_value.return_value = None
        agent = drop.DropRecovery(reset, self.fail)
        agent.monitor = agent.detector.monitor = self.monitor
        agent.measure = agent.wait.first.measure = lambda x: x

        def step(v):
            return agent(v, deadline=float("inf"))

        for v in self.pick + [view()] * 3:
            self.assertIsNone(step(v))
        for _ in range(10):
            self.assertEqual(step(view())[-1], -1)
        reset.assert_not_called()
        self.assertIsNone(step(view(1.16, 0.07)))
        self.assertEqual(agent.retry_step, 16)
        self.assertEqual(agent.target, self.monitor.target)
        step(view(1, 0.05, 80))
        step(view(1.04, 0.002, 50))
        with self.assertRaisesRegex(StopEpisode, "retry_limit"):
            step(view(1.06, 0.002, 45))
        reset.assert_called_once()

    def test_ambiguous_front_image_has_no_target(self):
        try:
            import numpy as np
            import scipy
        except ImportError:
            self.skipTest("camera tests require .venv-libero")
        image = np.full((256, 256, 3), 255, dtype=np.uint8)
        image[160:190, 100:140] = 120
        image[160:170, 100:140] = 40
        self.assertEqual(drop.bowl_center(image), [119.5, 174.5])
        image[160:190, 30:70] = image[160:190, 100:140]
        self.assertIsNone(drop.bowl_center(image))

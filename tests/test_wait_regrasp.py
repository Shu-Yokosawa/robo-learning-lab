import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import wait_regrasp
import wait_regrasp_review
from libero_run import StopEpisode


class WaitTests(unittest.TestCase):
    def setUp(self):
        self.reset = Mock()
        self.tracker = patch.object(wait_regrasp.regrasp.track_plate, "TrackingRetry")
        self.placement = self.tracker.start().return_value
        self.addCleanup(self.tracker.stop)
        self.placement.return_value = None
        self.policy = wait_regrasp.WaitAndPlace(self.reset, self.fail, lambda radius: radius, mode="wait")

    def step(self, z, gap, radius):
        view = dict(task="test", state=[0, 0, z, 0, 0, 0, gap, 0], wrist=radius)
        return self.policy(view, deadline=float("inf"))

    def missed(self):
        for args in [(1.20, 0.078, 40), (1, 0.05, 80), (1.04, 0.002, 50), (1.06, 0.002, 45)]:
            self.assertIsNone(self.step(*args))
        self.assertEqual(self.policy.wait.miss["step"], 3)
        self.assertFalse(self.policy.events)

    def test_self_grasp_leaves_original_policy_and_queue_alone(self):
        self.missed()
        for args in [(1.08, 0.07, 45), (1, 0.05, 80), (1, 0.005, 76), (1.03, 0.005, 65)]:
            self.assertIsNone(self.step(*args))
        for _ in range(40):
            self.assertIsNone(self.step(1.12, 0.07, 40))
        self.assertEqual(self.policy.wait.result["outcome"], "self_grasp")
        self.assertFalse(self.policy.events)
        self.reset.assert_not_called()
        self.placement.assert_not_called()

    def test_selective_uses_measured_horizontal_offset_on_either_side(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("run with .venv-libero for camera tests")

        def image(cx, radius):
            frame = np.zeros((256, 256, 3), dtype=np.uint8)
            y, x = np.indices(frame.shape[:2])
            frame[abs(np.hypot(x - cx, y - 160) - radius) < 2] = (190, 180, 60)
            return frame

        for cx in (98, 115, 128, 158):
            self.policy = wait_regrasp.WaitAndPlace(self.reset, self.fail)
            self.step(1.20, 0.078, None)
            self.step(1, 0.05, image(128, 80))
            self.step(1.04, 0.002, image(cx, 50))
            action = self.step(1.06, 0.002, image(cx, 50))
            self.assertAlmostEqual(self.policy.wait.offset, abs(cx - 128) / 50, delta=0.01)
            self.assertEqual(action is not None, abs(cx - 128) > 25)
        self.reset.assert_not_called()

    @patch("wait_regrasp.lateral_offset", return_value=0.5)
    def test_boundary_waits_and_intervenes_only_on_stall(self, offset):
        self.policy = wait_regrasp.WaitAndPlace(self.reset, self.fail, lambda r: r)
        self.missed()
        self.assertIsNone(self.policy.wait.result)
        for _ in range(wait_regrasp.WAIT_LIMIT - 1):
            self.assertIsNone(self.step(1.10, 0.07, 45))
        self.assertEqual(self.step(1.10, 0.07, 45)[-1], -1)
        offset.assert_called_once_with(45, 45)

    def test_confirmed_second_miss_delegates_once_then_stops(self):
        self.missed()
        for args in [(1.08, 0.07, 45), (1, 0.05, 80), (1.04, 0.002, 47)]:
            self.assertIsNone(self.step(*args))
        self.assertEqual(self.step(1.06, 0.002, 45)[-1], -1)
        self.assertEqual(self.policy.wait.result["outcome"], "second_miss")
        for _ in range(9):
            self.assertEqual(self.step(1.12, 0.07, 45)[-1], -1)
        self.assertIsNone(self.step(1.19, 0.07, 45))
        self.assertEqual(self.policy.retry_step, 17)
        self.placement.assert_called_once()
        self.step(1, 0.05, 80)
        self.step(1.04, 0.002, 50)
        with self.assertRaisesRegex(StopEpisode, "retry_limit"):
            self.step(1.06, 0.002, 45)
        self.reset.assert_called_once_with()

    def test_stalled_policy_gets_exact_wait_budget(self):
        self.missed()
        for _ in range(wait_regrasp.WAIT_LIMIT - 1):
            self.assertIsNone(self.step(1.07, 0.002, 45))
        self.assertEqual(self.step(1.07, 0.002, 45)[-1], -1)
        self.assertEqual(self.policy.wait.result["outcome"], "stalled")
        self.assertEqual(self.policy.events[0]["step"], 3 + wait_regrasp.WAIT_LIMIT)

    def test_early_intervention_requires_descent_opening_and_small_rim(self):
        self.policy = wait_regrasp.WaitAndPlace(self.reset, self.fail, lambda r: r,
                                                mode="approach")
        self.missed()
        for args in [(1.1, 0.005, 38), (1.08, 0.035, 38), (1.03, 0.04, None),
                     (1.02, 0.05, 50)]:
            self.assertIsNone(self.step(*args))
        self.assertEqual(self.step(1.01, 0.055, 36)[-1], -1)
        self.assertEqual(self.policy.wait.result["outcome"], "off_target")
        self.reset.assert_not_called()

    def test_only_watch_approach_mode_interrupts_during_opening(self):
        self.missed()
        self.step(1.1, 0.005, 38)
        self.assertIsNone(self.step(1.01, 0.055, 36))
        self.assertIsNone(self.policy.wait.result)

    def test_missing_visual_evidence_does_not_release_possible_grasp(self):
        self.missed()
        self.step(1.08, 0.07, 45)
        self.step(1, 0.05, 80)
        for _ in range(wait_regrasp.WAIT_LIMIT):
            self.assertIsNone(self.step(1.07, 0.006, None))
        self.assertEqual(self.policy.wait.result["outcome"], "uncertain")
        self.assertFalse(self.policy.events)
        self.reset.assert_not_called()

    def test_deadline_still_applies_during_wait(self):
        self.missed()
        with self.assertRaisesRegex(StopEpisode, "timeout"):
            self.policy({}, deadline=0)
        self.reset.assert_not_called()

    def test_review_checks_detection_even_if_no_intervention(self):
        self.missed()
        old = dict(recovery=dict(misses=[self.policy.wait.miss]))
        new = dict(recovery=self.policy.report(), steps=[{}] * 7)
        metrics = wait_regrasp_review.wait_metrics(old, new)
        self.assertEqual(metrics["wait_steps"], 4)
        old["recovery"]["misses"] = []
        with self.assertRaisesRegex(ValueError, "first miss"):
            wait_regrasp_review.wait_metrics(old, new)

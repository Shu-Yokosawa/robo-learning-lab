import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import regrasp
import regrasp_review
from libero_run import StopEpisode


def view(z, gap, radius):
    return dict(task="test", state=[0, 0, z, 0, 0, 0, gap, 0], wrist=radius)


class RegraspTests(unittest.TestCase):
    def test_gold_radius_ignores_finger_occlusion_and_rejects_missing_rim(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("run with .venv-libero for camera tests")
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        image[210:] = (190, 180, 60)
        self.assertIsNone(regrasp.rim_radius(image))
        y, x = np.indices(image.shape[:2])
        image[abs(np.hypot(x - 128, y - 145) - 84) < 2] = (190, 180, 60)
        self.assertAlmostEqual(regrasp.rim_radius(image), 84, delta=1)

    def setUp(self):
        self.reset = Mock()
        self.policy = regrasp.Regrasp(self.reset, lambda r: r)

    def step(self, z, gap, radius):
        return self.policy(view(z, gap, radius), deadline=float("inf"))

    def miss(self):
        self.assertIsNone(self.step(1.20, 0.078, 40))
        self.assertIsNone(self.step(1.00, 0.05, 80))
        self.assertIsNone(self.step(1.04, 0.002, 50))
        return self.step(1.06, 0.002, 45)

    def retreat(self):
        actions = [self.miss()] + [self.step(1.08, 0.04, 40) for _ in range(9)]
        self.assertTrue(all(a[-1] == -1 and len(a) == 7 for a in actions))
        self.reset.assert_not_called()

    def test_reset_once_after_retreat_and_stop_on_second_miss(self):
        self.retreat()
        self.assertIsNone(self.step(1.19, 0.078, 40))
        self.reset.assert_called_once_with()
        with self.assertRaisesRegex(StopEpisode, "retry_limit"):
            self.miss()
        self.reset.assert_called_once_with()
        report = self.policy.report()
        self.assertEqual(len(report["decisions"]), 10)
        self.assertEqual(report["retry_step"], 13)
        self.assertEqual([m["step"] for m in report["misses"]], [3, 17])

    def test_no_retry_without_clear_visual_and_proprioceptive_evidence(self):
        for z, gap, start, current in [(1.04, 0.002, 80, 40), (1.07, 0.005, 80, 40),
                                       (1.07, 0.002, 80, 70), (1.07, 0.002, None, 50),
                                       (1.07, 0.002, 80, None)]:
            detector = regrasp.EmptyGrasp(lambda x: x)
            for observation in (view(1, 0.04, start), view(z, gap, current), view(z, gap, current)):
                self.assertIsNone(detector.observe(observation))

    def test_reopening_disarms_grasp_check(self):
        for args in [(1, 0.04, 80), (1.03, 0.07, 70), (1.12, 0.002, 45), (1.14, 0.002, 40)]:
            self.assertIsNone(self.step(*args))
        self.assertFalse(self.policy.events)

    def test_missing_pose_stops_before_reset(self):
        self.step(1.00, 0.05, 80)
        self.step(1.04, 0.002, 50)
        with self.assertRaisesRegex(StopEpisode, "no_approach_pose"):
            self.step(1.06, 0.002, 45)
        self.reset.assert_not_called()

    def test_insufficient_clearance_stops_before_reset(self):
        self.retreat()
        with self.assertRaisesRegex(StopEpisode, "retreat_failed"):
            self.step(1.08, 0.078, 40)
        self.reset.assert_not_called()

    def test_deadline_applies_before_handoff(self):
        self.retreat()
        with self.assertRaisesRegex(StopEpisode, "timeout"):
            self.policy(view(1.19, 0.078, 40), deadline=0)
        self.reset.assert_not_called()

    @patch("regrasp.track_plate.TrackingRetry")
    def test_placement_receives_only_new_observations_after_retry(self, tracker):
        self.policy = regrasp.RegraspAndPlace(self.reset, self.fail)
        self.policy.measure = self.policy.detector.measure = lambda r: r
        self.retreat()
        tracker.return_value.assert_not_called()
        tracker.return_value.return_value = None
        self.assertIsNone(self.step(1.18, 0.078, 45))
        self.reset.assert_called_once_with()
        tracker.return_value.assert_called_once_with(view(1.18, 0.078, 45), deadline=float("inf"))

    @patch("regrasp_review.observations")
    def test_audit_rejects_changed_actuation_or_reset(self, observations):
        observations.return_value = [view(1.2, 0.078, None)]
        record = dict(reason="step_limit", success=False, config=dict(max_steps=1, timeout_seconds=5),
                      elapsed_seconds=1, recovery=self.policy.report(), frames=[{}, {}],
                      predictions=[dict(raw=[0] * 6 + [-1])],
                      steps=[dict(action=[0] * 6 + [-1], success=False)])
        regrasp_review.audit(None, record)
        record["recovery"]["retry_step"] = 1
        with self.assertRaisesRegex(ValueError, "decisions"):
            regrasp_review.audit(None, record)
        record["steps"][0]["action"][0] = 1
        with self.assertRaisesRegex(ValueError, "command"):
            regrasp_review.audit(None, record)

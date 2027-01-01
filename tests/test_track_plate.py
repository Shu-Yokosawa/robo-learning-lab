import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import track_plate as tracking
from libero_run import StopEpisode


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.initial = [60, 180, 20, 15]
        self.controller = tracking.TrackingRetry(self.fail)
        self.controller.measure = self.controller.inner.agent.measure = lambda _: None

    def observe(self, gap=0.05):
        view = dict(front="frame", wrist="occluded", task="test",
                    state=[0, 0, 0.95, 0, 0, 0, gap, 0])
        return self.controller(view, deadline=float("inf"))

    def start(self):
        with patch.object(tracking.reobserve, "plate_region", return_value=self.initial):
            self.assertIsNone(self.observe(0.01))
            self.assertIsNone(self.observe(0.04))

    @patch.object(tracking.reobserve, "front_offset", return_value=[6, 5])
    @patch.object(tracking, "locate")
    def test_new_target_is_used_and_partial_occlusion_is_bounded(self, locate, offset):
        self.start()
        updated = [62, 179, 20, 15]
        changed = [64, 179, 20, 15]
        locate.side_effect = [updated, None, changed, None, None, None, None]
        self.assertEqual(self.observe()[-1], 1)
        offset.assert_called_with("frame", updated)
        self.observe()
        offset.assert_called_with("frame", updated)
        self.observe()
        locate.assert_called_with("frame", updated)
        offset.assert_called_with("frame", changed)
        for _ in range(3):
            self.observe()
        offset.side_effect = lambda image, target: None if target is None else [6, 5]
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            self.observe()
        report = self.controller.report()
        self.assertEqual(report["initial_region"], self.initial)
        self.assertIsNone(report["tracking"][-1]["target"])
        self.assertEqual(report["retry_step"], 2)
        self.assertEqual(report["tracking"][1], dict(step=3, measured=False, target=updated))

    @patch.object(tracking.reobserve, "front_offset", return_value=[6, 5])
    @patch.object(tracking, "locate")
    def test_tracking_does_not_reset_the_decision_budget(self, locate, offset):
        self.start()
        locate.return_value = self.initial
        for _ in range(9):
            self.observe()
        with self.assertRaisesRegex(StopEpisode, "decision_limit"):
            self.observe()
        self.assertEqual(locate.call_count, 9)

    @patch.object(tracking.reobserve, "front_offset", return_value=[8, 6])
    @patch.object(tracking, "locate")
    def test_smoothed_motion_obeys_bounds_and_reduces_hidden_descent(self, locate, offset):
        self.controller = tracking.TrackingRetry(self.fail, smooth=True)
        self.controller.measure = self.controller.inner.agent.measure = lambda _: None
        self.start()
        locate.side_effect = [self.initial, self.initial, None, None, self.initial, self.initial]
        self.assertEqual(self.observe()[-1], 1)
        self.assertEqual(self.observe()[2], -0.85)
        self.assertAlmostEqual(self.observe()[2], -0.85 * 2 / 3)
        offset.return_value = [-8, 6]
        action = self.observe()
        self.assertEqual(action[0], -0.85)
        self.assertAlmostEqual(action[1], 0.4)
        self.assertAlmostEqual(action[2], -0.85 * 2 / 3)
        self.assertEqual(self.observe()[2], 0)
        self.assertEqual(self.observe()[2], -0.3)
        self.assertTrue(self.controller.report()["smooth"])

    def test_tracking_log_uses_the_observation_before_each_move(self):
        record = dict(predictions=[{}], steps=[{}, {}],
                      frames=[{}, dict(plate=[0, 0, 0], bowl=[0.04, 0, 0]),
                              dict(plate=[0, 0.01, 0], bowl=[0.02, 0.01, 0])],
                      recovery=dict(tracking=[dict(step=1, measured=True, target=self.initial)],
                                    offsets_px=[[2, -6]]))
        before, after = tracking.tracking_rows(record)
        self.assertEqual((before["target_x_px"], before["xy_mm"]), (60, 40))
        self.assertEqual((after["plate_shift_mm"], after["xy_mm"]), (10, 20))
        self.assertIsNone(after["detected"])
        record["recovery"]["tracking"][0]["step"] = 2
        with self.assertRaisesRegex(ValueError, "tracking step"):
            tracking.tracking_rows(record)

    @patch.object(tracking.reobserve, "front_offset", return_value=[6, 5])
    @patch.object(tracking, "locate")
    def test_control_keeps_visibility_feedback_but_locks_target(self, locate, offset):
        self.controller = tracking.TrackingRetry(self.fail, smooth=True, fixed_center=True)
        self.controller.measure = self.controller.inner.agent.measure = lambda _: None
        self.start()
        locate.side_effect = [[64, 181, 20, 15], None]
        self.observe()
        offset.assert_called_with("frame", self.initial)
        self.assertAlmostEqual(self.observe()[2], -0.85 * 2 / 3)
        history = self.controller.report()["tracking"]
        self.assertEqual([x["measured"] for x in history], [True, False])
        self.assertEqual([x["target"] for x in history], [self.initial] * 2)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "run with .venv-libero for camera tests")
    def test_partial_rim_with_noise_and_far_distractor(self):
        import numpy as np

        image = np.zeros((256, 256, 3), dtype=np.uint8)
        y, x = np.indices(image.shape[:2])
        image[(x > 130) & (y > 128)] = [200, 30, 30]
        self.assertIsNone(tracking.locate(image, self.initial))
        image[183, 42:71] = [200, 30, 30]
        self.assertIsNone(tracking.locate(image, self.initial))
        image[183, 42:71] = 0
        ring = np.hypot((x - 63) / 20, (y - 178) / 15)
        image[(abs(ring - 0.94) < 0.06) & (x > 53)] = [200, 30, 30]
        image[185, 61:63] = [200, 30, 30]
        cx, cy, rx, ry = tracking.locate(image, self.initial)
        self.assertLessEqual(abs(cx - 63), 1)
        self.assertLessEqual(abs(cy - 178), 1)
        self.assertEqual((rx, ry), (20, 15))

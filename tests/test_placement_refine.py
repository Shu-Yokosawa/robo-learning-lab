import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import placement_refine as run
import placement_review as review
from libero_run import StopEpisode


class PlacementTests(unittest.TestCase):
    def setUp(self):
        fallback = Mock(return_value=None)
        fallback.inner.controller = None
        region = [56, 186, 22, 15]
        fallback.inner.agent.region = region
        fallback.report.return_value = {}
        self.agent = run.RefinedApproach(fallback)
        self.x, self.y = run.original.plate_xy(region)
        self.y -= 0.027
        self.locate = self.mock("track_plate.locate", region)
        self.primary = self.mock("approach_release.grip_side", 1)
        self.wide = self.mock("placement_refine.wide_center", [202, 198])
        self.step(grip=-1, gap=0.07)
        self.step(z=0.95)

    def mock(self, name, value):
        p = patch(name, return_value=value)
        self.addCleanup(p.stop)
        return p.start()

    def step(self, x_error=0.0, z=1.10, gap=0.005, grip=1, y_error=0.0):
        view = dict(task="test", front=None, wrist=None, last_grip_request=grip,
                    state=[self.x - x_error, self.y - y_error, z, 0, 0, 0, gap, 0])
        return self.agent(view, deadline=float("inf"))

    def test_three_consistent_views_required_after_occlusion(self):
        self.primary.return_value = None
        self.wide.side_effect = [[190, 170], None, [185, 180], [198, 170],
                                 [197, 171], [198, 172], [197, 171]]
        for _ in range(5):
            self.assertIsNone(self.step())
        self.assertEqual(self.step()[-1], 1)
        self.assertEqual(self.agent.log[-1]["source"], "wide")
        self.step()
        self.assertGreater(self.agent.log[-1]["ahead_m"], 0)
        self.assertLessEqual(self.agent.log[-1]["ahead_m"], 0.02)

    def test_initial_command_keeps_grip_and_descends(self):
        self.assertEqual(self.step(x_error=0.03), [0.55, 0, -1, 0, 0, 0, 1])
        self.assertEqual(self.step(z=0.994)[-1], 1)
        self.assertEqual(self.step(z=0.985)[-1], -1)

    def test_wait_for_lateral_alignment_only_before_wide_takeover(self):
        self.primary.return_value = None
        for _ in range(4):
            self.assertIsNone(self.step(y_error=0.015))
        self.assertIsNone(self.agent.start)
        self.assertEqual(self.step(y_error=0.008)[-1], 1)
        self.assertEqual(self.step(y_error=0.012)[-1], 1)

    def test_original_orientation_can_start_with_lateral_error(self):
        self.assertEqual(self.step(y_error=0.035)[-1], 1)

    def test_no_confirmation_no_open(self):
        self.step()
        self.locate.return_value = None
        for _ in range(2):
            self.assertEqual(self.step(z=0.985)[-1], 1)
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            self.step(z=0.985)
        self.assertIsNone(self.agent.release)

    def test_confirm_plate_again_before_open(self):
        self.step()
        self.locate.return_value = None
        self.assertEqual(self.step(z=0.985)[-1], 1)
        self.locate.return_value = self.agent.region
        self.assertEqual(self.step(z=0.985)[-1], -1)

    def test_conflicting_side_stops(self):
        self.step()
        self.step()
        self.primary.return_value = -1
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            self.step(z=0.985)

    def test_missing_arc_after_takeover_stops(self):
        self.step()
        self.primary.return_value = None
        self.wide.return_value = None
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            self.step()

    def test_preserve_alignment_budget(self):
        for _ in range(10):
            self.assertEqual(self.step()[-1], 1)
        with self.assertRaisesRegex(StopEpisode, "decision_limit"):
            self.step()

    def test_lost_grip_stops(self):
        self.step()
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            self.step(gap=0.001)


class WristTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
            import scipy
        except ImportError:
            self.skipTest("camera tests require .venv-libero")
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        self.empty = image.copy()
        y, x = np.indices(image.shape[:2])
        image[abs(np.hypot(x-198, y-170)-92) <= 2] = (180, 172, 90)
        self.image = image

    def test_camera_finds_both_sides(self):
        self.assertIsNone(run.wide_center(self.empty))
        for frame, cx in ((self.image, 198), (self.image[:, ::-1], 57)):
            u, v = run.wide_center(frame)
            self.assertAlmostEqual(u, cx, delta=1)
            self.assertAlmostEqual(v, 170, delta=1)

    def test_join_short_gap_in_rim_only(self):
        self.image[:, 136:143] = 0
        self.assertIsNone(run.wide_center(self.image, join_radius=3))
        u, v = run.wide_center(self.image)
        self.assertAlmostEqual(u, 198, delta=1)
        self.assertAlmostEqual(v, 170, delta=1)
        self.image[:, 136:151] = 0
        self.assertIsNone(run.wide_center(self.image))


class AuditTests(unittest.TestCase):
    def test_distinguish_recorded_trials(self):
        self.assertEqual(review.trial_name({}), "initial")
        self.assertEqual(review.trial_name(dict(join_radius_px=6)), "early")
        self.assertEqual(review.trial_name(dict(join_radius_px=6, wait_for_lateral=True)), "final")

    def setUp(self):
        self.sample = dict(step=3, measured=True, error_m=[0.002, 0, 0.005], source="wide")
        placement = dict(release_step=3, tracking=[self.sample])
        self.record = dict(recovery=dict(retry_step=1, placement=placement),
                           steps=[dict(action=[g]) for g in (1, 1, 1, 1, -1)],
                           frames=[dict(bowl=[0, 0, 0], plate=[0, 0, 0])] * 6)

    def test_verify_open_gate(self):
        self.assertEqual(review.check_actions(self.record, 2)["alignment_steps"], 2)
        self.sample["error_m"][2] = 0.009
        with self.assertRaisesRegex(ValueError, "release"):
            review.check_actions(self.record, 2)

    def test_reject_early_open(self):
        self.record["steps"][2]["action"][-1] = -1
        with self.assertRaisesRegex(ValueError, "actions"):
            review.check_actions(self.record, 2)

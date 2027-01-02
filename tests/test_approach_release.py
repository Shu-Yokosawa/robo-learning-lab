import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import approach_release as release
import approach_review
from libero_run import StopEpisode


class ApproachTests(unittest.TestCase):
    def setUp(self):
        fallback = Mock(return_value=None)
        fallback.inner.controller = None
        self.region = [56, 186, 22, 15]
        fallback.inner.agent.region = self.region
        fallback.report.return_value = {}
        self.agent = release.Approach(fallback)
        self.x, self.y = release.plate_xy(self.region)
        self.y -= 0.027
        self.locate = self.start_patch("track_plate.locate", self.region)
        self.side = self.start_patch("approach_release.grip_side", 1)
        self.step(gap=0.075, request=-1)
        self.step(z=0.95)

    def start_patch(self, name, value):
        p = patch(name, return_value=value)
        self.addCleanup(p.stop)
        return p.start()

    def step(self, dx=0.0, dy=0.0, z=1.05, gap=0.005, request=1):
        view = dict(state=[self.x - dx, self.y - dy, z, 0, 0, 0, gap, 0],
                    task="test", last_grip_request=request, front=None, wrist=None)
        return self.agent(view, deadline=float("inf"))

    def test_wait_for_lift_proximity_and_valid_observations(self):
        self.assertIsNone(self.step(z=1.01))
        self.assertIsNone(self.step(dx=0.046))
        self.assertIsNone(self.step(gap=0.022))
        self.assertIsNone(self.step(request=-1))
        self.side.return_value = None
        self.assertIsNone(self.step())
        self.side.return_value = 1
        self.locate.return_value = None
        self.assertIsNone(self.step())
        self.assertIsNone(self.agent.start)

    def test_brake_correct_and_release_only_when_aligned(self):
        self.assertEqual(self.step(dx=0.04), [0] * 6 + [1])
        self.assertEqual(self.step(dx=0.02, dy=-0.02), [0.55, -0.55, -0.95, 0, 0, 0, 1])
        self.assertEqual(self.step(dx=0.01, z=0.985)[-1], 1)
        self.assertEqual(self.step(z=1.0)[-1], 1)
        self.assertEqual(self.step(z=0.985)[-1], -1)
        self.assertEqual(self.step(gap=0.04, request=-1)[-1], -1)
        self.assertEqual(self.agent.report()["release_step"], 6)

    def test_occlusion_blocks_open_and_stops_on_third_miss(self):
        self.step()
        self.locate.return_value = None
        for _ in range(2):
            self.assertEqual(self.step(z=0.985)[-1], 1)
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            self.step(z=0.985)
        self.assertIsNone(self.agent.release)

    def test_lost_grip_side_stops_motion(self):
        self.step()
        self.side.return_value = -1
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            self.step()
        self.assertIsNone(self.agent.release)

    def test_motion_budget(self):
        for _ in range(10):
            self.assertEqual(self.step()[-1], 1)
        with self.assertRaisesRegex(StopEpisode, "decision_limit"):
            self.step()

    def test_open_budget(self):
        self.step()
        for _ in range(10):
            self.assertEqual(self.step(z=0.985)[-1], -1)
        with self.assertRaisesRegex(StopEpisode, "decision_limit"):
            self.step()

    def test_reobserve_plate_before_release(self):
        self.step()
        self.locate.return_value = [60, 186, 22, 15]
        move = self.step(z=0.985)
        self.assertLess(move[1], 0)
        self.assertEqual(move[-1], 1)
        self.assertEqual(self.agent.log[-1]["target"][0], 60)


class CameraTests(unittest.TestCase):
    def test_projection_follows_front_camera_axes(self):
        x, y = release.plate_xy([127.5, 180])
        self.assertAlmostEqual(y, 0)
        self.assertGreater(release.plate_xy([127.5, 185])[0], x)
        self.assertGreater(release.plate_xy([100, 180])[1], y)

    def test_grip_side_ignores_small_patch_and_rejects_ambiguity(self):
        try:
            import numpy as np
            import scipy
        except ImportError:
            self.skipTest("camera tests require .venv-libero")
        im = np.zeros((256, 256, 3), dtype=np.uint8)
        gold = (180, 174, 90)
        im[110:130, 44:85] = gold
        self.assertIsNone(release.grip_side(im))
        im[140:143, 140:230] = gold
        self.assertEqual(release.grip_side(im), 1)
        self.assertEqual(release.grip_side(im[:, ::-1]), -1)
        im[140:143, 20:110] = gold
        self.assertIsNone(release.grip_side(im))


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.record = dict(config={"initial_state_id": 21}, task="test", sources={}, versions={},
                           asset_revision="", n_action_steps=10, fps=20, elapsed_seconds=1,
                           cloud_cost_jpy=0, success=True, reason="success",
                           recovery=dict(retry_step=1, decisions=[{}], drop={},
                                         placement=dict(approach_step=2, release_step=3)),
                           steps=[dict(requested=[g]) for g in (-1, 1, 1, 1, -1)],
                           frames=[dict(bowl=[0, 0, z], plate=[0, 0, 0], eef_position=[0, 0, z])
                                   for z in (0, 0, 0.03, 0.04, 0.02, 0)],
                           predictions=[dict(raw=[1]), dict(raw=[2])])
        self.base = dict(self.record, success=False, reason="step_limit",
                         steps=self.record["steps"][:3] + [{}] * 277)

    def test_indexing_of_handoff_and_first_release(self):
        row = approach_review.compare(self.base, self.record)
        self.assertEqual((row["lift_step"], row["approach_after"], row["release_request"]), (2, 3, 5))
        self.assertEqual((row["alignment_steps"], row["open_steps"]), (1, 1))

    def test_different_prefix_is_rejected(self):
        self.base["steps"][2] = dict(requested=[-1])
        with self.assertRaisesRegex(ValueError, "Diverged"):
            approach_review.compare(self.base, self.record)

    def test_release_must_match_command(self):
        self.record["steps"][-1] = dict(requested=[1])
        with self.assertRaisesRegex(ValueError, "Release step"):
            approach_review.compare(self.base, self.record)

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import rim_assist as rim
import rim_review
from libero_run import StopEpisode


class RimTests(unittest.TestCase):
    def setUp(self):
        self.reset = Mock()
        self.agent = rim.RimAssist(self.reset, self.fail)
        self.agent.retry_step = 80
        self.agent.step = 88
        self.agent.monitor.target = [0, 0, 1.09]

        def parent(agent, view, *, deadline):
            agent.step += 1

        for target, value in (("approach_release.ApproachRelease.__call__", parent),
                              ("rim_assist.rim_landmarks", lambda x: x)):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def step(self, point=rim.TARGET, z=0.95, gap=0.078, grip=-1, deadline=float("inf")):
        view = dict(task="test", wrist=point, state=[0, 0, z, 0, 0, 0, gap, 0],
                    last_grip_request=grip)
        return self.agent(view, deadline=deadline)

    def test_only_after_drop_while_descending_open(self):
        self.assertIsNone(self.step(z=1.03))
        self.assertIsNone(self.step(gap=0.06))
        self.assertIsNone(self.step(grip=1))
        self.agent.monitor.target = None
        self.assertIsNone(self.step())
        self.assertIsNone(self.agent.begin)

    def test_visual_feedback_closes_then_lifts_and_discards_stale_predictions_once(self):
        for _ in range(10):
            self.assertEqual(self.step()[-1], -1)
        self.assertEqual(self.step(), [0] * 6 + [1])
        for _ in range(9):
            self.assertEqual(self.step(grip=1, gap=0.04)[-1], 1)
        for _ in range(10):
            self.assertEqual(self.step(grip=1, gap=0.012), [0, 0, 0.65, 0, 0, 0, 1])
        self.reset.assert_not_called()
        self.assertIsNone(self.step(grip=1, z=1.025, gap=0.012))
        self.assertEqual(self.agent.transport, 118)
        self.assertIsNone(self.step())
        self.reset.assert_called_once()
        self.assertEqual(len(self.agent.samples), 11)

    def test_correction_limits_and_no_descent_far_from_rim(self):
        self.assertEqual(rim.correction([40, 150], 1)[:3], [-0.52, -0.9, 0])
        self.assertEqual(rim.correction([160, 70], 1)[:3], [0.52, 0.9, -0.72])

    def test_missing_measurement_stops(self):
        self.step()
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            self.step(None)
        self.assertEqual(self.agent.stop, "invalid_approach")

    def test_failed_alignment_does_not_close(self):
        for _ in range(10):
            self.step()
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            self.step([70, 105])
        self.assertEqual(self.agent.stop, "outside_grasp")
        self.assertNotIn("close", self.agent.phases)

    def test_empty_fingers_do_not_lift(self):
        for _ in range(20):
            self.step()
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            self.step(gap=0.002, grip=1)
        self.assertEqual(self.agent.stop, "lost_grip")
        self.reset.assert_not_called()

    def test_tool_timeout(self):
        with self.assertRaisesRegex(StopEpisode, "timeout"):
            self.step(deadline=0)

    def test_transport_requires_actual_hand_rise(self):
        for _ in range(20):
            self.step()
        for _ in range(10):
            self.step(gap=0.01, grip=1)
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            self.step(gap=0.01, grip=1, z=0.96)
        self.assertEqual(self.agent.stop, "unconfirmed_lift")
        self.reset.assert_not_called()


class MeasurementTests(unittest.TestCase):
    def test_arc_selection(self):
        try:
            import numpy as np
            import scipy
        except ImportError:
            self.skipTest("camera tests require .venv-libero")
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        gold = (180, 173, 90)
        frame[216:220, 120:210] = gold
        self.assertIsNone(rim.rim_landmarks(frame))
        frame[110:115, 120:210] = gold
        x, y = rim.rim_landmarks(frame)
        self.assertEqual(y, 110)
        self.assertAlmostEqual(x, 122, delta=1)
        frame[120:125, 20:100] = gold
        self.assertIsNone(rim.rim_landmarks(frame))

    def test_prefix_compares_all_actions_and_raw_predictions_up_to_takeover(self):
        base = dict(config={}, task="test", sources={}, asset_revision="x", fps=20, versions={},
                    n_action_steps=10, fault="open", window=[1, 2], frames=list(range(6)),
                    steps=list(range(5)), predictions=[dict(raw=[i]) for i in range(4)],
                    recovery=dict(drop={}, decisions=[{}], retry_step=2))
        trial = dict(base, recovery=dict(base["recovery"], rim=dict(begin=4)),
                     predictions=base["predictions"][:3])
        self.assertEqual(rim_review.match_prefix(base, trial), 4)
        with self.assertRaisesRegex(ValueError, "Diverged"):
            rim_review.match_prefix(base, dict(trial, frames=list(range(4)) + [22]))
        with self.assertRaisesRegex(ValueError, "Diverged"):
            rim_review.match_prefix(base, dict(trial, predictions=trial["predictions"][:-1]))

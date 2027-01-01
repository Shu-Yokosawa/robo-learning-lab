import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
from libero_run import StopEpisode
from reobserve import Reobserve


def obs(gap, offset=None):
    return dict(state=[0, 0, 0.9, 0, 0, 0, gap, 0], task="test", wrist=offset)


class ReobserveTests(unittest.TestCase):
    def start(self, controller):
        for gap in (0.07, 0.015, 0.029, 0.030):
            self.assertIsNone(controller(obs(gap), deadline=float("inf")))

    def test_only_retry_when_a_new_observation_has_rims(self):
        calls = []

        def classify(image):
            calls.append(image)
            return {"answer": "Yes"}

        controller = Reobserve(classify, lambda image: image)
        self.start(controller)
        self.assertIsNone(controller(obs(0.04), deadline=float("inf")))
        self.assertEqual(calls, [])
        view = obs(0.06, [40, -20])
        self.assertEqual(controller(view, deadline=float("inf"))[-1], 1)
        for _ in range(8):
            controller(view, deadline=float("inf"))
        with self.assertRaisesRegex(StopEpisode, "decision_limit"):
            controller(view, deadline=float("inf"))
        report = controller.report()
        self.assertEqual(calls, [[40, -20]])
        self.assertEqual((report["first_miss"], report["retry_step"]), (3, 5))
        self.assertEqual(len(report["observations"]), 2)
        self.assertEqual(len(report["decisions"]), 9)
        self.assertEqual(len(report["offsets_px"]), 9)

    def test_timeout_and_observation_limit(self):
        for invalid in (0, 17, True):
            with self.assertRaises(ValueError):
                Reobserve(self.fail, limit=invalid)
        controller = Reobserve(self.fail, lambda image: image, limit=2)
        self.start(controller)
        with self.assertRaisesRegex(StopEpisode, "timeout"):
            controller(obs(0.05), deadline=0)
        self.assertIsNone(controller(obs(0.05), deadline=float("inf")))
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            controller(obs(0.06), deadline=float("inf"))
        self.assertEqual(controller.report()["retry_step"], 5)

    def test_no_retry_for_small_offset_or_negative_answer(self):
        for offset in ([0, 1], [30, 30]):
            controller = Reobserve(lambda image: {"answer": "No"}, lambda image: image)
            controller(obs(0.01), deadline=float("inf"))
            with self.assertRaisesRegex(StopEpisode, "agent_finished"):
                controller(obs(0.04, offset), deadline=float("inf"))
            self.assertIsNone(controller.report()["first_miss"])

    def test_never_restart_after_correction_has_begun(self):
        controller = Reobserve(lambda image: {"answer": "Yes"}, lambda image: image)
        self.start(controller)
        controller(obs(0.06, [30, 30]), deadline=float("inf"))
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            controller(obs(0.05), deadline=float("inf"))
        self.assertEqual(len(controller.report()["observations"]), 1)

    @patch("reobserve.plate_region", return_value=[60, 180, 21, 17])
    @patch("reobserve.front_offset", return_value=[-12, 4])
    def test_front_uses_new_view_and_stops_on_lost_target(self, offset, region):
        controller = Reobserve(self.fail, lambda image: image, front=True)
        deadline = float("inf")
        controller(dict(obs(0.01), front="initial"), deadline=deadline)
        controller(dict(obs(0.04), front="occluded"), deadline=deadline)
        offset.assert_not_called()
        view = dict(obs(0.05), front="next")
        self.assertEqual(controller(view, deadline=deadline)[-1], 1)
        region.assert_called_once_with("initial")
        offset.assert_called_with("next", region.return_value)
        self.assertEqual(controller(view, deadline=deadline)[2], -0.85)
        view["state"][2] -= 0.024
        self.assertEqual(controller(view, deadline=deadline)[:3], [-0.6, -0.6, 0])
        offset.return_value = None
        with self.assertRaisesRegex(StopEpisode, "agent_finished"):
            controller(view, deadline=deadline)
        self.assertEqual(controller.report()["camera"], "front")
        self.assertEqual(controller.report()["retry_step"], 2)

    @patch("reobserve.plate_region", return_value=None)
    @patch("reobserve.front_offset", return_value=None)
    def test_unavailable_front_falls_back_to_wrist_only_once(self, offset, region):
        controller = Reobserve(lambda image: {"answer": "Yes"}, lambda image: image, front=True)
        for gap in (0.01, 0.04, 0.05, 0.06):
            self.assertIsNone(controller(dict(obs(gap), front="test"), deadline=float("inf")))
        self.assertEqual(controller(obs(0.07, [25, 0]), deadline=float("inf"))[-1], 1)
        offset.assert_called_once()
        self.assertEqual(controller.report()["camera"], "wrist")

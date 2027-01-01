import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import libero_run as lab
import smolvla


class PredictionTests(unittest.TestCase):
    def test_observation_requires_complete_measurements_and_instruction(self):
        valid = {"task": "pick up the bowl", "frames": [{"state": [0.1] * 8}]}
        smolvla.validate_observation(valid, 0)
        for frame in ({"eef_position": [0] * 3}, {"state": [0] * 7},
                      {"state": [False] * 8}, {"state": [float("nan")] * 8}):
            with self.assertRaises(ValueError):
                smolvla.validate_observation(dict(valid, frames=[frame]), 0)
        for index in (-1, 1):
            with self.assertRaises(ValueError):
                smolvla.validate_observation(valid, index)
        with self.assertRaises(ValueError):
            smolvla.validate_observation(dict(valid, task=""), 0)

    def test_prediction_does_not_silently_clip(self):
        values = [0.0] * 6 + [-1.015]
        result = smolvla.action_report(values)
        self.assertFalse(result["in_action_bounds"])
        self.assertEqual(result["out_of_bounds_indices"], [6])
        self.assertEqual(result["action"][-1], -1.015)
        self.assertTrue(smolvla.action_report(lab.ACTION)["in_action_bounds"])
        for action in ([0] * 6, [float("inf")] * 7):
            with self.assertRaises(ValueError):
                smolvla.action_report(action)

    def test_replay_accepts_legacy_frames_but_checks_new_state(self):
        original = {"frames": [{"front": "a"}], "reason": "step_limit",
                    "success": False, "steps": []}
        current = dict(original, frames=[{"front": "a", "state": [0] * 8}])
        lab.check_replay(current, original)
        with self.assertRaises(ValueError):
            lab.check_replay(current, dict(current, frames=[{"front": "a", "state": [1] * 8}]))
        with self.assertRaises(ValueError):
            lab.check_replay(current, dict(original, frames=[{"front": "b"}]))

import sys
import tomllib
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import libero_run as lab


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.config = tomllib.loads(lab.CONFIG.read_text())
        self.env = Mock()
        self.env.reset.return_value = ("start", {"is_success": False})
        self.env.step.return_value = ("step", 0, False, False, {"is_success": False})

    def simulate(self, actions, clock=lambda: 0):
        return lab.episode(self.env, self.config, actions, lambda i, obs: obs, clock)

    def test_task_and_state_must_match(self):
        task = self.config["task_name"]
        lab.validate_task(self.config, task, 1)
        with self.assertRaises(ValueError):
            lab.validate_task(self.config, "other", 1)
        for index in (-1, 1, True):
            with self.assertRaises(ValueError):
                lab.validate_task(dict(self.config, initial_state_id=index), task, 1)

    def test_invalid_action_never_reaches_simulator(self):
        for action in (None, [], [0] * 8, [0] * 6, [0] * 6 + [True],
                       [1.01] * 7, [-1.1] * 7, ["0"] * 7,
                       [float("nan")] * 7, [float("inf")] * 7):
            with self.subTest(action=action):
                result = self.simulate([action, lab.ACTION])
                self.assertEqual(result["reason"], "invalid_action")
                self.assertEqual(result["steps"], [])
        self.env.step.assert_not_called()

    def test_timeout_includes_reset_and_stops_before_step(self):
        self.config["timeout_seconds"] = 1
        result = self.simulate([lab.ACTION], iter([0, 1, 1]).__next__)
        self.assertEqual(result["reason"], "timeout")
        self.env.step.assert_not_called()

    def test_timeout_after_action_preserves_observations(self):
        self.config["timeout_seconds"] = 1
        result = self.simulate([lab.ACTION] * 2, iter([0, 0.1, 1.5, 1.5]).__next__)
        self.assertEqual(result["reason"], "timeout")
        self.assertEqual(result["frames"], ["start", "step"])
        self.env.step.assert_called_once()

    def test_termination_is_not_necessarily_success(self):
        for done, truncated, success, reason in (
            (True, False, True, "success"), (True, False, False, "terminated"),
            (False, True, False, "truncated"),
        ):
            self.env.step.return_value = ("end", 1, done, truncated, {"is_success": success})
            result = self.simulate([lab.ACTION] * 3)
            self.assertEqual(result["reason"], reason)
            self.assertEqual(result["success"], success)
            self.assertEqual(len(result["steps"]), 1)

    def test_bounded_recording_and_summary(self):
        self.config["max_steps"] = 2
        result = self.simulate([lab.ACTION] * 3)
        self.env.reset.assert_called_once_with(seed=self.config["seed"])
        self.assertEqual(result["frames"], ["start", "step", "step"])
        self.assertEqual(result["steps"][1]["action"], lab.ACTION)
        self.assertEqual(lab.summary([result, self.simulate([None])]), {
            "episodes": 2, "steps": 2, "successes": 0,
            "reasons": {"step_limit": 1, "invalid_action": 1},
        })

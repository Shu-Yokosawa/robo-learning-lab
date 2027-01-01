import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import closed_loop as loop
import libero_run as lab
from smolvla_review import metrics


class ConversionTests(unittest.TestCase):
    def test_panda_gripper_sign_and_osc_limits_preserve_predictions(self):
        arm = [-1.1, -1, -0.3, 0.0, 0.5, 1.1]
        for value, expected in ((-1.015, -1), (-0.01, -1), (0, 0), (0.2, 1), (1.04, 1)):
            raw = arm + [value]
            converted = loop.command(raw)
            self.assertEqual(converted, [-1, -1, -0.3, 0, 0.5, 1, expected])
            self.assertTrue(lab.valid_action(converted))
            self.assertEqual(raw, arm + [value])

    def test_bad_output_stops_before_step(self):
        env = Mock()
        env.reset.return_value = ("initial", {"is_success": False})
        config = {"seed": 42, "max_steps": 1, "timeout_seconds": 1}
        for values in (None, [0] * 6, [0] * 8, [0] * 6 + [True], ["x"] * 7,
                       [float("inf")] + [0] * 6, [0] * 6 + [float("nan")]):
            result = lab.episode(env, config, lambda obs, deadline: loop.command(values),
                                 lambda index, obs: obs)
            self.assertEqual(result["reason"], "invalid_action")
            self.assertEqual(result["steps"], [])
        env.step.assert_not_called()


class ResumeTests(unittest.TestCase):
    def test_resume_preserves_completed_trials_and_rejects_partial_or_changed_runs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {"config": {"seed": 42}, "versions": {"lerobot": "0.7.1"}}
            first, second = loop.pending(root, meta, 2)
            directory, trial = first
            directory.mkdir()
            with self.assertRaisesRegex(ValueError, "interrupted"):
                list(loop.pending(root, meta, 2))
            path = directory / "result.json"
            saved = json.dumps(dict(trial, mode="smolvla", sources=loop.smolvla.SOURCES,
                                    reason="step_limit"))
            path.write_text(saved)
            self.assertEqual(list(loop.pending(root, meta, 2)), [second])
            self.assertEqual(second[1]["config"]["initial_state_id"], 1)
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                list(loop.pending(root, dict(meta, config={"seed": 43}), 2))
            self.assertEqual(path.read_text(), saved)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.record = {
            "mode": "smolvla", "config": {"initial_state_id": 0},
            "success": False, "reason": "step_limit", "elapsed_seconds": 3, "cloud_cost_jpy": 0,
            "frames": [{"bowl": [0, 0, 0]}, {"bowl": [1, 0, 0.1]},
                       {"bowl": [1, 0, 0], "plate": [1, 0, 0]}],
            "steps": [{"action": [0] * 6 + [-1], "success": False},
                      {"action": [1] + [0] * 5 + [1], "success": False}],
            "predictions": [{"raw": [0] * 6 + [-1.015]}, {"raw": [1.1] + [0] * 5 + [0.6]}],
        }

    def test_diagnostics_do_not_override_environment_success(self):
        row = metrics(self.record)
        self.assertEqual(row["arm_clipped_steps"], 1)
        self.assertEqual(row["first_close_step"], 2)
        self.assertIsNone(row["first_reopen_step"])
        self.assertEqual(row["last_gripper_command"], 1)
        self.assertEqual(row["max_lift_m"], 0.1)
        self.assertEqual(row["final_xy_distance_m"], 0)
        self.assertFalse(row["success"])

    def test_open_after_closing_is_a_command_not_a_success_signal(self):
        self.record["steps"].reverse()
        self.record["predictions"].reverse()
        row = metrics(self.record)
        self.assertEqual(row["first_close_step"], 1)
        self.assertEqual(row["first_reopen_step"], 2)
        self.assertFalse(row["success"])

    def test_reject_wrong_mode_or_inconsistent_record(self):
        for change in ({"mode": "offline"}, {"mode": "rua_mock"}, {"frames": []},
                       {"predictions": []}, {"reason": "success"},
                       {"success": True, "reason": "success"}):
            with self.assertRaises(ValueError):
                metrics(dict(self.record, **change))
        self.record["predictions"][0]["raw"][-1] = 0.3
        with self.assertRaises(ValueError):
            metrics(self.record)

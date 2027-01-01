import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import libero_run as lab
import rua


class RobotToolTests(unittest.TestCase):
    def setUp(self):
        self.clock = lambda: 0
        state = Mock()
        state.tolist.return_value = [0] * 8
        self.obs = {
            "observation.images.image": [1], "observation.images.image2": [2],
            "observation.state": state, "object_pose": "hidden", "success": True,
        }
        self.env = Mock()
        self.env.reset.return_value = self.obs, {"is_success": False}
        self.env.step.return_value = self.obs, 0, False, False, {"is_success": False}

    def simulate(self, replies, **limits):
        self.agent = Mock(side_effect=replies)
        self.controller = rua.Controller(
            self.agent, "pick", clock=self.clock, observe=rua.select_fields, **limits,
        )
        return lab.episode(
            self.env, {"seed": 42, "timeout_seconds": 1, "max_steps": 8},
            self.controller, lambda i, obs: i, clock=self.clock,
        )

    def test_filtered_observations_and_finish_not_success(self):
        result = self.simulate([{"tool": "finish"}])
        view = self.agent.call_args.args[0]
        self.assertEqual(set(view), {"front", "wrist", "state", "task"})
        view["front"][0] = 99
        self.assertEqual(self.obs["observation.images.image"], [1])
        self.assertEqual(result["reason"], "agent_finished")
        self.assertFalse(result["success"])
        self.env.step.assert_not_called()

    def test_invalid_tools_stop_without_motion(self):
        for reply in (None, {"tool": "exec"}, {"tool": "finish", "success": True},
                      {"tool": "gripper", "command": 1}, {"tool": "move", "delta": [0] * 7},
                      {"tool": "move", "delta": [False] * 6},
                      {"tool": "move", "delta": [float("nan")] * 6},
                      {"tool": "move", "delta": [2] * 6}):
            with self.subTest(reply=reply):
                self.assertEqual(self.simulate([reply])["reason"], "invalid_tool")
        self.env.step.assert_not_called()

    def test_retry_does_not_repeat_motion_and_preserves_grip(self):
        result = self.simulate([
            {"tool": "gripper", "command": "close"}, {"tool": "retry"},
            {"tool": "move", "delta": [0.1] * 6}, {"tool": "finish"},
        ])
        self.assertEqual(self.controller.retries, 1)
        self.assertEqual(self.agent.call_count, 4)
        self.assertEqual(self.env.step.call_count, 2)
        self.assertEqual(result["steps"][-1]["action"], [0.1] * 6 + [1.0])

    def test_retry_limit_and_decision_limit(self):
        self.assertEqual(self.simulate([{"tool": "retry"}] * 2)["reason"], "retry_limit")
        self.assertEqual(self.simulate([{"tool": "retry"}], max_decisions=1)["reason"],
                         "decision_limit")
        self.env.step.assert_not_called()
        for limits in ({"max_retries": 2}, {"max_decisions": 11}):
            with self.assertRaises(ValueError):
                self.simulate([], **limits)

    def test_late_reply_and_provider_timeout_never_move(self):
        self.assertEqual(self.simulate([TimeoutError()])["reason"], "timeout")
        now = [0]
        self.clock = lambda: now[0]

        def slow(view):
            now[0] = 1.1
            return {"tool": "gripper", "command": "close"}

        self.assertEqual(self.simulate(slow)["reason"], "timeout")
        self.env.step.assert_not_called()

    def test_mock_and_offline_are_not_evaluation_results(self):
        for mode in ("rua_mock", "offline"):
            with self.assertRaises(ValueError):
                lab.summary([{"mode": mode, "success": True}])

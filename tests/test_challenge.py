import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import challenge
import fault_replay


class ChallengeTests(unittest.TestCase):
    def test_three_pairs_with_fixed_protocol_and_validated_resume(self):
        with patch.object(challenge.holdout.lab, "metadata", return_value={"config": {}}):
            meta = challenge.protocol()
        self.assertEqual(meta["task_ids"], [4, 9, 3])
        self.assertNotIn("holdout_states", meta)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = list(challenge.pending(root, meta))
            self.assertEqual(len(jobs), 6)
            for i, task in enumerate(meta["task_ids"]):
                a, b = jobs[2 * i:2 * i + 2]
                self.assertEqual((a[2], b[2]), ("smolvla", "smolvla_rua"))
                self.assertEqual(a[1], b[1])
                config = a[1]["config"]
                self.assertEqual(config["task_id"], task)
                self.assertIn(challenge.TASKS[task], config["task_name"])
                self.assertEqual(config["initial_state_id"], 0)
                self.assertEqual((config["seed"], config["max_steps"], config["timeout_seconds"]),
                                 (42, 280, 900))
            path, trial, mode = jobs[0]
            path.mkdir(parents=True)
            record = dict(trial, mode=mode, success=False)
            (path / "result.json").write_text(json.dumps(record))
            self.assertEqual(list(challenge.pending(root, meta)), jobs[1:])
            record["config"]["task_id"] = 9
            (path / "result.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "protocol"):
                list(challenge.pending(root, meta))

    def test_stage_indicators_are_distinct_from_success(self):
        def frame(x, z, gap=0.05):
            return dict(bowl=[x, 0, z], plate=[0, 0, 0], eef_position=[x, 0, z + gap])

        def diagnose(*frames, close=True, success=False):
            return challenge.diagnose(dict(
                frames=[frame(0.3, 0.2), *frames], success=success,
                steps=[dict(action=[0] * 6 + [1 if close else -1]) for _ in frames],
            ))

        high = frame(0.25, 0.28)
        self.assertEqual(diagnose(high, close=False)["stage"], "approach")
        self.assertEqual(diagnose(frame(0.3, 0.2))["stage"], "no_lift")
        self.assertEqual(diagnose(frame(0.25, 0.28, 0.2))["stage"], "no_lift")
        self.assertEqual(diagnose(high, frame(0.01, 0.20))["stage"], "transport_unresolved")
        lost = diagnose(high, frame(0.15, 0.05, 0.19))
        self.assertEqual((lost["stage"], lost["loss_step"]), ("possible_drop", 2))
        near = frame(0.04, 0.04)
        placed = diagnose(high, near, frame(0.04, 0.02, 0.2))
        self.assertEqual((placed["stage"], placed["near_step"]), ("placement", 2))
        self.assertIsNone(placed["loss_step"])
        self.assertEqual(diagnose(high, near, success=True)["stage"], "success")

    def test_faults_are_isolated_and_leave_reference_intact(self):
        source = {"steps": [{"action": [0] * 6 + [1 if 51 <= i <= 129 else -1]}
                            for i in range(1, 132)]}
        original = json.dumps(source)
        for fault, (first, last) in fault_replay.FAULTS.items():
            actions = fault_replay.commands(source, fault)
            self.assertEqual(len(actions), 143)
            self.assertEqual(json.dumps(source), original)
            self.assertEqual(actions[131:], [[0] * 6 + [-1]] * 12)
            changed = [i for i, step in enumerate(source["steps"], 1)
                       if actions[i - 1] != step["action"]]
            self.assertEqual(changed, list(range(first, last + 1)))
            expected = [0.35] + [0] * 5 + [1] if fault == "x_bias" else [0] * 6 + [-1]
            self.assertEqual(actions[first - 1], expected)

    def test_finish_is_a_handoff_even_without_a_move(self):
        frame = dict(bowl=[0.1, 0, 0], plate=[0, 0, 0], eef_position=[0, 0, 0])
        base = dict(fault="early_open", steps=[dict(action=[1])] * 2, frames=[frame] * 3,
                    success=False, reason="replay_end", elapsed_seconds=1, cloud_cost_jpy=0)
        hybrid = dict(base, steps=base["steps"][:1], frames=base["frames"][:2],
                      reason="agent_finished", replay_steps=1,
                      recovery={"decisions": [{"tool": "finish"}], "vision": None})
        row = fault_replay.compare(base, hybrid)
        self.assertEqual((row["tools"], row["rua_steps"]), ("finish", 0))
        hybrid["frames"][1] = dict(frame, bowl=[0.2, 0, 0])
        with self.assertRaisesRegex(ValueError, "replay pair"):
            fault_replay.compare(base, hybrid)

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import regrasp_holdout as run
import regrasp_holdout_review as review


class RegraspHoldoutTests(unittest.TestCase):
    def test_frozen_pairs(self):
        with patch.object(run.lab, "metadata", return_value={"config": {}}):
            meta = run.protocol()
        self.assertEqual(meta["controller_revision"], "470e7d4")
        self.assertEqual(meta["holdout_states"], list(range(11, 21)))
        with TemporaryDirectory() as tmp:
            jobs = list(run.pending(Path(tmp), meta))
            self.assertEqual(len(jobs), 20)
            for i, (path, trial, mode) in enumerate(jobs):
                state = 11 + i // 2
                self.assertEqual(path, Path(tmp) / mode / f"state-{state}")
                self.assertEqual(mode, ("smolvla", "smolvla_rua")[i % 2])
                config = trial["config"]
                self.assertEqual((config["task_id"], config["initial_state_id"]), (3, state))
                self.assertEqual((config["seed"], config["max_steps"], config["timeout_seconds"]),
                                 (42, 280, 900))
        for bad in (10, 21, 11.0, True):
            with self.assertRaises(ValueError):
                run.trial_meta(meta, bad)
        for name in run.FROZEN:
            with patch.dict(run.FROZEN, {name: "changed"}), self.assertRaisesRegex(ValueError, name):
                run.protocol()

    def test_resume_requires_matching_records_and_release_checks(self):
        meta = {"config": {}, "controller_revision": "470e7d4"}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = list(run.pending(root, meta))
            path, trial, mode = jobs[0]
            path.mkdir(parents=True)
            record = dict(trial, mode=mode, success=False, reason="timeout")
            result = path / "result.json"
            result.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                list(run.pending(root, meta))
            record.update(reason="success", success=True)
            result.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "release"):
                list(run.pending(root, meta))
            (path / "release").mkdir()
            (path / "release/check.json").write_text("{}")
            self.assertEqual(list(run.pending(root, meta)), jobs[1:])
            with self.assertRaisesRegex(ValueError, "protocol"):
                list(run.pending(root, dict(meta, controller_revision="other")))

    def test_comparison_requires_unchanged_actions_without_regrasp(self):
        frame = dict(front="image", bowl=[0, 0, 0], plate=[0, 0, 0], eef_position=[0, 0, 0])
        action = [0] * 6 + [-1]
        base = dict(config=dict(max_steps=1, timeout_seconds=900, initial_state_id=11),
                    mode="smolvla", frames=[frame, frame], steps=[dict(action=action, success=False)],
                    reason="step_limit", predictions=[dict(raw=action)], success=False, task="task",
                    sources={}, versions={}, asset_revision="fixed", n_action_steps=10,
                    elapsed_seconds=10, cloud_cost_jpy=0)
        info = dict(misses=[], decisions=[], retry_step=None, placement=dict(decisions=[], vision=None))
        hybrid = dict(base, mode="smolvla_rua", recovery=info)
        self.assertFalse(review.compare(base, hybrid)["intervened"])
        with self.assertRaisesRegex(ValueError, "before interrupt"):
            review.compare(base, dict(hybrid, predictions=[dict(raw=[1] * 7)]))
        with self.assertRaisesRegex(ValueError, "without intervention"):
            review.compare(base, dict(hybrid, reason="agent_finished"))
        del info["placement"]
        with self.assertRaisesRegex(ValueError, "RegraspAndPlace"):
            review.compare(base, hybrid)

    def test_baseline_open_and_reclose_are_counted_after_the_interrupt(self):
        steps = [dict(action=[v]) for v in (-1, 1, 1, -1, -1, 1)]
        self.assertEqual(review.baseline_gripper(steps, 2), (4, 6))
        self.assertEqual(review.baseline_gripper(steps, 5), (None, None))
        self.assertEqual(review.baseline_gripper(steps, None), (None, None))

    def test_recovery_regression_and_duplicate_images(self):
        rows = [dict(state=i, initial_front=str(i), baseline_success=i >= 13, success=i not in (12, 13),
                     recovered=i == 11, regressed=i == 13, intervened=i <= 13, misses=int(i <= 13),
                     retry_step=68 if i in (11, 13) else None, retry_lift_step=98 if i == 11 else None,
                     baseline_steps=120, steps=100, vla_steps=90, retreat_steps=10,
                     placement_steps=7 if i == 11 else 0, vision_calls=0,
                     baseline_seconds=3, seconds=2, extra_seconds=-1,
                     baseline_cloud_cost_jpy=0, cloud_cost_jpy=0,
                     baseline_last_20_on_plate=i >= 13, last_20_on_plate=i >= 14)
                for i in run.STATES]
        totals = review.summarize(rows)
        self.assertEqual((totals["baseline_success"], totals["success"]), (8, 8))
        self.assertEqual((totals["both_failed"], totals["both_succeeded"]), (1, 7))
        self.assertEqual((totals["recovered"], totals["regressed"]), (1, 1))
        self.assertEqual(totals["interventions_on_baseline_success"], 1)
        self.assertEqual((totals["intervened"], totals["retries"], totals["retry_lifts"]), (3, 2, 1))
        self.assertEqual((totals["stable_recoveries"], totals["stable_after_release"]), (0, 7))
        self.assertEqual(totals["extra_seconds"], -10)
        for image in ("12", next(iter(review.prior_images()))):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                review.summarize([dict(rows[0], initial_front=image)] + rows[1:])
        for invalid in (rows[:-1], rows[::-1]):
            with self.assertRaises(ValueError):
                review.summarize(invalid)

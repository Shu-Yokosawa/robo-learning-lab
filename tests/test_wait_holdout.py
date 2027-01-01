import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import wait_holdout as run
import wait_holdout_review as review


class WaitHoldoutTests(unittest.TestCase):
    def test_frozen_selective_protocol_and_trial_order(self):
        with patch.object(run.lab, "metadata", return_value={"config": {}}):
            meta = run.protocol()
        self.assertEqual(meta["controller_revision"], "f00f546")
        self.assertEqual((meta["wait_mode"], meta["max_wait_offset_radii"], meta["wait_limit"]),
                         ("selective", 0.5, 35))
        self.assertEqual(meta["holdout_states"], list(range(21, 31)))
        with TemporaryDirectory() as tmp:
            jobs = list(run.pending(Path(tmp), meta))
            self.assertEqual(len(jobs), 20)
            for i, (path, trial, mode) in enumerate(jobs):
                state = 21 + i // 2
                self.assertEqual(path, Path(tmp) / mode / f"state-{state}")
                self.assertEqual(mode, ("smolvla", "smolvla_rua")[i % 2])
                config = trial["config"]
                self.assertEqual((config["task_id"], config["initial_state_id"]), (3, state))
                self.assertEqual((config["seed"], config["max_steps"], config["timeout_seconds"]),
                                 (42, 280, 900))
        for bad in (20, 31, 21.0, True):
            with self.assertRaises(ValueError):
                run.trial_meta(meta, bad)
        for name in run.FROZEN:
            with patch.dict(run.FROZEN, {name: "changed"}), self.assertRaisesRegex(ValueError, name):
                run.protocol()

    def test_resume_checks_mode_and_partial_runs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {"config": {}, "wait_mode": "selective"}
            jobs = list(run.pending(root, meta))
            path, trial, mode = jobs[1]
            path.mkdir(parents=True)
            result = path / "result.json"
            record = dict(trial, mode=mode, success=False, reason="step_limit", recovery={})
            result.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                list(run.pending(root, meta))
            record["recovery"]["wait"] = {}
            result.write_text(json.dumps(record))
            self.assertEqual(list(run.pending(root, meta)), jobs[:1] + jobs[2:])
            with self.assertRaisesRegex(ValueError, "protocol"):
                list(run.pending(root, dict(meta, wait_mode="wait")))

    def test_wait_decision_distinct_from_interruption(self):
        steps = [dict(action=[v]) for v in (-1, 1, 1, -1, -1, 1)]
        base = dict(steps=steps)
        wait = dict(first_miss=dict(step=2), result=dict(step=6, outcome="self_grasp"),
                    lateral_offset_radii=0.2, opened=4, reclosed=6)
        info = dict(wait=wait, misses=[])
        hybrid = dict(recovery=info, steps=steps)
        row = review.wait_metrics(base, hybrid)
        self.assertEqual(row["misses"], 1)
        self.assertEqual((row["detected_step"], row["wait_steps"]), (2, 4))
        self.assertEqual((row["baseline_next_open_step"], row["baseline_reclose_step"]), (4, 6))
        info["misses"].append(dict(step=6))
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            review.wait_metrics(base, hybrid)
        wait["result"]["outcome"] = "second_miss"
        self.assertEqual(review.wait_metrics(base, hybrid)["decision_step"], 6)
        self.assertEqual(review.wait_metrics(base, hybrid)["misses"], 2)
        info["misses"][0]["step"] = 3
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            review.wait_metrics(base, hybrid)

    def test_outcomes_and_held_out_images(self):
        rows = []
        for i in run.STATES:
            outcome = {21: "misaligned", 22: "second_miss", 23: "self_grasp"}.get(i)
            rows.append(dict(state=i, initial_front=str(i), baseline_success=i not in (21, 24),
                             success=i not in (22, 24), recovered=i == 21, regressed=i == 22,
                             intervened=i <= 22, detected_step=50 if outcome else None,
                             wait_steps=25 if i in (22, 23) else 0, wait_outcome=outcome,
                             misses=int(i <= 22), retry_step=60 if i <= 22 else None,
                             retry_lift_step=80 if i == 21 else None, baseline_steps=120, steps=100,
                             vla_steps=90 if i <= 22 else 100, retreat_steps=10 if i <= 22 else 0,
                             placement_steps=0, vision_calls=0, baseline_seconds=3, seconds=2,
                             extra_seconds=-1, baseline_cloud_cost_jpy=0, cloud_cost_jpy=0,
                             baseline_last_20_on_plate=i not in (21, 24),
                             last_20_on_plate=i not in (22, 24)))
        totals = review.summarize(rows)
        self.assertEqual((totals["detected"], totals["waited"], totals["skipped"]), (3, 2, 1))
        self.assertEqual((totals["immediate"], totals["delayed"], totals["self_grasp"]), (1, 1, 1))
        self.assertEqual((totals["recovered"], totals["regressed"]), (1, 1))
        self.assertEqual(totals["failures_without_detection"], 1)
        self.assertEqual(len(review.prior_images()), 21)
        for image in ("22", next(iter(review.prior_images()))):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                review.summarize([dict(rows[0], initial_front=image)] + rows[1:])
        with self.assertRaises(ValueError):
            review.summarize(rows[:-1])

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import holdout


class HoldoutTests(unittest.TestCase):
    def test_frozen_inputs_and_state_range(self):
        with patch.object(holdout.lab, "metadata", return_value={"config": {}}):
            meta = holdout.protocol()
        self.assertEqual(meta["controller_revision"], "49e8436")
        self.assertEqual(meta["holdout_states"], list(range(5, 15)))
        for state in (0, 4, 15):
            with self.assertRaises(ValueError):
                holdout.trial_meta(meta, state)
        for state in holdout.STATES:
            self.assertEqual(holdout.trial_meta(meta, state)["config"], {
                "initial_state_id": state, "seed": 42, "max_steps": 280, "timeout_seconds": 900,
            })

    def test_paired_execution_and_resume(self):
        meta = {"config": {"seed": 42}}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = list(holdout.pending(root, meta))
            self.assertEqual(len(jobs), 20)
            for i in range(0, 20, 2):
                self.assertEqual(jobs[i][1], jobs[i + 1][1])
                self.assertEqual((jobs[i][2], jobs[i + 1][2]), holdout.MODES)
            path, trial, mode = jobs[0]
            path.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                list(holdout.pending(root, meta))
            record = dict(trial, mode=mode, success=True)
            (path / "result.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "release"):
                list(holdout.pending(root, meta))
            (path / "release").mkdir()
            (path / "release/check.json").write_text("{}")
            self.assertEqual(list(holdout.pending(root, meta)), jobs[1:])
            with self.assertRaisesRegex(ValueError, "protocol"):
                list(holdout.pending(root, {"config": {"seed": 43}}))

    def test_summary_requires_all_pairs_and_distinguishes_release_from_success(self):
        rows = [dict(state=i, initial_front=str(i), baseline_success=i > 6, success=i not in (6, 7),
                     baseline_last_20_on_plate=True if i > 6 else None,
                     last_20_on_plate=True if i > 7 else False if i == 5 else None,
                     recovered=i == 5, regressed=i == 7, intervened=i < 8,
                     baseline_steps=8, vla_steps=6 if i < 8 else 8, rua_steps=int(i == 5),
                     decisions=int(i < 8), vision_calls=int(i == 5), vision_input_tokens=0,
                     vision_output_tokens=0, cloud_cost_jpy=0, baseline_cloud_cost_jpy=0,
                     baseline_seconds=1, seconds=1) for i in range(5, 15)]
        totals = holdout.summarize(rows)
        self.assertEqual(totals["recovered"], 1)
        self.assertEqual(totals["regressed"], 1)
        self.assertEqual(totals["both_failed"], 1)
        self.assertEqual(totals["stable_after_release"], 7)
        self.assertEqual(totals["baseline_stable_after_release"], 8)
        self.assertEqual(totals["interventions_on_baseline_success"], 1)
        for bad in (rows[:-1], rows[1:] + rows[-1:], [dict(rows[0], state=2)] + rows[1:],
                    [dict(rows[0], initial_front="7")] + rows[1:]):
            with self.assertRaises(ValueError):
                holdout.summarize(bad)

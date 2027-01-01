import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import cookie_holdout as cookies


class CookieHoldoutTests(unittest.TestCase):
    def test_frozen_controller_and_paired_unseen_states(self):
        with patch.object(cookies.lab, "metadata", return_value={"config": {}}):
            meta = cookies.protocol()
        self.assertEqual(meta["controller_revision"], "4c09609")
        self.assertTrue(meta["front_enabled"])
        self.assertEqual(meta["holdout_states"], list(range(1, 11)))
        for bad in (0, 11, True):
            with self.assertRaises(ValueError):
                cookies.trial_meta(meta, bad)
        with patch.object(cookies, "REOBSERVE_SHA256", "changed"):
            with self.assertRaisesRegex(ValueError, "controller changed"):
                cookies.protocol()
        with TemporaryDirectory() as tmp:
            jobs = list(cookies.pending(Path(tmp), meta))
            self.assertEqual(len(jobs), 20)
            for i, (path, trial, mode) in enumerate(jobs):
                state = i // 2 + 1
                self.assertEqual(mode, ("smolvla", "smolvla_rua")[i % 2])
                self.assertEqual(path, Path(tmp) / mode / f"state-{state}")
                self.assertEqual(trial["config"], {
                    "task_id": 3, "task_name": "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
                    "initial_state_id": state, "seed": 42, "max_steps": 280, "timeout_seconds": 900,
                })

    def test_resume_rejects_incomplete_or_incompatible_records(self):
        meta = {"config": {}, "controller_revision": "4c09609"}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = list(cookies.pending(root, meta))
            path, trial, mode = jobs[0]
            path.mkdir(parents=True)
            record = dict(trial, mode=mode, success=False, reason="timeout")
            result = path / "result.json"
            result.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                list(cookies.pending(root, meta))
            record.update(success=True, reason="success")
            result.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "release"):
                list(cookies.pending(root, meta))
            (path / "release").mkdir()
            (path / "release/check.json").write_text("{}")
            self.assertEqual(list(cookies.pending(root, meta)), jobs[1:])
            with self.assertRaisesRegex(ValueError, "protocol"):
                list(cookies.pending(root, dict(meta, controller_revision="old")))

    def test_plate_shift_is_measured_from_the_first_actual_correction(self):
        def frame(x):
            return dict(plate=[x, 0, 0], bowl=[0.15, 0, 0], eef_position=[0, 0, 0])

        trial = dict(frames=[frame(0), frame(0.10), frame(0.12)], predictions=[{}],
                     steps=[dict(action=[0] * 7)] * 2, success=False)
        result = cookies.diagnostics(trial, trial)
        self.assertEqual(result["before_rua_xy_m"], 0.05)
        self.assertEqual(result["plate_shift_during_rua_m"], 0.02)
        stopped = cookies.diagnostics(trial, dict(trial, predictions=[{}, {}]))
        self.assertIsNone(stopped["before_rua_xy_m"])
        self.assertIsNone(stopped["plate_shift_during_rua_m"])

    def test_paired_outcomes_and_post_release_stability(self):
        rows = [dict(state=i, initial_front=str(i), baseline_success=i >= 4, success=i not in (3, 4),
                     recovered=i in (1, 2), regressed=i == 4, intervened=i < 5, retry_step=90 if i < 3 else None,
                     camera="front" if i == 1 else "wrist" if i < 5 else None,
                     baseline_steps=110, vla_steps=90, rua_steps=5 if i < 3 else 0,
                     decisions=int(i < 5), vision_calls=int(i == 2), vision_input_tokens=0,
                     vision_output_tokens=0, baseline_seconds=1, seconds=2, cloud_cost_jpy=0,
                     baseline_cloud_cost_jpy=0, baseline_last_20_on_plate=True if i >= 4 else None,
                     last_20_on_plate=False if i == 2 else None if i in (3, 4) else True)
                for i in range(1, 11)]
        totals = cookies.summarize(rows)
        self.assertEqual((totals["baseline_success"], totals["success"]), (7, 8))
        self.assertEqual((totals["recovered"], totals["regressed"]), (2, 1))
        self.assertEqual((totals["both_failed"], totals["both_succeeded"]), (1, 6))
        self.assertEqual((totals["retries"], totals["front_retries"]), (2, 1))
        self.assertEqual((totals["corrections"], totals["intervened"]), (2, 4))
        self.assertEqual((totals["stable_recoveries"], totals["stable_after_release"]), (1, 7))
        for invalid in (rows[:-1], rows[::-1], [dict(rows[0], initial_front="2")] + rows[1:]):
            with self.assertRaises(ValueError):
                cookies.summarize(invalid)

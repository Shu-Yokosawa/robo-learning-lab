import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import placement_holdout as run
import placement_holdout_review as review


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        with patch.object(run.lab, "metadata", return_value=dict(config={}, versions={}, asset_revision="test")):
            self.meta = run.protocol()
        self.clean = dict(run.trial_meta(self.meta, 31), steps=[{}] * 100)

    def test_frozen_clean_and_fault_duration(self):
        self.assertEqual(self.meta["holdout_states"], list(range(31, 41)))
        self.assertEqual(self.meta["controller_revision"], "3ffe855")
        self.assertEqual(self.clean["window"], [281, 281])
        self.assertEqual(self.clean["config"]["seed"], 42)
        self.assertEqual(self.clean["fault"], "none")
        with patch.object(run.challenge, "diagnose", return_value={"lift_step": 57}):
            disturbed = run.trial_meta(self.meta, 31, self.clean)
        self.assertEqual(disturbed["window"], [62, 69])
        self.assertEqual(disturbed["fault"], "open")
        self.assertEqual(disturbed["config"], self.clean["config"])

    def test_no_lift_or_too_late_remains_unpaired(self):
        for lift in (None, 96):
            with patch.object(run.challenge, "diagnose", return_value={"lift_step": lift}):
                self.assertIsNone(run.trial_meta(self.meta, 31, self.clean))

    def test_reject_wrong_reference_or_state(self):
        with self.assertRaises(ValueError):
            run.trial_meta(self.meta, 32, self.clean)
        for state in (30, 41, 31.0):
            with self.assertRaises(ValueError):
                run.trial_meta(self.meta, state)

    def test_incomplete_reference_blocks_resume(self):
        with TemporaryDirectory() as tmp:
            pairs = run.pairs(Path(tmp), self.meta)
            path, _ = next(pairs)
            path.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                next(pairs)


class AuditTests(unittest.TestCase):
    def test_actuation_and_truncated_window(self):
        command = [0] * 6 + [1]
        opened = [0] * 6 + [-1]
        steps = [dict(requested=command, action=a) for a in (command, opened, opened)]
        trial = dict(fault="open", window=[2, 9], steps=steps)
        self.assertTrue(all(s["action"] == command for s in review.requests(trial)["steps"]))
        with self.assertRaises(ValueError):
            review.requests(dict(trial, fault="none", window=[281, 281]))
        with self.assertRaises(ValueError):
            review.requests(dict(trial, window=[3, 10]))

    @patch("challenge.diagnose", return_value={"lift_step": 12})
    def test_compare_including_first_disturbed_request_after_retreat(self, diagnose):
        clean = dict(config={}, task="test", fps=20, sources={}, versions={}, asset_revision="a",
                     n_action_steps=10, frames=list(range(31)),
                     steps=[dict(requested=[1], action=[1])] * 30,
                     predictions=[dict(raw=[i]) for i in range(20)],
                     recovery=dict(retry_step=11, decisions=[{}] * 10))
        trial = dict(clean, window=[17, 24],
                     predictions=clean["predictions"][:7] + [dict(raw=[-1])])
        self.assertEqual(review.match(clean, trial), 12)
        with self.assertRaises(ValueError):
            review.match(clean, dict(trial, frames=[-1] * 31))
        trial["predictions"][6] = dict(raw=[-1])
        with self.assertRaisesRegex(ValueError, "model outputs"):
            review.match(clean, trial)

    def test_stability_requires_four_consecutive_frames_and_pairwise_agreement(self):
        try:
            from PIL import Image
            import numpy
        except ImportError:
            self.skipTest("camera tests require .venv-libero")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for i in range(8):
                Image.new("RGB", (8, 8)).save(path / f"front-{i:03d}.png")
            samples = [[0, 0]] * 3 + [None, [0, 0], [3, 0], [2, 0], [2, 0]]
            with patch.object(review.drop_recovery, "bowl_center", side_effect=samples):
                self.assertIsNone(review.front_stability(path, 0, 7))
            samples[5] = [2.5, 0]
            with patch.object(review.drop_recovery, "bowl_center", side_effect=samples):
                self.assertEqual(review.front_stability(path, 0, 7), 7)

    def test_missing_and_duplicate_clean_trials_rejected(self):
        rows = [dict(state=i, initial_front=str(i), eligible=False, success=False, steps=1,
                     last_20_on_plate=None, matched_selective=True, seconds=1, cloud_cost_jpy=0)
                for i in run.STATES]
        totals = review.summarize(rows, [])
        self.assertEqual(totals["clean"]["skipped"], list(run.STATES))
        self.assertEqual(totals["trials"], 0)
        with self.assertRaises(ValueError):
            review.summarize(rows[1:], [])
        rows[2]["initial_front"] = rows[1]["initial_front"]
        with self.assertRaises(ValueError):
            review.summarize(rows, [])

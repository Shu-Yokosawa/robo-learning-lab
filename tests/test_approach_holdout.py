import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import approach_holdout as run
import approach_holdout_review as review


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        with patch.object(run.lab, "metadata", return_value=dict(config={}, versions={}, asset_revision="test")):
            self.meta = run.protocol()

    def test_fixed_start_and_duration_exclude_tuning_state(self):
        self.assertEqual(self.meta["controller_revision"], "717e7c8")
        starts = (63, 61, 62, 100, 57, 92, 62, 61, 64)
        for state, first in enumerate(starts, 22):
            trial = run.trial_meta(self.meta, state)
            self.assertEqual(trial["config"]["initial_state_id"], state)
            self.assertEqual(trial["config"]["seed"], 42)
            self.assertEqual(trial["window"], [first, first + 7])
        for state in (21, 31, 22.0):
            with self.assertRaises(ValueError):
                run.trial_meta(self.meta, state)

    def test_resume_fails_on_incomplete_trial(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(len(list(run.pending(root, self.meta))), 9)
            (root / "state-22").mkdir()
            with self.assertRaises(FileNotFoundError):
                list(run.pending(root, self.meta))

    def test_actuator_rejects_shifted_window_even_when_commands_are_consistent(self):
        command = [0] * 6 + [1]
        window = [100, 107]
        steps = [dict(requested=command, action=run.grasp_faults.actuate(command, "open", i, window=window))
                 for i in range(1, 109)]
        trial = dict(steps=steps, fault="open", window=window)
        self.assertEqual([i for i, s in enumerate(steps, 1) if s["action"] != command],
                         list(range(100, 108)))
        review.faults.requested_record(trial, expected_window=window)
        with self.assertRaises(ValueError):
            review.faults.requested_record(trial, expected_window=[99, 106])
        with self.assertRaises(ValueError):
            review.faults.requested_record(trial)

    def test_early_finish_still_requires_first_open_and_every_applied_command(self):
        window = [3, 10]
        command = [0] * 6 + [1]
        trial = dict(steps=[dict(requested=command, action=run.grasp_faults.actuate(
            command, "open", i, window=window)) for i in range(1, 6)],
            fault="open", reason="agent_finished", window=window)
        with self.assertRaises(ValueError):
            review.faults.requested_record(trial, expected_window=window)
        options = dict(expected_window=window, allow_early_finish=True)
        review.faults.requested_record(trial, **options)
        with self.assertRaises(ValueError):
            review.faults.requested_record(dict(trial, reason="timeout"), **options)
        with self.assertRaises(ValueError):
            review.faults.requested_record(dict(trial, steps=trial["steps"][:2]), **options)
        self.assertIsNone(review.relift_step(dict(trial, frames=[{}] * 6), 5))
        trial["steps"][-1]["action"][-1] = 1
        with self.assertRaises(ValueError):
            review.faults.requested_record(trial, **options)

    @patch("approach_holdout_review.challenge.diagnose", return_value={"lift_step": 95})
    def test_compare_predictions_before_fault_excludes_earlier_retreat(self, diagnose):
        clean = dict(success=True, task="task", fps=20, config={}, sources={}, versions={},
                     asset_revision="fixed", n_action_steps=10, frames=list(range(110)),
                     predictions=[dict(raw=[i]) for i in range(100)],
                     steps=[dict(action=[1])] * 109, recovery=dict(decisions=[{}] * 10, retry_step=67))
        trial = dict(clean, window=[100, 107], steps=[dict(requested=[1])] * 109,
                     predictions=clean["predictions"][:90] + [dict(raw=[-1])])
        self.assertEqual(review.match_reference(clean, trial), 95)
        trial["predictions"][89] = dict(raw=[-1])
        with self.assertRaisesRegex(ValueError, "VLA outputs"):
            review.match_reference(clean, trial)


class PhysicalOutcomeTests(unittest.TestCase):
    @staticmethod
    def frame(z, distance, gap=0.005):
        return dict(bowl=[0, 0, z], eef_position=[0, distance, z],
                    state=[0] * 6 + [gap, 0])

    def test_loss_requires_descent_and_separation_near_opening(self):
        frames = [self.frame(1, 0.05)] * 16
        frames[3] = self.frame(0.98, 0.15)
        frames[4] = self.frame(0.94, 0.10)
        frames[15] = self.frame(0.93, 0.17)
        self.assertIsNone(review.loss_step(frames, 1, [3, 10]))
        frames[5] = self.frame(0.94, 0.15)
        self.assertEqual(review.loss_step(frames, 1, [3, 10]), 5)
        with self.assertRaisesRegex(ValueError, "before disturbance"):
            review.loss_step(frames, 1, [6, 13])

    def test_relift_excludes_bounce_and_unrelated_close(self):
        frames = [self.frame(0.90, 0.16)] * 11
        frames += [self.frame(0.96, 0.16), self.frame(0.96, 0.07, 0.055),
                   self.frame(0.94, 0.07), self.frame(0.94, 0.07)]
        trial = dict(window=[3, 10], frames=frames,
                     steps=[dict(action=[1])] * 12 + [dict(action=[-1]), dict(action=[1])])
        self.assertIsNone(review.relift_step(trial, None))
        self.assertEqual(review.relift_step(trial, 5), 14)
        self.assertIsNone(review.relift_step(trial, 5, consecutive=5))
        frames.extend([self.frame(0.96, 0.05)] * 4)
        trial["steps"].extend([dict(action=[1])] * 4)
        self.assertEqual(review.relift_step(trial, 5, consecutive=5), 14)

    def test_success_without_loss_is_not_a_recovery(self):
        rows = [dict(state=i, initial_front=str(i), last=10, applied_until=10,
                     physical_loss=None, prior_retry=None,
                     detected=None, drop_retry=None, relift=None, sustained_relift=None, approach_after=None,
                     success=True, last_20_on_plate=True, steps=100, rua_steps=0, seconds=2, cloud_cost_jpy=0)
                for i in run.STARTS]
        rows[0].update(physical_loss=65, detected=70, drop_retry=80, relift=105, rua_steps=10)
        rows[1].update(physical_loss=63, prior_retry=50, success=False, last_20_on_plate=None)
        rows[2].update(physical_loss=60, relift=81)
        totals = review.summarize(rows)
        self.assertEqual((totals["losses"], totals["successes"]), (3, 8))
        self.assertEqual(totals["among_losses"]["stable"], 2)
        self.assertEqual(totals["among_losses"]["stable_without_rua"], 1)
        self.assertEqual(totals["among_losses"]["stable_after_retry"], 1)
        self.assertEqual(totals["among_losses"]["prior_retry"], 1)
        rows[0]["initial_front"] = rows[1]["initial_front"]
        with self.assertRaises(ValueError):
            review.summarize(rows)

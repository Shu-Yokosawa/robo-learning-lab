import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import grasp_faults as run
import grasp_faults_review as review


class GraspFaultTests(unittest.TestCase):
    def test_full_matrix_has_one_common_protocol(self):
        with patch.object(run.lab, "metadata", return_value=dict(config={}, versions={}, asset_revision="test")):
            meta = run.protocol()
        jobs = list(run.trials(Path("root"), meta))
        self.assertEqual(len(set(p for p, _ in jobs)), 9)
        self.assertEqual(meta["policies"], ["smolvla", "immediate", "selective"])
        self.assertEqual(meta["windows"], {"shift": [36, 41], "delay": [42, 51], "open": [60, 67]})
        for path, trial in jobs:
            self.assertEqual(path, Path("root") / trial["fault"] / trial["policy"])
            self.assertEqual(trial["window"], meta["windows"][trial["fault"]])
            config = trial["config"]
            self.assertEqual((config["task_id"], config["initial_state_id"]), (3, 21))
            self.assertEqual((config["seed"], config["max_steps"], config["timeout_seconds"]),
                             (42, 280, 900))

    def test_perturbations_are_isolated_and_leave_requests_intact(self):
        command = [0.2, 0.5, -0.3, 0, 0, 0, 1.0]
        for fault, (first, last) in run.ALL_WINDOWS.items():
            for i in range(1, 281):
                output = run.actuate(command, fault, i)
                expected = command.copy()
                if first <= i <= last:
                    if fault == "shift":
                        expected[1] = 1.0
                    elif fault == "height":
                        expected[2] = 0.7
                    else:
                        expected[-1] = -1.0
                self.assertEqual(output, expected)
                self.assertIsNot(output, command)
        self.assertEqual(command, [0.2, 0.5, -0.3, 0, 0, 0, 1.0])
        self.assertAlmostEqual(run.actuate([0] * 7, "shift", 36)[1], 0.7)

    def test_height_probe_is_a_separate_triplet(self):
        with patch.object(run.lab, "metadata", return_value=dict(config={}, versions={}, asset_revision="test")):
            meta = run.protocol(height=True)
        self.assertEqual(meta["windows"], {"height": [41, 48]})
        self.assertEqual(len(list(run.trials(Path("root"), meta))), 3)
        self.assertEqual(run.actuate([1] * 7, "height", 41), [1] * 7)

    def test_audit_reconstructs_requests_and_rejects_changed_actions(self):
        request = [0] * 6 + [1]
        steps = [dict(action=run.actuate(request, "delay", i), requested=request)
                 for i in range(1, 55)]
        data = dict(steps=steps, fault="delay", window=[42, 51])
        restored = review.requested_record(data)
        self.assertEqual(restored["steps"][41]["action"], request)
        self.assertEqual(data["steps"][41]["action"][-1], -1)
        with self.assertRaisesRegex(ValueError, "window"):
            review.requested_record(dict(data, steps=steps[:50]))
        for index in (40, 41, 50, 51):
            steps[index]["action"][-1] *= -1
            with self.assertRaisesRegex(ValueError, "actuation"):
                review.requested_record(data)
            steps[index]["action"][-1] *= -1
        steps[41]["requested"] = steps[41]["action"]
        with self.assertRaisesRegex(ValueError, "did not change"):
            review.requested_record(data)

    def test_clean_match_includes_first_prediction_but_not_faulted_frame(self):
        clean = dict(config={}, task="bowl", fps=20, sources={}, versions={}, asset_revision="fixed",
                     n_action_steps=10, frames=list(range(50)), steps=[dict(action=[0])] * 49,
                     predictions=[dict(raw=[0])] * 49)
        modified = dict(clean, window=[36, 41], frames=clean["frames"][:36] + ["changed"],
                        predictions=clean["predictions"].copy())
        review.match_clean(clean, modified)
        modified["predictions"][35] = dict(raw=[1])
        with self.assertRaisesRegex(ValueError, "Diverged"):
            review.match_clean(clean, modified)

    def test_totals_distinguish_success_recovery_and_regression(self):
        rows = []
        for fault in run.WINDOWS:
            for policy in run.POLICIES:
                ok = fault == "shift"
                success = ok if policy == "smolvla" else fault == "delay"
                rows.append(dict(fault=fault, policy=policy, success=success,
                                 recovered=success and not ok, regressed=not success and ok,
                                 last_20_on_plate=success, interrupt_step=None if policy == "smolvla" else 60,
                                 steps=100, seconds=5, cloud_cost_jpy=0))
        totals = review.summarize(rows)
        self.assertEqual(totals["smolvla"]["recovered"], 0)
        self.assertEqual(totals["immediate"]["regressed"], 1)
        self.assertEqual(totals["selective"]["recovered"], 1)
        with self.assertRaises(ValueError):
            review.summarize(rows[:-1])

    def test_first_gap_includes_motion_after_open_command_but_not_next_grasp(self):
        record = dict(steps=[dict(action=[a]) for a in (-1, 1, -1, -1, 1, 1)],
                      frames=[dict(state=[0] * 7 + [g]) for g in (.08, .08, .03, .01, .02, .015, .004)])
        result = review.grasp_timing(record, 2)
        self.assertEqual((result["first_open_after_close"], result["next_close_step"]), (3, 5))
        self.assertEqual(result["first_min_gap_m"], .01)

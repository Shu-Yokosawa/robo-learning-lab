import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lab"))
import libero_run as lab
from recovery import Correction, Handoff, compare
from recovery_suite import release_result, summarize


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.classify = Mock(return_value={"answer": "Yes"})
        self.measure = Mock(return_value=[60, 40])
        self.control = Handoff(Correction(self.classify, self.measure))

    def step(self, gap, deadline=float("inf")):
        view = {"wrist": "image", "front": "other", "task": "pick",
                "state": [0, 0, 1, 0, 0, 0, gap / 2, -gap / 2]}
        return self.control(view, deadline=deadline)

    def test_requires_closure_then_reopening_and_only_one_handoff(self):
        for gap in (0.07, 0.04, 0.01, 0.02):
            self.assertIsNone(self.step(gap))
        self.classify.assert_not_called()
        self.assertEqual(self.step(0.031), [0] * 6 + [1])
        self.assertEqual(self.step(0.01), [0.65, -0.6, -0.75, 0, 0, 0, 1])
        self.measure.return_value = [-60, -40]
        self.assertEqual(self.step(0.031), [-0.65, 0.6, -0.75, 0, 0, 0, 1])
        for _ in range(7):
            action = self.step(0.02)
        self.assertEqual(action[2], 0)
        with self.assertRaisesRegex(lab.StopEpisode, "decision_limit"):
            self.step(0.02)
        self.classify.assert_called_once_with("image")
        self.assertEqual(len(self.control.report()["decisions"]), 10)

    def test_negative_decision_cannot_trigger_movement(self):
        self.classify.return_value = {"answer": "No"}
        self.step(0.005)
        with self.assertRaisesRegex(lab.StopEpisode, "agent_finished"):
            self.step(0.035)
        self.assertEqual(self.control.report()["decisions"], [{"tool": "finish"}])

    def test_unavailable_or_near_centered_rims_stop(self):
        for offset in (None, [2, -3], [float("nan"), 30]):
            control = Correction(self.classify, lambda image: offset)
            self.assertEqual(control({"wrist": "image"}), {"tool": "finish"})
        self.classify.assert_not_called()

    def test_deadline_covers_handoff(self):
        self.step(0.01)
        with self.assertRaisesRegex(lab.StopEpisode, "timeout"):
            self.step(0.04, deadline=0)
        self.classify.assert_not_called()

    def test_comparison_rejects_divergence_or_different_limits(self):
        baseline = dict(mode="smolvla", config={"max_steps": 280}, task="pick", versions={},
                        sources={}, asset_revision="v1", n_action_steps=10, elapsed_seconds=20,
                        steps=[1, 2], frames=[0, 1, 2], success=False, reason="step_limit")
        trial = dict(baseline, mode="smolvla_rua", steps=[1, 3], frames=[0, 1, 3],
                     predictions=[{}], success=True, reason="success",
                     recovery={"decisions": [{"tool": "gripper"}]}, cloud_cost_jpy=0)
        self.assertTrue(compare(trial, baseline)["recovered"])
        for change in ({"frames": [0, 2, 3]}, {"steps": [0, 3]}, {"config": {"max_steps": 281}},
                       {"predictions": [{}, {}, {}]}, {"frames": [0, 1]}):
            with self.assertRaises(ValueError):
                compare(dict(trial, **change), baseline)
        self.assertFalse(compare(dict(trial, success=False, reason="agent_finished"), baseline)["recovered"])


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.base = dict(mode="smolvla", config={"max_steps": 280}, task="pick", versions={},
                         sources={}, asset_revision="v1", n_action_steps=10, elapsed_seconds=20,
                         steps=[1, 2], frames=[0, 1, 2], success=True, reason="success")
        self.trial = dict(self.base, mode="smolvla_rua", predictions=[{}, {}],
                          recovery={"decisions": []}, cloud_cost_jpy=0)

    def test_success_with_no_intervention_requires_exact_full_trajectory(self):
        result = compare(self.trial, self.base)
        self.assertFalse(result["intervened"] or result["regressed"] or result["recovered"])
        with self.assertRaises(ValueError):
            compare(dict(self.trial, frames=[0, 1, 4]), self.base)
        with self.assertRaises(ValueError):
            compare(dict(self.trial, predictions=[{}]), self.base)

    def test_finish_without_moving_can_lose_a_success(self):
        early = dict(self.trial, predictions=[{}], steps=[1], frames=[0, 1], success=False,
                     reason="agent_finished", recovery={"decisions": [{"tool": "finish"}]})
        result = compare(early, self.base)
        self.assertTrue(result["intervened"] and result["regressed"])
        self.assertEqual(result["rua_steps"], 0)

    def test_intervention_on_success_is_counted_even_if_outcome_unchanged(self):
        trial = dict(self.trial, predictions=[{}], steps=[1, 3], frames=[0, 1, 3],
                     recovery={"decisions": [{"tool": "move"}]})
        result = compare(trial, self.base)
        self.assertTrue(result["intervened"])
        self.assertFalse(result["recovered"] or result["regressed"])

    def test_totals_separate_recovery_regression_and_release(self):
        rows = [dict(state=i, baseline_success=i != 2, success=i != 3, regressed=i == 3,
                     recovered=i == 2, intervened=i in (2, 3), last_20_on_plate=i < 3,
                     baseline_steps=2, vla_steps=1, rua_steps=int(i == 2), decisions=int(i in (2, 3)),
                     vision_calls=int(i == 2), vision_input_tokens=92 if i == 2 else 0,
                     vision_output_tokens=int(i == 2), cloud_cost_jpy=0, baseline_seconds=1, seconds=1)
                for i in range(5)]
        result = summarize(rows)
        self.assertEqual(result["interventions_on_baseline_success"], 1)
        self.assertEqual(result["stable_after_release"], 3)
        self.assertEqual(result["regressed"], 1)
        self.assertEqual(result["recovered"], 1)
        self.assertEqual(result["vision_input_tokens"], 92)
        for invalid in (rows[:-1], rows[1:] + rows[-1:]):
            with self.assertRaises(ValueError):
                summarize(invalid)

    def test_release_check_uses_final_twenty_frames_only(self):
        check = {"on_plate": [False] * 22 + [True] * 20, "last_20_on_plate": True}
        self.assertTrue(release_result(check))
        with self.assertRaises(ValueError):
            release_result(dict(check, on_plate=[True] * 20))
        check["on_plate"][-1] = False
        with self.assertRaises(ValueError):
            release_result(check)
        self.assertFalse(release_result(dict(check, last_20_on_plate=False)))

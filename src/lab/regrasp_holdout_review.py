"""Audit paired #17 records without feeding privileged scene data to the policy."""

import argparse
import csv
import json
from pathlib import Path

import challenge
import holdout
import libero_run as lab
import recovery_suite
import regrasp
import regrasp_holdout as run
import regrasp_review
import smolvla_review


def prior_images():
    """The earlier cookie-box runs cover state 0 (#13) and states 1–10 (#15)."""
    seen = {}
    for name in ("challenge-spatial.csv", "cookie-holdout-01-10.csv"):
        with (lab.ROOT / "experiments" / name).open() as stream:
            for row in csv.DictReader(stream):
                if row.get("task_id", "3") == "3":
                    seen[int(row["state"])] = row["initial_front"]
    if set(seen) != set(range(11)):
        raise ValueError("Missing reference states")
    return set(seen.values())


def release(path, record):
    if not record["success"]:
        return None
    check = json.loads((path / "release/check.json").read_text())
    return recovery_suite.release_result(check)


def baseline_gripper(steps, interrupt):
    """When would the uninterrupted policy next command open, then close?"""
    if interrupt is None:
        return None, None
    remaining = enumerate(steps[interrupt:], start=interrupt + 1)
    opened = next((i for i, step in remaining if step["action"][-1] < 0), None)
    closed = next((i for i, step in remaining if step["action"][-1] > 0), None)
    return opened, closed


def compare(base, hybrid):
    config = base["config"]
    if (base["reason"] not in ("success", "step_limit")
            or len(base["steps"]) > config["max_steps"]
            or (base["reason"] == "step_limit" and len(base["steps"]) != config["max_steps"])
            or base["elapsed_seconds"] > config["timeout_seconds"]):
        raise ValueError("Invalid baseline termination")
    info = hybrid["recovery"]
    if "placement" not in info:
        raise ValueError("Expected RegraspAndPlace")
    row = regrasp_review.compare(base, hybrid)
    if not info["misses"] and (row["baseline_steps"] != row["steps"]
                               or base["reason"] != hybrid["reason"]):
        raise ValueError("Different outcome without intervention")
    before, after = challenge.diagnose(base), challenge.diagnose(hybrid)
    opened, closed = baseline_gripper(base["steps"], row["interrupt_step"])
    placement = info["placement"]
    row.update(initial_front=base["frames"][0]["front"], baseline_reason=base["reason"],
               baseline_stage=before["stage"], hybrid_stage=after["stage"],
               baseline_next_open_step=opened, baseline_reclose_step=closed,
               baseline_lift_step=before["lift_step"], hybrid_lift_step=after["lift_step"],
               baseline_max_lift_m=before["max_lift_m"], hybrid_max_lift_m=after["max_lift_m"],
               intervened=bool(info["misses"]), regressed=base["success"] and not hybrid["success"],
               misses=len(info["misses"]), placement_decisions=len(placement["decisions"])
               + int("initial_decision" in placement), vision_calls=int(placement["vision"] is not None))
    return row


def evaluate_pair(root, meta, state):
    return evaluate_trial(root, run.trial_meta(meta, state))


def evaluate_trial(root, trial, *, controller=regrasp.RegraspAndPlace, extra_metrics=None):
    state = trial["config"]["initial_state_id"]
    paths = [root / mode / f"state-{state}" for mode in holdout.MODES]
    base, hybrid = [holdout.read_trial(path, trial, mode)
                    for path, mode in zip(paths, holdout.MODES, strict=True)]
    regrasp_review.audit(paths[1], hybrid, controller=controller)
    row = compare(base, hybrid)
    if extra_metrics:
        row.update(extra_metrics(base, hybrid))
    row.update(baseline_last_20_on_plate=release(paths[0], base),
               last_20_on_plate=release(paths[1], hybrid))
    for prefix, path, record in zip(("baseline_", ""), paths, (base, hybrid), strict=True):
        video = smolvla_review.video(path, record)
        row.update({prefix + key: value for key, value in video.items()})
    return row


def summarize(rows, *, states=run.STATES, prior=None):
    if [r["state"] for r in rows] != list(states):
        raise ValueError("Expected one pair per state in order")
    images = {r["initial_front"] for r in rows}
    if len(images) != len(states) or images & (prior_images() if prior is None else prior):
        raise ValueError("Duplicate initial image")
    counts = {key: sum(r[key] for r in rows) for key in (
        "baseline_success", "success", "recovered", "regressed", "intervened", "misses",
        "baseline_steps", "steps", "vla_steps", "retreat_steps", "placement_steps",
        "vision_calls", "baseline_cloud_cost_jpy", "cloud_cost_jpy",
    )}
    for key in ("baseline_seconds", "seconds", "extra_seconds"):
        counts[key] = round(sum(r[key] for r in rows), 4)
    counts.update(
        both_failed=sum(not r["baseline_success"] and not r["success"] for r in rows),
        both_succeeded=sum(r["baseline_success"] and r["success"] for r in rows),
        interventions_on_baseline_success=sum(r["baseline_success"] and r["intervened"] for r in rows),
        retries=sum(r["retry_step"] is not None for r in rows),
        retry_lifts=sum(r["retry_lift_step"] is not None for r in rows),
        corrections=sum(r["placement_steps"] > 0 for r in rows),
        baseline_stable_after_release=sum(r["baseline_last_20_on_plate"] is True for r in rows),
        stable_after_release=sum(r["last_20_on_plate"] is True for r in rows),
        stable_recoveries=sum(r["recovered"] and r["last_20_on_plate"] is True for r in rows),
    )
    return counts


def review(root):
    meta = run.protocol()
    if json.loads((root / "protocol.json").read_text()) != meta or list(run.pending(root, meta)):
        raise ValueError("Expected a complete run with the frozen protocol")
    rows = []
    for state in run.STATES:
        row = evaluate_pair(root, meta, state)
        print(state, row["baseline_stage"], row["hybrid_stage"], row["retry_step"])
        rows.append(row)
    write_report(root, meta, rows, summarize(rows))


def write_report(root, meta, rows, totals):
    report = dict(protocol=meta, totals=totals, trials=rows)
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    challenge.write_csv(root, rows)
    template = Path(__file__).with_name("regrasp_compare.html").read_text()
    (root / "compare.html").write_text(
        template.replace("__ROWS__", json.dumps(rows, allow_nan=False).replace("<", r"\u003c"))
    )
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    review(parser.parse_args().directory)

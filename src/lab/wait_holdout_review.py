"""Validate the #19 wait decisions and compare paired rollouts on states 21–30."""

import argparse
import csv
import json
from pathlib import Path

import libero_run as lab
import regrasp_holdout_review as paired
import wait_holdout as run
import wait_regrasp


def prior_images():
    seen = paired.prior_images()
    with (lab.ROOT / "experiments/regrasp-holdout-11-20.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["state"]) for r in rows] != list(range(11, 21)):
        raise ValueError("Missing #17 reference states")
    seen.update(r["initial_front"] for r in rows)
    if len(seen) != 21:
        raise ValueError("Duplicate reference images")
    return seen


def wait_metrics(base, hybrid):
    info = hybrid["recovery"]
    wait = info["wait"]
    first, end = wait["first_miss"], wait["result"]
    detected = first["step"] if first else None
    decision = end["step"] if end else None
    duration = 0
    if detected is not None:
        duration = (decision if decision is not None else len(hybrid["steps"])) - detected
    outcome = end["outcome"] if end else None
    interrupt = info["misses"][0]["step"] if info["misses"] else None
    if (not 0 <= duration <= wait_regrasp.WAIT_LIMIT
            or (interrupt is not None) != (outcome in ("misaligned", "stalled", "second_miss"))
            or (interrupt is not None and decision != interrupt)):
        raise ValueError("Inconsistent wait and intervention")
    # Count baseline commands from the initial detection, even if RUA never took over.
    opened, closed = paired.baseline_gripper(base["steps"], detected)
    # The inherited misses log starts at handoff. Count the original detection
    # exactly once, including when we wait, and exclude a timeout-only handoff.
    misses = int(first is not None) + int(outcome == "second_miss") + len(info["misses"][1:])
    return dict(detected_step=detected, lateral_offset_radii=wait["lateral_offset_radii"],
                wait_steps=duration, wait_outcome=outcome, decision_step=decision, misses=misses,
                reopened_step=wait["opened"], reclosed_step=wait["reclosed"],
                baseline_next_open_step=opened, baseline_reclose_step=closed)


def evaluate_pair(root, meta, state):
    return paired.evaluate_trial(root, run.trial_meta(meta, state),
                                 controller=wait_regrasp.WaitAndPlace, extra_metrics=wait_metrics)


def summarize(rows):
    counts = paired.summarize(rows, states=run.STATES, prior=prior_images())
    counts.update(
        detected=sum(r["detected_step"] is not None for r in rows),
        waited=sum(r["wait_steps"] > 0 for r in rows),
        immediate=sum(r["wait_outcome"] == "misaligned" for r in rows),
        delayed=sum(r["intervened"] and r["wait_steps"] > 0 for r in rows),
        self_grasp=sum(r["wait_outcome"] == "self_grasp" for r in rows),
        skipped=sum(r["detected_step"] is not None and not r["intervened"] for r in rows),
        failures_without_detection=sum(not r["baseline_success"] and r["detected_step"] is None
                                       for r in rows),
    )
    return counts


def review(root):
    meta = run.protocol()
    if json.loads((root / "protocol.json").read_text()) != meta or list(run.pending(root, meta)):
        raise ValueError("Expected a complete run with the frozen wait protocol")
    rows = []
    for state in run.STATES:
        row = evaluate_pair(root, meta, state)
        rows.append(row)
        print(state, row["baseline_stage"], row["hybrid_stage"], row["wait_outcome"])
    paired.write_report(root, meta, rows, summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    review(parser.parse_args().directory)

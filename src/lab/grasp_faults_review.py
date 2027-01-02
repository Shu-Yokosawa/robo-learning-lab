"""Verify paired closed-loop fault trials against the clean #19 recording."""

import argparse
import json
from pathlib import Path

import challenge
import grasp_faults as run
import holdout
import libero_run as lab
import regrasp
import regrasp_holdout_review as paired
import regrasp_review
import smolvla_review
import wait_holdout
import wait_holdout_review
import wait_regrasp


def requested_record(record, *, expected_window=None, allow_early_finish=False):
    """Check the actuator separately, then audit policies against pre-fault requests."""
    first, last = record["window"]
    if expected_window is None:
        expected_window = run.ALL_WINDOWS[record["fault"]]
    minimum = first if allow_early_finish and record.get("reason") == "agent_finished" else last
    if record["window"] != expected_window or len(record["steps"]) < minimum:
        raise ValueError("Incorrect or incomplete fault window")
    steps = []
    for i, step in enumerate(record["steps"], 1):
        request = step["requested"]
        if (not lab.valid_action(request) or not lab.valid_action(step["action"])
                or run.actuate(request, record["fault"], i, window=expected_window) != step["action"]):
            raise ValueError(f"Unexpected actuation at {i}")
        steps.append(dict(step, action=request))
    if record["steps"][first - 1]["action"] == steps[first - 1]["action"]:
        raise ValueError("Fault did not change the first command")
    return dict(record, steps=steps)


def match_clean(clean, trial):
    n = trial["window"][0] - 1
    for key in ("config", "task", "fps", "sources", "versions", "asset_revision", "n_action_steps"):
        if clean[key] != trial[key]:
            raise ValueError(f"Different {key}")
    if (trial["frames"][:n + 1] != clean["frames"][:n + 1]
            or [s["action"] for s in trial["steps"][:n]] != [s["action"] for s in clean["steps"][:n]]
            or [p["raw"] for p in trial["predictions"][:n + 1]]
            != [p["raw"] for p in clean["predictions"][:n + 1]]):
        raise ValueError("Diverged from clean state 21 before fault")


def gap(frame):
    return abs(frame["state"][6] - frame["state"][7])


def grasp_timing(record, close):
    """Separate the initial close from any subsequent attempt by SmolVLA."""
    opened, reclosed = paired.baseline_gripper(record["steps"], close)
    # Gripper travel can continue briefly after a reversal of the command.
    frames = record["frames"][close:reclosed] if close is not None else []
    minimum = min(map(gap, frames), default=None)
    return dict(first_open_after_close=opened, next_close_step=reclosed,
                first_min_gap_m=None if minimum is None else round(minimum, 6))


def evaluate(path, record, base, clean):
    match_clean(clean, record)
    requested = requested_record(record)
    first, last = record["window"]
    if (record["steps"][:last] != base["steps"][:last]
            or record["frames"][:last + 1] != base["frames"][:last + 1]):
        raise ValueError("Different exposure across policies")
    policy = record["policy"]
    interrupt = detected = retry = outcome = None
    waited = retreat = placement = 0
    if policy == "smolvla":
        smolvla_review.metrics(requested)
        config = record["config"]
        if (record["reason"] not in ("success", "step_limit")
                or (not record["success"] and len(record["steps"]) != config["max_steps"])
                or len(record["steps"]) > config["max_steps"]
                or record["elapsed_seconds"] > config["timeout_seconds"]):
            raise ValueError("Invalid baseline termination")
    else:
        selective = policy == "selective"
        controller = wait_regrasp.WaitAndPlace if selective else regrasp.RegraspAndPlace
        regrasp_review.audit(path, requested, controller=controller)
        # Same deterministic actuator plus identical inputs implies identical applied
        # commands until takeover. Compare all raw outputs and observations as well.
        pair = paired.compare(requested_record(base), requested)
        interrupt = detected = pair["interrupt_step"]
        if interrupt is not None and interrupt < last:
            raise ValueError("Intervention during fault")
        retry = pair["retry_step"]
        retreat, placement = pair["retreat_steps"], pair["placement_steps"]
        if selective:
            wait = wait_holdout_review.wait_metrics(base, record)
            detected, waited, outcome = wait["detected_step"], wait["wait_steps"], wait["wait_outcome"]
    frames = record["frames"]
    stable = paired.release(path, record)
    changed = sum(s["action"] != s["requested"] for s in record["steps"])
    row = dict(fault=record["fault"], policy=policy, state=run.STATE, first=first, last=last,
               changed_steps=changed, success=record["success"], reason=record["reason"],
               recovered=not base["success"] and record["success"],
               regressed=base["success"] and not record["success"],
               last_20_on_plate=stable, steps=len(record["steps"]),
               seconds=record["elapsed_seconds"], cloud_cost_jpy=record["cloud_cost_jpy"],
               detected_step=detected, wait_steps=waited, wait_outcome=outcome,
               interrupt_step=interrupt, retreat_steps=retreat, retry_step=retry,
               placement_steps=placement, vla_steps=len(record["predictions"]),
               y_change_m=round(frames[last]["eef_position"][1] - clean["frames"][last]["eef_position"][1], 6),
               z_change_m=round(frames[last]["eef_position"][2] - clean["frames"][last]["eef_position"][2], 6),
               gap_before_m=round(gap(frames[first - 1]), 6), gap_end_m=round(gap(frames[last]), 6),
               clean_gap_end_m=round(gap(clean["frames"][last]), 6))
    # All diagnosis fields refer to the actions actually applied, not the requests.
    row.update(challenge.diagnose(record))
    row.update(grasp_timing(record, row["close_step"]))
    row.update(smolvla_review.video(path, record))
    return row


def summarize(rows, windows=run.WINDOWS):
    if [(r["fault"], r["policy"]) for r in rows] != [
            (f, p) for f in windows for p in run.POLICIES]:
        raise ValueError("Expected one trial per fault and policy")
    totals = {}
    for policy in run.POLICIES:
        group = [r for r in rows if r["policy"] == policy]
        totals[policy] = dict(
            successes=sum(r["success"] for r in group),
            stable=sum(r["last_20_on_plate"] is True for r in group),
            interventions=sum(r["interrupt_step"] is not None for r in group),
            recovered=sum(r["recovered"] for r in group),
            regressed=sum(r["regressed"] for r in group),
            steps=sum(r["steps"] for r in group),
            seconds=round(sum(r["seconds"] for r in group), 4),
            cloud_cost_jpy=sum(r["cloud_cost_jpy"] for r in group))
    return totals


def review(root, reference, height=False):
    meta = run.protocol(height)
    if json.loads((root / "protocol.json").read_text()) != meta:
        raise ValueError("Fault protocol mismatch")
    trial = wait_holdout.trial_meta(wait_holdout.protocol(), run.STATE)
    clean = holdout.read_trial(reference / "smolvla" / f"state-{run.STATE}", trial, "smolvla")
    diagnosis = challenge.diagnose(clean)
    if (not smolvla_review.metrics(clean)["success"] or len(clean["steps"]) != 87
            or diagnosis["close_step"] != 42 or diagnosis["lift_step"] != 55):
        raise ValueError("Unexpected #19 reference")
    rows = []
    for path, trial in run.trials(root, meta):
        record = run.read(path, trial)
        if trial["policy"] == "smolvla":
            base = record
        row = evaluate(path, record, base, clean)
        rows.append(row)
        print(row["fault"], row["policy"], row["stage"], row["wait_outcome"], row["steps"])
    report = dict(protocol=meta, totals=summarize(rows, meta["windows"]), trials=rows)
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    challenge.write_csv(root, rows)
    template = Path(__file__).with_name("grasp_compare.html").read_text()
    (root / "compare.html").write_text(
        template.replace("__ROWS__", json.dumps(rows, allow_nan=False).replace("<", r"\u003c"))
    )
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--height", action="store_true")
    args = parser.parse_args()
    review(args.directory, args.reference, args.height)

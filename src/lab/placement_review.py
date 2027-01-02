"""Audit the #26 grasp prefix, approach actions, release gates and withdrawal."""

import argparse
import json
import math
from pathlib import Path

import approach_holdout
import approach_holdout_review as prior
import approach_review
import challenge
import grasp_faults
import grasp_faults_review
import placement_refine as run
import regrasp_review
import rim_assist
import rim_review
import smolvla_review


def compare(base, record):
    rim_review.match_prefix(base, record)
    info = record["recovery"]
    rim = info["rim"]
    placement = info["placement"]
    if (base["success"] or rim != base["recovery"]["rim"] or rim["transport"] is None
            or "approach_step" not in placement):
        raise ValueError("Expected a matching grasp and an approach after transport")
    start = info["retry_step"] + placement["approach_step"]
    count = start - len(info["decisions"]) - sum(len(t) for t in rim["phases"].values())
    if (start < rim["transport"] or base["steps"][:start] != record["steps"][:start]
            or base["frames"][:start+1] != record["frames"][:start+1]
            or len(record["predictions"]) != count
            or [p["raw"] for p in base["predictions"][:count]] != [p["raw"] for p in record["predictions"]]):
        raise ValueError("Diverged before placement correction")
    lift = challenge.diagnose(base)["lift_step"]
    before, after = [prior.stages(d, lift) for d in (base, record)]
    if after["sustained_relift"] is None or before["sustained_relift"] != after["sustained_relift"]:
        raise ValueError("Different sustained grip")
    row = dict(state=record["config"]["initial_state_id"], begin_after=start,
               transport_after=rim["transport"])
    for k in ("reason", "steps", "seconds", "success", "closest_xy_m", "release_request"):
        row["baseline_" + k] = before[k]
    row.update(after)
    row.update(check_actions(record, start))
    return row


def check_actions(record, start):
    info = record["recovery"]
    placement = info["placement"]
    release = placement["release_step"]
    end = len(record["steps"]) if release is None else info["retry_step"] + release
    moves = record["steps"][start:end]
    opened = record["steps"][end:]
    if (not 1 <= len(moves) <= 10 or len(opened) > 10
            or any(step["action"][-1] <= 0 for step in moves)
            or any(step["action"][-1] >= 0 for step in opened)):
        raise ValueError("Invalid placement actions")
    samples = placement["tracking"]
    final = samples[-1]
    dx, dy, dz = final["error_m"]
    if release is not None and (not opened or not final["measured"] or release != final["step"]
                                or not (math.hypot(dx, dy) <= 0.009 and abs(dz) <= 0.008)):
        raise ValueError("Unsafe or unconfirmed release")
    frame = record["frames"][end]
    return dict(alignment_steps=len(moves), open_steps=len(opened), first_source=samples[0]["source"],
                wide_only=sum(s["source"] == "wide" for s in samples),
                last_xy_error_m=round(math.hypot(dx, dy), 6), last_z_error_m=round(dz, 6),
                before_open_xy_m=round(math.dist(frame["bowl"][:2], frame["plate"][:2]), 6)
                if opened else None)


def evaluate(root, reference, state, meta):
    baseline, path = (p / f"state-{state}" for p in (reference, root))
    old = approach_holdout.trial_meta(rim_assist.protocol(), state)
    base = grasp_faults.read(baseline, old)
    record = grasp_faults.read(path, approach_holdout.trial_meta(meta, state))
    factory = run.FACTORIES[trial_name(meta)]
    for directory, trial, controller in ((baseline, base, rim_assist.RimAssist), (path, record, factory)):
        requested = grasp_faults_review.requested_record(trial, expected_window=old["window"])
        regrasp_review.audit(directory, requested, controller=controller)
    row = compare(base, record)
    row.update(approach_review.release_metrics(path, record))
    row.update(smolvla_review.video(path, record))
    return row


def trial_name(meta):
    # The first two recorded protocols predate the lateral handoff condition.
    if "wait_for_lateral" in meta:
        return "final"
    return "early" if "join_radius_px" in meta else "initial"


def review(root, reference):
    meta = json.loads((root / "protocol.json").read_text())
    if meta != run.protocol(trial=trial_name(meta)):
        raise ValueError("Different placement protocol")
    rows = []
    for state in run.STATES:
        row = evaluate(root, reference, state, meta)
        rows.append(row)
        print(state, row["first_source"], row["reason"], row["last_20_on_plate"])
    rim_review.write_report(root, reference, meta, rows, refine=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    review(args.directory, args.reference)

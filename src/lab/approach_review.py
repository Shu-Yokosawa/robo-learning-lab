"""Compare the pre-release intervention to #22 and verify post-release stability."""

import argparse
import json
import math
from pathlib import Path

import approach_release
import challenge
import drop_recovery
import drop_review
import grasp_faults
import grasp_faults_review
import regrasp_holdout_review as paired
import regrasp_review
import smolvla_review


def compare(base, record):
    info = record["recovery"]
    placement = info["placement"]
    retry = info["retry_step"]
    if retry is None or "approach_step" not in placement:
        raise ValueError("No approach after drop recovery")
    start = retry + placement["approach_step"]
    n = start - len(info["decisions"])
    if (any(base[k] != record[k] for k in ("config", "task", "sources", "versions",
                                          "asset_revision", "n_action_steps", "fps"))
            or any(base["recovery"][k] != info[k] for k in ("retry_step", "decisions", "drop"))
            or base["frames"][:start + 1] != record["frames"][:start + 1]
            or base["steps"][:start] != record["steps"][:start]
            or len(record["predictions"]) != n
            or [p["raw"] for p in base["predictions"][:n]] != [p["raw"] for p in record["predictions"]]):
        raise ValueError("Diverged before approach")
    if base["success"] or base["reason"] != "step_limit" or len(base["steps"]) != 280:
        raise ValueError("Expected the #22 failure")
    frames = record["frames"]
    lift = next((i for i in range(retry, start + 1)
                 if frames[i]["bowl"][2] >= frames[retry]["bowl"][2] + 0.02
                 and math.dist(frames[i]["bowl"], frames[i]["eef_position"]) <= 0.10), None)
    if lift is None:
        raise ValueError("No confirmed lift before approach")
    transport = drop_review.transport(record, lift)
    opened = transport["release_request"]
    expected = placement["release_step"]
    if opened != (retry + expected + 1 if expected is not None else None):
        raise ValueError("Release step mismatch")

    def distance(trial, i):
        frame = trial["frames"][i]
        return round(math.dist(frame["bowl"][:2], frame["plate"][:2]), 6)

    return dict(state=record["config"]["initial_state_id"], retry_step=retry, lift_step=lift,
                approach_after=start, initial_xy_m=distance(record, start),
                before_open_xy_m=distance(record, opened - 1) if opened else None,
                **transport, final_xy_m=distance(record, -1), baseline_final_xy_m=distance(base, -1),
                baseline_steps=len(base["steps"]), baseline_success=base["success"],
                steps=len(record["steps"]),
                vla_steps=n, alignment_steps=(opened - 1 if opened else len(record["steps"])) - start,
                open_steps=len(record["steps"]) + 1 - opened if opened else 0,
                success=record["success"], reason=record["reason"],
                baseline_seconds=base["elapsed_seconds"], seconds=record["elapsed_seconds"],
                cloud_cost_jpy=record["cloud_cost_jpy"])


def review(path, reference):
    base = grasp_faults.read(reference, drop_recovery.trial_meta())
    record = grasp_faults.read(path, approach_release.trial_meta())
    for directory, trial, controller in ((reference, base, drop_recovery.DropRecovery),
                                          (path, record, approach_release.ApproachRelease)):
        requested = grasp_faults_review.requested_record(trial)
        regrasp_review.audit(directory, requested, controller=controller)
    row = compare(base, record)
    row.update(release_metrics(path, record))
    row.update(smolvla_review.video(path, record))
    challenge.write_csv(path, [row])
    print(json.dumps(row, indent=2, allow_nan=False))


def release_metrics(path, record):
    stable = paired.release(path, record)
    row = dict(last_20_on_plate=stable, on_plate_count=None, release_gap_m=None, hand_rise_m=None)
    if record["success"]:
        check = json.loads((path / "release/check.json").read_text())
        if len(check["frames"]) != 42:
            raise ValueError("Incomplete withdrawal recording")
        last = check["frames"][-1]["state"]
        rise = last[2] - record["frames"][-1]["state"][2]
        gap = abs(last[6] - last[7])
        if gap < 0.065 or rise < 0.05:
            raise ValueError("Incomplete opening or withdrawal")
        for _ in smolvla_review.images(path / "release", check["frames"]):
            pass
        row.update(on_plate_count=sum(check["on_plate"]),
                   release_gap_m=round(gap, 6), hand_rise_m=round(rise, 6))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    review(args.directory, args.reference)

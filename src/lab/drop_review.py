"""Audit #22 and screen the drop detector separately on recorded observations."""

import argparse
import json
import math
from pathlib import Path

import challenge
import drop_recovery as drop
import grasp_faults
import grasp_faults_review as faults
import holdout
import regrasp_holdout_review as paired
import regrasp_review
import smolvla_review
import wait_holdout


def screen(path, condition, state, *, intended_open=False):
    record = json.loads((path / "result.json").read_text())
    config = record["config"]
    if (record["mode"] != "smolvla" or config["initial_state_id"] != state
            or config["task_id"] != 3 or record.get("fault", "clean") != condition):
        raise ValueError(f"Unexpected control: {path}")
    if condition != "clean":
        faults.requested_record(record)
    monitor = drop.DropMonitor()
    steps = record["steps"]
    detected = None
    for i, view in enumerate(regrasp_review.observations(path, record, len(steps) + 1)):
        prior = steps[i - 1] if i else None
        key = "action" if intended_open or condition == "clean" else "requested"
        view["last_grip_request"] = prior[key][-1] if prior else None
        if monitor.observe(view, i):
            detected = i
            break
    # The post-score check is a separate sequence of 42 explicit open commands.
    release = path / "release"
    if record["success"]:
        paired.release(path, record)
        check = json.loads((release / "check.json").read_text())
        check["task"] = record["task"]
        for j, view in enumerate(regrasp_review.observations(release, check, 42), 1):
            view["last_grip_request"] = -1
            if monitor.observe(view, len(steps) + j):
                detected = len(steps) + j
                break
    return dict(condition="commanded_open" if intended_open else condition, state=state,
                success=record["success"], origin_found=monitor.origin is not None,
                held_step=monitor.held, planned_release=monitor.release, detected=detected)


def controls(roots, faults_root, wait, output):
    cookie, regrasp, height = roots
    rows = []
    for i in range(1, 31):
        root = (cookie, regrasp, wait)[(i - 1) // 10]
        rows.append(screen(root / "smolvla" / f"state-{i}", "clean", i))
    for name in ("shift", "delay", "height"):
        root = height if name == "height" else faults_root
        rows.append(screen(root / name / "smolvla", name, grasp_faults.STATE))
    path = faults_root / "open/smolvla"
    rows.append(screen(path, "open", grasp_faults.STATE))
    rows.append(screen(path, "open", grasp_faults.STATE, intended_open=True))
    output.mkdir(exist_ok=True)
    challenge.write_csv(output, rows)
    for name, group in (("clean", rows[:30]), ("other faults", rows[30:33]),
                        ("open", rows[33:34]), ("commanded_open", rows[34:])):
        print(name, len(group), {key: sum(r[key] is not None for r in group)
              for key in ("held_step", "planned_release", "detected")})


def transport(record, lift):
    """Only the offline reviewer can see bowl and plate coordinates."""
    if lift is None:
        return dict(closest_step=None, closest_xy_m=None, release_request=None)
    frames = record["frames"]
    distances = [math.dist(f["bowl"][:2], f["plate"][:2]) for f in frames[lift:]]
    opened = next((i for i, s in enumerate(record["steps"][lift:], lift + 1)
                   if s["requested"][-1] < 0), None)
    return dict(closest_step=lift + distances.index(min(distances)),
                closest_xy_m=round(min(distances), 6), release_request=opened)


def review(root, reference, wait):
    trial = wait_holdout.trial_meta(wait_holdout.protocol(), grasp_faults.STATE)
    clean = holdout.read_trial(wait / "smolvla/state-21", trial, "smolvla")
    meta = dict(grasp_faults.protocol(), policy="smolvla", fault="open",
                window=grasp_faults.WINDOWS["open"])
    base = grasp_faults.read(reference / "open/smolvla", meta)
    previous = grasp_faults.read(reference / "open/selective", dict(meta, policy="selective"))
    if (previous["steps"] != base["steps"] or previous["frames"] != base["frames"]
            or previous["recovery"]["misses"]):
        raise ValueError("Expected the unchanged #20 selective baseline")
    record = grasp_faults.read(root, drop.trial_meta())
    faults.match_clean(clean, record)
    requested = faults.requested_record(record)
    regrasp_review.audit(root, requested, controller=drop.DropRecovery)
    row = paired.compare(faults.requested_record(base), requested)
    info = record["recovery"]["drop"]
    n = row["interrupt_step"]
    if n is not None and (n < meta["window"][1] or record["steps"][:n] != base["steps"][:n]):
        raise ValueError("Unequal fault exposure")
    row.update(held_step=info["held"], first_signal=next((o["step"] for o in info["observations"]), None),
               last_20_on_plate=paired.release(root, record))
    row.update(transport(record, row["retry_lift_step"]))
    row.update(smolvla_review.video(root, record))
    challenge.write_csv(root, [row])
    print(json.dumps(row, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("wait", type=Path)
    parser.add_argument("--controls", nargs=3, type=Path, metavar=("COOKIE", "REGRASP", "HEIGHT"))
    args = parser.parse_args()
    review(args.directory, args.reference, args.wait)
    if args.controls:
        controls(args.controls, args.reference, args.wait, args.directory / "controls")

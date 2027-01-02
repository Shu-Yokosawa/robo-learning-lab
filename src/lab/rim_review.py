"""Audit the single retry and compare sustained holding to #24."""

import argparse
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

import approach_holdout
import approach_holdout_review as prior
import approach_release
import approach_review
import challenge
import grasp_faults
import grasp_faults_review
import regrasp_review
import rim_assist
import smolvla_review


def match_prefix(base, record):
    info = record["recovery"]
    start = info["rim"]["begin"]
    if start is None or info["retry_step"] is None or start <= info["retry_step"]:
        raise ValueError("Missing intervention after retry")
    n = start - len(info["decisions"])
    if (any(base[k] != record[k] for k in ("config", "task", "sources", "asset_revision", "fps",
                                          "versions", "n_action_steps", "fault", "window"))
            or any(base["recovery"][k] != info[k] for k in ("drop", "decisions", "retry_step"))
            or base["frames"][:start + 1] != record["frames"][:start + 1]
            or base["steps"][:start] != record["steps"][:start]
            or len(record["predictions"]) < n
            or [p["raw"] for p in base["predictions"][:n]]
            != [p["raw"] for p in record["predictions"][:n]]):
        raise ValueError("Diverged before rim alignment")
    return start


def transport_check(path, record, start):
    """Measure grip-side visibility near the plate, outside the live controller."""
    from PIL import Image
    import numpy as np

    near = visible = 0
    if start is not None:
        for i in range(start, len(record["steps"])):
            frame = record["frames"][i]
            if math.dist(frame["bowl"][:2], frame["plate"][:2]) > 0.08:
                continue
            near += 1
            with Image.open(path / f"wrist-{i:03d}.png") as image:
                visible += int(approach_release.grip_side(np.asarray(image)) is not None)
    return dict(near_frames=near, known_side_frames=visible)


def evaluate(root, reference, state, meta):
    name = f"state-{state}"
    baseline, path = reference / name, root / name
    old = approach_holdout.trial_meta(approach_holdout.protocol(), state)
    base = grasp_faults.read(baseline, old)
    record = grasp_faults.read(path, approach_holdout.trial_meta(meta, state))
    for directory, trial, controller in ((baseline, base, approach_release.ApproachRelease),
                                          (path, record, rim_assist.RimAssist)):
        requested = grasp_faults_review.requested_record(trial, expected_window=old["window"])
        regrasp_review.audit(directory, requested, controller=controller)
    start = match_prefix(base, record)
    lift = challenge.diagnose(base)["lift_step"]
    before, after = [prior.stages(d, lift) for d in (base, record)]
    if (base["success"] or before["physical_loss"] is None
            or before["physical_loss"] != after["physical_loss"]):
        raise ValueError("Expected matching drops and unsuccessful #24 trial")
    rim = record["recovery"]["rim"]
    samples = rim["samples"]
    tracking = record["recovery"]["placement"]["tracking"]
    rise = None
    if rim["transport"] is not None:
        frames = record["frames"]
        rise = frames[rim["transport"]]["bowl"][2] - frames[samples[-1]["step"]]["bowl"][2]
    row = dict(state=state, begin_after=start, transport_after=rim["transport"], stop=rim["stop"],
               lift_at_transport_m=round(rise, 6) if rise is not None else None,
               last_height_error_m=round(tracking[-1]["error_m"][2], 6)
               if tracking and "error_m" in tracking[-1] else None,
               rim_steps=sum(len(trace) for trace in rim["phases"].values()))
    for prefix, obs in (("initial", samples[0]), ("last", samples[-1])):
        for k, axis in enumerate(("left", "top")):
            row[f"{prefix}_{axis}_px"] = None if obs["point"] is None else round(obs["point"][k], 2)
    for k in ("relift", "sustained_relift", "success", "plate_shift_m", "reason", "steps", "seconds"):
        row["baseline_" + k] = before[k]
    row.update(after)
    row.update(transport_check(path, record, rim["transport"]))
    row.update(approach_review.release_metrics(path, record))
    row.update(smolvla_review.video(path, record))
    return row


def review(root, reference):
    meta = rim_assist.protocol()
    if meta != json.loads((root / "protocol.json").read_text()):
        raise ValueError("Different rim protocol")
    rows = []
    for state in rim_assist.STATES:
        row = evaluate(root, reference, state, meta)
        rows.append(row)
        print(state, row["sustained_relift"], row["reason"], row["last_20_on_plate"])
    write_report(root, reference, meta, rows)


def write_report(root, reference, meta, rows, *, refine=False):
    totals = dict(held=sum(r["sustained_relift"] is not None for r in rows),
                  successes=sum(r["success"] for r in rows),
                  stable=sum(r["last_20_on_plate"] is True for r in rows),
                  seconds=round(sum(r["seconds"] for r in rows), 4),
                  cloud_cost_jpy=sum(r["cloud_cost_jpy"] for r in rows))
    report = dict(protocol=meta, totals=totals, trials=rows)
    (root / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    challenge.write_csv(root, rows)
    relative = quote(Path(os.path.relpath(reference, root)).as_posix())
    display = [dict(r, referencePath=relative, recovered=r["success"], refine=refine) for r in rows]
    template = Path(__file__).with_name("regrasp_compare.html").read_text()
    (root / "compare.html").write_text(template.replace(
        "__ROWS__", json.dumps(display, allow_nan=False).replace("<", r"\u003c")))
    print(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    review(args.directory, args.reference)

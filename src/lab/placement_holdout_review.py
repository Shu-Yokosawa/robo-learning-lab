"""Verify the two #27 runs per state and count recoveries only after physical loss."""

import argparse
import json
import math
from pathlib import Path

import approach_holdout_review as previous
import approach_review
import challenge
import drop_recovery
import grasp_faults
import placement_holdout as run
import placement_refine
import placement_review
import regrasp_review
import smolvla_review
import wait_regrasp


def requests(record):
    """Reconstruct command history including any truncated disturbance."""
    result = []
    for i, step in enumerate(record["steps"], 1):
        command = step["requested"]
        expected = grasp_faults.actuate(command, record["fault"], i, window=record["window"])
        if (not run.lab.valid_action(command) or expected != step["action"]
                or (record["fault"] == "none" and command != step["action"])):
            raise ValueError(f"Unexpected actuator output at {i}")
        result.append(dict(step, action=command))
    return dict(record, steps=result)


def match(clean, disturbed):
    first, last = disturbed["window"]
    lift = challenge.diagnose(clean)["lift_step"]
    if (lift is None or first != lift + 5 or last != first + 7
            or any(disturbed[key] != clean[key] for key in
                   ("config", "task", "fps", "sources", "versions", "asset_revision", "n_action_steps"))
            or min(len(d["steps"]) for d in (clean, disturbed)) < first
            or clean["frames"][:first] != disturbed["frames"][:first]
            or clean["steps"][:first-1] != disturbed["steps"][:first-1]
            or clean["steps"][first-1]["requested"] != disturbed["steps"][first-1]["requested"]):
        raise ValueError("Different observations or requests before disturbance")
    # In the event of an initial miss, the retreat precedes the first lift.
    # The actual lift can also occur during the placement controller.
    retry = clean["recovery"]["retry_step"]
    retreat = len(clean["recovery"]["decisions"]) if retry is not None and retry < first else 0
    count = min(first - retreat, len(clean["predictions"]))
    if ([p["raw"] for p in clean["predictions"][:count]]
            != [p["raw"] for p in disturbed["predictions"][:count]]):
        raise ValueError("Different model outputs before disturbance")
    return lift


def verify(path, record):
    requested = requests(record)
    regrasp_review.audit(path, requested, controller=placement_refine.RefinedPlacement)
    row = approach_review.release_metrics(path, record)
    row.update(smolvla_review.video(path, record))
    return row


def clean_metrics(path, clean):
    info = clean["recovery"]
    metrics = verify(path, clean)
    detected = any(m.get("cause") == "drop" for m in info["misses"])
    if not detected:
        # Replay the pre-drop controller with the very same images and model
        # outputs. Drop and rim diagnostics do not exist in that controller.
        prior = {k: v for k, v in info.items() if k not in ("drop", "rim")}
        regrasp_review.audit(path, dict(clean, recovery=prior), controller=wait_regrasp.WaitAndPlace)
    return dict(state=clean["config"]["initial_state_id"], initial_front=clean["frames"][0]["front"],
                first_lift=challenge.diagnose(clean)["lift_step"], retry=info["retry_step"],
                detected_drop=detected, matched_selective=True if not detected else None,
                success=clean["success"], reason=clean["reason"], steps=len(clean["steps"]),
                seconds=clean["elapsed_seconds"], cloud_cost_jpy=clean["cloud_cost_jpy"], **metrics)


def front_stability(path, loss, last):
    """Offline only. Check the front image even after a commanded opening."""
    import numpy as np
    from PIL import Image

    centers = []
    for step in range(loss, last + 1):
        with Image.open(path / f"front-{step:03d}.png") as image:
            center = drop_recovery.bowl_center(np.asarray(image))
        if center is None:
            centers.clear()
            continue
        centers.append(center)
        recent = centers[-4:]
        if len(recent) == 4 and max(math.dist(a, b) for a in recent for b in recent) <= 2.5:
            return step
    return None


def disturbed_metrics(path, clean, record):
    lift = match(clean, record)
    metrics = verify(path, record)
    info = record["recovery"]
    rim = info["rim"]
    row = dict(state=record["config"]["initial_state_id"], initial_front=record["frames"][0]["front"],
               clean_success=clean["success"], rim_after=rim["begin"], rim_stop=rim["stop"],
               transport_after=rim["transport"], **previous.stages(record, lift), **metrics)
    row.update(previous.screen_monitor(path, record))
    loss = row["physical_loss"]
    until = min(row["steps"], row["last"] + 8)
    row["front_stable_step"] = front_stability(path, loss, until) if loss is not None else None
    keys = ("alignment_steps", "open_steps", "first_source", "wide_only",
            "last_xy_error_m", "last_z_error_m", "before_open_xy_m")
    row.update(dict.fromkeys(keys))
    if row["approach_after"] is not None:
        row.update(placement_review.check_actions(record, row["approach_after"]))
    return row


def summarize(clean, rows):
    if ([r["state"] for r in clean] != list(run.STATES)
            or len({r["initial_front"] for r in clean}) != len(run.STATES)):
        raise ValueError("Expected ten distinct clean configurations")
    eligible = [r["state"] for r in clean if r["eligible"]]
    totals = previous.summarize(rows, states=eligible)
    totals["clean"] = dict(trials=len(clean), successes=sum(r["success"] for r in clean),
                           stable=sum(r["last_20_on_plate"] is True for r in clean),
                           matched_selective=sum(r["matched_selective"] is True for r in clean),
                           skipped=[r["state"] for r in clean if not r["eligible"]],
                           seconds=round(sum(r["seconds"] for r in clean), 4),
                           steps=sum(r["steps"] for r in clean),
                           cloud_cost_jpy=sum(r["cloud_cost_jpy"] for r in clean))
    return totals


def review(root):
    meta = run.protocol()
    if json.loads((root / "protocol.json").read_text()) != meta:
        raise ValueError("Holdout protocol mismatch")
    clean_rows, rows = [], []
    for path, trial in run.pairs(root, meta):
        record = grasp_faults.read(path, trial)
        if trial["fault"] == "none":
            clean = record
            row = clean_metrics(path, clean)
            row["eligible"] = run.trial_meta(meta, row["state"], clean) is not None
            clean_rows.append(row)
        else:
            row = disturbed_metrics(path, clean, record)
            row.update(clean_steps=len(clean["steps"]), clean_stable=clean_rows[-1]["last_20_on_plate"])
            rows.append(row)
        print(path, row["reason"], row["last_20_on_plate"])
    totals = summarize(clean_rows, rows)
    report = dict(protocol=meta, totals=totals, clean=clean_rows, trials=rows)
    (root / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    challenge.write_csv(root / "clean", clean_rows)
    if rows:
        challenge.write_csv(root, rows)
        template = Path(__file__).with_name("approach_grid.html").read_text()
        (root / "compare.html").write_text(template.replace(
            "__ROWS__", json.dumps(rows, allow_nan=False).replace("<", r"\u003c")))
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    review(parser.parse_args().directory)

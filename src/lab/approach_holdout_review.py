"""Audit transport faults independently of RUA's drop and placement decisions."""

import argparse
import json
import math
from pathlib import Path

import approach_holdout as run
import approach_release
import approach_review
import challenge
import drop_recovery
import drop_review
import grasp_faults
import grasp_faults_review as faults
import holdout
import regrasp_review
import smolvla_review
import wait_holdout


def match_reference(clean, record):
    """Account for a retreat in #19 before the drop, notably in state 25."""
    first, last = record["window"]
    lift = challenge.diagnose(clean)["lift_step"]
    if lift is None or first != lift + 5 or last != lift + 12 or not clean["success"]:
        raise ValueError("Expected eight forced openings five steps after the #19 lift")
    if any(record[k] != clean[k] for k in
           ("config", "task", "fps", "sources", "versions", "asset_revision", "n_action_steps")):
        raise ValueError("Different clean reference")
    if (record["frames"][:first] != clean["frames"][:first]
            or [s["requested"] for s in record["steps"][:first]]
            != [s["action"] for s in clean["steps"][:first]]):
        raise ValueError("Diverged before opening")
    retreat = len(clean["recovery"]["decisions"])
    if retreat and clean["recovery"]["retry_step"] >= first:
        raise ValueError("Reference retreat overlaps the fault")
    n = first - retreat
    if ([p["raw"] for p in record["predictions"][:n]]
            != [p["raw"] for p in clean["predictions"][:n]]):
        raise ValueError("Different pre-fault VLA outputs")
    return lift


def loss_step(frames, lift, window):
    """The #20 physical loss indicator, restricted to the disturbance and its aftermath."""
    first, last = window
    peak = frames[lift]["bowl"][2]
    for i in range(lift, min(len(frames), last + 5)):
        f = frames[i]
        peak = max(peak, f["bowl"][2])
        if peak - f["bowl"][2] >= 0.04 and math.dist(f["bowl"], f["eef_position"]) > 0.12:
            if i < first:
                raise ValueError("Loss before disturbance")
            return i
    return None


def relift_step(record, loss, *, consecutive=1):
    """Count a physical re-lift even if SmolVLA recovered without a RUA reset."""
    if loss is None:
        return None
    frames = record["frames"]
    start = max(loss, record["window"][1])
    if start >= len(frames) - 1:
        return None
    low = frames[start]["bowl"][2]
    streak = 0
    for i in range(start + 1, len(frames)):
        f = frames[i]
        low = min(low, f["bowl"][2])
        if (record["steps"][i - 1]["action"][-1] > 0 and faults.gap(f) < 0.016
                and f["bowl"][2] >= low + 0.02 and math.dist(f["bowl"], f["eef_position"]) <= 0.10):
            streak += 1
            if streak == consecutive:
                return i - streak + 1
        else:
            streak = 0
    return None


def stages(record, lift):
    first, last = record["window"]
    info = record["recovery"]
    drop = info["drop"]
    placed = info["placement"]
    loss = loss_step(record["frames"], lift, record["window"])
    detected = next((m["step"] for m in info["misses"] if m.get("cause") == "drop"), None)
    retry = info["retry_step"]
    relift = relift_step(record, loss)
    approach = placed.get("approach_step")
    plates = [f["plate"][:2] for f in record["frames"]]
    return dict(first=first, last=last, applied_until=min(last, len(record["steps"])), first_lift=lift,
                forced_changes=sum(s["requested"] != s["action"] for s in record["steps"]),
                physical_loss=loss, held=drop["held"], planned_release=drop["planned_release"],
                origin_found=drop["origin"] is not None,
                wait_outcome=(info["wait"]["result"] or {}).get("outcome"),
                prior_retry=retry if retry is not None and retry < first else None,
                detected=detected, drop_retry=retry if detected is not None else None,
                relift=relift, sustained_relift=relift_step(record, loss, consecutive=5),
                plate_shift_m=round(max(math.dist(plates[0], p) for p in plates), 6),
                approach_after=retry + approach if approach is not None else None,
                **drop_review.transport(record, relift),
                vla_steps=len(record["predictions"]), rua_steps=len(record["steps"]) - len(record["predictions"]),
                success=record["success"], reason=record["reason"], steps=len(record["steps"]),
                seconds=record["elapsed_seconds"], cloud_cost_jpy=record["cloud_cost_jpy"])


def screen_monitor(path, record):
    """Diagnostic replay without the initial-miss gate. Never send an action."""
    monitor = drop_recovery.DropMonitor()
    steps = record["steps"]
    longest = 0
    for i, view in enumerate(regrasp_review.observations(path, record, len(steps) + 1)):
        view["last_grip_request"] = steps[i - 1]["requested"][-1] if i else None
        monitor.observe(view, i)
        longest = max(longest, len(monitor.samples))
        if monitor.finished:
            break
    return dict(screen_held=monitor.held, screen_samples=longest,
                screen_open=monitor.release, screen_detected=i if monitor.target else None)


def evaluate(path, trial, clean, *, video=True):
    record = grasp_faults.read(path, trial)
    # An explicit RUA finish can precede the end of the window. The audit below
    # must reproduce the terminal decision on the exact last observation.
    requested = faults.requested_record(record, expected_window=trial["window"], allow_early_finish=True)
    lift = match_reference(clean, record)
    regrasp_review.audit(path, requested, controller=approach_release.ApproachRelease)
    row = dict(state=trial["config"]["initial_state_id"], initial_front=record["frames"][0]["front"])
    row.update(stages(record, lift))
    row.update(screen_monitor(path, record))
    row.update(approach_review.release_metrics(path, record))
    if video:
        row.update(smolvla_review.video(path, record))
    return row


def summarize(rows, *, states=run.STARTS):
    if ([row["state"] for row in rows] != list(states)
            or len({row["initial_front"] for row in rows}) != len(rows)):
        raise ValueError("Expected all distinct initial states in order")
    losses = [row for row in rows if row["physical_loss"] is not None]
    totals = dict(trials=len(rows), losses=len(losses),
                  full_windows=sum(r["applied_until"] == r["last"] for r in rows),
                  detections_without_loss=sum(r["detected"] is not None and r["physical_loss"] is None
                                              for r in rows),
                  successes=sum(r["success"] for r in rows),
                  stable=sum(r["last_20_on_plate"] is True for r in rows),
                  steps=sum(r["steps"] for r in rows),
                  seconds=round(sum(r["seconds"] for r in rows), 4),
                  cloud_cost_jpy=sum(r["cloud_cost_jpy"] for r in rows))
    totals["among_losses"] = {k: sum(r[k] is not None for r in losses) for k in
                              ("prior_retry", "detected", "drop_retry", "relift", "sustained_relift",
                               "approach_after")}
    totals["among_losses"].update(successes=sum(r["success"] for r in losses),
                                  stable=sum(r["last_20_on_plate"] is True for r in losses),
                                  stable_after_retry=sum(r["drop_retry"] is not None and
                                                         r["last_20_on_plate"] is True for r in losses),
                                  stable_without_rua=sum(r["rua_steps"] == 0 and
                                                         r["last_20_on_plate"] is True for r in losses))
    return totals


def review(root, reference):
    meta = run.protocol()
    if json.loads((root / "protocol.json").read_text()) != meta or list(run.pending(root, meta)):
        raise ValueError("Incomplete or different approach protocol")
    clean_meta = wait_holdout.protocol()
    rows = []
    for state in run.STARTS:
        clean = holdout.read_trial(reference / "smolvla_rua" / f"state-{state}",
                                   wait_holdout.trial_meta(clean_meta, state), "smolvla_rua")
        row = evaluate(root / f"state-{state}", run.trial_meta(meta, state), clean)
        rows.append(row)
        print(state, row["physical_loss"], row["detected"], row["relift"], row["reason"])
    report = dict(protocol=meta, totals=summarize(rows), trials=rows)
    (root / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    challenge.write_csv(root, rows)
    template = Path(__file__).with_name("approach_grid.html").read_text()
    (root / "compare.html").write_text(template.replace(
        "__ROWS__", json.dumps(rows, allow_nan=False).replace("<", r"\u003c")))
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    review(args.directory, args.reference)

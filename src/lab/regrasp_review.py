"""Audit the first attempted grasp, RUA retreat and second policy invocation."""

import argparse
import json
import math
from pathlib import Path

import challenge
import closed_loop
import cookie_holdout
import holdout
import libero_run as lab
import recovery_suite
import regrasp
import smolvla_review


def observations(directory, record, count):
    import numpy as np
    from PIL import Image

    for index in range(count):
        view = dict(task=record["task"], state=record["frames"][index]["state"])
        for camera in ("front", "wrist"):
            with Image.open(directory / f"{camera}-{index:03d}.png") as image:
                view[camera] = np.asarray(image)
        yield view


def audit(directory, record, *, controller=regrasp.RegraspAndPlace):
    """Match every action to one decision or one VLA output, including after reset."""
    info = record["recovery"]
    resets = []

    def reset():
        resets.append(index)

    if "placement" in info:
        agent = controller(reset, lambda _: info["placement"]["vision"])
    else:
        agent = regrasp.Regrasp(reset)
    steps, predictions = record["steps"], record["predictions"]
    stopped = record["reason"] in ("retry_limit", "no_approach_pose", "retreat_failed",
                                   "decision_limit", "agent_finished")
    if ((record["reason"] not in ("success", "step_limit") and not stopped)
            or (record["reason"] == "step_limit" and len(steps) != record["config"]["max_steps"])
            or len(steps) + 1 != len(record["frames"]) or len(steps) > record["config"]["max_steps"]
            or record["elapsed_seconds"] > record["config"]["timeout_seconds"]
            or record["success"] != (record["reason"] == "success")
            or any(step["success"] != (record["success"] and i == len(steps) - 1)
                   for i, step in enumerate(steps))):
        raise ValueError("Invalid trial length or termination")
    j = 0
    for index, view in enumerate(observations(directory, record, len(steps) + int(stopped))):
        if "drop" in info:
            view["last_grip_request"] = steps[index - 1]["requested"][-1] if index else None
        try:
            action = agent(view, deadline=float("inf"))
        except lab.StopEpisode as stop:
            if index != len(steps) or str(stop) != record["reason"]:
                raise ValueError("Different RUA stop") from stop
            break
        if action is None:
            if j >= len(predictions):
                raise ValueError("Missing policy output")
            action = closed_loop.command(predictions[j]["raw"])
            j += 1
        if index == len(steps) or action != steps[index]["action"]:
            raise ValueError(f"Unexpected command at step {index + 1}")
    replayed = agent.report()
    if "placement" in info:
        replayed["placement"]["tool_seconds"] = info["placement"]["tool_seconds"]
    expected = [info["retry_step"], info.get("rim", {}).get("transport")]
    if (replayed != info or j != len(predictions)
            or resets != [step for step in expected if step is not None]):
        raise ValueError("Inconsistent regrasp decisions or prediction count")


def compare(base, record):
    smolvla_review.metrics(base)
    for k in ("config", "task", "sources", "versions", "asset_revision", "n_action_steps"):
        if base[k] != record[k]:
            raise ValueError(f"Different {k}")
    info = record["recovery"]
    first = info["misses"][0] if info["misses"] else None
    n = first["step"] if first else len(record["steps"])
    if (base["frames"][:n + 1] != record["frames"][:n + 1]
            or base["steps"][:n] != record["steps"][:n]
            or [p["raw"] for p in base["predictions"][:n]] !=
               [p["raw"] for p in record["predictions"][:n]]):
        raise ValueError("Difference before interrupt")
    retry = info["retry_step"]
    steps = record["steps"]
    frames = record["frames"]
    close = lift = None
    if retry is not None:
        close = next((i + 1 for i in range(retry, len(steps)) if steps[i]["action"][6] > 0), None)
        if close is not None:
            lift = next((i for i in range(close, len(frames))
                         if frames[i]["bowl"][2] - frames[retry]["bowl"][2] >= 0.02
                         and math.dist(frames[i]["bowl"], frames[i]["eef_position"]) <= 0.10), None)
    placement = info.get("placement", {})
    return dict(state=base["config"]["initial_state_id"], baseline_success=base["success"],
                success=record["success"], reason=record["reason"],
                recovered=not base["success"] and retry is not None and record["success"],
                baseline_steps=len(base["steps"]), steps=len(steps),
                interrupt_step=n if first else None, retreat_steps=len(info["decisions"]),
                retry_step=retry, retry_close_step=close, retry_lift_step=lift,
                interrupt_gap_m=first["gap_m"] if first else None,
                interrupt_rise_m=first["rise_m"] if first else None,
                start_radius_px=first["start_radius_px"] if first else None,
                interrupt_radius_px=first["radius_px"] if first else None,
                placement_enabled="placement" in info,
                placement_steps=len(steps) - len(record["predictions"]) - len(info["decisions"]),
                placement_camera=placement["camera"] if placement.get("decisions") else None,
                baseline_final_xy_m=challenge.diagnose(base)["final_xy_m"],
                final_xy_m=challenge.diagnose(record)["final_xy_m"],
                vla_steps=len(record["predictions"]), baseline_seconds=base["elapsed_seconds"],
                seconds=record["elapsed_seconds"],
                extra_seconds=round(record["elapsed_seconds"] - base["elapsed_seconds"], 4),
                baseline_cloud_cost_jpy=base["cloud_cost_jpy"], cloud_cost_jpy=record["cloud_cost_jpy"])


def screen(reference):
    """Check the detector on #15 data without letting it change any action."""
    meta = cookie_holdout.protocol()
    rows = []
    for state in cookie_holdout.STATES:
        path = reference / "smolvla" / f"state-{state}"
        trial = cookie_holdout.trial_meta(meta, state)
        record = holdout.read_trial(path, trial, "smolvla")
        detector = regrasp.EmptyGrasp()
        views = observations(path, record, len(record["steps"]))
        miss = next((i for i, view in enumerate(views) if detector.observe(view)), None)
        rows.append(dict(state=state, outcome=challenge.diagnose(record)["stage"], interrupt_step=miss))
    return rows


def review(directory, reference):
    trial = cookie_holdout.trial_meta(cookie_holdout.protocol(), 8)
    base = holdout.read_trial(reference / "smolvla/state-8", trial, "smolvla")
    record = holdout.read_trial(directory, trial, "smolvla_rua")
    audit(directory, record)
    row = compare(base, record)
    row["last_20_on_plate"] = None
    if record["success"]:
        check = json.loads((directory / "release/check.json").read_text())
        row["last_20_on_plate"] = recovery_suite.release_result(check)
    row.update(smolvla_review.video(directory, record))
    challenge.write_csv(directory, [row])
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--screen", action="store_true")
    args = parser.parse_args()
    if args.screen:
        rows = screen(args.reference)
        args.directory.mkdir(parents=True, exist_ok=True)
        challenge.write_csv(args.directory, rows)
        print(rows)
    else:
        review(args.directory, args.reference)

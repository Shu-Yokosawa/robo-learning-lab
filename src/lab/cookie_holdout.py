"""Evaluate the frozen #14 controller on LIBERO-Spatial 03 states 1–10."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import challenge
import closed_loop
import holdout
import libero_run as lab
import recovery_suite
import release_check
import reobserve
import rua_vision
import smolvla


STATES = range(1, 11)
REOBSERVE_SHA256 = "7fd6685873a7f77efb0ec9e1672a3d3b46de7c2f0b92b90c9f79cab1309e816f"


def protocol():
    if hashlib.sha256((lab.ROOT / "src/lab/reobserve.py").read_bytes()).hexdigest() != REOBSERVE_SHA256:
        raise ValueError("Re-observation controller changed since 4c09609")
    # holdout.protocol verifies the rest of the control stack and model manifests.
    meta = challenge.trial_meta(holdout.protocol(), 3)
    return dict(meta, controller_revision="4c09609", holdout_states=list(STATES),
                reobserve_sha256=REOBSERVE_SHA256, front_enabled=True)


def trial_meta(meta, state):
    if type(state) is not int or state not in STATES:
        raise ValueError("Expected cookie box state 1 through 10")
    return dict(meta, config=dict(meta["config"], initial_state_id=state))


def pending(root, meta):
    for state in STATES:
        trial = trial_meta(meta, state)
        for mode in holdout.MODES:
            path = root / mode / f"state-{state}"
            if path.exists():
                saved = holdout.read_trial(path, trial, mode)
                if saved["reason"] not in {"success", "step_limit", "agent_finished", "decision_limit"}:
                    raise ValueError(f"Incomplete recording: {path}")
            else:
                yield path, trial, mode


def run(root, resume):
    meta = protocol()
    path = root / "protocol.json"
    if resume:
        if json.loads(path.read_text()) != meta:
            raise ValueError("Cookie box protocol mismatch")
    else:
        root.mkdir(parents=True)
        path.write_text(json.dumps(meta, indent=2) + "\n")
    todo = list(pending(root, meta))
    if not todo:
        print("All 20 trials completed")
        return
    import torch

    print("Gripper probe", closed_loop.probe(meta["config"]))
    vision = rua_vision.Overlap()
    policy = smolvla.load_policy(meta["config"]["seed"])
    rng = torch.get_rng_state()
    for path, trial, mode in todo:
        print("Starting", path)
        path.parent.mkdir(exist_ok=True)
        controller = reobserve.Reobserve(vision, front=True) if mode == "smolvla_rua" else None
        closed_loop.rollout(path, trial, policy, rng, intervention=controller,
                            after_success=release_check.after_success)


def audit_controller(path, record, *, factory=None):
    """Replay only the RUA decisions, using stored images and any recorded VLM answer."""
    import numpy as np
    from PIL import Image

    info = record["recovery"]
    def classify(_):
        if info["vision"] is None:
            raise ValueError("Missing recorded VLM answer")
        return info["vision"]

    controller = factory(classify) if factory else reobserve.Reobserve(classify, front=True)
    steps = record["steps"]
    n = len(record["predictions"])
    # A stop decision consumes one observation without taking another action.
    stopped = record["reason"] in ("agent_finished", "decision_limit")
    for i in range(len(steps) + int(stopped)):
        view = {"task": record["task"], "state": record["frames"][i]["state"]}
        for camera in ("wrist", "front"):
            with Image.open(path / f"{camera}-{i:03d}.png") as image:
                view[camera] = np.asarray(image)
        try:
            action = controller(view, deadline=float("inf"))
        except lab.StopEpisode as stop:
            if i != len(steps) or str(stop) != record["reason"]:
                raise ValueError(f"Different stop at step {i}") from stop
            break
        if i == len(steps) or action != (None if i < n else steps[i]["action"]):
            raise ValueError(f"Different RUA action at step {i}")
    replayed = controller.report()
    if any(replayed.get(k) != info.get(k) for k in set(replayed) | set(info) if k != "tool_seconds"):
        raise ValueError("RUA decisions differ on recorded observations")


def diagnostics(base, hybrid):
    """Measure final error and plate displacement offline, outside the controller."""
    start = len(hybrid["predictions"])
    before, after = hybrid["frames"][start], hybrid["frames"][-1]
    base_stage, stage = challenge.diagnose(base), challenge.diagnose(hybrid)
    return dict(baseline_stage=base_stage["stage"], hybrid_stage=stage["stage"],
                baseline_max_lift_m=base_stage["max_lift_m"], hybrid_max_lift_m=stage["max_lift_m"],
                baseline_final_xy_m=base_stage["final_xy_m"], hybrid_final_xy_m=stage["final_xy_m"],
                before_rua_xy_m=round(math.dist(before["bowl"][:2], before["plate"][:2]), 5)
                if start < len(hybrid["steps"]) else None,
                plate_shift_during_rua_m=round(math.dist(before["plate"][:2], after["plate"][:2]), 5)
                if start < len(hybrid["steps"]) else None)


def evaluate_pair(root, meta, state):
    paths = [root / mode / f"state-{state}" for mode in holdout.MODES]
    row = holdout.evaluate_paths(trial_meta(meta, state), *paths)
    base, hybrid = [json.loads((p / "result.json").read_text()) for p in paths]
    audit_controller(paths[1], hybrid)
    info = hybrid["recovery"]
    # Reobserve moves an unsuccessful initial decision out of the movement log.
    if info["first_miss"] is not None:
        row["decisions"] += 1
        row["intervened"] = True
        row["handoff_after_step"] = info["first_miss"]
    row.update(diagnostics(base, hybrid))
    row.update(reobservations=len(info["observations"]), retry_step=info["retry_step"],
               camera=info["camera"] if info["decisions"] else None,
               front_region_found=info["region"] is not None)
    return row


def summarize(rows):
    totals = recovery_suite.summarize(rows, states=STATES)
    if len({r["initial_front"] for r in rows}) != len(STATES):
        raise ValueError("Duplicate initial image")
    totals.update(
        baseline_stable_after_release=sum(r["baseline_last_20_on_plate"] is True for r in rows),
        baseline_cloud_cost_jpy=sum(r["baseline_cloud_cost_jpy"] for r in rows),
        both_failed=sum(not r["baseline_success"] and not r["success"] for r in rows),
        both_succeeded=sum(r["baseline_success"] and r["success"] for r in rows),
        stable_recoveries=sum(r["recovered"] and r["last_20_on_plate"] is True for r in rows),
        hybrid_steps=totals["vla_steps"] + totals["rua_steps"],
        retries=sum(r["retry_step"] is not None for r in rows),
        front_retries=sum(r["camera"] == "front" for r in rows),
        corrections=sum(r["rua_steps"] > 0 for r in rows),
    )
    return totals


def review(root):
    meta = protocol()
    if json.loads((root / "protocol.json").read_text()) != meta or list(pending(root, meta)):
        raise ValueError("Expected the complete cookie box run")
    rows = []
    for state in STATES:
        row = evaluate_pair(root, meta, state)
        rows.append(row)
        print(state, row["baseline_stage"], row["hybrid_stage"], row["camera"], row["rua_steps"])
    report = dict(protocol=meta, totals=summarize(rows), trials=rows)
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    challenge.write_csv(root, rows)
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--review", action="store_true")
    args = parser.parse_args()
    if args.review:
        review(args.directory)
    else:
        run(args.directory, args.resume)

"""Paired CPU evaluation of unchanged controllers on LIBERO states 5 through 14."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import closed_loop
import libero_run as lab
import recovery
import recovery_suite
import release_check
import rua_vision
import smolvla
import smolvla_review

STATES = range(5, 15)
MODES = ("smolvla", "smolvla_rua")


def protocol():
    meta = lab.metadata()
    meta["config"].update(seed=42, max_steps=280, timeout_seconds=900)
    files = (lab.ROOT / "experiments/holdout.sha256").read_text().splitlines()
    for line in files:
        digest, name = line.split("  ", 1)
        if hashlib.sha256((lab.ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Holdout protocol changed: {name}")
    return dict(meta, controller_revision="49e8436", holdout_states=list(STATES))


def trial_meta(meta, state):
    if state not in STATES:
        raise ValueError("Expected a held-out state")
    return dict(meta, config=dict(meta["config"], initial_state_id=state))


def read_trial(path, trial, mode):
    record = json.loads((path / "result.json").read_text())
    if record["mode"] != mode or any(record[k] != v for k, v in trial.items()):
        raise ValueError(f"Different protocol: {path}")
    if record["success"] and not (path / "release/check.json").is_file():
        raise ValueError(f"Incomplete release diagnostic: {path}")
    return record


def pending(root, meta):
    for state in STATES:
        trial = trial_meta(meta, state)
        for mode in MODES:
            path = root / mode / f"state-{state}"
            if path.exists():
                read_trial(path, trial, mode)
            else:
                yield path, trial, mode


def run(root, resume):
    meta = protocol()
    if resume:
        if json.loads((root / "protocol.json").read_text()) != meta:
            raise ValueError("Holdout protocol mismatch")
    else:
        root.mkdir(parents=True)
        (root / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
    todo = list(pending(root, meta))
    if not todo:
        print("All 20 trials completed")
        return
    run_trials(meta, todo)


def run_trials(meta, todo):
    import torch

    print("Gripper probe", closed_loop.probe(meta["config"]))
    vision = rua_vision.Overlap()
    policy = smolvla.load_policy(meta["config"]["seed"])
    rng = torch.get_rng_state()
    for path, trial, mode in todo:
        print("Starting", path)
        path.parent.mkdir(exist_ok=True)
        controller = None
        if mode == "smolvla_rua":
            controller = recovery.Handoff(recovery.Correction(vision))
        closed_loop.rollout(path, trial, policy, rng, intervention=controller,
                            after_success=release_check.after_success)


def evaluate_pair(root, meta, state):
    trial = trial_meta(meta, state)
    base_dir, hybrid_dir = (root / mode / f"state-{state}" for mode in MODES)
    return evaluate_paths(trial, base_dir, hybrid_dir)


def evaluate_paths(trial, base_dir, hybrid_dir):
    state = trial["config"]["initial_state_id"]
    base = read_trial(base_dir, trial, MODES[0])
    hybrid = read_trial(hybrid_dir, trial, MODES[1])
    row = recovery_suite.trial_row(hybrid_dir, base_dir, state)
    before_release = None
    if base["success"]:
        check = json.loads((base_dir / "release/check.json").read_text())
        before_release = recovery_suite.release_result(check)
    vision = hybrid["recovery"]["vision"]
    baseline_video = smolvla_review.video(base_dir, base)
    # Audit the trigger on the baseline observations, excluding the terminal
    # observation, which never goes to a controller.
    gaps = [abs(f["state"][6] - f["state"][7]) for f in base["frames"][:-1]]
    closed = next((i for i, gap in enumerate(gaps) if gap < 0.016), None)
    row.update(initial_front=base["frames"][0]["front"],
               baseline_min_gap_m=min(gaps, default=None),
               baseline_peak_after_close_m=max(gaps[closed:]) if closed is not None else None,
               baseline_reason=base["reason"], baseline_last_20_on_plate=before_release,
               baseline_cloud_cost_jpy=base["cloud_cost_jpy"],
               baseline_video_frames=baseline_video["video_frames"],
               hybrid_steps=len(hybrid["steps"]),
               handoff_after_step=row["vla_steps"] if row["intervened"] else None,
               vision_answer=vision["answer"] if vision else None)
    return row


def summarize(rows):
    totals = recovery_suite.summarize(rows, states=STATES)
    if len({row["initial_front"] for row in rows}) != len(STATES):
        raise ValueError("Duplicate initial camera frame across holdout states")
    totals.update(
        baseline_stable_after_release=sum(r["baseline_last_20_on_plate"] is True for r in rows),
        baseline_cloud_cost_jpy=sum(r["baseline_cloud_cost_jpy"] for r in rows),
        both_failed=sum(not r["baseline_success"] and not r["success"] for r in rows),
        hybrid_steps=totals["vla_steps"] + totals["rua_steps"],
    )
    return totals


def review(root):
    meta = protocol()
    if json.loads((root / "protocol.json").read_text()) != meta:
        raise ValueError("Holdout protocol mismatch")
    rows = []
    for state in STATES:
        print("Checking state", state)
        rows.append(evaluate_pair(root, meta, state))
    report = {"protocol": meta, "totals": summarize(rows), "trials": rows}
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["state", *(k for k in rows[0] if k != "state")],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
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

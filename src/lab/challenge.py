"""Evaluate the fixed bowl-to-plate controllers across different starting surfaces."""

import argparse
import csv
import json
import math
from pathlib import Path

import holdout
import recovery


TASKS = {
    4: "in_the_top_drawer_of_the_wooden_cabinet",
    9: "on_the_wooden_cabinet",
    3: "on_the_cookie_box",
}


def trial_meta(meta, task_id):
    name = f"pick_up_the_black_bowl_{TASKS[task_id]}_and_place_it_on_the_plate"
    config = dict(meta["config"], task_id=task_id, task_name=name, initial_state_id=0)
    return dict(meta, config=config)


def protocol():
    meta = holdout.protocol()
    del meta["holdout_states"]
    return dict(meta, task_ids=list(TASKS))


def pending(root, meta):
    for task in TASKS:
        trial = trial_meta(meta, task)
        for mode in holdout.MODES:
            path = root / mode / f"task-{task:02}"
            if path.exists():
                holdout.read_trial(path, trial, mode)
            else:
                yield path, trial, mode


def run(root, resume):
    meta = protocol()
    path = root / "protocol.json"
    if resume:
        if json.loads(path.read_text()) != meta:
            raise ValueError("Challenge protocol mismatch")
    else:
        root.mkdir(parents=True)
        path.write_text(json.dumps(meta, indent=2) + "\n")
    todo = list(pending(root, meta))
    if todo:
        holdout.run_trials(meta, todo)


def diagnose(record):
    """Post-hoc indicators for visual review. Only LIBERO decides success."""
    frames = record["frames"]
    initial_z = frames[0]["bowl"][2]
    lift = [f["bowl"][2] - initial_z for f in frames]
    xy = [math.dist(f["bowl"][:2], f["plate"][:2]) for f in frames]
    separation = [math.dist(f["bowl"], f["eef_position"]) for f in frames]
    close = next((i for i, step in enumerate(record["steps"], 1) if step["action"][-1] > 0), None)
    raised = next((i for i in range(close or len(frames), len(frames))
                   if lift[i] >= 0.02 and separation[i] <= 0.10), None)
    near = None
    lost = None
    if raised is not None:
        peak = lift[raised]
        for i in range(raised, len(frames)):
            peak = max(peak, lift[i])
            if xy[i] <= 0.06 and abs(frames[i]["bowl"][2] - frames[i]["plate"][2]) <= 0.06:
                near = i
                break
            if peak - lift[i] >= 0.04 and separation[i] > 0.12:
                lost = i
                break
    if record["success"]:
        stage = "success"
    elif close is None:
        stage = "approach"
    elif raised is None:
        stage = "no_lift"
    elif near is not None:
        stage = "placement"
    elif lost is not None:
        stage = "possible_drop"
    else:
        stage = "transport_unresolved"
    return {"stage": stage, "close_step": close, "lift_step": raised, "near_step": near,
            "loss_step": lost, "max_lift_m": round(max(lift), 5),
            "final_xy_m": round(xy[-1], 5)}


def handoff_view(directory, step, last):
    """Audit visibility on the baseline images. Never feed future frames to RUA."""
    import numpy as np
    from PIL import Image

    audit = dict(handoff_plate_pixels=None, handoff_bowl_pixels=None,
                 baseline_first_fit_from_handoff=None, baseline_first_fit_norm_px=None)
    if step is None:
        return audit
    for i in range(step, last + 1):
        with Image.open(directory / f"wrist-{i:03d}.png") as image:
            wrist = np.asarray(image)
        if i == step:
            # Same masks and crop as the pinned recovery.rim_offset.
            r, g, b = wrist[:210].astype(np.int16).transpose(2, 0, 1)
            audit["handoff_plate_pixels"] = int(((r - g > 35) & (r - b > 35)).sum())
            audit["handoff_bowl_pixels"] = int(
                ((r - b > 45) & (g - b > 35) & (abs(r - g) < 22)).sum())
        offset = recovery.rim_offset(wrist)
        if offset is not None:
            audit["baseline_first_fit_from_handoff"] = i
            audit["baseline_first_fit_norm_px"] = round(math.hypot(*offset), 2)
            break
    return audit


def review(root):
    meta = protocol()
    if json.loads((root / "protocol.json").read_text()) != meta:
        raise ValueError("Challenge protocol mismatch")
    rows = []
    for task in TASKS:
        dirs = [root / mode / f"task-{task:02}" for mode in holdout.MODES]
        row = {"task_id": task, "source": TASKS[task]}
        row.update(holdout.evaluate_paths(trial_meta(meta, task), *dirs))
        row.update(handoff_view(dirs[0], row["handoff_after_step"], row["baseline_steps"]))
        for prefix, path in zip(("baseline_", "hybrid_"), dirs, strict=True):
            diagnosis = diagnose(json.loads((path / "result.json").read_text()))
            row.update({prefix + k: v for k, v in diagnosis.items()})
        rows.append(row)
        print(task, row["baseline_stage"], row["hybrid_stage"],
              "handoff", row["handoff_after_step"], "moves", row["rua_steps"])
    write_csv(root, rows)


def write_csv(root, rows):
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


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

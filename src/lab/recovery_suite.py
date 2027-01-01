"""Evaluate the frozen state-2 recovery logic on the five fixed LIBERO states."""

import argparse
import json
from pathlib import Path

import recovery
import release_check
import rua_vision
import smolvla_review

STATES = range(5)


def run(root, states):
    if len(set(states)) != len(states):
        raise ValueError("Duplicate state ID")
    recovery.run_trials({i: root / f"state-{i}" for i in states},
                        after_success=release_check.after_success)


def release_result(check):
    flags = check["on_plate"]
    if (len(flags) != 42 or any(type(v) is not bool for v in flags)
            or check["last_20_on_plate"] != all(flags[-20:])):
        raise ValueError("Incomplete or inconsistent release check")
    return all(flags[-20:])


def trial_row(directory, baseline_path, state):
    record = json.loads((directory / "result.json").read_text())
    baseline = json.loads((baseline_path / "result.json").read_text())
    base = smolvla_review.metrics(baseline)
    if base["state"] != state:
        raise ValueError("Unexpected state ID")
    result = recovery.compare(record, baseline)
    for trial, original in zip(record["predictions"], baseline["predictions"][:result["vla_steps"]],
                               strict=True):
        if trial["raw"] != original["raw"]:
            raise ValueError("SmolVLA outputs differ before command conversion")
    if (result["model"], result["revision"], result["question"]) != (
        rua_vision.REPO, rua_vision.REVISION, rua_vision.QUESTION
    ):
        raise ValueError("Different recovery model or question")
    decisions = result["decisions"]
    tools = [d["tool"] for d in decisions]
    if (len(tools) > 10 or sum(t in ("move", "gripper") for t in tools) != result["rua_steps"]
            or any(t not in ("move", "gripper", "finish") for t in tools)):
        raise ValueError("Unexpected recovery commands")
    if record["steps"] and record["steps"][-1]["success"] != record["success"]:
        raise ValueError("Inconsistent terminal step")
    vision = result["vision"]
    if vision is not None and not result["intervened"]:
        raise ValueError("Vision decision without a handoff")
    check = {}
    if record["success"]:
        check = json.loads((directory / "release/check.json").read_text())
    row = {k: result[k] for k in (
        "baseline_success", "success", "reason", "intervened", "recovered", "regressed",
        "baseline_steps", "vla_steps", "rua_steps", "baseline_seconds", "seconds", "cloud_cost_jpy",
    )}
    row.update(state=state, last_20_on_plate=release_result(check) if record["success"] else None,
               final_gap_m=check.get("final_gap_m"), hand_rise_m=check.get("hand_rise_m"),
               decisions=len(tools),
               vision_calls=int(vision is not None),
               vision_input_tokens=vision["input_tokens"] if vision else 0,
               vision_output_tokens=vision["output_tokens"] if vision else 0)
    row.update(smolvla_review.video(directory, record))
    return row


def summarize(rows, states=STATES):
    if [row["state"] for row in rows] != list(states):
        raise ValueError("Expected exactly one trial per state, in order")
    counts = {key: sum(row[key] for row in rows) for key in (
        "baseline_success", "success", "intervened", "regressed", "recovered", "baseline_steps",
        "vla_steps", "rua_steps", "decisions", "vision_calls", "vision_input_tokens",
        "vision_output_tokens", "cloud_cost_jpy",
    )}
    for key in ("baseline_seconds", "seconds"):
        counts[key] = round(sum(row[key] for row in rows), 4)
    counts["interventions_on_baseline_success"] = sum(
        row["baseline_success"] and row["intervened"] for row in rows
    )
    counts["stable_after_release"] = sum(row["last_20_on_plate"] is True for row in rows)
    return counts


def review(root, baseline):
    rows = [trial_row(root / f"state-{i}", baseline / f"state-{i}", i) for i in STATES]
    report = {"totals": summarize(rows), "trials": rows}
    text = json.dumps(report, indent=2, allow_nan=False)
    (root / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--states", type=int, nargs="+", choices=STATES, default=STATES)
    mode.add_argument("--review", type=Path, metavar="BASELINE")
    args = parser.parse_args()
    if args.review:
        review(args.directory, args.review)
    else:
        run(args.directory, args.states)

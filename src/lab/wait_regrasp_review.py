"""Compare the wait policy with matched single-policy and immediate-intervention runs."""

import argparse
import json
from functools import partial
from pathlib import Path

import challenge
import cookie_holdout
import holdout
import regrasp_holdout
import regrasp_holdout_review as paired
import regrasp_review
import smolvla_review
import wait_regrasp


def wait_metrics(immediate, delayed):
    wait = delayed["recovery"]["wait"]
    first = wait["first_miss"]
    previous = immediate["recovery"]["misses"]
    if first != (previous[0] if previous else None):
        raise ValueError("Different first miss")
    end = wait["result"]
    return dict(detected_step=first["step"] if first else None,
                lateral_offset_radii=wait.get("lateral_offset_radii"),
                reopened_step=wait["opened"], reclosed_step=wait["reclosed"],
                wait_steps=(end["step"] if end else len(delayed["steps"])) - first["step"]
                if first else None,
                wait_outcome=end["outcome"] if end else None,
                decision_gap_m=end["gap_m"] if end else None,
                decision_rise_m=end["rise_m"] if end else None,
                decision_radius_px=end["radius_px"] if end else None)


def evaluate(root, cookies, placement, holdout_root, meta, state, mode):
    source = cookie_holdout if state == 8 else regrasp_holdout
    old_meta = source.trial_meta(source.protocol(), state)
    reference = cookies if state == 8 else holdout_root
    base_dir = reference / "smolvla" / f"state-{state}"
    old_dir = placement if state == 8 else reference / "smolvla_rua" / f"state-{state}"
    new_dir = root / f"state-{state}"
    trial = dict(meta, config=dict(meta["config"], initial_state_id=state))
    base = holdout.read_trial(base_dir, old_meta, "smolvla")
    old = holdout.read_trial(old_dir, old_meta, "smolvla_rua")
    new = holdout.read_trial(new_dir, trial, "smolvla_rua")
    regrasp_review.audit(old_dir, old)
    controller = partial(wait_regrasp.WaitAndPlace, mode=mode)
    regrasp_review.audit(new_dir, new, controller=controller)
    previous = paired.compare(base, old)
    delayed = paired.compare(base, new)
    if delayed["interrupt_step"] == previous["interrupt_step"] and previous["intervened"]:
        if (old["frames"] != new["frames"] or old["steps"] != new["steps"]
                or [p["raw"] for p in old["predictions"]] != [p["raw"] for p in new["predictions"]]):
            raise ValueError("Different trajectory despite immediate intervention")
    row = dict(state=state, mode=mode, baseline_success=base["success"], immediate_success=old["success"],
               wait_success=new["success"], baseline_steps=len(base["steps"]),
               immediate_steps=len(old["steps"]), wait_total_steps=len(new["steps"]),
               baseline_seconds=base["elapsed_seconds"], immediate_seconds=old["elapsed_seconds"],
               wait_seconds=new["elapsed_seconds"], baseline_stable=paired.release(base_dir, base),
               immediate_stable=paired.release(old_dir, old), wait_stable=paired.release(new_dir, new),
               immediate_interrupt_step=previous["interrupt_step"],
               immediate_reason=old["reason"], wait_reason=new["reason"],
               baseline_final_xy_m=previous["baseline_final_xy_m"],
               immediate_final_xy_m=previous["final_xy_m"], wait_final_xy_m=delayed["final_xy_m"],
               baseline_cloud_cost_jpy=base["cloud_cost_jpy"], immediate_cloud_cost_jpy=old["cloud_cost_jpy"],
               wait_cloud_cost_jpy=new["cloud_cost_jpy"])
    row.update(wait_metrics(old, new))
    row.update({key: delayed[key] for key in (
        "interrupt_step", "retreat_steps", "retry_step", "retry_close_step", "retry_lift_step",
        "placement_steps", "hybrid_lift_step", "hybrid_stage", "vla_steps", "recovered", "regressed",
    )})
    row.update(smolvla_review.video(new_dir, new))
    return row


def review(root, cookies, placement, holdout_root, mode):
    meta = json.loads((root / "protocol.json").read_text())
    if meta != wait_regrasp.protocol(mode):
        raise ValueError("Different wait protocol")
    rows = []
    for state in wait_regrasp.STATES:
        row = evaluate(root, cookies, placement, holdout_root, meta, state, mode)
        rows.append(row)
        print(state, row["wait_outcome"], row["wait_reason"], row["wait_stable"])
    challenge.write_csv(root, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cookies", "placement", "holdout_root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", choices=wait_regrasp.MODES, default="selective")
    args = parser.parse_args()
    review(**vars(args))

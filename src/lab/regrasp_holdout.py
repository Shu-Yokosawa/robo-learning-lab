"""Run the frozen #8 RegraspAndPlace policy on LIBERO-Spatial 03 states 11–20."""

import argparse
import hashlib
import json
from pathlib import Path

import closed_loop
import cookie_holdout
import holdout
import libero_run as lab
import regrasp
import release_check
import rua_vision
import smolvla


STATES = range(11, 21)
FROZEN = {
    "src/lab/regrasp.py": "944a5945afe21e9fbbdae2eee276974ed56ae56af4011aa533b55b593687dbf6",
    "src/lab/track_plate.py": "0973c9d0153a05cf10ceb5a5fb70ceeaa8da0abfe3d63aca9a32e3f998b65b53",
    "experiments/holdout.sha256": "a3cccd4a3ed42a4f5d99a3e67a9b20162c85cf39e659388216929f542921c055",
}
STOPS = {"success", "step_limit", "agent_finished", "decision_limit", "retry_limit",
         "retreat_failed", "no_approach_pose"}


def protocol():
    for name, digest in FROZEN.items():
        if hashlib.sha256((lab.ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed since 470e7d4: {name}")
    # Also verifies reobserve.py and all dependencies in holdout.sha256.
    meta = cookie_holdout.protocol()
    return dict(meta, controller_revision="470e7d4", controller="RegraspAndPlace",
                holdout_states=list(STATES), frozen_sha256=FROZEN)


def trial_meta(meta, state):
    if type(state) is not int or state not in STATES:
        raise ValueError("Expected cookie box state 11 through 20")
    return dict(meta, config=dict(meta["config"], initial_state_id=state))


def pending(root, meta):
    for state in STATES:
        trial = trial_meta(meta, state)
        for mode in holdout.MODES:
            path = root / mode / f"state-{state}"
            if path.exists():
                record = holdout.read_trial(path, trial, mode)
                if record["reason"] not in STOPS:
                    raise ValueError(f"Incomplete recording: {path}")
            else:
                yield path, trial, mode


def run(root, resume):
    meta = protocol()
    path = root / "protocol.json"
    if resume:
        if json.loads(path.read_text()) != meta:
            raise ValueError("Regrasp protocol mismatch")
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
        controller = (regrasp.RegraspAndPlace(policy[0].reset, vision)
                      if mode == "smolvla_rua" else None)
        closed_loop.rollout(path, trial, policy, rng, intervention=controller,
                            after_success=release_check.after_success)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.resume)

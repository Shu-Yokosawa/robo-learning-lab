"""Paired clean and forced-release trials with the frozen #27 controller."""

import argparse
import hashlib
import json
from pathlib import Path

import challenge
import closed_loop
import grasp_faults
import libero_run as lab
import placement_refine
import rua_vision
import smolvla


STATES = range(31, 41)
FROZEN = {
    "src/lab/placement_refine.py": "3771364ebbfba17ffb2c766f7a5ebbff153aa52c4d74c230110df6745b7fcbf7",
    "src/lab/grasp_faults.py": "1e11fd690b5b7b4f45d4a16ffd113d1a42d184b4d080d0706d83559cb60692b2",
}


def protocol():
    for name, expected in FROZEN.items():
        if hashlib.sha256((lab.ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed since #27: {name}")
    meta = placement_refine.protocol()
    del meta["windows"], meta["fault"]
    return dict(meta, holdout_states=list(STATES), controller_revision="3ffe855",
                frozen_sha256={**meta["frozen_sha256"], **FROZEN},
                opening_after_lift=5, opening_steps=8)


def trial_meta(meta, state, clean=None):
    if type(state) is not int or state not in STATES:
        raise ValueError("Expected state 31 through 40")
    config = dict(meta["config"], initial_state_id=state)
    if clean is None:
        # The existing actuator accepts an inclusive window. Disable it beyond
        # the hard step limit so both trials follow exactly the same code path.
        return dict(meta, config=config, fault="none", window=[config["max_steps"] + 1] * 2)
    if clean["config"] != config or clean["fault"] != "none":
        raise ValueError("Different clean reference")
    lift = challenge.diagnose(clean)["lift_step"]
    if lift is None or lift + meta["opening_after_lift"] > len(clean["steps"]):
        return None
    first = lift + meta["opening_after_lift"]
    return dict(meta, config=config, fault="open", window=[first, first + meta["opening_steps"] - 1])


def pairs(root, meta):
    for state in STATES:
        clean_path = root / "clean" / f"state-{state}"
        clean_trial = trial_meta(meta, state)
        yield clean_path, clean_trial
        clean = grasp_faults.read(clean_path, clean_trial)
        disturbed = trial_meta(meta, state, clean)
        path = root / f"state-{state}"
        if disturbed is not None:
            yield path, disturbed
        elif path.exists():
            raise ValueError(f"Unexpected trial without a reference lift: {path}")
        else:
            print("No eligible lift", state)


def run(root, resume):
    meta = protocol()
    manifest = root / "protocol.json"
    if resume:
        if json.loads(manifest.read_text()) != meta:
            raise ValueError("Holdout protocol mismatch")
    else:
        root.mkdir(parents=True)
        manifest.write_text(json.dumps(meta, indent=2) + "\n")
    policy = None
    for path, trial in pairs(root, meta):
        if path.exists():
            grasp_faults.read(path, trial)
            continue
        if policy is None:
            import torch

            print("Gripper probe", closed_loop.probe(meta["config"]))
            vision = rua_vision.Overlap()
            policy = smolvla.load_policy(meta["config"]["seed"])
            rng = torch.get_rng_state()
        print("Starting", path, trial["fault"], trial["window"])
        grasp_faults.rollout(path, trial, policy, rng, vision,
                             agent_factory=placement_refine.RefinedPlacement)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.resume)

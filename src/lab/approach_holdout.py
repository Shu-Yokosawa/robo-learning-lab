"""Repeat #23 with fixed, pre-registered transport disturbances in states 22–30."""

import argparse
import hashlib
import json
from pathlib import Path

import approach_release
import closed_loop
import grasp_faults
import libero_run as lab
import rua_vision
import smolvla
import wait_holdout


# One-based inclusive windows. First lifted frame in #19 (selective) + 5.
STARTS = {22: 63, 23: 61, 24: 62, 25: 100, 26: 57, 27: 92, 28: 62, 29: 61, 30: 64}
FROZEN = {
    "src/lab/approach_release.py": "8b77408817cd244a6f60e3cc9ccf24b5bb9cc4fed5ec3fc708e32b201d52ea64",
    "src/lab/drop_recovery.py": "88aef7750f336e3e16732803a92603eca244dce697e5af2de9cb95966c1152a7",
}


def protocol():
    for name, digest in FROZEN.items():
        if hashlib.sha256((lab.ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed since 717e7c8: {name}")
    # Also checks prior controller revisions, model manifests and simulation files.
    meta = wait_holdout.protocol()
    return dict(meta, controller_revision="717e7c8", controller="ApproachRelease",
                policy="approach", fault="open", holdout_states=list(STARTS),
                windows={str(i): [s, s + 7] for i, s in STARTS.items()},
                frozen_sha256={**meta["frozen_sha256"], **FROZEN})


def trial_meta(meta, state):
    if type(state) is not int or state not in STARTS:
        raise ValueError("Expected a state from 22 to 30")
    return dict(meta, config=dict(meta["config"], initial_state_id=state),
                window=meta["windows"][str(state)])


def pending(root, meta):
    for state in STARTS:
        directory = root / f"state-{state}"
        trial = trial_meta(meta, state)
        if directory.exists():
            record = grasp_faults.read(directory, trial)
            if "drop" not in record["recovery"]:
                raise ValueError(f"Missing drop log: {directory}")
        else:
            yield directory, trial


def run(root, resume):
    meta = protocol()
    path = root / "protocol.json"
    if resume:
        if json.loads(path.read_text()) != meta:
            raise ValueError("Different approach protocol")
    else:
        root.mkdir(parents=True)
        path.write_text(json.dumps(meta, indent=2) + "\n")
    todo = list(pending(root, meta))
    if not todo:
        print("All nine trials completed")
        return
    import torch

    print("Gripper probe", closed_loop.probe(meta["config"]))
    vision = rua_vision.Overlap()
    policy = smolvla.load_policy(meta["config"]["seed"])
    rng = torch.get_rng_state()
    for directory, trial in todo:
        print("Starting", directory, trial["window"])
        grasp_faults.rollout(directory, trial, policy, rng, vision,
                             agent_factory=approach_release.ApproachRelease)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.resume)

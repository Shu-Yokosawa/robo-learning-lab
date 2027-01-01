"""Evaluate the frozen #18 selective wait policy on LIBERO-Spatial 03 states 21–30."""

import argparse
import hashlib
import json
from pathlib import Path

import closed_loop
import holdout
import libero_run as lab
import regrasp_holdout
import release_check
import rua_vision
import smolvla
import wait_regrasp


STATES = range(21, 31)
FROZEN = {
    "src/lab/wait_regrasp.py": "8a6bd5ff0366f70be16bfeed2551d37042c1403e37a8b24c713a18ed660e1c03",
    "src/lab/regrasp_holdout.py": "dcf43011a5618e4e90d16f922c0894381a011bd2bd62eaefccf1d0d6c1fad7dc",
}


def protocol():
    for name, expected in FROZEN.items():
        if hashlib.sha256((lab.ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed since f00f546: {name}")
    # This also validates the earlier regrasp, tracking and VLA manifests.
    meta = wait_regrasp.protocol("selective")
    return dict(meta, controller_revision="f00f546", wait_mode="selective",
                frozen_sha256={**meta["frozen_sha256"], **FROZEN}, holdout_states=list(STATES))


def trial_meta(meta, state):
    if type(state) is not int or state not in STATES:
        raise ValueError("Expected cookie box state 21 through 30")
    return dict(meta, config=dict(meta["config"], initial_state_id=state))


def pending(root, meta):
    for state in STATES:
        trial = trial_meta(meta, state)
        for mode in holdout.MODES:
            path = root / mode / f"state-{state}"
            if not path.exists():
                yield path, trial, mode
                continue
            record = holdout.read_trial(path, trial, mode)
            if (record["reason"] not in regrasp_holdout.STOPS
                    or (mode == "smolvla_rua" and "wait" not in record["recovery"])):
                raise ValueError(f"Incomplete wait recording: {path}")


def run(root, resume):
    meta = protocol()
    path = root / "protocol.json"
    if resume:
        if json.loads(path.read_text()) != meta:
            raise ValueError("Wait holdout protocol mismatch")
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
        controller = None
        if mode == "smolvla_rua":
            controller = wait_regrasp.WaitAndPlace(policy[0].reset, vision, mode=meta["wait_mode"])
        closed_loop.rollout(path, trial, policy, rng, intervention=controller,
                            after_success=release_check.after_success)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.resume)

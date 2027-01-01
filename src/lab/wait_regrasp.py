"""Let SmolVLA try to recover a missed grasp before a single RUA retry."""

import argparse
import json
from pathlib import Path

import closed_loop
import holdout
import regrasp
import regrasp_holdout
import release_check
import rua_vision
import smolvla


STATES = (8, 13, 18)
WAIT_LIMIT = 35
MAX_WAIT_OFFSET_RADII = 0.5
MODES = ("wait", "approach", "selective")


def lateral_offset(wrist, radius):
    """Horizontal error in bowl radii using the frozen detector's circle fit."""
    import numpy as np

    # EmptyGrasp already checked the pixel count, radius and rank for this frame.
    r, g, b = wrist[:210].astype(np.int16).transpose(2, 0, 1)
    y, x = np.where((r - b > 45) & (g - b > 35) & (abs(r - g) < 22))
    design = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    (cx, _, _), _, _, _ = np.linalg.lstsq(design, x * x + y * y, rcond=None)
    return float(abs(cx - wrist.shape[1] / 2) / radius)


class WaitForRegrasp:
    """Hold the first empty-grasp signal while the policy keeps moving."""

    def __init__(self, measure=regrasp.rim_radius, *, mode="selective"):
        if mode not in MODES:
            raise ValueError("Unknown wait mode")
        self.first = regrasp.EmptyGrasp(measure)
        self.mode = mode
        self.offset = None
        self.peak = None
        self.step = 0
        self.miss = None
        self.opened = None
        self.reclosed = None
        self.low = None
        self.narrow = 0
        self.result = None

    @property
    def start_z(self):
        # Keep the original approach height for the frozen retreat controller.
        return self.first.start_z

    def observe(self, view):
        i = self.step
        self.step += 1
        if self.result is not None:
            return None
        if self.miss is None:
            miss = self.first.observe(view)
            if miss is not None:
                self.miss = dict(step=i, **miss)
                self.peak = view["state"][2]
                if self.mode == "selective":
                    self.offset = lateral_offset(view["wrist"], miss["radius_px"])
                    if self.offset > MAX_WAIT_OFFSET_RADII:
                        self.result = dict(step=i, outcome="misaligned", **miss)
                        return miss
            return None

        state = view["state"]
        gap = abs(state[6] - state[7])
        self.peak = max(self.peak, state[2])
        if self.opened is None and gap >= 0.060:
            self.opened = i
        if self.opened is not None and self.reclosed is None and gap < 0.060:
            self.reclosed = i
            self.low = state[2]
        if self.low is not None:
            self.low = min(self.low, state[2])
        rise = state[2] - (self.low if self.low is not None else self.start_z)
        self.narrow = self.narrow + 1 if gap < 0.003 else 0
        expired = i - self.miss["step"] >= WAIT_LIMIT
        approaching = (self.mode == "approach" and self.reclosed is None and gap >= 0.030
                       and self.peak - state[2] >= 0.050)
        if not expired and not approaching and (self.reclosed is None or rise < 0.020):
            return None

        radius = self.first.measure(view["wrist"])
        start = self.first.start_radius
        outcome = None
        if approaching and radius is not None and radius < 0.50 * start:
            outcome = "off_target"
        elif self.reclosed is not None and rise >= 0.020:
            if 0.003 <= gap < 0.016 and radius is not None and radius >= 0.60 * start:
                outcome = "self_grasp"
            elif self.narrow >= 2 and rise >= 0.050 and radius is not None and radius < 0.75 * start:
                outcome = "second_miss"
        if outcome is None:
            if not expired:
                return None
            # Never open the fingers on a possible grasp just because time ran out.
            outcome = "stalled" if gap >= 0.060 or self.narrow >= 2 else "uncertain"
        evidence = dict(gap_m=gap, rise_m=rise, start_radius_px=start, radius_px=radius)
        self.result = dict(step=i, outcome=outcome, **evidence)
        return evidence if outcome in ("second_miss", "stalled", "off_target") else None

    def report(self):
        info = dict(limit=WAIT_LIMIT, first_miss=self.miss, opened=self.opened,
                    reclosed=self.reclosed, result=self.result)
        if self.mode == "selective":
            info["lateral_offset_radii"] = self.offset
        return info


class WaitAndPlace(regrasp.RegraspAndPlace):
    def __init__(self, reset_policy, classify, measure=regrasp.rim_radius, *, mode="selective"):
        super().__init__(reset_policy, classify)
        # Regrasp replaces the detector after its one reset, so no second wait.
        self.measure = measure
        self.wait = WaitForRegrasp(measure, mode=mode)
        self.detector = self.wait

    def report(self):
        return dict(super().report(), wait=self.wait.report())


def protocol(mode="selective"):
    meta = dict(regrasp_holdout.protocol(), controller="WaitAndPlace", wait_limit=WAIT_LIMIT,
                holdout_states=list(STATES))
    if mode == "approach":
        meta["watch_approach"] = True
    elif mode == "selective":
        meta["max_wait_offset_radii"] = MAX_WAIT_OFFSET_RADII
    elif mode != "wait":
        raise ValueError("Unknown wait mode")
    return meta


def run(root, resume, mode):
    meta = protocol(mode)
    path = root / "protocol.json"
    if resume:
        if json.loads(path.read_text()) != meta:
            raise ValueError("Different wait protocol")
    else:
        root.mkdir(parents=True)
        path.write_text(json.dumps(meta, indent=2) + "\n")
    todo = []
    for state in STATES:
        trial = dict(meta, config=dict(meta["config"], initial_state_id=state))
        directory = root / f"state-{state}"
        if directory.exists():
            record = holdout.read_trial(directory, trial, "smolvla_rua")
            if record["reason"] not in regrasp_holdout.STOPS or "wait" not in record["recovery"]:
                raise ValueError(f"Incomplete wait trial: {directory}")
        else:
            todo.append((directory, trial))
    if not todo:
        print("All wait trials completed")
        return
    import torch

    print("Gripper probe", closed_loop.probe(meta["config"]))
    vision = rua_vision.Overlap()
    policy = smolvla.load_policy(meta["config"]["seed"])
    rng = torch.get_rng_state()
    for directory, trial in todo:
        print("Starting", directory)
        controller = WaitAndPlace(policy[0].reset, vision, mode=mode)
        record = closed_loop.rollout(directory, trial, policy, rng, intervention=controller,
                                     after_success=release_check.after_success)
        print(record["recovery"]["wait"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mode", choices=MODES, default="selective")
    args = parser.parse_args()
    run(args.directory, args.resume, args.mode)

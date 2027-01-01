"""One RUA-supervised SmolVLA regrasp on LIBERO-Spatial 03, state 8."""

import argparse
import json
import math
import time
from pathlib import Path

import closed_loop
import cookie_holdout
import libero_run as lab
import release_check
import rua
import rua_vision
import smolvla
import track_plate


def rim_radius(wrist):
    """Fit the bowl's gold rim above the finger occlusion in the wrist camera."""
    import numpy as np

    r, g, b = wrist[:210].astype(np.int16).transpose(2, 0, 1)
    y, x = np.where((r - b > 45) & (g - b > 35) & (abs(r - g) < 22))
    if len(x) < 100:
        return None
    design = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    (u, v, c), _, rank, _ = np.linalg.lstsq(design, x * x + y * y, rcond=None)
    squared = u * u + v * v + c
    if rank == 3 and 30**2 <= squared <= 145**2:
        return float(math.sqrt(squared))
    return None


class EmptyGrasp:
    """Watch the first closure of an attempt, before the gripper reopens."""

    def __init__(self, measure=rim_radius):
        self.measure = measure
        self.start_z = None
        self.start_radius = None
        self.narrow = 0
        self.finished = False

    def observe(self, view):
        state = view["state"]
        gap = abs(state[6] - state[7])
        if self.finished:
            return None
        if self.start_z is None:
            if gap >= 0.060:
                return None
            self.start_z = state[2]
            self.start_radius = self.measure(view["wrist"])
        if gap >= 0.060:
            self.finished = True
            return None
        self.start_z = min(self.start_z, state[2])
        self.narrow = self.narrow + 1 if gap < 0.003 else 0
        rise = state[2] - self.start_z
        if self.narrow < 2 or rise < 0.05 or self.start_radius is None:
            return None
        radius = self.measure(view["wrist"])
        if radius is None or radius >= self.start_radius * 0.75:
            return None
        self.finished = True
        return dict(gap_m=gap, rise_m=rise, start_radius_px=self.start_radius, radius_px=radius)


class Regrasp:
    """None delegates to SmolVLA. Only the retreat overrides the policy."""

    def __init__(self, reset_policy, measure=rim_radius):
        self.reset_policy = reset_policy
        self.measure = measure
        self.detector = EmptyGrasp(measure)
        self.history = []
        self.events = []
        self.controller = None
        self.target = None
        self.retry_step = None
        self.step = 0

    def retreat(self, view):
        # A new tool controller starts with the gripper open.
        delta = [max(-1.0, min(1.0, (t - s) * 70))
                 for t, s in zip(self.target, view["state"][:3], strict=True)]
        return {"tool": "move", "delta": delta + [0, 0, 0]}

    def __call__(self, view, *, deadline):
        if time.monotonic() >= deadline:
            raise lab.StopEpisode("timeout")
        i = self.step
        self.step += 1
        state = view["state"]
        if self.controller is None or self.retry_step is not None:
            miss = self.detector.observe(view)
            if miss is None:
                if self.controller is None:
                    self.history.append(state[:3])
                return None
            self.events.append(dict(step=i, **miss))
            if self.retry_step is not None:
                raise lab.StopEpisode("retry_limit")
            self.target = next((pose for pose in reversed(self.history)
                                if pose[2] >= self.detector.start_z + 0.15), None)
            if self.target is None:
                raise lab.StopEpisode("no_approach_pose")
            self.controller = rua.Controller(self.retreat, view["task"], max_retries=0,
                                             observe=lambda public, task: public)
        if len(self.controller.trace) < self.controller.max_decisions:
            return self.controller(view, deadline=deadline)
        if abs(state[6] - state[7]) < 0.065 or state[2] < self.detector.start_z + 0.10:
            raise lab.StopEpisode("retreat_failed")
        self.reset_policy()
        self.detector = EmptyGrasp(self.measure)
        self.retry_step = i
        return None

    def report(self):
        return dict(kind="regrasp", misses=self.events, target=self.target,
                    retry_step=self.retry_step,
                    decisions=self.controller.trace if self.controller else [])


class RegraspAndPlace(Regrasp):
    """Delegate placement to the unchanged #16 controller only after the retry."""

    def __init__(self, reset_policy, classify):
        super().__init__(reset_policy)
        self.placement = track_plate.TrackingRetry(classify, smooth=True)

    def __call__(self, view, *, deadline):
        action = super().__call__(view, deadline=deadline)
        if self.retry_step is not None:
            return self.placement(view, deadline=deadline)
        return action

    def report(self):
        return dict(super().report(), placement=self.placement.report())


def run(directory, place=False):
    import torch

    trial = cookie_holdout.trial_meta(cookie_holdout.protocol(), 8)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    print("Gripper probe", closed_loop.probe(trial["config"]))
    vision = rua_vision.Overlap() if place else None
    policy = smolvla.load_policy(trial["config"]["seed"])
    supervisor = (RegraspAndPlace(policy[0].reset, vision) if place
                  else Regrasp(policy[0].reset))
    record = closed_loop.rollout(directory, trial, policy, torch.get_rng_state(),
                                 intervention=supervisor, after_success=release_check.after_success)
    print(json.dumps(record["recovery"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--place", action="store_true", help="enable #16 placement after retry")
    args = parser.parse_args()
    run(args.directory, place=args.place)

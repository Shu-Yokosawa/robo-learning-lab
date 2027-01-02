"""Correct the rim grasp during the existing single retry, then resume transport."""

import argparse
import json
from pathlib import Path

import approach_holdout
import approach_release
import closed_loop
import grasp_faults
import libero_run as lab
import rua
import rua_vision
import smolvla


STATES = (24, 28, 29)
# Canonical 256 px wrist view, relative to the center between the open fingers.
FINGER_MID_X = 128
TARGET = (FINGER_MID_X - 7, 105)
HEIGHT = 0.949


def rim_landmarks(wrist):
    """Left edge and top of one wide, bright gold arc above the fingers."""
    import numpy as np
    from scipy.ndimage import binary_dilation, label

    r, g, b = wrist[:210].astype(np.int16).transpose(2, 0, 1)
    gold = ((r - b > 45) & (g - b > 35) & (abs(r - g) < 22)
            & (r > 145) & (g > 140) & (b > 45))
    regions, count = label(binary_dilation(gold, iterations=2))
    arcs = []
    for i in range(1, count + 1):
        y, x = np.where(gold & (regions == i))
        if len(y) >= 100 and np.ptp(x) >= 55:
            arcs.append([float(np.percentile(x, 3)), float(y.min())])
    return arcs[0] if len(arcs) == 1 else None


def correction(point, z):
    u, v = point

    def clip(value, limit):
        return max(-limit, min(limit, value))

    dx = clip((TARGET[1] - v) * 0.024, 0.52)
    dy = clip((u - TARGET[0]) * 0.029, 0.9)
    dz = max(-0.72, min(0.4, (HEIGHT - z) * 48)) if abs(u - TARGET[0]) < 45 else 0
    return [dx, dy, dz, 0, 0, 0]


class RimAssist(approach_release.ApproachRelease):
    """No extra regrasp. Each phase is bounded by the standard ten tool decisions."""

    def __init__(self, reset_policy, classify):
        super().__init__(reset_policy, classify)
        self.begin = self.transport = None
        self.phases = {}
        self.samples = []
        self.stop = None

    def halt(self, why):
        self.stop = why
        raise lab.StopEpisode("agent_finished")

    def __call__(self, view, *, deadline):
        i = self.step
        action = super().__call__(view, deadline=deadline)
        if (action is not None or self.retry_step is None or self.monitor.target is None
                or self.transport is not None):
            return action
        s = view["state"]
        gap = abs(s[6] - s[7])
        if self.begin is None:
            if s[2] > 1.006 or gap < 0.065 or view["last_grip_request"] >= 0:
                return None
            self.begin = i
        elapsed = i - self.begin
        if elapsed < 11:
            point = rim_landmarks(view["wrist"])
            self.samples.append(dict(step=i, point=point, z=s[2]))
            if point is None or gap < 0.065 or not 0.930 <= s[2] <= 1.015:
                self.halt("invalid_approach")
            if elapsed == 10 and (abs(point[0] - TARGET[0]) > 32
                                  or abs(point[1] - TARGET[1]) > 35 or abs(s[2] - HEIGHT) > 0.010):
                self.halt("outside_grasp")
        if elapsed < 10:
            phase = "align"
            request = dict(tool="move", delta=correction(point, s[2]))
        elif elapsed < 20:
            phase = "close"
            request = dict(tool="gripper", command="close")
        elif elapsed < 30:
            if gap > 0.025 or gap < 0.003:
                self.halt("lost_grip")
            phase = "lift"
            request = dict(tool="move", delta=[0, 0, 0.65, 0, 0, 0])
        else:
            if not 0.003 <= gap < 0.016 or s[2] < self.samples[-1]["z"] + 0.055:
                self.halt("unconfirmed_lift")
            # Discard queued approach actions. The next VLA input is the lifted pose.
            self.reset_policy()
            self.transport = i
            return None
        if phase not in self.phases:
            tool = rua.Controller(lambda public: public, view["task"], max_retries=0,
                                  observe=lambda public, _: public)
            tool.grip = view["last_grip_request"]
            self.phases[phase] = tool
        return self.phases[phase](request, deadline=deadline)

    def report(self):
        return dict(super().report(), rim=dict(begin=self.begin, transport=self.transport,
                    target=list(TARGET), height=HEIGHT, samples=self.samples, stop=self.stop,
                    phases={key: tool.trace for key, tool in self.phases.items()}))


def protocol():
    return dict(approach_holdout.protocol(), holdout_states=list(STATES),
                controller="RimAssist", policy="rim", controller_revision="bd98538+rim",
                rim_target=list(TARGET), rim_height=HEIGHT)


def run(root):
    import torch

    meta = protocol()
    root.mkdir(parents=True)
    (root / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Gripper probe", closed_loop.probe(meta["config"]))
    vision = rua_vision.Overlap()
    policy = smolvla.load_policy(meta["config"]["seed"])
    rng = torch.get_rng_state()
    for state in STATES:
        trial = approach_holdout.trial_meta(meta, state)
        directory = root / f"state-{state}"
        print("Starting", directory)
        grasp_faults.rollout(directory, trial, policy, rng, vision, agent_factory=RimAssist)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)

"""Detect an uncommanded release, relocate the bowl and request one SmolVLA retry."""

import argparse
import math
from pathlib import Path

import closed_loop
import grasp_faults
import regrasp
import rua_vision
import smolvla
import wait_regrasp


def bowl_center(front):
    """Find one isolated dark, textured bowl in the tabletop part of the front image."""
    import numpy as np
    from scipy.ndimage import find_objects, label

    neutral = (np.ptp(front, axis=2) < 14) & (front.max(axis=2) < 198)
    regions, _ = label(neutral)
    centers = []
    for i, (y, x) in enumerate(find_objects(regions), 1):
        if (y.start < 128 or not 28 <= x.stop - x.start <= 48
                or not 22 <= y.stop - y.start <= 42):
            continue
        pixels = front[y, x][regions[y, x] == i]
        if len(pixels) >= 400 and (pixels.max(axis=1) < 83).sum() >= 80 and pixels.std() >= 20:
            centers.append([(x.start + x.stop - 1) / 2, (y.start + y.stop - 1) / 2])
    return centers[0] if len(centers) == 1 else None


class DropMonitor:
    """Only the prior intended command is available, never the applied disturbance."""

    def __init__(self, locate=bowl_center, radius=regrasp.rim_radius):
        self.locate, self.radius = locate, radius
        self.origin = self.anchor = self.held = self.release = None
        self.peak = 0
        self.samples = []
        self.target = None
        self.finished = False

    def observe(self, view, i):
        if self.finished:
            return None
        if i == 0:
            self.origin = self.locate(view["front"])
        grip = view["last_grip_request"]
        if grip is None or grip <= 0:
            if self.held is not None:
                self.release = i
                self.finished = True
            self.anchor = None
            return None
        s = view["state"]
        gap = abs(s[6] - s[7])
        if 0.003 <= gap < 0.016:
            if self.anchor is None or s[2] < self.anchor[2]:
                self.anchor = s[:3]
            if s[2] - self.anchor[2] >= 0.03:
                radius = self.radius(view["wrist"])
                if radius is not None:
                    if self.held is None:
                        self.held = i
                    self.peak = max(self.peak, radius)
        if self.held is None or self.origin is None:
            return None
        radius = self.radius(view["wrist"]) if gap >= 0.020 else None
        center = self.locate(view["front"]) if radius is not None and radius < 0.75 * self.peak else None
        if center is None:
            self.samples.clear()
            return None
        self.samples.append(dict(step=i, center=center, gap_m=gap, radius_px=radius))
        recent = self.samples[-4:]
        if len(recent) < 4 or any(math.dist(a["center"], b["center"]) > 2.5
                                  for a in recent for b in recent):
            return None
        # Relative image displacement on the fixed camera's tabletop plane.
        u, v = [sum(r["center"][k] for r in recent) / 4 for k in (0, 1)]
        dx, dy = (v - self.origin[1]) / 300, (self.origin[0] - u) / 440
        self.finished = True
        if math.hypot(dx, dy) > 0.18:
            return None
        self.target = [self.anchor[0] + dx, self.anchor[1] + dy, self.anchor[2] + 0.15]
        return dict(gap_m=gap, rise_m=s[2] - self.anchor[2],
                    start_radius_px=self.peak, radius_px=radius, cause="drop")

    def report(self):
        return dict(origin=self.origin, anchor=self.anchor, held=self.held,
                    planned_release=self.release, peak_radius_px=self.peak,
                    observations=self.samples, target=self.target)


class DropDetector:
    """Preserve the selective policy for initial empty grasps."""

    def __init__(self, wait, monitor):
        self.wait, self.monitor = wait, monitor

    @property
    def start_z(self):
        if self.monitor.target is not None:
            return self.monitor.anchor[2]
        return self.wait.start_z

    def observe(self, view):
        i = self.wait.step
        miss = self.wait.observe(view)
        if miss is not None or self.wait.miss is not None:
            return miss
        return self.monitor.observe(view, i)


class DropRecovery(wait_regrasp.WaitAndPlace):
    def __init__(self, reset_policy, classify):
        super().__init__(reset_policy, classify)
        self.monitor = DropMonitor()
        self.detector = DropDetector(self.wait, self.monitor)

    def retreat(self, view):
        if self.monitor.target is not None:
            self.target = self.monitor.target
        return super().retreat(view)

    def report(self):
        return dict(super().report(), drop=self.monitor.report())


def trial_meta():
    return dict(grasp_faults.protocol(), policy="drop", fault="open",
                window=grasp_faults.WINDOWS["open"], controller="DropRecovery")


def run(path, trial=None, controller=DropRecovery):
    import torch

    if path.exists():
        raise FileExistsError(path)
    trial = trial or trial_meta()
    print("Gripper probe", closed_loop.probe(trial["config"]))
    vision = rua_vision.Overlap()
    policy = smolvla.load_policy(trial["config"]["seed"])
    grasp_faults.rollout(path, trial, policy, torch.get_rng_state(), vision,
                         agent_factory=controller)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)

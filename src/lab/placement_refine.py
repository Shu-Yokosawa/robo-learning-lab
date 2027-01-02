"""Recheck the carried rim and start descent without dropping the closing command."""

import argparse
import hashlib
import json
import math
from collections import deque
from pathlib import Path

import approach_holdout
import approach_release as original
import closed_loop
import grasp_faults
import libero_run as lab
import rim_assist
import rua_vision
import smolvla
import track_plate


STATES = (24, 28)
RIM_SHA256 = "da84d0ae6addcc33168e0bb102a0186d252c743ddfbccbbca55f3a4a7647e4c8"


def wide_center(wrist, *, join_radius=6):
    """Fit a single broad gold arc, including pixels above the original crop."""
    import numpy as np
    from scipy.ndimage import binary_dilation, label

    r, g, b = wrist[:210].astype(np.int16).transpose(2, 0, 1)
    mask = ((r - b > 45) & (g - b > 35) & (abs(r - g) < 22)
            & (r > 145) & (g > 140) & (b > 45))
    # Join short gaps only for component selection. Fit and check the circle
    # against the original gold pixels, never the dilated mask.
    regions, count = label(binary_dilation(mask, iterations=join_radius))
    centers = []
    for i in range(1, count + 1):
        y, x = np.where(mask & (regions == i))
        if len(x) < 100 or np.ptp(x) < 70 or np.ptp(y) < 40:
            continue
        design = np.column_stack([2*x, 2*y, np.ones(len(x))])
        (u, v, c), _, rank, _ = np.linalg.lstsq(design, x*x + y*y, rcond=None)
        if (rank == 3 and 50**2 <= c + u*u + v*v <= 125**2 and abs(u - 128) >= 22
                and 0 <= u < 256 and 100 <= v <= 240 and np.std(np.hypot(x-u, y-v)) < 4):
            centers.append([round(float(u), 2), round(float(v), 2)])
    return centers[0] if len(centers) == 1 else None


class RefinedApproach(original.Approach):
    """Reuse #23's take-over, release thresholds, stop conditions and tool limits."""

    join_radius = 6
    wait_for_lateral = True

    def __init__(self, fallback):
        super().__init__(fallback)
        self.recent = deque(maxlen=3)

    def orientation(self, wrist):
        primary = original.grip_side(wrist)
        center = wide_center(wrist, join_radius=self.join_radius)
        if center is None:
            self.recent.clear()
        else:
            self.recent.append(center)
        if len(self.recent) == 3 and all(math.dist(c, center) <= 6 for c in self.recent):
            side = 1 if center[0] > 128 else -1
            if primary is not None and primary != side:
                return None
            return side, center, "wide" if primary is None else "both"
        return None if primary is None else (primary, None, "original")

    def measure(self, view):
        s = view["state"]
        if not 0.003 <= abs(s[6]-s[7]) < 0.016 or view["last_grip_request"] <= 0:
            self.recent.clear()
            return None
        self.low = min(self.low, s[2]) if self.low is not None else s[2]
        if self.start is None and s[2] - self.low < 0.065:
            return None
        result = self.orientation(view["wrist"])
        if result is None:
            return None
        side, center, source = result
        if self.side is not None and self.side != side:
            return None
        found = track_plate.locate(view["front"], self.region) if self.region else None
        self.missing = 0 if found else self.missing + 1
        if not found and (self.start is None or self.missing > 2):
            return None
        self.region = found or self.region
        x, y = original.plate_xy(self.region)
        dy = y - 0.027 * side - s[1]
        # With only the wide estimate, let transport reduce lateral error
        # before committing the bounded descent to a more uncertain grasp.
        if self.wait_for_lateral and self.start is None and source == "wide" and abs(dy) > 0.009:
            return None
        dz = self.low + 0.035 - s[2]
        # Acquire the plate with the same nominal lateral offset. Refine depth
        # during descent when the wrist sees the bowl ahead of the fingers.
        ahead = 0.0
        if center and (self.start is not None or abs(dz) <= 0.008):
            ahead = min(0.020, max(0.0, (195 - center[1]) * 0.00075))
        return dict(step=self.step - 1, target=self.region, measured=bool(found),
                    side=side, center=center, source=source, ahead_m=ahead,
                    error_m=[x - ahead - s[0], dy, dz])

    def adjust(self, view):
        # measure() requires a positive grip request. Carry it through the first
        # motion instead of spending a decision issuing a separate close.
        self.align.grip = view["last_grip_request"]
        dx, dy, dz = self.log[-1]["error_m"]
        delta = [max(-limit, min(limit, d * 65)) for d, limit in
                 zip([dx, dy, dz], [0.55, 0.55, 1.0], strict=True)]
        return {"tool": "move", "delta": delta + [0, 0, 0]}


class RefinedPlacement(rim_assist.RimAssist):
    approach = RefinedApproach

    def __call__(self, view, *, deadline):
        if self.monitor.target and self.retry_step is None and not isinstance(self.placement, RefinedApproach):
            self.placement = self.approach(self.placement)
        return super().__call__(view, deadline=deadline)


class EarlyApproach(RefinedApproach):
    wait_for_lateral = False


class EarlyPlacement(RefinedPlacement):
    approach = EarlyApproach


class InitialApproach(EarlyApproach):
    join_radius = 3


class InitialPlacement(RefinedPlacement):
    approach = InitialApproach


def protocol(*, trial="final"):
    if hashlib.sha256((lab.ROOT / "src/lab/rim_assist.py").read_bytes()).hexdigest() != RIM_SHA256:
        raise ValueError("Rim assistance changed since #26")
    meta = rim_assist.protocol()
    result = dict(meta, holdout_states=list(STATES), policy="refine", controller="RefinedPlacement",
                  controller_revision="7a65a3a+refine",
                  frozen_sha256={**meta["frozen_sha256"], "src/lab/rim_assist.py": RIM_SHA256})
    if trial != "initial":
        result["join_radius_px"] = RefinedApproach.join_radius
    if trial == "final":
        result["wait_for_lateral"] = True
    return result


FACTORIES = {"initial": InitialPlacement, "early": EarlyPlacement, "final": RefinedPlacement}


def run(root, *, trial="final"):
    import torch

    meta = protocol(trial=trial)
    factory = FACTORIES[trial]
    root.mkdir(parents=True)
    (root / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Gripper probe", closed_loop.probe(meta["config"]))
    vision = rua_vision.Overlap()
    policy = smolvla.load_policy(meta["config"]["seed"])
    rng = torch.get_rng_state()
    for state in STATES:
        config = approach_holdout.trial_meta(meta, state)
        directory = root / f"state-{state}"
        print("Starting", directory)
        grasp_faults.rollout(directory, config, policy, rng, vision, agent_factory=factory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trial", choices=FACTORIES, default="final")
    args = parser.parse_args()
    run(args.directory, trial=args.trial)

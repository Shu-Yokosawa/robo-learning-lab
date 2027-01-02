"""Bounded visual approach and release after a single drop recovery."""

import argparse
import math
from pathlib import Path

import drop_recovery
import libero_run as lab
import rua
import track_plate


def plate_xy(region):
    """Intersect the canonical 256 px agentview ray with the plate rim plane."""
    # LIBERO tabletop agentview extrinsics, 45 degree vertical field of view.
    u, v = region[:2]
    f = 128 / math.tan(math.pi / 8)
    down = v - 127.5
    scale = (1.61035 - 0.920) / (0.628266 * f + 0.777998 * down)
    return 0.658613 + scale * (0.628266 * down - 0.777998 * f), scale * (127.5 - u)


def grip_side(wrist):
    """Identify which side of the fingers contains the high arc of the gold rim."""
    import numpy as np
    from scipy.ndimage import binary_dilation, label

    r, g, b = wrist[80:165].astype(np.int16).transpose(2, 0, 1)
    gold = (r - b > 45) & (g - b > 35) & (abs(r - g) < 22)
    regions, count = label(binary_dilation(gold, iterations=3))
    arcs = []
    for i in range(1, count + 1):
        _, x = np.where(gold & (regions == i))
        if len(x) >= 100 and np.ptp(x) >= 70:
            arcs.append(float(np.median(x)))
    if len(arcs) != 1:
        return None
    offset = arcs[0] - 128
    return None if abs(offset) < 22 else (1 if offset > 0 else -1)


class Approach:
    """Take over only on approach with a confirmed lift and a visible target."""

    def __init__(self, fallback):
        self.fallback = fallback
        self.region = None
        self.low = self.side = self.start = self.release = None
        self.align = self.open = None
        self.step = 0
        self.log = []
        self.missing = 0

    def measure(self, view):
        s = view["state"]
        gap = abs(s[6] - s[7])
        if not 0.003 <= gap < 0.016 or view["last_grip_request"] <= 0:
            return None
        if self.low is None or s[2] < self.low:
            self.low = s[2]
        if self.start is None and s[2] - self.low < 0.065:
            return None
        side = grip_side(view["wrist"])
        if side is None or (self.side is not None and self.side != side):
            return None
        found = track_plate.locate(view["front"], self.region) if self.region else None
        self.missing = 0 if found else self.missing + 1
        # The descending hand can briefly occlude the rim.
        if not found and (self.start is None or self.missing > 2):
            return None
        self.region = found or self.region
        x, y = plate_xy(self.region)
        # Nominal lateral finger-to-bowl offset for a rim grasp.
        error = [x - s[0], y - 0.027 * side - s[1], self.low + 0.035 - s[2]]
        return dict(step=self.step - 1, target=self.region, measured=bool(found),
                    side=side, error_m=error)

    def adjust(self, view):
        if len(self.align.trace) == 1:
            return {"tool": "gripper", "command": "close"}
        dx, dy, dz = self.log[-1]["error_m"]
        delta = [max(-limit, min(limit, d * 65)) for d, limit in
                 zip([dx, dy, dz], [0.55, 0.55, 0.95], strict=True)]
        return {"tool": "move", "delta": delta + [0, 0, 0]}

    @staticmethod
    def tools(agent, task):
        return rua.Controller(agent, task, max_retries=0, observe=lambda v, _: v)

    def __call__(self, view, *, deadline):
        i = self.step
        self.step += 1
        if self.open:
            return self.open(view, deadline=deadline)
        if not i or self.fallback.inner.controller is not None:
            action = self.fallback(view, deadline=deadline)
            self.region = self.fallback.inner.agent.region
            return action
        sample = self.measure(view)
        if self.start is None:
            if sample is None or math.hypot(*sample["error_m"][:2]) > 0.045:
                return self.fallback(view, deadline=deadline)
            self.start, self.side = i, sample["side"]
            self.align = self.tools(self.adjust, view["task"])
        if sample is None:
            raise lab.StopEpisode("agent_finished")
        self.log.append(sample)
        dx, dy, dz = sample["error_m"]
        if math.hypot(dx, dy) <= 0.009 and abs(dz) <= 0.008 and sample["measured"]:
            self.release = i
            self.open = self.tools(lambda _: {"tool": "gripper", "command": "open"}, view["task"])
            return self.open(view, deadline=deadline)
        return self.align(view, deadline=deadline)

    def report(self):
        result = self.fallback.report()
        if self.align:
            result.update(decisions=self.align.trace + (self.open.trace if self.open else []),
                          camera="front", tracking=self.log, approach_step=self.start,
                          release_step=self.release, grip_side=self.side, low_m=self.low)
        return result


class ApproachRelease(drop_recovery.DropRecovery):
    def __call__(self, view, *, deadline):
        if self.monitor.target and self.retry_step is None and not isinstance(self.placement, Approach):
            self.placement = Approach(self.placement)
        return super().__call__(view, deadline=deadline)


def trial_meta():
    return dict(drop_recovery.trial_meta(), policy="approach", controller="ApproachRelease")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    drop_recovery.run(parser.parse_args().directory, trial_meta(), ApproachRelease)

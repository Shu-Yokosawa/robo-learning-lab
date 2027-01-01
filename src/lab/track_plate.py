"""Track the plate during front-camera retries in LIBERO-Spatial 03, state 7."""

import argparse
import json
import math
from pathlib import Path

import challenge
import closed_loop
import cookie_holdout
import holdout
import recovery
import recovery_suite
import release_check
import reobserve
import rua
import rua_vision
import smolvla


def locate(image, previous, radius=4):
    import numpy as np

    cx, cy, rx, ry = previous
    r, g, b = image.astype(np.int16).transpose(2, 0, 1)
    y, x = np.where((r - g > 35) & (r - b > 35))
    near = (abs(x - cx) <= rx + radius + 3) & (abs(y - cy) <= ry + radius + 3)
    x, y = x[near], y[near]
    if len(x) < 16 or np.ptp(x) < rx or np.ptp(y) < ry * 0.65:
        return None
    a = np.arange(-radius, radius + 1)
    u, v = (m.reshape(-1, 1) for m in np.meshgrid(a, a))
    # The visible red stripes are usually inside the outer edge.
    dist = np.sqrt(((x - cx - u) / rx)**2 + ((y - cy - v) / ry)**2)
    score = np.minimum((dist - 0.94)**2, 0.05).mean(axis=1)
    score += 0.00025 * (u[:, 0]**2 + v[:, 0]**2)
    best = score.argmin()
    if score[best] > 0.025:
        return None
    return [cx + int(u[best, 0]), cy + int(v[best, 0]), rx, ry]


class SmoothCorrection(reobserve.RetryCorrection):
    """Filter the front residual and reduce descent when the rim is obscured."""

    visible = True
    filtered = None

    def __call__(self, view):
        request = super().__call__(view)
        if not self.use_front or request["tool"] == "finish":
            return request
        current = self.offsets[-1]
        if self.filtered is None:
            self.filtered = current
        else:
            self.filtered = [(3 * a + b) / 4 for a, b in zip(self.filtered, current, strict=True)]
        if request["tool"] != "move":
            return request
        delta = request["delta"]
        if delta[2] < 0 and not self.visible:
            delta[2] *= 2 / 3
        n = len(self.offsets)
        if n >= 4:
            u, v = self.filtered
            delta[0] = max(-0.85, min(0.85, -v / 4))
            delta[1] = max(-0.6, min(0.6, u / 10))
        if n >= 6:
            delta[2] = max(-0.3, min(0.3, (self.start_z - 0.024 - view["state"][2]) * 60))
        return request


class TrackingRetry(reobserve.Reobserve):
    """Refresh the target before the existing front-camera offset calculation."""

    def __init__(self, classify, *, smooth=False, fixed_center=False):
        super().__init__(classify, front=True)
        self.fixed_center = fixed_center
        self.smooth = smooth
        if smooth:
            self.inner.agent = SmoothCorrection(classify)
        self.history = []
        self.misses = 0
        self.initial = None

    def __call__(self, view, *, deadline):
        agent = self.inner.agent
        if (self.first_miss is not None and (not self.observations or agent.use_front)
                and agent.region is not None and len(self.inner.controller.trace) < 10):
            if not self.history:
                self.initial = agent.region
            found = locate(view["front"], agent.region)
            if self.smooth:
                agent.visible = found is not None
            if found is None:
                self.misses += 1
                if self.misses > 3:
                    agent.region = None
            else:
                self.misses = 0
                # The control experiment keeps the visibility signal but freezes the center.
                if not self.fixed_center:
                    agent.region = found
            self.history.append(dict(step=self.step, measured=found is not None,
                                     target=agent.region))
        return super().__call__(view, deadline=deadline)

    def report(self):
        info = dict(super().report(), initial_region=self.initial, tracking=self.history)
        if self.smooth:
            info["smooth"] = True
        if self.fixed_center:
            info["fixed_center"] = True
        return info


def run(directory, smooth=False, fixed_center=False):
    import torch

    trial = cookie_holdout.trial_meta(cookie_holdout.protocol(), 7)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    print("Gripper probe", closed_loop.probe(trial["config"]))
    controller = TrackingRetry(rua_vision.Overlap(), smooth=smooth, fixed_center=fixed_center)
    policy = smolvla.load_policy(trial["config"]["seed"])
    result = closed_loop.rollout(directory, trial, policy, torch.get_rng_state(),
                                 intervention=controller, after_success=release_check.after_success)
    print(json.dumps(result["recovery"]))


def tracking_rows(record):
    """Join the controller log to simulator positions for post-run analysis only."""
    info = record["recovery"]
    frames = record["frames"]
    start = len(record["predictions"])
    initial_plate = frames[start]["plate"][:2]
    rows = []
    for i in range(start, len(frames)):
        frame = frames[i]
        entry = info["tracking"][i - start] if i - start < len(info["tracking"]) else None
        if entry and entry["step"] != i:
            raise ValueError("Unexpected tracking step")
        target = entry["target"] if entry else None
        offset = info["offsets_px"][i - start] if entry else None
        rows.append(dict(step=i, detected=entry["measured"] if entry else None,
                         target_x_px=target[0] if target else None,
                         target_y_px=target[1] if target else None,
                         offset_x_px=round(offset[0], 3) if offset else None,
                         offset_y_px=round(offset[1], 3) if offset else None,
                         xy_mm=round(math.dist(frame["plate"][:2], frame["bowl"][:2]) * 1000, 2),
                         plate_shift_mm=round(math.dist(initial_plate, frame["plate"][:2]) * 1000, 2)))
    return rows


def first_target_effect(directory, record):
    """Hold only the center fixed on the same images. Stop at the first divergence."""
    import numpy as np
    from PIL import Image

    info = record["recovery"]
    cls = SmoothCorrection if info.get("smooth") else reobserve.RetryCorrection
    agent = cls(None)
    agent.region = info["initial_region"]
    agent.use_front = True
    grip = -1.0
    for entry in info["tracking"]:
        i = entry["step"]
        agent.visible = entry["measured"]
        with Image.open(directory / f"front-{i:03d}.png") as image:
            request = agent(dict(front=np.asarray(image), state=record["frames"][i]["state"]))
        _, action = rua.parse_tool(request, grip)
        actual = record["steps"][i]["action"] if i < len(record["steps"]) else None
        if action != actual:
            return i + 1
        if action is not None:
            grip = action[-1]
    return None


def review(directory, reference):
    trial = cookie_holdout.trial_meta(cookie_holdout.protocol(), 7)
    baseline, fixed = (reference / mode / "state-7" for mode in holdout.MODES)
    base = holdout.read_trial(baseline, trial, "smolvla")
    old = holdout.read_trial(fixed, trial, "smolvla_rua")
    current = holdout.read_trial(directory, trial, "smolvla_rua")
    previous = recovery.compare(old, base)
    row = recovery_suite.trial_row(directory, baseline, 7)
    info = current["recovery"]
    if (previous["success"] or previous["baseline_success"]
            or previous["vla_steps"] != row["vla_steps"]
            or previous["first_miss"] != info["first_miss"]
            or previous["retry_step"] != info["retry_step"] or info["camera"] != "front"
            or [p["raw"] for p in old["predictions"]] != [p["raw"] for p in current["predictions"]]):
        raise ValueError("Expected the same missed placement and retry as #15")
    smooth = info.get("smooth", False)
    fixed_center = info.get("fixed_center", False)
    cookie_holdout.audit_controller(
        directory, current,
        factory=lambda classify: TrackingRetry(classify, smooth=smooth, fixed_center=fixed_center),
    )
    log = tracking_rows(current)
    row.update(smooth=smooth, fixed_center=fixed_center,
               first_changed_action=first_target_effect(directory, current),
               fixed_steps=len(old["steps"]), fixed_seconds=previous["seconds"],
               fixed_xy_m=challenge.diagnose(old)["final_xy_m"],
               total_steps=len(current["steps"]), total_decisions=row["decisions"] + 1,
               retry_step=info["retry_step"], detected=sum(t["measured"] for t in info["tracking"]))
    row.update(cookie_holdout.diagnostics(base, current))
    challenge.write_csv(directory, [row])
    (directory / "tracking").mkdir(exist_ok=True)
    challenge.write_csv(directory / "tracking", log)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smooth", action="store_true", help="use coupled height and filtered XY control")
    parser.add_argument("--fixed-center", action="store_true", help="keep visibility checks but freeze the center")
    parser.add_argument("--review", type=Path, metavar="COOKIE_HOLDOUT")
    args = parser.parse_args()
    if args.review:
        review(args.directory, args.review)
    else:
        run(args.directory, smooth=args.smooth, fixed_center=args.fixed_center)

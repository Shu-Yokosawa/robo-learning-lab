"""Retry a failed wrist measurement once on fresh LIBERO observations."""

import argparse
import json
import time
from pathlib import Path

import challenge
import closed_loop
import holdout
import libero_run as lab
import recovery
import recovery_suite
import release_check
import rua_vision
import smolvla


def plate_region(front):
    """Find the broad red-striped ellipse in the lower half of the fixed camera."""
    import numpy as np

    r, g, b = front.astype(np.int16).transpose(2, 0, 1)
    y, x = np.where((r - g > 35) & (r - b > 35))
    x, y = x[y >= 128], y[y >= 128]
    ordered = np.sort(x)
    candidates = []
    for group in np.split(ordered, np.flatnonzero(np.diff(ordered) > 6) + 1):
        if len(group) < 100:
            continue
        left, right = int(group.min()), int(group.max())
        rows = y[(x >= left) & (x <= right)]
        top, bottom = int(rows.min()), int(rows.max())
        if 34 <= right - left <= 56 and 24 <= bottom - top <= 42:
            candidates.append([(left + right) / 2, (top + bottom) / 2,
                               (right - left) / 2, (bottom - top) / 2])
    return candidates[0] if len(candidates) == 1 else None


def front_offset(front, region):
    """Estimate the dark bowl base relative to its expected position on the plate."""
    import numpy as np

    if region is None:
        return None
    cx, cy, rx, ry = region
    y, x = np.where(front.max(axis=2) < 95)
    nearby = (abs(x - cx) < 1.35 * rx) & (abs(y - cy) < 1.2 * ry)
    x, y = x[nearby], y[nearby]
    rows = np.flatnonzero(np.bincount(y) >= 6)
    if len(rows) < 5:
        return None
    bottom = int(rows[-1])
    u = float(np.median(x[(y >= bottom - 3) & (y <= bottom)])) - cx
    v = bottom - (cy + 0.56 * ry)
    if (u / rx) ** 2 + (v / ry) ** 2 > 1:
        return None
    return [u, v]


class RetryCorrection(recovery.Correction):
    """Keep wrist control unchanged unless a fresh front observation is selected."""

    use_front = False
    region = None

    def __call__(self, view):
        if not self.use_front:
            return super().__call__(view)
        offset = front_offset(view["front"], self.region)
        self.offsets.append(offset)
        if offset is None or max(map(abs, offset)) < 3:
            return {"tool": "finish"}
        if self.start_z is None:
            self.start_z = view["state"][2]
            return {"tool": "gripper", "command": "close"}
        if len(self.offsets) <= 4 and view["state"][2] > self.start_z - 0.022:
            return {"tool": "move", "delta": [0, 0, -0.85, 0, 0, 0]}
        u, v = offset
        dx = max(-0.6, min(0.6, -v / 6))
        dy = max(-0.6, min(0.6, u / 16))
        return {"tool": "move", "delta": [dx, dy, 0, 0, 0, 0]}


class Reobserve:
    """Defer the first correction while the rims are occluded, never repeat a move."""

    def __init__(self, classify, measure=recovery.rim_offset, *, limit=16, front=False):
        if type(limit) is not int or not 1 <= limit <= 16:
            raise ValueError("Expected 1 to 16 new observations")
        self.limit = limit
        self.measure = measure
        self.front = front
        self.inner = recovery.Handoff(RetryCorrection(classify, measure))
        self.step = 0
        self.first_miss = None
        self.observations = []
        self.retry_step = None

    def __call__(self, view, *, deadline):
        if time.monotonic() >= deadline:
            raise lab.StopEpisode("timeout")
        i = self.step
        self.step += 1
        agent = self.inner.agent
        if self.front and i == 0:
            agent.region = plate_region(view["front"])
        if self.first_miss is not None and self.retry_step is None:
            offset = self.measure(view["wrist"])
            if self.front and offset is None and len(self.observations) == 0:
                # Only retry from the front while the releasing hand is still close.
                offset = front_offset(view["front"], agent.region)
                agent.use_front = offset is not None
            self.observations.append({"step": i, "offset_px": offset})
            if offset is None and len(self.observations) < self.limit:
                return None
            self.retry_step = i
        try:
            return self.inner(view, deadline=deadline)
        except lab.StopEpisode as stop:
            if (str(stop) != "agent_finished" or self.first_miss is not None
                    or agent.offsets != [None] or agent.vision is not None):
                raise
            self.first_miss = i
            agent.offsets.clear()
            # The only decision so far was finish. Keep the same bounded
            # controller and charge that decision against its original budget.
            return None

    def report(self):
        info = self.inner.report()
        if self.first_miss is not None:
            # Keep the movement log aligned with executed RUA steps.
            info["initial_decision"] = info["decisions"][0]
            info["decisions"] = info["decisions"][1:]
        return dict(info, first_miss=self.first_miss, retry_step=self.retry_step,
                    camera="front" if self.inner.agent.use_front else "wrist",
                    region=self.inner.agent.region,
                    observations=self.observations, limit=self.limit)


def run(directory, front):
    import torch

    meta = challenge.trial_meta(challenge.protocol(), 3)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    print("Gripper probe", closed_loop.probe(meta["config"]))
    vision = rua_vision.Overlap()
    policy = smolvla.load_policy(meta["config"]["seed"])
    controller = Reobserve(vision, front=front)
    record = closed_loop.rollout(directory, meta, policy, torch.get_rng_state(),
                                 intervention=controller, after_success=release_check.after_success)
    print(json.dumps(record["recovery"]))


def verify_images(directory, info):
    """Recompute each measurement from the stored camera frames."""
    import numpy as np
    from PIL import Image

    def read(camera, i):
        with Image.open(directory / f"{camera}-{i:03d}.png") as image:
            return np.asarray(image)

    camera = info.get("camera", "wrist")
    first, retry = info["first_miss"], info["retry_step"]
    if camera not in ("front", "wrist"):
        raise ValueError("Unknown retry camera")
    if camera == "front":
        region = plate_region(read("front", 0))
        if (region is None or region != info["region"] or retry != first + 1
                or info["vision"] is not None):
            raise ValueError("Invalid front retry")
    for i in range(first, retry + int(camera == "front")):
        if recovery.rim_offset(read("wrist", i)) is not None:
            raise ValueError("Skipped a visible wrist measurement")
    for i, saved in enumerate(info["offsets_px"], retry):
        image = read(camera, i)
        measured = front_offset(image, region) if camera == "front" else recovery.rim_offset(image)
        if saved != measured:
            raise ValueError("Recorded measurement differs from image")


def review(directory, reference):
    trial = challenge.trial_meta(challenge.protocol(), 3)
    baseline = reference / "smolvla/task-03"
    base = holdout.read_trial(baseline, trial, "smolvla")
    old = holdout.read_trial(reference / "smolvla_rua/task-03", trial, "smolvla_rua")
    current = holdout.read_trial(directory, trial, "smolvla_rua")
    previous = recovery.compare(old, base)
    row = recovery_suite.trial_row(directory, baseline, 0)
    info = current["recovery"]
    first = info["first_miss"]
    retry = info["retry_step"]
    frames = info["observations"]
    if (previous["success"] or previous["baseline_success"] or previous["rua_steps"]
            or previous["offsets_px"] != [None] or previous["vla_steps"] != first
            or [p["raw"] for p in old["predictions"]] !=
               [p["raw"] for p in current["predictions"][:first]]):
        raise ValueError("Expected the same failed first measurement as #13")
    if (retry != row["vla_steps"] or not 1 <= len(frames) <= info["limit"] <= 16
            or [f["step"] for f in frames] != list(range(first + 1, retry + 1))
            or any(f["offset_px"] is not None for f in frames[:-1])
            or frames[-1]["offset_px"] != info["offsets_px"][0]
            or info["initial_decision"] != {"tool": "finish"} or row["decisions"] + 1 > 10):
        raise ValueError("Inconsistent re-observation history")
    verify_images(directory, info)
    row.update(camera=info.get("camera", "wrist"), previous_steps=first,
               previous_seconds=previous["seconds"], total_steps=len(current["steps"]),
               reobservations=len(frames), retry_step=retry, vision_answer=(
                   info["vision"]["answer"] if info["vision"] else None),
               total_decisions=row["decisions"] + 1,
               final_xy_m=challenge.diagnose(current)["final_xy_m"])
    challenge.write_csv(directory, [row])
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--front", action="store_true", help="allow a front-camera retry")
    parser.add_argument("--review", type=Path, metavar="CHALLENGE")
    args = parser.parse_args()
    if args.review:
        review(args.directory, args.review)
    else:
        run(args.directory, args.front)

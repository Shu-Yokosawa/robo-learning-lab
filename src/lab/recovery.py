"""One local SmolVLA + RUA correction on LIBERO-Spatial 00, initial state 2."""

import argparse
import json
import math
import time
from pathlib import Path

import closed_loop
import libero_run as lab
import rua
import rua_vision
import smolvla
import smolvla_review


def rim_offset(wrist):
    """Fit circles to the red stripes and gold edge in this task's wrist view."""
    import numpy as np

    def center(mask):
        y, x = np.where(mask)
        if len(x) < 100:
            return None
        design = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
        (u, v, c), _, rank, _ = np.linalg.lstsq(design, x * x + y * y, rcond=None)
        if rank != 3 or not 40**2 <= c + u * u + v * v <= 145**2:
            return None
        return float(u), float(v)

    # Exclude the fingers at the bottom of the 256x256 frame.
    r, g, b = wrist[:210].astype(np.int16).transpose(2, 0, 1)
    plate = center((r - g > 35) & (r - b > 35))
    bowl = center((r - b > 45) & (g - b > 35) & (abs(r - g) < 22))
    if plate is None or bowl is None:
        return None
    return [bowl[0] - plate[0], bowl[1] - plate[1]]


class Correction:
    """A single vision decision followed by bounded, image-guided tool calls."""

    def __init__(self, classify, measure=rim_offset):
        self.classify = classify
        self.measure = measure
        self.vision = None
        self.offsets = []
        self.start_z = None

    def __call__(self, view):
        offset = self.measure(view["wrist"])
        self.offsets.append(offset)
        if offset is None or not all(map(math.isfinite, offset)) or math.hypot(*offset) < 20:
            return {"tool": "finish"}
        z = view["state"][2]
        if self.vision is None:
            self.vision = self.classify(view["wrist"])
            if self.vision["answer"] != "Yes":
                return {"tool": "finish"}
            self.start_z = z
            return {"tool": "gripper", "command": "close"}
        # At release in this camera pose, image down maps to +X and right to -Y
        # for a correction. Limit the descent to the first three movements.
        u, v = offset
        dx = max(-0.65, min(0.65, v / 40))
        dy = max(-0.60, min(0.60, -u / 80))
        dz = -0.75 if len(self.offsets) <= 4 and z > self.start_z - 0.015 else 0.0
        return {"tool": "move", "delta": [dx, dy, dz, 0, 0, 0]}


class Handoff:
    """Return None to continue SmolVLA. Never switch back after release."""

    def __init__(self, agent):
        self.agent = agent
        self.closed = False
        self.controller = None
        self.seconds = 0.0

    def __call__(self, view, *, deadline):
        if self.controller is None:
            gap = abs(view["state"][6] - view["state"][7])
            self.closed |= gap < 0.016
            if not self.closed or gap < 0.030:
                return None
            # closed_loop has already selected and copied the public fields.
            self.controller = rua.Controller(self.agent, view["task"], max_retries=0,
                                             observe=lambda public, task: public)
        start = time.monotonic()
        try:
            return self.controller(view, deadline=deadline)
        finally:
            self.seconds += time.monotonic() - start

    def report(self):
        return {"model": rua_vision.REPO, "revision": rua_vision.REVISION,
                "question": rua_vision.QUESTION, "vision": self.agent.vision,
                "tool_seconds": round(self.seconds, 4), "offsets_px": self.agent.offsets,
                "decisions": self.controller.trace if self.controller else []}


def compare(record, baseline):
    """Only evaluation sees the original trial. Check every pre-intervention frame."""
    if (baseline["mode"] != "smolvla" or baseline["success"]
            or baseline["reason"] != "step_limit" or record["mode"] != "smolvla_rua"):
        raise ValueError("Expected a failed baseline and a hybrid trial")
    for key in ("config", "task", "sources", "versions", "asset_revision", "n_action_steps"):
        if record[key] != baseline[key]:
            raise ValueError(f"Different trial settings: {key}")
    n = len(record["predictions"])
    actions = len(record["steps"]) - n
    if (not 0 <= actions <= 10 or len(record["frames"]) != len(record["steps"]) + 1
            or len(baseline["frames"]) != len(baseline["steps"]) + 1):
        raise ValueError("Inconsistent intervention or frame count")
    if (record["steps"][:n] != baseline["steps"][:n]
            or record["frames"][:n + 1] != baseline["frames"][:n + 1]):
        raise ValueError("Trajectory diverged before RUA")
    return {"baseline_steps": len(baseline["steps"]), "vla_steps": n, "rua_steps": actions,
            "recovered": bool(actions and record["success"]),
            "baseline_seconds": baseline["elapsed_seconds"], "seconds": record["elapsed_seconds"],
            "cloud_cost_jpy": record["cloud_cost_jpy"], "reason": record["reason"],
            **record["recovery"]}


def run(directory, baseline_path):
    import torch

    if directory.exists():
        raise FileExistsError(directory)
    meta = lab.metadata()
    meta["config"].update(initial_state_id=2, max_steps=280, timeout_seconds=900)
    baseline = json.loads((baseline_path / "result.json").read_text())
    if baseline["config"] != meta["config"]:
        raise ValueError("Expected the state 2 recording from #6")
    closed_loop.probe(meta["config"])
    agent = Correction(rua_vision.Overlap())
    policy = smolvla.load_policy(meta["config"]["seed"])
    directory.parent.mkdir(exist_ok=True, parents=True)
    closed_loop.rollout(directory, meta, policy, torch.get_rng_state(), intervention=Handoff(agent))
    record = json.loads((directory / "result.json").read_text())
    report = compare(record, baseline)
    report.update(smolvla_review.video(directory, record))
    text = json.dumps(report, indent=2, allow_nan=False)
    (directory / "comparison.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    run(args.directory, args.baseline)

"""Validate recorded actions and images, and export synchronized two-camera video."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from closed_loop import command
from libero_run import summary


def metrics(record):
    steps, frames = record["steps"], record["frames"]
    if record["mode"] != "smolvla" or len(frames) != len(steps) + 1:
        raise ValueError("Expected a closed-loop recording with an initial observation")
    if (record["reason"] == "success") != record["success"]:
        raise ValueError("Result does not match stop reason")
    if steps and (any(s["success"] for s in steps[:-1])
                  or steps[-1]["success"] != record["success"]):
        raise ValueError("Result does not match terminal step")
    clipped = 0
    first_close = first_open_after_close = None
    for i, (step, prediction) in enumerate(zip(steps, record["predictions"], strict=True), 1):
        raw = prediction["raw"]
        if command(raw) != step["action"]:
            raise ValueError("Recorded command differs from policy conversion")
        clipped += raw[:6] != step["action"][:6]
        if raw[-1] > 0 and first_close is None:
            first_close = i
        if raw[-1] < 0 and first_close is not None and first_open_after_close is None:
            first_open_after_close = i
    last = frames[-1]
    return {
        "state": record["config"]["initial_state_id"], "success": record["success"],
        "reason": record["reason"], "steps": len(steps),
        "elapsed_seconds": record["elapsed_seconds"], "cloud_cost_jpy": record["cloud_cost_jpy"],
        "arm_clipped_steps": clipped,
        "first_close_step": first_close, "first_reopen_step": first_open_after_close,
        "last_gripper_command": steps[-1]["action"][-1] if steps else None,
        "max_lift_m": max(f["bowl"][2] for f in frames) - frames[0]["bowl"][2],
        "final_xy_distance_m": math.dist(last["bowl"][:2], last["plate"][:2]),
    }


def images(directory, frames):
    import numpy as np
    from PIL import Image

    for index, frame in enumerate(frames):
        views = []
        for key in ("front", "wrist"):
            path = directory / f"{key}-{index:03d}.png"
            with Image.open(path) as image:
                if hashlib.sha256(image.tobytes()).hexdigest() != frame[key]:
                    raise ValueError(f"Frame mismatch: {path}")
                views.append(np.array(image))
        yield np.concatenate(views, axis=1)


def video(directory, record):
    import av
    import numpy as np

    path = directory / "rollout.mp4"
    frames = record["frames"]
    with av.open(str(path), "w") as movie:
        stream = movie.add_stream("libx264", rate=record["fps"])
        stream.width, stream.height = 512, 256
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "15", "preset": "fast"}
        for rgb in images(directory, frames):
            movie.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        movie.mux(stream.encode())
    # H.264 with chroma subsampling is lossy. Check frame count, timestamps
    # and per-frame mean absolute channel error against the ordered PNG pairs.
    with av.open(str(path)) as movie:
        worst = 0.0
        pairs = zip(movie.decode(video=0), images(directory, frames), strict=True)
        for i, (decoded, rgb) in enumerate(pairs):
            if not math.isclose(decoded.time, i / record["fps"], abs_tol=1e-5):
                raise ValueError(f"Video timestamp mismatch at frame {i}")
            delta = decoded.to_ndarray(format="rgb24").astype(np.int16) - rgb
            worst = max(worst, float(np.abs(delta).mean()))
            if worst > 5:
                raise ValueError(f"Video mismatch at frame {i}")
    return {"video_frames": len(frames), "max_frame_mae": round(worst, 3)}


def review(root):
    records, rows = [], []
    for directory in sorted(root.glob("state-*")):
        record = json.loads((directory / "result.json").read_text())
        row = metrics(record)
        if row["state"] != len(rows) or directory.name != f"state-{row['state']}":
            raise ValueError("Unexpected state ID or missing recording")
        row.update(video(directory, record))
        rows.append(row)
        records.append(record)
    if not rows:
        raise ValueError("No recordings found")
    report = {**summary(records), "trials": rows}
    text = json.dumps(report, indent=2, allow_nan=False)
    (root / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    review(parser.parse_args().directory)

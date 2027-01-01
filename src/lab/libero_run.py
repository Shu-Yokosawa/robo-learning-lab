"""Run and replay one offline LeRobot LIBERO-Spatial episode on CPU."""

import argparse
import ctypes
import hashlib
import json
import math
import os
import time
import tomllib
from collections import Counter
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import libero_assets

ROOT = libero_assets.ROOT
CONFIG = ROOT / "experiments/libero_spatial_00.toml"
ACTION = [0.0, 0.3, 0.0, 0.0, 0.0, 0.0, -1.0]


class StopEpisode(Exception):
    """A controller stopped without issuing a simulator action."""


def validate_task(config, task_name, state_count):
    if config["task_name"] != task_name:
        raise ValueError(f"Unexpected task: {task_name}")
    # LeRobot otherwise wraps an out-of-range episode index modulo state_count.
    state = config["initial_state_id"]
    if type(state) is not int or not 0 <= state < state_count:
        raise ValueError(f"Invalid initial state ID: {state}")


def software_device():
    # EGL can enumerate a hardware device first, even with LIBGL_ALWAYS_SOFTWARE.
    from mujoco.egl import egl_ext as egl

    address = egl.eglGetProcAddress("eglQueryDeviceStringEXT")
    if address:
        query = ctypes.CFUNCTYPE(ctypes.c_char_p, egl.EGLDeviceEXT, egl.EGLint)(address)
        for index, device in enumerate(egl.eglQueryDevicesEXT()):
            extensions = query(device, egl.EGL_EXTENSIONS) or b""
            if b"EGL_MESA_device_software" in extensions.split():
                return str(index)
    raise RuntimeError("Mesa EGL software device unavailable")


def environment(config):
    libero_assets.verify()
    os.environ.update(
        MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
        HF_HUB_OFFLINE="1", WANDB_MODE="disabled", OMP_NUM_THREADS="1",
        LIBERO_CONFIG_PATH=str(ROOT / ".local/libero-config"),
    )
    os.environ["MUJOCO_EGL_DEVICE_ID"] = software_device()
    from libero.libero import benchmark
    from lerobot.sim.integrations.libero import LiberoEnv, get_task_init_states

    suite = benchmark.get_benchmark_dict()[config["suite"]]()
    task_id = config["task_id"]
    if type(task_id) is not int or not 0 <= task_id < suite.get_num_tasks():
        raise ValueError("Invalid task ID")
    states = get_task_init_states(suite, task_id)
    validate_task(config, suite.get_task(task_id).name, len(states))
    return LiberoEnv(
        suite, task_id, config["suite"], episode_index=config["initial_state_id"],
        obs_type="pixels_agent_pos", init_states=True,
    )


def valid_action(action):
    return isinstance(action, list) and len(action) == 7 and all(
        type(x) in (int, float) and -1 <= x <= 1 for x in action
    )


def episode(env, config, actions, capture, clock=time.monotonic, convert=list):
    limit, seconds = config["max_steps"], config["timeout_seconds"]
    if type(limit) is not int or limit <= 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected positive step and time limits")
    start = clock()
    obs, info = env.reset(seed=config["seed"])
    frames = [capture(0, obs)]
    steps = []
    success = bool(info["is_success"])
    reason = "success" if success else "step_limit"
    for index in range(limit):
        if success:
            break
        if clock() - start >= seconds:
            reason = "timeout"
            break
        if callable(actions):
            try:
                action = actions(obs, deadline=start + seconds)
            except StopEpisode as stop:
                reason = str(stop)
                break
            if clock() - start >= seconds:
                reason = "timeout"
                break
        else:
            action = actions[index] if index < len(actions) else None
        if not valid_action(action):
            reason = "invalid_action"
            break
        obs, reward, terminated, truncated, info = env.step(convert(action))
        success = bool(info["is_success"])
        steps.append({"action": action, "reward": float(reward), "success": success})
        frames.append(capture(index + 1, obs))
        if success:
            reason = "success"
            break
        if terminated or truncated:
            reason = "terminated" if terminated else "truncated"
            break
        if clock() - start >= seconds:
            reason = "timeout"
            break
    return {"success": success, "reason": reason, "steps": steps, "frames": frames,
            "elapsed_seconds": round(clock() - start, 4)}


def frame(directory, index, obs, replay):
    from lerobot.sim.integrations.libero import canonical_observation
    from PIL import Image

    canonical = canonical_observation(obs)
    data = {
        "eef_position": obs["robot_state"]["eef"]["pos"].tolist(),
        "state": canonical["observation.state"].tolist(),
    }
    for name, key in (("front", "image"), ("wrist", "image2")):
        rgb = canonical[f"observation.images.{key}"]
        path = directory / f"{name}-{index:03d}.png"
        data[name] = hashlib.sha256(rgb.tobytes()).hexdigest()
        if replay:
            with Image.open(path) as saved:
                if saved.tobytes() != rgb.tobytes():
                    raise ValueError(f"Replay mismatch: {path}")
        else:
            Image.fromarray(rgb).save(path)
    return data


def check_replay(result, previous):
    for key in ("reason", "success", "steps"):
        if result[key] != previous[key]:
            raise ValueError(f"Replay mismatch: {key}")
    for actual, saved in zip(result["frames"], previous["frames"], strict=True):
        # Initial recordings predate the eight-dimensional policy state.
        if "state" not in saved:
            actual = {k: v for k, v in actual.items() if k != "state"}
        if actual != saved:
            raise ValueError("Replay mismatch: frames")


def metadata():
    pins = dict(line.split("==") for line in
                (ROOT / "requirements/libero.txt").read_text().splitlines())
    versions = {name: version(name) for name in ("lerobot", "hf-libero", "mujoco", "robosuite")}
    for name, installed in versions.items():
        if installed != pins[name]:
            raise ValueError(f"{name} version mismatch. Run make libero-setup")
    return {"versions": versions, "asset_revision": libero_assets.REVISION,
            "config": tomllib.loads(CONFIG.read_text())}


def write_record(path, data):
    record = json.dumps(data, allow_nan=False, indent=2)
    path.write_text(record + "\n")
    template = Path(__file__).with_name("replay.html").read_text()
    path.with_name("replay.html").write_text(
        template.replace("__RECORD__", record.replace("<", r"\u003c"))
    )


def execute(directory, replay):
    meta = metadata()
    config = meta["config"]
    path = directory / "result.json"
    if replay:
        previous = json.loads(path.read_text())
        if any(previous[k] != v for k, v in meta.items()):
            raise ValueError("Replay configuration or version mismatch")
        actions = [row["action"] for row in previous["steps"]]
    else:
        actions = [ACTION] * config["max_steps"]
    import numpy as np

    with closing(environment(config)) as env:
        if not replay:
            directory.mkdir(parents=True, exist_ok=False)
        result = episode(
            env, config, actions,
            lambda index, obs: frame(directory, index, obs, replay),
            convert=lambda action: np.asarray(action, dtype=np.float32),
        )
    if replay:
        check_replay(result, previous)
        print(f"Replay matched {len(result['frames'])} frames per camera")
    else:
        write_record(path, {**meta, "task": env.task_description, **result})
    print(path, result["reason"], len(result["steps"]), "steps")
    if result["reason"] in ("timeout", "invalid_action"):
        raise SystemExit(1)


def summary(records):
    if any(row.get("mode") in {"rua_mock", "offline"} for row in records):
        raise ValueError("Mock and offline predictions are not evaluation episodes")
    return {"episodes": len(records), "successes": sum(row["success"] for row in records),
            "steps": sum(len(row["steps"]) for row in records),
            "reasons": dict(Counter(row["reason"] for row in records))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "replay"):
        commands.add_parser(name).add_argument("directory", type=Path)
    commands.add_parser("summary").add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "summary":
        records = [json.loads((d / "result.json").read_text()) for d in args.directories]
        print(json.dumps(summary(records), indent=2))
    else:
        execute(args.directory, args.command == "replay")


if __name__ == "__main__":
    main()

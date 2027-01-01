"""Local SmolVLA evaluation on the fixed LIBERO-Spatial bowl task."""

import argparse
import json
import math
import time
from contextlib import closing
from pathlib import Path

import libero_run as lab
import smolvla


def command(values):
    """Match OSC input saturation and PandaGripper.format_action after unnormalizing."""
    if not isinstance(values, list) or len(values) != 7 or not all(
        type(x) in (int, float) and math.isfinite(x) for x in values
    ):
        raise lab.StopEpisode("invalid_action")
    grip = values[-1]
    return [max(-1.0, min(x, 1.0)) for x in values[:6]] + [math.copysign(1.0, grip) if grip else 0.0]


def probe(config):
    import numpy as np

    def gap(obs):
        left, right = obs["robot_state"]["gripper"]["qpos"]
        return float(abs(left - right))

    with closing(lab.environment(config)) as env:
        obs, _ = env.reset(seed=config["seed"])
        robot = env._env.robots[0]
        if (type(robot.gripper).__name__ != "PandaGripper"
                or not np.array_equal(robot.controller.input_min, [-1] * 6)
                or not np.array_equal(robot.controller.input_max, [1] * 6)):
            raise ValueError("Unexpected controller")
        widths = [gap(obs)]
        for value in (0.5, 0.0, -1.015):
            target = robot.gripper.current_action.copy()
            action = command([0.0] * 6 + [value])
            for _ in range(8):
                obs, _, done, truncated, _ = env.step(np.array(action, dtype=np.float32))
                if done or truncated:
                    raise ValueError("Probe interrupted")
            if value == 0 and not np.array_equal(target, robot.gripper.current_action):
                raise ValueError("Zero changed gripper target")
            widths.append(gap(obs))
        if not (widths[0] - widths[1] > 0.01 and widths[3] - widths[2] > 0.01):
            raise ValueError(f"Gripper direction check failed: {widths}")
        return dict(zip(("initial", "close", "hold", "open"), widths, strict=True))


def observation(obs, task):
    import torch
    from lerobot.sim.integrations.libero import canonical_observation

    data = canonical_observation(obs)
    batch = {"observation.state": torch.tensor(data["observation.state"], dtype=torch.float32),
             "task": task}
    for key in ("observation.images.image", "observation.images.image2"):
        batch[key] = torch.from_numpy(data[key].copy()).permute(2, 0, 1).float() / 255
    return batch


def rollout(directory, meta, policy, rng, *, intervention=None, after_success=None):
    import numpy as np
    import torch

    model, pre, post, _ = policy
    config = meta["config"]
    predictions = []
    directory.mkdir()

    def control(obs, *, deadline):
        if intervention is not None:
            from rua import public_observation

            override = intervention(public_observation(obs, env.task_description), deadline=deadline)
            if override is not None:
                return override
        start = time.monotonic()
        with torch.inference_mode():
            batch = pre(observation(obs, env.task_description))
            values = post(model.select_action(batch))[0].tolist()
        action = command(values)
        elapsed = round(time.monotonic() - start, 4)
        if len(predictions) % model.config.n_action_steps == 0:
            print(directory.name, len(predictions), "grip", round(values[-1], 3), elapsed, "s")
        predictions.append({"raw": values, "seconds": elapsed})
        return action

    def capture(index, obs):
        data = lab.frame(directory, index, obs, False)
        # The BDDL goal is (On akita_black_bowl_1 plate_1). Evaluation only.
        scene = env._env.env
        for key, name in (("bowl", "akita_black_bowl_1"), ("plate", "plate_1")):
            data[key] = scene.sim.data.body_xpos[scene.obj_body_id[name]].tolist()
        return data

    with closing(lab.environment(config)) as env:
        if config["max_steps"] != env._max_episode_steps:
            raise ValueError("Unexpected LIBERO-Spatial step limit")
        model.reset()
        torch.set_rng_state(rng)
        result = lab.episode(env, config, control, capture,
                             convert=lambda a: np.asarray(a, dtype=np.float32))
        record = {**meta, "mode": "smolvla", "sources": smolvla.SOURCES,
                  "task": env.task_description, "fps": env.control_freq,
                  "n_action_steps": model.config.n_action_steps, "cloud_cost_jpy": 0,
                  "predictions": predictions[:len(result["steps"])], **result}
        if intervention is not None:
            record.update(mode="smolvla_rua", recovery=intervention.report())
        lab.write_record(directory / "result.json", record)
        if result["success"] and after_success is not None:
            after_success(env, directory, result["frames"][-1])
    print(directory, result["reason"], len(result["steps"]), result["elapsed_seconds"], "s")
    if result["reason"] in ("timeout", "invalid_action"):
        raise SystemExit(1)
    return record


def pending(root, meta, count):
    sources = {key: list(value) for key, value in smolvla.SOURCES.items()}
    for state in range(count):
        directory = root / f"state-{state}"
        config = dict(meta["config"], initial_state_id=state, timeout_seconds=900, max_steps=280)
        trial = dict(meta, config=config)
        if not directory.exists():
            yield directory, trial
            continue
        path = directory / "result.json"
        if not path.is_file():
            raise ValueError(f"Move the interrupted recording out of the run before resuming: {directory}")
        saved = json.loads(path.read_text())
        if (any(saved.get(k) != v for k, v in trial.items())
                or saved.get("mode") != "smolvla" or saved.get("sources") != sources
                or saved.get("reason") not in {"success", "step_limit", "terminated", "truncated"}):
            raise ValueError(f"Incompatible or incomplete recording: {directory}")


def run(root, count, resume=False):
    meta = lab.metadata()
    config = meta["config"]
    path = root / "probe.json"
    if resume:
        if not path.is_file():
            raise ValueError("Cannot resume without the original gripper probe")
    else:
        root.mkdir(parents=True, exist_ok=False)
    todo = list(pending(root, meta, count))
    if not todo:
        print("All requested states are recorded")
        return
    widths = probe(config)
    print("Gripper gap (m)", widths)
    if not resume:
        path.write_text(json.dumps(widths, indent=2) + "\n")
    import torch

    policy = smolvla.load_policy(config["seed"])
    rng = torch.get_rng_state()
    for directory, trial in todo:
        rollout(directory, trial, policy, rng)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--resume", action="store_true", help="skip completed states, never overwrite")
    args = parser.parse_args()
    run(args.directory, args.count, args.resume)

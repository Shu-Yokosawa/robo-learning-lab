"""Run isolated actuation faults in closed loop on LIBERO-Spatial 03."""

import argparse
import json
import time
from contextlib import closing
from pathlib import Path

import closed_loop
import holdout
import libero_run as lab
import regrasp
import regrasp_holdout
import release_check
import rua
import rua_vision
import smolvla
import wait_holdout
import wait_regrasp


STATE = 21
POLICIES = ("smolvla", "immediate", "selective")
# One-based, inclusive windows at 20 Hz. Never feed these to a controller.
WINDOWS = {"shift": [36, 41], "delay": [42, 51], "open": [60, 67]}
HEIGHT = {"height": [41, 48]}
ALL_WINDOWS = WINDOWS | HEIGHT
Y_BIAS = 0.7
Z_BIAS = 1.0


def protocol(height=False):
    reference = wait_holdout.trial_meta(wait_holdout.protocol(), STATE)
    return {key: reference[key] for key in ("versions", "asset_revision", "config",
            "frozen_sha256", "reobserve_sha256", "wait_limit", "max_wait_offset_radii")} | {
        "windows": HEIGHT if height else WINDOWS, "policies": list(POLICIES),
        **({"z_bias": Z_BIAS} if height else {"y_bias": Y_BIAS}),
        "controller_revisions": {"immediate": "470e7d4", "selective": "f00f546"},
    }


def actuate(request, fault, step, *, window=None):
    first, last = ALL_WINDOWS[fault] if window is None else window
    action = request.copy()
    if first <= step <= last:
        if fault == "shift":
            action[1] = min(1.0, action[1] + Y_BIAS)
        elif fault == "height":
            action[2] = min(1.0, action[2] + Z_BIAS)
        else:
            action[-1] = -1.0
    return action


def read(path, trial):
    mode = "smolvla" if trial["policy"] == "smolvla" else "smolvla_rua"
    record = holdout.read_trial(path, trial, mode)
    if record["reason"] not in regrasp_holdout.STOPS:
        raise ValueError(f"Incomplete fault trial: {path}")
    return record


def trials(root, meta):
    for fault, window in meta["windows"].items():
        for policy in POLICIES:
            yield root / fault / policy, dict(meta, fault=fault, window=window, policy=policy)


def rollout(path, trial, policy, rng, vision, *, agent_factory=None):
    import numpy as np
    import torch

    model, pre, post, _ = policy
    config = trial["config"]
    agent = None
    if agent_factory is not None:
        agent = agent_factory(model.reset, vision)
    elif trial["policy"] == "immediate":
        agent = regrasp.RegraspAndPlace(model.reset, vision)
    elif trial["policy"] == "selective":
        agent = wait_regrasp.WaitAndPlace(model.reset, vision, mode="selective")
    predictions, requests = [], []
    path.mkdir(parents=True)

    def control(obs, *, deadline):
        request = None
        if agent is not None:
            view = rua.public_observation(obs, env.task_description)
            if agent_factory is not None:
                view["last_grip_request"] = requests[-1][-1] if requests else None
            request = agent(view, deadline=deadline)
        if request is None:
            start = time.monotonic()
            with torch.inference_mode():
                batch = pre(closed_loop.observation(obs, env.task_description))
                values = post(model.select_action(batch))[0].tolist()
            request = closed_loop.command(values)
            predictions.append(dict(raw=values, seconds=round(time.monotonic() - start, 4)))
        requests.append(request)
        return actuate(request, trial["fault"], len(requests), window=trial["window"])

    def capture(index, obs):
        frame = lab.frame(path, index, obs, False)
        # Positions are saved for evaluation only, outside the observation path.
        scene = env._env.env
        for key, name in (("bowl", "akita_black_bowl_1"), ("plate", "plate_1")):
            frame[key] = scene.sim.data.body_xpos[scene.obj_body_id[name]].tolist()
        if index and index % 40 == 0:
            print(path, "step", index)
        return frame

    with closing(lab.environment(config)) as env:
        if config["max_steps"] != env._max_episode_steps or env.control_freq != 20:
            raise ValueError("Different time base")
        model.reset()
        torch.set_rng_state(rng)
        result = lab.episode(env, config, control, capture,
                             convert=lambda a: np.asarray(a, dtype=np.float32))
        if result["reason"] not in regrasp_holdout.STOPS:
            raise ValueError(f"Incomplete episode: {result['reason']}")
        for step, request in zip(result["steps"], requests, strict=True):
            step["requested"] = request
        record = dict(trial, **result, task=env.task_description, fps=env.control_freq,
                      n_action_steps=model.config.n_action_steps, predictions=predictions,
                      mode="smolvla" if agent is None else "smolvla_rua",
                      sources=smolvla.SOURCES, cloud_cost_jpy=0)
        if agent is not None:
            record["recovery"] = agent.report()
        lab.write_record(path / "result.json", record)
        if result["success"]:
            release_check.after_success(env, path, result["frames"][-1])
        print(path, result["reason"], len(result["steps"]), result["elapsed_seconds"], "s")


def run(root, resume, height=False):
    meta = protocol(height)
    path = root / "protocol.json"
    if resume:
        if json.loads(path.read_text()) != meta:
            raise ValueError("Fault protocol mismatch")
    else:
        root.mkdir(parents=True)
        path.write_text(json.dumps(meta, indent=2) + "\n")
    todo = []
    for directory, trial in trials(root, meta):
        if directory.exists():
            read(directory, trial)
        else:
            todo.append((directory, trial))
    if not todo:
        print("All fault trials completed")
        return
    import torch

    print("Gripper probe", closed_loop.probe(meta["config"]))
    vision = rua_vision.Overlap()
    policy = smolvla.load_policy(meta["config"]["seed"])
    rng = torch.get_rng_state()
    for directory, trial in todo:
        print("Starting", directory)
        rollout(directory, trial, policy, rng, vision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--height", action="store_true", help="separate height probe only")
    args = parser.parse_args()
    run(args.directory, args.resume, args.height)

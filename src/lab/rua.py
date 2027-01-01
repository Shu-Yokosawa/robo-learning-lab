"""A bounded robot tool loop. Only the local scripted agent is wired to the CLI."""

import argparse
import time
from contextlib import closing
from pathlib import Path

import libero_run as lab


def public_observation(obs, task):
    """Copy only the two canonical camera views, proprioception and instruction."""
    from lerobot.sim.integrations.libero import canonical_observation

    return select_fields(canonical_observation(obs), task)


def select_fields(data, task):
    return {
        "task": task,
        "front": data["observation.images.image"].copy(),
        "wrist": data["observation.images.image2"].copy(),
        "state": data["observation.state"].tolist(),
    }


def parse_tool(request, grip):
    if type(request) is not dict:
        raise lab.StopEpisode("invalid_tool")
    name = request.get("tool")
    if type(name) is not str:
        raise lab.StopEpisode("invalid_tool")
    if name in ("finish", "retry") and set(request) == {"tool"}:
        return name, None
    if name == "move" and set(request) == {"tool", "delta"}:
        delta = request["delta"]
        if type(delta) is list and lab.valid_action([*delta, grip]):
            return name, [*delta, grip]
    if name == "gripper" and set(request) == {"tool", "command"}:
        if type(request["command"]) is str and request["command"] in ("open", "close"):
            return name, [0.0] * 6 + [1.0 if request["command"] == "close" else -1.0]
    raise lab.StopEpisode("invalid_tool")


class Controller:
    """One instance per episode. A retry asks for a new decision, never repeats motion."""

    def __init__(self, agent, task, *, max_decisions=10, max_retries=1,
                 observe=public_observation, clock=time.monotonic):
        if type(max_decisions) is not int or not 1 <= max_decisions <= 10:
            raise ValueError("Expected 1 to 10 decisions")
        if type(max_retries) is not int or not 0 <= max_retries <= 1:
            raise ValueError("At most one retry")
        self.agent = agent
        self.task = task
        self.max_decisions = max_decisions
        self.max_retries = max_retries
        self.observe = observe
        self.clock = clock
        self.grip = -1.0
        self.trace = []
        self.retries = 0

    def __call__(self, obs, *, deadline):
        while len(self.trace) < self.max_decisions:
            if self.clock() >= deadline:
                raise lab.StopEpisode("timeout")
            view = self.observe(obs, self.task)
            if self.clock() >= deadline:
                raise lab.StopEpisode("timeout")
            entry = {"tool": None}
            self.trace.append(entry)
            try:
                request = self.agent(view)
            except TimeoutError as exc:
                raise lab.StopEpisode("timeout") from exc
            if self.clock() >= deadline:
                raise lab.StopEpisode("timeout")
            name, action = parse_tool(request, self.grip)
            entry["tool"] = name
            if name == "finish":
                raise lab.StopEpisode("agent_finished")
            if name == "retry":
                if self.retries >= self.max_retries:
                    raise lab.StopEpisode("retry_limit")
                self.retries += 1
                continue
            self.grip = action[-1]
            return action
        raise lab.StopEpisode("decision_limit")


def mock_trial(directory):
    import numpy as np

    replies = iter([
        {"tool": "retry"},
        {"tool": "move", "delta": [0, 0.3, 0, 0, 0, 0]},
        {"tool": "gripper", "command": "close"},
        {"tool": "gripper", "command": "open"},
        {"tool": "finish"},
    ])
    meta = lab.metadata()
    directory.mkdir(parents=True, exist_ok=False)
    with closing(lab.environment(meta["config"])) as env:
        controller = Controller(lambda view: next(replies), env.task_description)
        record = lab.episode(
            env, meta["config"], controller,
            lambda i, obs: lab.frame(directory, i, obs, replay=False),
            convert=lambda action: np.asarray(action, dtype=np.float32),
        )
    report = {
        **meta, **record, "mode": "rua_mock", "task": controller.task,
        "decisions": controller.trace, "retries": controller.retries,
    }
    # Keep scripted runs outside the result.json evaluation stream.
    path = directory / "mock.json"
    lab.write_record(path, report)
    print(path, record["reason"], len(controller.trace), "decisions",
          len(record["steps"]), "actions", controller.retries, "retries")
    if record["reason"] != "agent_finished":
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mock_trial(parser.parse_args().directory)

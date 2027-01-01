"""Probe the fixed RUA handoff on disturbed replays, without SmolVLA re-planning."""

import argparse
from contextlib import closing
from pathlib import Path

import challenge
import holdout
import libero_run as lab
import recovery
import release_check
import rua
import rua_vision
import smolvla_review


# One-based steps on the successful task 04 trajectory. Each fault acts alone.
FAULTS = {"blocked_grip": (51, 129), "early_open": (81, 92), "x_bias": (118, 128)}


def commands(source, fault):
    first, last = FAULTS[fault]
    actions = [s["action"].copy() for s in source["steps"]]
    if len(actions) != 131 or actions[50][-1] != 1 or actions[129][-1] != -1:
        raise ValueError("Expected task 04 reference with close at 51 and opening at 130")
    for action in actions[first - 1:last]:
        if fault == "x_bias":
            action[0] = min(1.0, action[0] + 0.35)
        else:
            action[-1] = -1.0
    # Give all replays the same opportunity to release and trigger the handoff.
    return actions + [[0.0] * 6 + [-1.0] for _ in range(12)]


def replay(directory, source, fault, handoff):
    import numpy as np

    directory.mkdir(parents=True)
    actions = commands(source, fault)
    count = 0

    def control(obs, *, deadline):
        nonlocal count
        if handoff is not None:
            action = handoff(rua.public_observation(obs, env.task_description), deadline=deadline)
            if action is not None:
                return action
        if count == len(actions):
            raise lab.StopEpisode("replay_end")
        count += 1
        return actions[count - 1]

    def capture(index, obs):
        frame = lab.frame(directory, index, obs, False)
        scene = env._env.env
        for key, name in (("bowl", "akita_black_bowl_1"), ("plate", "plate_1")):
            frame[key] = scene.sim.data.body_xpos[scene.obj_body_id[name]].tolist()
        return frame

    config = source["config"]
    with closing(lab.environment(config)) as env:
        result = lab.episode(env, config, control, capture,
                             convert=lambda a: np.asarray(a, dtype=np.float32))
        if result["reason"] not in {"replay_end", "success", "agent_finished", "decision_limit"}:
            raise ValueError(result["reason"])
        first, last = FAULTS[fault]
        if (count < first or result["frames"][:first] != source["frames"][:first]
                or result["steps"][:first - 1] != source["steps"][:first - 1]):
            raise ValueError("Reference trajectory diverged before fault")
        result.update(mode=directory.name, task=env.task_description, config=config,
                      fault=fault, window=[first, last], fps=env.control_freq,
                      replay_steps=count, cloud_cost_jpy=0,
                      recovery=handoff.report() if handoff is not None else None)
        lab.write_record(directory / "result.json", result)
        if result["success"]:
            release_check.after_success(env, directory, result["frames"][-1])
    return result


def compare(base, hybrid):
    n = hybrid["replay_steps"]
    info = hybrid["recovery"]
    tools = [d["tool"] for d in info["decisions"]]
    moves = len(hybrid["steps"]) - n
    if (hybrid["steps"][:n] != base["steps"][:n]
            or hybrid["frames"][:n + 1] != base["frames"][:n + 1]
            or moves != sum(t in ("move", "gripper") for t in tools)
            or not tools and (len(base["steps"]) != n or base["reason"] != hybrid["reason"])):
        raise ValueError("Inconsistent replay pair")
    row = dict(fault=base["fault"], baseline_success=base["success"], success=hybrid["success"],
               baseline_reason=base["reason"], reason=hybrid["reason"],
               baseline_steps=len(base["steps"]), replay_steps=n, rua_steps=moves,
               tools=" ".join(tools), vision=info["vision"]["answer"] if info["vision"] else None,
               baseline_seconds=base["elapsed_seconds"], seconds=hybrid["elapsed_seconds"],
               cloud_cost_jpy=base["cloud_cost_jpy"] + hybrid["cloud_cost_jpy"])
    for prefix, record in (("baseline_", base), ("hybrid_", hybrid)):
        row.update({prefix + k: v for k, v in challenge.diagnose(record).items()})
    return row


def run(root):
    meta = challenge.trial_meta(challenge.protocol(), 4)
    source = holdout.read_trial(root / "smolvla/task-04", meta, "smolvla")
    if not smolvla_review.metrics(source)["success"]:
        raise ValueError("Task 04 reference did not succeed")
    output = root / "faults"
    output.mkdir()
    vision = rua_vision.Overlap()
    rows = []
    for fault in FAULTS:
        path = output / fault
        print("Testing", fault)
        base = replay(path / "replay", source, fault, None)
        handoff = recovery.Handoff(recovery.Correction(vision))
        hybrid = replay(path / "replay_rua", source, fault, handoff)
        row = compare(base, hybrid)
        print(row)
        rows.append(row)
    challenge.write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)

"""Replay a successful hybrid trial and test release separately from its score."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import libero_run as lab
from smolvla_review import video


def check(directory):
    import numpy as np

    record = json.loads((directory / "result.json").read_text())
    if record["mode"] != "smolvla_rua" or not record["success"]:
        raise ValueError("Expected a successful hybrid trial")
    with closing(lab.environment(record["config"])) as env:
        actions = [step["action"] for step in record["steps"]]
        replay = lab.episode(env, record["config"], actions,
                             lambda i, obs: lab.frame(directory, i, obs, True),
                             convert=lambda a: np.asarray(a, dtype=np.float32))
        expected = [{k: v for k, v in f.items() if k not in ("bowl", "plate")}
                    for f in record["frames"]]
        lab.check_replay(replay, dict(record, frames=expected))
        after_success(env, directory, expected[-1])


def after_success(env, directory, terminal):
    """Continue the underlying physics after scoring, without calling the agent."""
    import numpy as np

    output = directory / "release"
    output.mkdir()
    frames, checks = [], []
    for index, dz in enumerate([0.0] * 12 + [0.7] * 10 + [0.0] * 20):
        action = np.array([0, 0, dz, 0, 0, 0, -1], dtype=np.float32)
        raw, _, _, _ = env._env.step(action)
        obs = env._format_raw_obs(raw)
        frames.append(lab.frame(output, index, obs, False))
        checks.append(bool(env._env.check_success()))
    report = {"fps": env.control_freq, "frames": frames, "on_plate": checks,
              "last_20_on_plate": all(checks[-20:]),
              "final_gap_m": abs(frames[-1]["state"][6] - frames[-1]["state"][7]),
              "hand_rise_m": frames[-1]["state"][2] - terminal["state"][2]}
    report.update(video(output, report))
    (output / "check.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "frames"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)

"""Check a single recorded LIBERO observation against the public SmolVLA policy."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

from libero_run import ROOT, valid_action

MODELS = ROOT / ".local/smolvla"
SOURCES = {
    "policy": ("lerobot/smolvla_libero", "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"),
    "vlm": ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "4cde9d208e19519c36917aa170fffc7e381aa0ad"),
}


def verify_files(download=False):
    for line in (ROOT / "requirements/smolvla.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = MODELS / name
        if download and not path.exists():
            from huggingface_hub import hf_hub_download

            repo, revision = SOURCES[path.parent.name]
            hf_hub_download(repo, path.name, revision=revision, local_dir=path.parent, token=False)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected model file: {name}")


def validate_observation(record, index):
    if not 0 <= index < len(record["frames"]):
        raise ValueError("Invalid frame index")
    state = record["frames"][index].get("state")
    if not isinstance(state, list) or len(state) != 8 or not all(
        type(x) in (float, int) and math.isfinite(x) for x in state
    ):
        raise ValueError("Expected eight measured values. Record again with make libero-run")
    if not isinstance(record.get("task"), str) or not record["task"].strip():
        raise ValueError("Missing task instruction")


def action_report(values):
    if len(values) != 7 or not all(math.isfinite(x) for x in values):
        raise ValueError("Invalid policy output")
    return {
        "action": values,
        "in_action_bounds": valid_action(values),
        "out_of_bounds_indices": [i for i, value in enumerate(values) if abs(value) > 1],
    }


def observation(directory, index):
    import numpy as np
    import torch
    from PIL import Image

    record = json.loads((directory / "result.json").read_text())
    validate_observation(record, index)
    frame = record["frames"][index]
    obs = {"observation.state": torch.tensor(frame["state"], dtype=torch.float32),
           "task": record["task"]}
    for camera, key in (("front", "image"), ("wrist", "image2")):
        with Image.open(directory / f"{camera}-{index:03d}.png") as image:
            if image.mode != "RGB" or image.size != (256, 256):
                raise ValueError("Expected RGB 256x256")
            if hashlib.sha256(image.tobytes()).hexdigest() != frame[camera]:
                raise ValueError(f"Frame mismatch: {camera}")
            # Saved pixels are already in LeRobot's camera orientation.
            obs[f"observation.images.{key}"] = torch.from_numpy(
                np.array(image)
            ).permute(2, 0, 1).float() / 255
    return obs


def load_policy(seed=42):
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    verify_files()
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAConfig, SmolVLAPolicy
    from safetensors.torch import load_file

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(seed)
    path = MODELS / "policy"
    config = SmolVLAConfig.from_pretrained(path, local_files_only=True)
    config.device = "cpu"
    config.vlm_model_name = str(MODELS / "vlm")
    # The policy checkpoint already contains all retained VLM layers.
    config.load_vlm_weights = False
    pre, post = make_pre_post_processors(
        config, pretrained_path=str(path), preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "tokenizer_processor": {"tokenizer_name": config.vlm_model_name},
        },
    )
    stats = load_file(path / "policy_preprocessor_step_5_normalizer_processor.safetensors")
    model = SmolVLAPolicy.from_pretrained(
        path, config=config, local_files_only=True, strict=True
    ).float().eval()
    return model, pre, post, stats


def infer(directory, index):
    import torch

    obs = observation(directory, index)
    model, pre, post, stats = load_policy()
    state = obs["observation.state"].clone()
    batch = pre(obs)
    expected = (state - stats["observation.state.mean"]) / (stats["observation.state.std"] + 1e-8)
    torch.testing.assert_close(batch["observation.state"], expected.unsqueeze(0))
    shapes = {k: list(v.shape) for k, v in batch.items() if torch.is_tensor(v)}
    for key, feature in model.config.input_features.items():
        if shapes.get(key) != [1, *feature.shape]:
            raise ValueError(f"Unexpected input shape: {key}")
    start = time.monotonic()
    with torch.inference_mode():
        raw = model.select_action(batch)
        expected_action = raw * stats["action.std"] + stats["action.mean"]
        action = post(raw)
    elapsed = time.monotonic() - start
    torch.testing.assert_close(action, expected_action)
    if tuple(action.shape) != (1, 7):
        raise ValueError("Invalid policy output")
    values = action[0].tolist()
    return {
        "mode": "offline", "sources": SOURCES, "seed": 42, "frame": index,
        "recording": directory.name, "task": obs["task"], "input_shapes": shapes,
        "state": state.tolist(), "normalized_state": batch["observation.state"][0].tolist(),
        **action_report(values),
        "inference_seconds": round(elapsed, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup")
    run = commands.add_parser("infer")
    run.add_argument("recording", type=Path)
    run.add_argument("--frame", type=int, default=0)
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "setup":
        verify_files(download=True)
        print("Verified the SmolVLA checkpoint, processors and tokenizer")
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        result = infer(args.recording, args.frame)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(result, indent=2, allow_nan=False)
        with args.output.open("x") as stream:
            stream.write(text + "\n")
        print(text)
        if not result["in_action_bounds"]:
            print("Outside LIBERO bounds. Diagnostic only. No actions sent.")

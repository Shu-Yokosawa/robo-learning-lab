"""Run one CPU trial and transfer its observations without credentials or Drive."""

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/lab"))
import libero_run as lab


def images(record):
    frames = record["frames"]
    if not frames or len(frames) != len(record["steps"]) + 1:
        raise ValueError("Expected an initial frame and one frame per action")
    return {
        f"{camera}-{i:03d}.png": frame[camera]
        for i, frame in enumerate(frames)
        for camera in ("front", "wrist")
    }


def gpu_info():
    """Report hardware assigned by the runtime, independently of CPU rendering."""
    try:
        fields = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).splitlines()[0]
        name, memory = fields.rsplit(",", 1)
        return name.strip(), int(memory)
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None, None


def run_trial(directory, source, setup_seconds):
    if not math.isfinite(setup_seconds) or setup_seconds < 0:
        raise ValueError("Invalid setup time")
    if directory.exists() or directory.with_name(directory.name + ".zip").exists():
        raise FileExistsError(directory)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    gpu_type, gpu_memory = gpu_info()
    start = time.monotonic()
    lab.execute(directory, replay=False)
    elapsed = time.monotonic() - start
    details = {
        "source": source,
        "revision": revision,
        "python": platform.python_version(),
        "setup_seconds": round(setup_seconds, 3),
        "run_seconds": round(elapsed, 3),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "renderer": "Mesa CPU",
        "gpu_type": gpu_type,
        "gpu_memory_mib": gpu_memory,
        "compute_units": None,
    }
    (directory / "runtime.json").write_text(json.dumps(details, indent=2) + "\n")
    record = json.loads((directory / "result.json").read_text())
    archive = directory.with_name(directory.name + ".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in ("result.json", "runtime.json", *images(record)):
            bundle.write(directory / name, name)
    print(archive)


def import_trial(archive, directory):
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory(
        dir=directory.parent
    ) as tmp:
        # Never extract paths or HTML supplied by the archive.
        members = bundle.infolist()
        if len(members) > 64 or any(m.file_size > 1024 * 1024 for m in members):
            raise ValueError("Unexpected archive size")
        record = json.loads(bundle.read("result.json"))
        if record["config"] != tomllib.loads(lab.CONFIG.read_text()):
            raise ValueError("Unexpected task or initial state")
        expected = images(record)
        names = {"result.json", "runtime.json", *expected}
        if set(bundle.namelist()) != names or len(members) != len(names):
            raise ValueError("Missing, duplicate or unexpected file")
        from PIL import Image

        runtime = json.loads(bundle.read("runtime.json"))
        staging = Path(tmp) / "episode"
        staging.mkdir()
        for name in names:
            target = staging / name
            target.write_bytes(bundle.read(name))
            if name in expected:
                with Image.open(target, formats=["PNG"]) as image:
                    if (image.size != (256, 256) or image.mode != "RGB"
                            or hashlib.sha256(image.tobytes()).hexdigest() != expected[name]):
                        raise ValueError(f"Frame mismatch: {name}")
        template = (ROOT / "src/lab/replay.html").read_text()
        data = json.dumps(record, allow_nan=False).replace("<", r"\u003c")
        (staging / "replay.html").write_text(template.replace("__RECORD__", data))
        summary = lab.summary([record])
        staging.rename(directory)
    return {"summary": summary, "runtime": runtime}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("directory", type=Path)
    run.add_argument("--setup-seconds", required=True, type=float)
    load = commands.add_parser("import")
    load.add_argument("archive", type=Path)
    load.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        source = "colab" if os.environ.get("LAB_COLAB_FREE_CPU") == "1" else "local"
        run_trial(args.directory, source, args.setup_seconds)
    else:
        print(json.dumps(import_trial(args.archive, args.directory), indent=2))


if __name__ == "__main__":
    main()

"""Prepare the assets used by the single LIBERO-Spatial smoke test."""

import hashlib
import importlib.metadata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
REVISION = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
ASSETS = ROOT / ".local/libero-assets" / REVISION
MANIFEST = ROOT / "requirements/libero-assets.sha256"


def asset_link():
    distribution = importlib.metadata.distribution("hf-libero")
    return distribution.locate_file("libero/libero/assets")


def check_asset(line, download=False):
    digest, name = line.split("  ", 1)
    target = ASSETS / name
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
        return
    if not download:
        raise RuntimeError(f"Missing or changed {name}. Run make libero-setup")
    url = f"https://huggingface.co/datasets/lerobot/libero-assets/resolve/{REVISION}/{name}"
    with urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Asset checksum mismatch: {name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def verify():
    if asset_link().resolve() != ASSETS:
        raise RuntimeError("Unexpected asset directory. Run make libero-setup")
    for line in MANIFEST.read_text().splitlines():
        check_asset(line)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda line: check_asset(line, True), MANIFEST.read_text().splitlines()))
    # hf-libero prefers this location to fetching the entire dataset at import.
    link = asset_link()
    if not link.exists() and not link.is_symlink():
        link.symlink_to(ASSETS, target_is_directory=True)
    verify()
    print(f"Verified LIBERO assets at {ASSETS}")

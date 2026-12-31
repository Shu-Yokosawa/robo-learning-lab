import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import colab_trial as trial


class TransferTests(unittest.TestCase):
    def test_gpu_info_can_be_unavailable(self):
        with patch.object(subprocess, "check_output", side_effect=FileNotFoundError):
            self.assertEqual(trial.gpu_info(), (None, None))
        with patch.object(subprocess, "check_output", return_value="Tesla T4, 15360\n"):
            self.assertEqual(trial.gpu_info(), ("Tesla T4", 15360))

    def test_archive_has_no_unrelated_files(self):
        def simulate(directory, replay):
            self.assertFalse(replay)
            directory.mkdir()
            (directory / "result.json").write_text(json.dumps({
                "frames": [{"front": "abc", "wrist": "def"}], "steps": [],
            }))
            for name in ("front-000.png", "wrist-000.png", ".env", "replay.html"):
                (directory / name).write_bytes(b"test")

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(trial.lab, "execute", side_effect=simulate) as execute, \
             patch.object(trial, "gpu_info", return_value=(None, None)), \
             patch.object(subprocess, "check_output", return_value="abc"):
            directory = Path(tmp) / "trial"
            trial.run_trial(directory, "local", 0)
            with self.assertRaises(FileExistsError):
                trial.run_trial(directory, "local", 0)
            execute.assert_called_once()
            with zipfile.ZipFile(directory.with_suffix(".zip")) as bundle:
                self.assertEqual(set(bundle.namelist()), {
                    "front-000.png", "wrist-000.png", "result.json", "runtime.json",
                })
                info = json.loads(bundle.read("runtime.json"))
                self.assertIsNone(info["compute_units"])
                self.assertEqual(info["setup_seconds"], 0)
                self.assertEqual(info["source"], "local")

    def test_missing_frame_rejected(self):
        with self.assertRaises(ValueError):
            trial.images({"frames": [], "steps": []})

    def test_invalid_import_leaves_no_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "trial"
            archive = Path(tmp) / "bad.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("result.json", json.dumps({
                    "config": tomllib.loads(trial.lab.CONFIG.read_text()),
                    "frames": [{"front": "abc", "wrist": "def"}], "steps": [],
                }))
                bundle.writestr("../unexpected", b"bad")
            with self.assertRaisesRegex(ValueError, "unexpected file"):
                trial.import_trial(archive, destination)
            self.assertFalse(destination.exists())

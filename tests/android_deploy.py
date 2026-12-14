"""Offline deployment checks. No Android SDK, device or model download required."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import android


class AndroidDeploymentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = {}
        for name in android.sources(True):
            path = self.root/"src"/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
            self.files[name] = path

    def test_prepare_no_device(self):
        sums = {name: android.digest(path) for name, path in self.files.items()}
        bundle = self.root/"copy"
        with patch.object(android.sp, "run", side_effect=AssertionError):
            android.prepare(bundle, self.files, sums)
            self.assertEqual({name: android.digest(bundle/name) for name in sums}, sums)
            with self.assertRaises(FileExistsError):
                android.prepare(bundle, self.files, sums)

    def test_restricted_device_stops_before_weights(self):
        with patch.object(android.sp, "run", return_value=subprocess.CompletedProcess(
                [], 126, b"", b"Permission denied")) as run:
            with self.assertRaisesRegex(RuntimeError, "before model upload"):
                android.deploy("adb", self.files)
        pushes = [call.args[0] for call in run.call_args_list if call.args[0][1] == "push"]
        self.assertEqual([cmd[-1] for cmd in pushes], [android.REMOTE+"/lookahead_bench"])

    def test_windows_host_paths_only(self):
        with patch.object(android.sys, "platform", "linux"), patch.object(
                android.sp, "check_output", return_value="E:\\Android\\bundle file\n") as convert, patch.object(
                android.sp, "run", return_value=subprocess.CompletedProcess(
                    [], 2, b"", b"lookahead_bench config.json prompts.tsv")) as run:
            android.deploy("/mnt/e/adb.exe", self.files)
        pushes = [call.args[0] for call in run.call_args_list if call.args[0][1] == "push"]
        self.assertEqual(convert.call_count, len(self.files))
        self.assertEqual([cmd[2] for cmd in pushes], [r"E:\Android\bundle file"]*len(self.files))
        self.assertEqual([cmd[3] for cmd in pushes], [android.REMOTE+"/"+name for name in self.files])


if __name__ == "__main__":
    unittest.main()

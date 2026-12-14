"""Prepare a Windows-readable bundle offline, or run the benchmark on one ARM64 phone."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess as sp
import sys

from model import FILES, digest

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/data/local/tmp/mnn_la"
BINARY = "lookahead_bench"
CONFIG = "model/config.json"


def sources(normal):
    files = {BINARY: ROOT/"build/lookahead_bench-arm64",
             "prompts.tsv": ROOT/"bench/prompts.tsv",
             CONFIG: ROOT/"model"/("normal.json" if normal else "block.json")}
    for name in ("llm.mnn", "llm_config.json", "tokenizer.mtok", "llm.mnn.weight"):
        files["model/"+name] = ROOT/"model"/name
    return files


def host_path(path, adb):
    # Only the local operand of adb push is a Windows path. Phone paths stay POSIX.
    if sys.platform == "linux" and adb.lower().endswith(".exe"):
        return sp.check_output(["wslpath", "-w", str(path.resolve())], text=True).strip()
    return str(path)


def checksums(files):
    sums = {name: digest(path) for name, path in files.items()}
    for name, expected in FILES.items():
        if name != "config.json" and sums["model/"+name] != expected:
            raise ValueError(f"Unexpected model asset: {name}")
    return sums


def prepare(folder, files, sums):
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"model").mkdir()
    for name, path in files.items():
        shutil.copyfile(path, folder/name)
        if digest(folder/name) != sums[name]:
            raise ValueError(f"Copy verification failed: {name}")
    print("Verified offline bundle", folder)


def deploy(adb, files):
    def call(*args):
        sp.run([adb, *args], check=True)

    call("shell", "mkdir", REMOTE)
    call("shell", "mkdir", REMOTE+"/model")
    for name, path in files.items():
        target = REMOTE+"/"+name
        call("push", host_path(path, adb), target)
        if name == BINARY:
            # The no-argument usage path exercises the loader before a 395 MiB upload.
            call("shell", "chmod", "755", target)
            probe = sp.run([adb, "shell", target], capture_output=True, timeout=30)
            if probe.returncode != 2 or b"lookahead_bench config.json" not in probe.stdout + probe.stderr:
                raise RuntimeError(f"ARM64 launch failed before model upload: {probe!r}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adb", default="adb")
    p.add_argument("--out", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--reps", type=int, default=3)
    opts = p.add_mutually_exclusive_group()
    opts.add_argument("--prepare", type=Path, help="write a new bundle without contacting a phone")
    opts.add_argument("--bundle", type=Path, help="push a verified copy prepared on this checkout")
    opts.add_argument("--reuse", action="store_true", help="verify and reuse previously staged files")
    p.add_argument("--normal", action="store_true", help="use normal.json instead of block.json")
    p.add_argument("--feedback", action="store_true", help="also run the V3 feedback gate")
    a = p.parse_args()
    if a.threads < 1 or a.reps < 1:
        p.error("threads and reps must be positive")
    if not a.prepare and (not a.out or a.out.exists()):
        p.error("choose a fresh --out directory")
    files = sources(a.normal)
    sums = checksums(files)
    if a.prepare:
        prepare(a.prepare, files, sums)
        return
    if a.bundle:
        files = {name: a.bundle/name for name in files}
        if checksums(files) != sums:
            p.error("stale bundle or different profile, check --normal and rebuild the bundle")

    def shell(command):
        return sp.check_output([a.adb, "shell", command], text=True, errors="replace", timeout=60)

    if "arm64-v8a" not in shell("getprop ro.product.cpu.abilist").strip().split(","):
        p.error("need one Android ARM64 device")
    if not a.reuse:
        deploy(a.adb, files)
    lines = shell(f"cd {REMOTE} && sha256sum " + " ".join(sums)).splitlines()
    actual = {name: sha for sha, name in (line.split() for line in lines)}
    if a.reuse and not a.normal and actual.get(CONFIG) == digest(ROOT/"model/normal.json"):
        # Legacy --reuse retains the uploaded profile even when --normal is omitted.
        sums[CONFIG] = actual[CONFIG]
    if actual != sums:
        p.error("remote files differ from this build, prompts or model")
    meta = shell(f"cd {REMOTE} && getprop ro.product.model; getprop ro.build.version.sdk; "
                 "getprop ro.soc.model; cat model/config.json; echo; grep Cpus_allowed_list /proc/self/status")
    cmd = [sys.executable, str(ROOT/"bench/measure.py"), "--adb", a.adb, "--threads", str(a.threads),
           "--reps", str(a.reps), "--out", str(a.out)]
    if a.feedback:
        cmd.append("--feedback")
    result = sp.run(cmd)
    if a.out.exists():
        (a.out/"device.txt").write_text(meta, encoding="utf-8")
        (a.out/"sha256.json").write_text(json.dumps(sums, indent=2)+"\n", encoding="utf-8")
        shutil.copyfile(files["prompts.tsv"], a.out/"prompts.tsv")
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()

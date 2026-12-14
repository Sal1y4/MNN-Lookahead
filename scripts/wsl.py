"""Copy the Windows project to native Linux storage and support independent T3 checkouts."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

from build import REV
from model import FILES, digest

ROOT = Path(__file__).resolve().parents[1]


def call(cwd, *cmd):
    print("+", *cmd, flush=True)
    sp.run([str(x) for x in cmd], cwd=cwd, check=True)


def git(where, *args):
    return sp.check_output(["git", *args], cwd=where, text=True).strip()


def hydrate(src, dst):
    # Only copy the verified inference assets, never Windows objects or a whole working tree.
    folder = dst / "model"
    folder.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        target = folder / name
        if not target.exists():
            original = src / "model" / name
            if digest(original) != expected:
                raise SystemExit(f"Damaged source model file: {original}")
            partial = folder / (name + ".transfer")
            with original.open("rb") as r, partial.open("xb") as w:
                shutil.copyfileobj(r, w, 1024 * 1024)
            if digest(partial) != expected:
                raise SystemExit(f"Bad copy: {partial}")
            partial.rename(target)
        elif digest(target) != expected:
            raise SystemExit(f"Preserving modified file: {target}")
    call(dst, sys.executable, "scripts/model.py")


def upstream(source, root):
    repo = root / "vendor/MNN"
    if repo.exists():
        if git(repo, "rev-parse", "HEAD") != REV:
            raise SystemExit(f"Unexpected MNN version in {repo}. Preserving your checkout.")
        return
    original = source / "vendor/MNN"
    if not (original / ".git").exists():
        raise SystemExit(f"Local upstream missing: {original}. Run python3 scripts/build.py --prepare.")
    if git(original, "rev-parse", "HEAD") != REV:
        raise SystemExit(f"Unexpected upstream HEAD in {original}")
    repo.parent.mkdir(exist_ok=True)
    # Use the Git transport for shallow repositories, never copy Windows checkout metadata.
    call(root, "git", "clone", "-c", "core.autocrlf=false", "--no-local", "--depth=1", original, repo)
    call(repo, "git", "remote", "remove", "origin")


def install(dst):
    bundle = ROOT.parent / "MNN-Lookahead.bundle"
    if dst == ROOT or dst == Path.home() or dst.is_relative_to(ROOT):
        raise SystemExit("Choose a new directory under your Linux home.")
    if dst.exists():
        if not (dst / ".git").is_dir() or not (dst / "scripts/wsl.py").is_file():
            raise SystemExit(f"Refusing to overwrite {dst}. Pass --dest with a new path.")
        if git(dst, "rev-parse", "HEAD") != git(ROOT, "rev-parse", "HEAD") or git(dst, "status", "--porcelain"):
            raise SystemExit(f"Preserving existing project at {dst}. Run python3 scripts/wsl.py build there.")
    else:
        if not bundle.is_file():
            raise SystemExit(f"Missing bundle: {bundle}")
        if git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD") != git(
                ROOT, "bundle", "list-heads", str(bundle), "refs/heads/main").split()[0]:
            raise SystemExit("Windows checkout changed. Refresh the main bundle before migration.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        call(dst.parent, "git", "clone", "-c", "core.autocrlf=false", "-b", "main", bundle, dst)
        call(dst, "git", "remote", "remove", "origin")
    print(f"Open this folder in T3 Code (WSL): {dst}", flush=True)
    hydrate(ROOT, dst)
    upstream(ROOT, dst)
    call(dst, sys.executable, "scripts/build.py", "--prepare")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("install", "test", "build", "bench"), nargs="?", default="install")
    p.add_argument("--dest", type=Path, default=Path.home() / "projects/MNN-Lookahead")
    p.add_argument("-j", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--profile", choices=("normal", "block", "config"), default="normal")
    p.add_argument("--no-build", action="store_true")
    p.add_argument("--feedback", action="store_true", help="include feedback in benchmark rotation")
    args = p.parse_args()
    if not sys.platform.startswith("linux"):
        p.error("Run in a Linux / WSL terminal with python3.")
    if not shutil.which("git"):
        p.error("Install git in WSL first.")
    if args.task == "install":
        root = args.dest.expanduser().resolve()
        install(root)
        if args.no_build:
            return
    else:
        root = ROOT
    shared = (root / git(root, "rev-parse", "--git-common-dir")).resolve().parent
    cxx = os.environ.get("CXX", "c++")
    needs = [cxx] if args.task == "test" else [cxx, "cmake", "ninja"]
    missing = [x for x in needs if not shutil.which(x)]
    if missing:
        p.error(f"Missing {missing}. On Ubuntu: sudo apt install build-essential cmake ninja-build. "
                f"Then cd {root} && python3 scripts/wsl.py {args.task if args.task != 'install' else 'build'}")
    if args.task == "test":
        out = root / "build"
        out.mkdir(exist_ok=True)
        call(root, cxx, "-std=c++11", "-Iruntime", "tests/gate.cpp", "-o", out / "gate")
        call(out, "./gate")
        return
    upstream(shared, root)
    call(root, sys.executable, "scripts/build.py", "-j", args.j)
    if args.task == "install":
        call(root, sys.executable, "tests/budget.py", "build/lookahead_bench", "model/config.json")
        print(f"Ready: {root}")
    if args.task == "bench":
        model = shared / "model" / (args.profile + ".json")
        try:
            call(root, sys.executable, "bench/measure.py", "--config", model, "--reps", args.reps,
                 "--out", root / "runs" / f"linux-{time.time_ns()}",
                 *(["--feedback"] if args.feedback else []))
        except sp.CalledProcessError as error:
            raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()

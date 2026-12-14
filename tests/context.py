"""Opt-in Linux integration checks against the local, already-built MNN archive."""
import argparse
import os
from pathlib import Path
import subprocess as sp
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="compare forced prefixes and logits")
    args = parser.parse_args()
    common = sp.check_output(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, text=True)
    model = (ROOT / common.strip()).resolve().parent / "model"
    build = ROOT / "build"
    cxx = os.environ.get("CXX", "c++")
    flags = [cxx, "-std=c++11", "-O3", "-fno-exceptions", "-fno-rtti",
             "-Ivendor/MNN/include", "-Ivendor/MNN/transformers/llm/engine/include"]
    libs = ["-Wl,--whole-archive", "build/host/libMNN.a", "-lpthread",
            "-Wl,--no-whole-archive", "-ldl", "-lm"]
    if args.replay:
        exe = build / "replay"
        sp.run([*flags, "tests/replay.cpp", *libs, "-o", exe], cwd=ROOT, check=True)
        for profile in ("block", "normal"):
            print(f"--- {profile} ---", flush=True)
            sp.run([exe, model / (profile + ".json")], cwd=build, check=True, timeout=300)
        return 0
    sp.run([*flags, "-Iruntime", "-Ivendor/MNN/transformers/llm/engine/src/speculative_decoding",
            "tests/ngram.cpp", "-o", build / "ngram"], cwd=ROOT, check=True)
    sp.run([build / "ngram"], cwd=build, check=True)
    exe = build / "context"
    sp.run([*flags, "tests/context.cpp", *libs, "-o", exe], cwd=ROOT, check=True)
    failed = False
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        fixture = Path(tmp)
        for name in ("llm.mnn", "llm.mnn.weight", "llm_config.json", "block.json"):
            (fixture / name).symlink_to(model / name)
        # The pinned tokenizer lists special, stop and prefix IDs in that order.
        # Simulate stop positions without touching the shared tokenizer or model.
        header, counts, ids, rest = (model / "tokenizer.mtok").read_bytes().split(b"\n", 3)
        if counts.split() != [b"14", b"2", b"0"] or len(ids.split()) != 16:
            raise ValueError("Unexpected tokenizer layout for the Qwen3-0.6B fixture")
        for test, stop in [("text", None), ("chunk", None), ("resume", 262),
                           ("first", 284), ("middle", 15)]:
            cfg = model / ("normal.json" if test == "chunk" else "block.json")
            if stop is not None:
                (fixture / "tokenizer.mtok").write_bytes(
                    b"\n".join((header, b"14 3 0", ids.rstrip() + f" {stop}".encode(), rest)))
                cfg = fixture / "block.json"
            print(f"--- {test} ---", flush=True)
            proc = sp.run([exe, cfg, ROOT / "bench/prompts.tsv", test], cwd=build,
                          stdout=sp.PIPE, text=True, timeout=300)
            print(proc.stdout, end="", flush=True)
            if proc.returncode not in (0, 2):
                proc.check_returncode()
            # The first response in each mode must hit the intended path.
            # Secondary calls (silent or single-step) may emit other traces.
            trace = None
            seen = set()
            for line in proc.stdout.splitlines():
                if line.startswith("LA_TRACE ") and trace is None:
                    trace = line.split()
                if line.startswith(("PASS ", "FAIL ")):
                    mode = line.split()[1]
                    if " tokens=" in line:
                        seen.add(mode)
                        if mode != "ar" and (trace is None or
                                (test not in ("chunk", "first") and int(trace[2]) == 0)):
                            raise RuntimeError(f"{test} did not exercise {mode}")
                    trace = None
            if seen != {"ar", "fixed", "adaptive", "feedback"}:
                raise RuntimeError(f"incomplete test: {test}")
            failed |= proc.returncode == 2
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

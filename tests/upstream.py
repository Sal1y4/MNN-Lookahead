"""Reproduce a one-token budget violation without switching or modifying vendor/MNN."""
import json
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build import REV, SRC

SD = Path("transformers/llm/engine/src/speculative_decoding")
BUILD = ROOT / "build"


def upstream_binary(tmp):
    # Reuse the original compile flags and replace only the Lookahead translation
    # unit in a private copy of the Linux static archive. ngram.hpp is local to it.
    head = sp.check_output(["git", "rev-parse", "HEAD"], cwd=SRC, text=True).strip()
    if head != REV:
        raise RuntimeError(f"Expected MNN {REV}, got {head}")
    for name in ("lookahead.cpp", "ngram.hpp"):
        source = sp.check_output(["git", "show", f"{REV}:{SD / name}"], cwd=SRC)
        (tmp / name).write_bytes(source)
    commands = sp.check_output(["ninja", "-t", "commands", "MNN"], cwd=BUILD / "host", text=True)
    cmd, = [shlex.split(line) for line in commands.splitlines() if line.endswith("/lookahead.cpp")]
    obj = tmp / "lookahead.cpp.o"
    sp.run([*cmd[:cmd.index("-MD")], "-I", SRC / SD, "-c", tmp / "lookahead.cpp", "-o", obj],
           cwd=BUILD / "host", check=True)
    archive = tmp / "libMNN.a"
    shutil.copyfile(BUILD / "host/libMNN.a", archive)
    members = sp.check_output(["ar", "t", archive], text=True).splitlines()
    if members.count(obj.name) != 1:
        raise RuntimeError("Expected one Lookahead object in the host library")
    sp.run(["ar", "r", archive, obj], check=True)
    exe = tmp / "upstream"
    sp.run([cmd[0], "-std=c++11", "-O3", "-fno-exceptions", "-fno-rtti", "-I", SRC / "include",
            "-I", SRC / "transformers/llm/engine/include", ROOT / "bench/lookahead_bench.cpp",
            "-Wl,--whole-archive", archive, "-lpthread", "-Wl,--no-whole-archive",
            "-ldl", "-lm", "-o", exe], check=True)
    return exe


def main():
    common = sp.check_output(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, text=True)
    config = (ROOT / common.strip()).resolve().parent / "model/config.json"
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        tmp = Path(tmp)
        original = upstream_binary(tmp)
        fixture = tmp / "code.tsv"
        cases = (ROOT / "bench/prompts.tsv").read_text(encoding="utf-8").splitlines()
        fixture.write_text(next(line for line in cases if line.startswith("code\t")) + "\n")
        for label, exe in [("upstream", original), ("fixed", BUILD / "lookahead_bench")]:
            proc = sp.run([exe, config, fixture, "fixed", "3", "4", "1"], cwd=tmp,
                          stdout=sp.PIPE, text=True, timeout=120)
            print(label, proc.stdout, flush=True)
            # Exit 8 is the benchmark rejecting the original inconsistent state.
            if proc.returncode != (8 if label == "upstream" else 0):
                raise RuntimeError(f"{label} returned {proc.returncode}")
            r, = [json.loads(s[7:]) for s in proc.stdout.splitlines() if s.startswith("RESULT ")]
            if label == "upstream":
                if len(r["ids"]) <= 1 or "LA_TRACE " in proc.stdout:
                    raise RuntimeError("The pinned upstream did not reproduce the overflow")
                expected = r["ids"][:1]
            elif r["ids"] != expected or "LA_TRACE " not in proc.stdout or not r["consistent"]:
                raise RuntimeError("Fixed runtime failed the one-token boundary")
        print("PASS upstream overflow reproduced and fixed prefix verified")


if __name__ == "__main__":
    main()

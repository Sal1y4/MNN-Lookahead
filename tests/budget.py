"""Exercise stream-length boundaries on a deterministic, high-overlap continuation."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser()
p.add_argument("exe", type=Path)
p.add_argument("config", type=Path)
a = p.parse_args()
exe, config = a.exe.resolve(), a.config.resolve()
source = Path(__file__).resolve().parents[1]/"bench/prompts.tsv"
case = next(line for line in source.read_text(encoding="utf-8").splitlines() if line.startswith("code\t"))
with tempfile.TemporaryDirectory(dir=exe.parent) as td:
    prompt = Path(td)/"code.tsv"
    prompt.write_text(case+"\n",encoding="utf-8")
    for size in (1, 3, 4, 5, 7):
        ref = None
        for mode in ("ar","fixed","adaptive","feedback"):
            data = subprocess.check_output([str(exe), str(config), str(prompt), mode, "3","4",str(size)],
                                           cwd=exe.parent).decode("utf-8","replace")
            rows = [json.loads(s[7:]) for s in data.splitlines() if s.startswith("RESULT ")]
            if len(rows)!=1 or len(rows[0]["ids"]) != size:
                raise RuntimeError((size,mode,rows))
            if mode=="ar":
                ref=rows[0]["ids"]
            elif rows[0]["ids"]!=ref or "LA_TRACE " not in data:
                raise RuntimeError((size,mode,ref,rows))
            if size>=4 and mode!="ar":
                line = next(s for s in data.splitlines() if s.startswith("LA_TRACE "))
                if int(line.split()[2])==0:
                    raise RuntimeError("test did not exercise batched verification")
        print("PASS",size,ref,flush=True)

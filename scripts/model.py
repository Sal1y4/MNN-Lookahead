"""Materialize exactly the five upstream inference assets, without executing model code."""
from pathlib import Path
import hashlib
import json
import subprocess

BASE = Path(__file__).resolve().parents[1]/"model"
URL = "https://huggingface.co/taobao-mnn/Qwen3-0.6B-MNN/resolve/87d3a7dacb6816d300b537db4a6de757acf9cb53/"
FILES = {
    "config.json": "10d7ed81ce99ca30ffe2058c7c7c97db144d266c418ff0cea4a38d7d90a67c71",
    "llm_config.json": "546d4256db2b055e19079d18d48f7ca03a33bc760f8cf47e23d025df98300df0",
    "llm.mnn": "81bf8a623eeda0128be91bfaf1663bf8fbadbe0d3222a1990d12a7929880f019",
    "tokenizer.mtok": "259f6da772b8c3535a778455f3820f529d8ed8cc8c854d14b799917ed8d319d0",
    "llm.mnn.weight": "47395a161f60e9aede2d86966a4067b388bdecd2759443ec2c8402b38e3442cd",
}

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    BASE.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        path = BASE / name
        if not path.exists():
            part = BASE / (name+".part")
            subprocess.run(["curl","-fLsS","--retry","2",URL+name,"-o",str(part)],check=True)
            if digest(part) != expected:
                raise ValueError(f"SHA256 mismatch: {part}")
            part.rename(path)
        if digest(path) != expected:
            raise ValueError(f"Modified local file: {path}. Keeping it untouched.")
        print("verified",name)
    cfg=json.loads((BASE/"config.json").read_text(encoding="utf-8"))
    (BASE/"block.json").write_text(json.dumps(dict(cfg,dynamic_option=2),indent=2),encoding="utf-8")
    cfg.update(memory="normal",precision="normal")
    (BASE/"normal.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")

"""Run matched, warm CPU trials and keep raw token IDs, including any mismatches."""
import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TRACE = "rounds batches skipped candidates accepted pad rollback lookup_us forward_us verify_us".split()
MODES = ("ar", "fixed", "adaptive")


def parse(text, mode, cases):
    rows, trace = [], {}
    for line in text.splitlines():
        if "LA_TRACE " in line:
            nums = [int(x) for x in line.split("LA_TRACE ", 1)[1].split()]
            if len(nums) != len(TRACE) or trace:
                raise ValueError("malformed/duplicate trace")
            trace = dict(zip(TRACE, nums))
        if not line.startswith("RESULT "):
            continue
        data = json.loads(line[7:])
        if data["mode"] != mode or bool(trace) != (mode != "ar"):
            raise ValueError("missing Lookahead trace: check model logits_index and build flags")
        if len(data["ids"]) > data["limit"] or not data["ids"]:
            raise ValueError("token limit violated: " + str(data))
        if data.get("consistent") is False:
            raise ValueError("output state mismatch: " + str(data))
        if trace and "eos" in data:
            slots = trace["batches"] * data["draft"]
            if (slots != trace["candidates"] + trace["pad"] or
                    slots != trace["accepted"] + trace["rollback"] or
                    trace["rounds"] + trace["accepted"] + int(data["eos"]) != len(data["ids"])):
                raise ValueError("inconsistent verification counts: " + str((data, trace)))
        rows.append({**data, **trace})
        trace = {}
    if trace or [r["case"] for r in rows] != cases:
        raise ValueError("runner returned incomplete results")
    return rows


def run(a, out):
    prompts = a.prompts.resolve()
    names = [r.split("\t")[0] for r in prompts.read_text(encoding="utf-8").splitlines()
             if r.strip() and not r.startswith("#")]
    if len(set(names)) != len(names) or len(names) < 2 or names[0] != "warmup":
        raise ValueError("Use unique case names and begin with warmup")
    modes = MODES + (("feedback",) if a.feedback else ())
    if not a.adb:
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        metadata = dict(platform=platform.platform(), modes=modes, config=json.loads(a.config.read_text()),
                        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                        reps=a.reps, threads=a.threads, draft=a.draft, limit=a.limit,
                        sha256={f.name: digest(f) for f in [a.exe, a.config, prompts,
                            Path(__file__), ROOT/"bench/lookahead_bench.cpp",
                            *sorted((ROOT/"runtime").glob("*.cpp")), *sorted((ROOT/"runtime").glob("*.hpp"))]})
        (out/"run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        (out/"prompts.tsv").write_bytes(prompts.read_bytes())
    for trial in range(a.reps):
        offset = trial % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            args = [mode, str(a.draft), str(a.threads), str(a.limit)]
            if a.adb:
                cmd = [a.adb, "shell", "cd /data/local/tmp/mnn_la && ./lookahead_bench model/config.json prompts.tsv", *args]
                cwd = ROOT
            else:
                cmd = [str(a.exe.resolve()), str(a.config.resolve()), str(prompts), *args]
                cwd = a.exe.resolve().parent
            print("trial", trial+1, mode, flush=True)
            proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
            text = proc.stdout.decode("utf-8", "replace")
            (out/f"{trial}-{mode}.log").write_text(text, encoding="utf-8")
            proc.check_returncode()
            rows = parse(text, mode, names)
            if mode != "ar" and a.limit > a.draft and not any(r["batches"] for r in rows):
                raise ValueError("no speculative verification occurred")
            for r in rows:
                yield dict(trial=trial, **r)


def summarize(records, out):
    by_trial = {(r["trial"],r["case"]): r["ids"] for r in records if r["mode"] == "ar"}
    for r in records:
        other = by_trial[r["trial"],r["case"]]
        first = next((i for i, pair in enumerate(zip(other,r["ids"])) if pair[0]!=pair[1]), None)
        if first is None and len(other)!=len(r["ids"]):
            first = min(len(other),len(r["ids"]))
        r["first_diff"] = first
    with (out/"raw.jsonl").open("w",encoding="utf-8") as f:
        for r in records:
            print(json.dumps(r), file=f)
    result = []
    modes = list(dict.fromkeys(r["mode"] for r in records))
    for case in dict.fromkeys(r["case"] for r in records if r["case"] != "warmup"):
        for mode in modes:
            rows = [r for r in records if r["case"] == case and r["mode"] == mode]
            def med(key):
                return statistics.median(r[key] for r in rows)
            valid = sum(r["first_diff"] is None for r in rows)
            metrics = dict(case=case, mode=mode, exact=valid, runs=len(rows),
                           wall_ms=round(med("wall_us")/1000,2), ttft_ms=round(med("ttft_us")/1000,2),
                           peak_mib=round(med("peak_kib")/1024,1))
            if mode != "ar":
                metrics.update({k:med(k) for k in TRACE})
            result.append(metrics)
            print(case,mode,valid,"/",len(rows),"exact",metrics["wall_ms"],"ms",metrics.get("skipped",""))
    with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(result[0])+TRACE)
        writer.writeheader()
        writer.writerows(result)
    failures = [r for r in records if r["first_diff"] is not None]
    comparison = {"all_exact": not failures, "failures": [], "trials": []}
    for r in failures:
        i = r["first_diff"]
        ref = by_trial[r["trial"], r["case"]]
        comparison["failures"].append(dict(trial=r["trial"], case=r["case"], mode=r["mode"],
            index=i, ar=ref[i:i+1], actual=r["ids"][i:i+1]))
    for trial in sorted({r["trial"] for r in records}):
        totals = {}
        for mode in modes:
            rows = [r for r in records if r["trial"] == trial and r["mode"] == mode]
            formal = [r for r in rows if r["case"] != "warmup"]
            totals[mode] = dict(warmup_exact=rows[0]["first_diff"] is None,
                exact=sum(r["first_diff"] is None for r in formal), requests=len(formal),
                wall_us=sum(r["wall_us"] for r in formal),
                tokens=sum(len(r["ids"]) for r in formal))
        comparison["trials"].append(totals)
    (out/"comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    return len(failures)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--exe",type=Path,default=ROOT/"build"/("lookahead_bench.exe" if os.name=="nt" else "lookahead_bench"))
    p.add_argument("--config",type=Path,default=ROOT/"model/normal.json")
    p.add_argument("--prompts",type=Path,default=ROOT/"bench/prompts.tsv")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--adb",help="adb executable (after deploying to /data/local/tmp/mnn_la)")
    p.add_argument("--limit",type=int,default=24)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--draft",type=int,default=3)
    p.add_argument("--reps",type=int,default=3)
    p.add_argument("--feedback", action="store_true", help="also test V3 short-match feedback")
    args=p.parse_args()
    if args.reps < 1:
        p.error("reps must be positive")
    args.out.mkdir(parents=True,exist_ok=False)
    mismatches = summarize(list(run(args,args.out)),args.out)
    if mismatches:
        print(f"WARNING: {mismatches} mismatches vs AR including warmups. See first_diff in raw.jsonl.",file=sys.stderr)
        sys.exit(2)

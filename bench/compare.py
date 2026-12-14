"""Recompute paired CPU results from raw IDs. Fail closed on mismatches, including warmup."""
import argparse
import json
from pathlib import Path
import statistics
import sys


def compare(records):
    rows = {}
    modes = list(dict.fromkeys(r["mode"] for r in records))
    cases = list(dict.fromkeys(r["case"] for r in records))
    trials = sorted({r["trial"] for r in records})
    if "ar" not in modes or "fixed" not in modes or "warmup" not in cases or len(cases) < 2:
        raise ValueError("need ar, fixed, warmup and at least one timed case")
    cases.remove("warmup")
    if len({(r["draft"], r["threads"], r["limit"]) for r in records}) != 1:
        raise ValueError("incompatible trial settings")
    for r in records:
        key = (r["trial"], r["case"], r["mode"])
        if key in rows or not r["ids"] or len(r["ids"]) > r["limit"] or r["wall_us"] <= 0:
            raise ValueError(f"invalid or duplicate row {key}")
        rows[key] = r
    failures = []
    for t in trials:
        for case in ["warmup"] + cases:
            ref = rows[t, case, "ar"]
            for mode in modes:
                r = rows[t, case, mode]
                if r["prompt_tokens"] != ref["prompt_tokens"]:
                    raise ValueError(f"unpaired prompts {case}")
                if (r["ids"] != ref["ids"] or r.get("eos") != ref.get("eos") or
                        not r.get("consistent", True)):
                    i = next((i for i, (a, b) in enumerate(zip(ref["ids"], r["ids"])) if a != b),
                             min(len(ref["ids"]), len(r["ids"])))
                    failures.append((t, case, mode, i, ref["ids"][i:i+1], r["ids"][i:i+1]))
    if failures:
        for failure in failures:
            print("MISMATCH trial case mode index ar actual", *failure)
        print("No speed comparison: at least one request failed.")
        return 2

    print(f"{len(trials)} trial(s), {len(cases)} timed cases, {len(rows)} records including warmup")
    if not all("consistent" in r for r in records):
        print("Legacy data: output state was not verified.")
    times = {}
    for mode in modes:
        timed = [rows[t, c, mode] for t in trials for c in cases]
        times[mode] = [sum(rows[t, c, mode]["wall_us"] for c in cases) for t in trials]
        print(mode, "wall_s", round(sum(times[mode]) / 1e6, 4),
              "tokens", sum(len(r["ids"]) for r in timed),
              *[f"{k}={sum(r[k] for r in timed)}" for k in
                ("rounds", "batches", "accepted", "rollback", "skipped") if k in timed[0]])
    for baseline in ("ar", "fixed"):
        for mode in modes:
            if mode == baseline or mode == "ar":
                continue
            deltas = [100 * (v / b - 1) for v, b in zip(times[mode], times[baseline])]
            total = 100 * (sum(times[mode]) / sum(times[baseline]) - 1)
            print(f"{mode} vs {baseline} wall delta {total:+.2f}%  paired trials",
                  " ".join(f"{d:+.2f}%" for d in deltas))
    print("Per-case median wall_ms", *modes)
    for case in cases:
        print(case, *[round(statistics.median(rows[t, case, m]["wall_us"] for t in trials) / 1000, 2)
                      for m in modes])
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with (args.directory / "raw.jsonl").open(encoding="utf-8") as data:
        sys.exit(compare([json.loads(line) for line in data]))

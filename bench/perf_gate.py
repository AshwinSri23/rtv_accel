#!/usr/bin/env python3
"""
bench/perf_gate.py -- fail if any benchmark program takes more simulated cycles than the saved baseline.

The simulator's timing model is deterministic: the same program on the same HAL config gives the same cycle count on
every machine, so a single extra cycle is a real change, not noise. CI runs this on every push and pull request.

Programs measured (all small enough for a CI runner, no model download):
  expert_gemm_decode   one Gemma-4-26B-A4B expert projection (K=2816 -> N=704, INT4W g32), one activation row
  expert_gemm_batch16  the same GEMM with 16 live rows
  tiny_gemma4_decode   the tiny random Gemma-4 in toolchain/rtv_tvm/fixtures: prompt + a few decoded tokens,
                       every program it sends to the simulator, summed

  .venv-tvm/bin/python bench/perf_gate.py            # compare with bench/data/perf_baseline.json
  .venv-tvm/bin/python bench/perf_gate.py --update   # write the current numbers as the new baseline

A change that makes a program faster also fails, with a message to update the baseline, so the baseline always
matches the code and every performance change is visible in the commit that made it.
"""
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "toolchain"))
sys.path.insert(0, os.path.join(ROOT, "bench"))
BASELINE = os.path.join(ROOT, "bench", "data", "perf_baseline.json")
SIM = os.path.join(ROOT, "build", "rtv_sim")
HAL = os.path.join(ROOT, "toolchain", "hal_config.json")
FIELDS = ("instrs", "serial", "db")


def expert_gemm(m):
    import matmul_sweep
    serial, db, instrs = matmul_sweep.cycles(m, 3, m, {}, np.random.default_rng(0))
    return dict(instrs=instrs, serial=serial, db=db)


def tiny_gemma4():
    import generate
    import gemma4_model
    runs, orig = [], generate._SimSession._cmd

    def cmd(self, line):
        r = orig(self, line)
        if line.startswith("RUN"):
            m = re.search(r"instrs=(\d+) serial=(\d+) db=(\d+)", r)
            runs.append(tuple(int(g) for g in m.groups()))
        return r

    generate._SimSession._cmd = cmd
    try:
        fx = os.path.join(ROOT, "toolchain", "rtv_tvm", "fixtures")
        ref = json.load(open(os.path.join(fx, "gemma4_tiny_hf_reference.json")))
        gemma4_model.generate_gemma4(os.path.join(fx, "gemma4_tiny_model"), ref["prompt"], 4, SIM, HAL)
    finally:
        generate._SimSession._cmd = orig
    return dict(zip(FIELDS, (sum(r[i] for r in runs) for i in range(3))), programs=len(runs))


def measure():
    os.environ.pop("RTV_NO_GEMMA_RELOC", None)
    return {"expert_gemm_decode": expert_gemm(1),
            "expert_gemm_batch16": expert_gemm(16),
            "tiny_gemma4_decode": tiny_gemma4()}


def main():
    cur = measure()
    if "--update" in sys.argv:
        json.dump(cur, open(BASELINE, "w"), indent=2)
        open(BASELINE, "a").write("\n")
        print(f"wrote {os.path.relpath(BASELINE, ROOT)}")
        return 0

    base = json.load(open(BASELINE))
    out = ["| program | metric | baseline | now | change |", "|---|---|---|---|---|"]
    slower, faster = [], []
    for name in sorted(set(base) | set(cur)):
        if name not in base or name not in cur:
            slower.append(f"{name}: in {'the code' if name in cur else 'the baseline'} only")
            continue
        for k in sorted(set(base[name]) | set(cur[name])):
            b, c = base[name].get(k), cur[name].get(k)
            if b is None or c is None:
                out.append(f"| {name} | {k} | {b} | {c} | n/a |")
                slower.append(f"{name}.{k}: {b} -> {c}")
                continue
            out.append(f"| {name} | {k} | {b:,} | {c:,} | {(c - b) / b * 100:+.3f}% |")
            if c > b:
                slower.append(f"{name}.{k}: {b:,} -> {c:,}")
            elif c < b:
                faster.append(f"{name}.{k}: {b:,} -> {c:,}")

    fix = "run `bench/perf_gate.py --update` and commit bench/data/perf_baseline.json with this change."
    if slower:
        out += ["", "**FAIL**: more cycles (or instructions) than the baseline:", *(f"- {x}" for x in slower),
                "", f"If this is intended, {fix}"]
    elif faster:
        out += ["", "**FAIL**: faster than the baseline (good!), but the baseline is now stale:",
                *(f"- {x}" for x in faster), "", f"To accept it, {fix}"]
    else:
        out += ["", "**PASS**: every program matches the baseline exactly."]
    text = "\n".join(out)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):         # shown on the run's page in GitHub Actions
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("## Cycle-count gate\n\n" + text + "\n")
    return 1 if slower or faster else 0

if __name__ == "__main__":
    sys.exit(main())

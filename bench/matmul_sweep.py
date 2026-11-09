#!/usr/bin/env python3
"""
bench/matmul_sweep.py -- cycle-count sweeps of the decode matmul on the simulated chip.

The matrix is one Gemma-4-26B-A4B expert projection: K=2816 -> N=704, 4-bit weights (INT4W, group 32), FP32
activations -- the same GEMM the real model runs (7,744 output-tile steps). All numbers are SIMULATOR CYCLES from
rtv_sim's own timing model (one shared DMA engine, fixed DRAM latency); no wall-clock, no energy, no silicon.

  A. prefetch depth x DRAM bandwidth x DRAM latency, one live activation row (decode, batch 1)
  B. batch size: M live rows share one load of the weights (cycles per token vs batch)

Run with the TVM venv from the repo root:   .venv-tvm/bin/python bench/matmul_sweep.py [--quick]
Prints markdown tables. "db" is the overlapped (double-buffered) cycle count, "serial" the same program with no
overlap. Everything here is a measurement of the model in src/simulator.cpp; change hal_config.json to model other chips.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "toolchain"))
from compiler_state import NPUCompiler, DType            # noqa: E402
import tvm_backend                                        # noqa: E402

SIM = os.path.join(ROOT, "build", "rtv_sim")
HAL = os.path.join(ROOT, "toolchain", "hal_config.json")
K, N, GROUP = 2816, 704, 32


def hal_with(wd, **over):
    cfg = json.load(open(HAL))
    cfg.update(over)
    p = os.path.join(wd, "hal.json")
    json.dump(cfg, open(p, "w"))
    return p


def cycles(M, depth, a_rows, hal_over, rng):
    """(serial, db) simulator cycles for C(M,N) = A(M,K) @ dequant(B(K,N))."""
    comp = NPUCompiler(HAL)
    comp.dtype = DType.FP32
    comp.instruction_stream = bytearray()
    comp._dram_cursor = 0x180000
    comp.gemm_a_rows = a_rows
    a_addr, b_addr, c_addr = 0x1000, 0x40000, 0x40000 + K * N // 2 + (K // GROUP) * N * 4 + 0x1000
    c_addr = (c_addr + 0xFFF) & ~0xFFF
    tvm_backend._emit_matmul_int4w_fp32(comp, M, N, K, a_addr, b_addr, c_addr, GROUP, depth=depth)
    dram = bytearray(max(c_addr + 16 * N * 4 + 0x1000, comp.dram_bytes_needed + 0x1000))
    ap = np.zeros((16, K), np.float32)
    ap[:M] = rng.normal(size=(M, K)).astype(np.float32)
    dram[a_addr:a_addr + ap.nbytes] = ap.tobytes()
    q = rng.integers(-8, 8, size=(K, N)).astype(np.int8)
    s = rng.uniform(0.01, 0.05, size=(K // GROUP, N)).astype(np.float32)
    blob = tvm_backend.int4_weight_blob(q, s)
    dram[b_addr:b_addr + blob.nbytes] = blob.tobytes()
    with tempfile.TemporaryDirectory(prefix="rtv_sweep_") as wd:
        prog, img = os.path.join(wd, "p.bin"), os.path.join(wd, "d.img")
        open(prog, "wb").write(bytes(comp.instruction_stream))
        open(img, "wb").write(bytes(dram))
        r = subprocess.run([SIM, prog, hal_with(wd, **hal_over), str(len(dram) // (1 << 20) + 2), "--dram-image", img],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stdout[-300:] + r.stderr[-300:])
        return (int(re.search(r"serial\s+(\d+)", r.stdout).group(1)), int(re.search(r"\bdb\s+(\d+)", r.stdout).group(1)),
                len(comp.instruction_stream) // 16)


def main():
    quick = "--quick" in sys.argv
    rng = np.random.default_rng(0)
    depths = (1, 2, 3, 4)
    bpcs = (1, 4, 16, 64) if not quick else (16,)
    lats = (30, 120, 480) if not quick else (120,)

    print(f"## A. Prefetch depth x bandwidth x latency  (one expert GEMM, K={K} N={N}, batch 1, INT4W)\n")
    print("Cycles (db = overlapped). 'x vs depth 1' is the gain from prefetching deeper.\n")
    print("| bytes/cycle | DRAM latency | depth 1 | depth 2 | depth 3 | depth 4 | best / depth 1 |")
    print("|---|---|---|---|---|---|---|")
    for bpc in bpcs:
        for lat in lats:
            over = dict(dram_bytes_per_cycle=bpc, dram_latency_cycles=lat)
            db = [cycles(1, d, 1, over, rng)[1] for d in depths]
            print(f"| {bpc} | {lat} | " + " | ".join(f"{c:,}" for c in db) + f" | {db[0] / min(db):.2f}x |")

    print(f"\n## B. Batch size (rows sharing one load of the weights)  [16 B/cycle, 120-cycle latency, depth 3]\n")
    print("| live rows (tokens) | db cycles | cycles per token | per-token cost vs batch 1 |")
    print("|---|---|---|---|")
    base = None
    for m in (1, 2, 4, 8, 16):
        _, db, _ = cycles(m, 3, m, {}, rng)
        per = db / m
        base = base or per
        print(f"| {m} | {db:,} | {per:,.0f} | {per / base:.2f}x |")


if __name__ == "__main__":
    main()

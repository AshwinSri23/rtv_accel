#!/usr/bin/env python3
"""
test_retarget_8x8.py -- the same compiler, a second chip: an 8x8 PE array instead of 16x16.

The array size is one number in the chip config (pe_array_dim). Nothing else is edited: RTV_HAL points the toolchain
at toolchain/hal_config_8x8.json and the unchanged compiler tiles, addresses and schedules for 8x8.

Checked here, each in a fresh Python process started with RTV_HAL set (the tile size is fixed at import time):
  1. One INT4-weight matmul at the real Gemma-4-26B expert shape (1 x 2816 -> 704, group 32), compiled for 8x8 and for
     16x16, executed on rtv_sim, compared with numpy on the dequantised weights. Prints instruction and cycle counts
     for both so the cost of the smaller array is visible.
  2. Tests that take their shapes from the chip config, re-run under the 8x8 config: the tiny random Gemma-4 against
     Hugging Face, the multi-turn chat session, GGUF quant types, MoE routing (host-segmented and on-device), whole
     models with INT4 weights, schedule relocation, staging reuse, the stream cache.
  3. A 32x32 config is REFUSED with an error (a 32x32 FP32 tile is 4 KiB, the SRAM slot map gives a tile 1 KiB), rather
     than compiled into a program that runs and returns wrong numbers.

Not covered: the tests that write 16-row inputs into their own shapes (attention unit tests, BYOC graph tests, prefill
batching); they need their shapes parametrised before they can run on another array size.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
TOOLCHAIN = os.path.dirname(_HERE)
ROOT = os.path.dirname(TOOLCHAIN)
HAL16 = os.path.join(TOOLCHAIN, "hal_config.json")
HAL8 = os.path.join(TOOLCHAIN, "hal_config_8x8.json")
SIM = os.path.join(ROOT, "build", "rtv_sim")
RERUN = ["test_gemma4_model", "test_gemma4_chat", "test_gemma4_quant_types", "test_moe_ffn", "test_moe_block",
         "test_moe_ondevice", "test_moe_ondevice_planar", "test_moe_quant", "test_int4_weights_model",
         "test_schedule_relocation", "test_staging_reuse", "test_stream_cache"]
EXPERT_SHAPE = (1, 704, 2816, 32)       # rows, out, in, INT4 group: one Gemma-4-26B expert gate/up projection
TOL = 1e-3


def probe():
    """Runs in a child process whose RTV_HAL selects the chip: compile one matmul, run it, print a JSON record."""
    sys.path.insert(0, TOOLCHAIN)
    import numpy as np
    import compiler_state
    from compiler_state import NPUCompiler, DType
    import tvm_backend

    M, N, K, group = EXPERT_SHAPE
    hal, T = compiler_state.HAL_PATH, compiler_state.TILE
    rng = np.random.default_rng(0)
    comp = NPUCompiler(hal)
    comp.dtype, comp.instruction_stream, comp._dram_cursor, comp.gemm_a_rows = DType.FP32, bytearray(), 0x180000, 1
    a_addr, b_addr = 0x1000, 0x40000
    c_addr = (b_addr + K * N // 2 + (K // group) * N * 4 + 0x1FFF) & ~0xFFF
    tvm_backend._emit_matmul_int4w_fp32(comp, M, N, K, a_addr, b_addr, c_addr, group)
    dram = bytearray(max(c_addr + T * N * 4 + 0x1000, comp.dram_bytes_needed + 0x1000))
    a = np.zeros((T, K), np.float32)
    a[:M] = rng.normal(size=(M, K)).astype(np.float32)
    dram[a_addr:a_addr + a.nbytes] = a.tobytes()
    q = rng.integers(-8, 8, size=(K, N)).astype(np.int8)
    s = rng.uniform(0.01, 0.05, size=(K // group, N)).astype(np.float32)
    blob = tvm_backend.int4_weight_blob(q, s)
    dram[b_addr:b_addr + blob.nbytes] = blob.tobytes()
    for addr, data in comp._const_regions.items():
        dram[addr:addr + len(data)] = bytes(data)
    with tempfile.TemporaryDirectory() as wd:
        p, d, o = (os.path.join(wd, n) for n in ("p.bin", "d.img", "o.bin"))
        open(p, "wb").write(bytes(comp.instruction_stream))
        open(d, "wb").write(bytes(dram))
        r = subprocess.run([SIM, p, hal, str(len(dram) // (1 << 20) + 2), "--dram-image", d,
                            "--dump", f"{c_addr}:{T * N * 4}:{o}"], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("rtv_sim failed: " + (r.stdout + r.stderr)[-300:])
        got = np.frombuffer(open(o, "rb").read(), np.float32).reshape(T, N)[:M]
    ref = a[:M] @ tvm_backend.int4_dequant(q, s, group)
    print("RESULT " + json.dumps(dict(
        tile=T, err=float(np.abs(got - ref).max()), ref_scale=float(np.abs(ref).max()),
        instrs=len(comp.instruction_stream) // 16, db=int(re.search(r"\bdb\s+(\d+)", r.stdout).group(1)))))


def child(args, hal):
    return subprocess.run([sys.executable] + args, env=dict(os.environ, RTV_HAL=hal), capture_output=True, text=True)


def main():
    if "--probe" in sys.argv:
        return probe()
    ok = []

    def check(name, passed, detail=""):
        ok.append(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f"  -- {detail}" if detail else ""), flush=True)

    recs = {}
    for hal in (HAL16, HAL8):
        r = child([__file__, "--probe"], hal)
        line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT ")), None)
        if line is None:
            check(f"expert-shape INT4 matmul, {os.path.basename(hal)}", False, (r.stdout + r.stderr)[-300:])
            continue
        d = recs[hal] = json.loads(line[7:])
        check(f"expert-shape INT4 matmul on {d['tile']}x{d['tile']} == numpy", d["err"] < TOL * d["ref_scale"],
              f"max err {d['err']:.2e} (values up to {d['ref_scale']:.1f}), {d['instrs']:,} instrs, {d['db']:,} cycles")
    if len(recs) == 2:
        a, b = recs[HAL16], recs[HAL8]
        check("8x8 really compiled for 8x8", b["tile"] == 8 and a["tile"] == 16 and b["instrs"] > 2 * a["instrs"],
              f"{b['instrs'] / a['instrs']:.2f}x the instructions, {b['db'] / a['db']:.3f}x the simulated cycles")

    def rerun(t):
        r = child([os.path.join(_HERE, t + ".py")], HAL8)
        tail = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
        return t, r.returncode, (tail[-1][:160] if tail else "")

    with ThreadPoolExecutor(4) as ex:
        for t, rc, tail in ex.map(rerun, RERUN):
            check(f"{t} under the 8x8 config", rc == 0, tail)

    with tempfile.TemporaryDirectory() as wd:
        hal32 = os.path.join(wd, "hal32.json")
        cfg = json.load(open(HAL16))
        cfg["pe_array_dim"] = 32
        json.dump(cfg, open(hal32, "w"))
        r = child(["-c", f"import sys; sys.path.insert(0, {TOOLCHAIN!r}); import compiler_state"], hal32)
        check("a 32x32 config is refused, not miscompiled", r.returncode != 0 and "new memory map" in r.stderr,
              r.stderr.strip().splitlines()[-1][:150] if r.stderr.strip() else "no error raised")

    print(f"\n{sum(ok)}/{len(ok)} passed")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())

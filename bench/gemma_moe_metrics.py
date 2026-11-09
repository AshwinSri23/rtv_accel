#!/usr/bin/env python3
"""
bench/gemma_moe_metrics.py -- simulator cycles and compile time for the real Gemma-4-26B-A4B (Q4_0 GGUF) decode step.

What it measures (all on the first N layers of the real model, a few decode positions, batch 1):
  1. Simulator cycles per layer program: Program A (attention + dense MLP + router) and Program B (the 8 chosen
     experts + norms), for a sliding-window layer and a full-attention layer. "serial" = no DMA/compute overlap,
     "db" = overlapped (prefetching). serial/db is the gain from prefetching, the same method as the Qwen3 2.28x.
  2. Compile time per decode step with program reuse (relocation, the default) vs every program compiled for real
     (RTV_NO_GEMMA_RELOC=1), single-threaded in both cases (RTV_COMPILE_WORKERS=0).

Cycle counts are the simulator's own timing model, not wall-clock and not silicon. Compile time is host wall-clock
on this machine and varies with it. Extrapolation to all 30 layers is an estimate from per-layer-type means.

Run from the repo root (needs the GGUF, ~17 GB RAM, a built build/rtv_sim, the TVM venv):
    .venv-tvm/bin/python bench/gemma_moe_metrics.py [--layers 6] [--positions 4] [--out bench/data/gemma_moe_metrics.json]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GGUF = os.path.expanduser("~/models/gguf/gemma-4-26B_q4_0-it.gguf")
IDS = os.path.join(ROOT, "bench", "data", "wikitext2_test_48_ids.json")


def worker(args):
    """One run: open the model once, step through the positions, print a JSON record on the last stdout line."""
    sys.path.insert(0, os.path.join(ROOT, "toolchain"))
    sys.path.insert(0, os.path.join(ROOT, "toolchain", "rtv_tvm"))
    import generate
    import gemma4_model
    from gemma4_gguf import load_gemma4_gguf

    runs, sim_time = [], [0.0]
    orig_cmd, orig_step = generate._SimSession._cmd, generate._SimSession.run_step

    def cmd(self, line):
        r = orig_cmd(self, line)
        if line.startswith("RUN"):
            m = re.search(r"instrs=(\d+) serial=(\d+) db=(\d+)", r)
            runs.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
        return r

    def run_step(self, comp, extra_dumps=()):
        t = time.time()
        try:
            return orig_step(self, comp, extra_dumps)
        finally:
            sim_time[0] += time.time() - t

    generate._SimSession._cmd, generate._SimSession.run_step = cmd, run_step

    ids = json.load(open(IDS))[:args.positions]
    src = load_gemma4_gguf(GGUF, args.layers)
    cfg, layers = src[0], src[1]
    ltypes = [l["type"] for l in layers]
    from gemma4_gguf import GGUF as GGUFFile, gguf_config
    out = dict(layer_types=ltypes, all_layer_types=gguf_config(GGUFFile(GGUF))["layer_types"], steps=[])
    with gemma4_model.open_gemma4(src, len(ids), os.path.join(ROOT, "build", "rtv_sim"),
                                  os.path.join(ROOT, "toolchain", "hal_config.json"), int4_group=32,
                                  image_dir=os.path.expanduser("~/.cache/rtv_accel")) as s:
        for pos, tok in enumerate(ids):
            n0, s0, t0 = len(runs), sim_time[0], time.time()
            s.step(tok, pos)
            wall, sim = time.time() - t0, sim_time[0] - s0
            progs = runs[n0:]
            assert len(progs) == 2 * len(layers), len(progs)
            out["steps"].append(dict(pos=pos, wall_s=wall, sim_side_s=sim, compile_s=wall - sim,
                                     programs=[dict(layer=i // 2, kind="AB"[i % 2], instrs=p[0], serial=p[1], db=p[2])
                                               for i, p in enumerate(progs)]))
            print(f"  pos {pos}: wall {wall:.1f}s (simulator side {sim:.1f}s, compile ~{wall - sim:.1f}s)",
                  file=sys.stderr, flush=True)
    print("RESULT " + json.dumps(out))


def run_mode(args, reloc):
    env = dict(os.environ, RTV_COMPILE_WORKERS="0")
    env.pop("RTV_NO_GEMMA_RELOC", None)
    if not reloc:
        env["RTV_NO_GEMMA_RELOC"] = "1"
    print(f"[{'with program reuse' if reloc else 'every program compiled'}] {args.layers} layers x {args.positions} positions",
          file=sys.stderr, flush=True)
    r = subprocess.run([sys.executable, __file__, "--worker", "--layers", str(args.layers),
                        "--positions", str(args.positions)], env=env, stdout=subprocess.PIPE, text=True)
    if r.returncode:
        raise SystemExit(f"worker failed ({r.returncode})")
    return json.loads(next(l for l in r.stdout.splitlines() if l.startswith("RESULT "))[7:])


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def report(res, reloc_res, args):
    lt = res["layer_types"]
    tot = res["all_layer_types"]
    step = res["steps"][-1]
    print("\n## 1. Simulator cycles per decode step (real Gemma-4-26B-A4B, batch 1, position "
          f"{step['pos']}, {args.layers} layers)\n")
    print("| layer | type | program | serial cycles | overlapped (db) cycles | prefetch gain |")
    print("|---|---|---|---|---|---|")
    for p in step["programs"]:
        what = "A: attention + dense MLP + router" if p["kind"] == "A" else "B: 8 experts + norms"
        print(f"| {p['layer']} | {lt[p['layer']].split('_')[0]} | {what} | {p['serial']:,} | {p['db']:,} | "
              f"{p['serial'] / p['db']:.2f}x |")
    A = sum(p["db"] for p in step["programs"] if p["kind"] == "A")
    B = sum(p["db"] for p in step["programs"] if p["kind"] == "B")
    As = sum(p["serial"] for p in step["programs"] if p["kind"] == "A")
    Bs = sum(p["serial"] for p in step["programs"] if p["kind"] == "B")
    print(f"\nOver these {args.layers} layers: overlapped {A + B:,} cycles "
          f"(attention-side {A:,} = {A / (A + B):.0%}, experts {B:,} = {B / (A + B):.0%}); "
          f"serial {As + Bs:,}; whole-step prefetch gain {(As + Bs) / (A + B):.2f}x.")
    # estimate for all layers from per-type means
    est = est_s = 0
    for t in set(tot):
        idx = [i for i, x in enumerate(lt) if x == t]
        if not idx:
            continue
        per_db = mean(p["db"] for p in step["programs"] if lt[p["layer"]] == t)
        per_se = mean(p["serial"] for p in step["programs"] if lt[p["layer"]] == t)
        # per-type pair (A+B) cost: sum over A and B of that type's layers divided by number of layers of the type
        pair_db = sum(p["db"] for p in step["programs"] if lt[p["layer"]] == t) / len(idx)
        pair_se = sum(p["serial"] for p in step["programs"] if lt[p["layer"]] == t) / len(idx)
        est += pair_db * tot.count(t)
        est_s += pair_se * tot.count(t)
    print(f"\nEstimate for all {len(tot)} layers (per-layer-type means x layer counts; an extrapolation, not a run): "
          f"overlapped ~{est / 1e6:.1f}M cycles per token, serial ~{est_s / 1e6:.1f}M.")

    print("\n## 2. Compile time per decode step (host wall-clock, single-threaded)\n")
    print("| mode | step 0 (cold) | steps 1..N (mean) |")
    print("|---|---|---|")
    for name, r in (("programs compiled for real (RTV_NO_GEMMA_RELOC=1)", res), ("with program reuse (default)", reloc_res)):
        st = r["steps"]
        print(f"| {name} | {st[0]['compile_s']:.1f} s | {mean(x['compile_s'] for x in st[1:]):.1f} s |")
    a, b = res["steps"], reloc_res["steps"]
    print(f"\nTotal compile over {len(a)} steps: {sum(x['compile_s'] for x in a):.1f} s vs {sum(x['compile_s'] for x in b):.1f} s "
          f"= {sum(x['compile_s'] for x in a) / sum(x['compile_s'] for x in b):.1f}x less with reuse.")
    same = all((p["serial"], p["db"]) == (q["serial"], q["db"])
               for x, y in zip(a, b) for p, q in zip(x["programs"], y["programs"]))
    print(f"\nSimulated cycles identical in both modes: {same} (reuse must not change the program).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="re-print the tables from --out without running")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--positions", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "data", "gemma_moe_metrics.json"))
    args = ap.parse_args()
    if args.worker:
        return worker(args)
    if args.report_only:
        d = json.load(open(args.out))
        if len(d["full_compile"]["all_layer_types"]) <= args.layers:   # JSON written before the full pattern was saved
            sys.path.insert(0, os.path.join(ROOT, "toolchain"))
            from gemma4_gguf import GGUF as GGUFFile, gguf_config
            full_pat = gguf_config(GGUFFile(GGUF))["layer_types"]
            for k in ("full_compile", "reuse"):
                d[k]["all_layer_types"] = full_pat
        return report(d["full_compile"], d["reuse"], args)
    full = run_mode(args, reloc=False)
    reuse = run_mode(args, reloc=True)
    json.dump(dict(full_compile=full, reuse=reuse), open(args.out, "w"), indent=1)
    report(full, reuse, args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
bench/gemma_moe_traffic.py -- DRAM bytes moved per decoded token on the real Gemma-4-26B-A4B, and what the MoE saves.

Counts bytes from the compiled instruction streams (the bytes every LOAD_TILE / STORE_TILE asks the DMA engine to move,
rows x columns of each tile, the same quantity the simulator's cost model charges). Nothing is timed. A load is a
"weight" load if its DRAM address is in the weight region of the image (above the staging window); everything else is
activations, KV cache and constants.

From the three programs of one decode step (Program A for a sliding and a full-attention layer, Program B for the 8
chosen experts) it works out per-token weight traffic for the layer pattern of the real 30-layer model, and compares it
with a layer that read all 128 experts instead of the 8 the router picks.

Run from the repo root:  .venv-tvm/bin/python bench/gemma_moe_traffic.py [--out bench/data/gemma_moe_traffic.json]
Needs the GGUF; opens the first 6 layers (one of them full-attention) at position 0, which takes about a minute.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "toolchain"))
sys.path.insert(0, os.path.join(ROOT, "toolchain", "rtv_tvm"))
GGUF = os.path.expanduser("~/models/gguf/gemma-4-26B_q4_0-it.gguf")
STAGING_RESERVE = 1 << 30            # open_gemma4's default: the weights start this far above the staging base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "data", "gemma_moe_traffic.json"))
    args = ap.parse_args()

    import gemma4_model
    from gemma4_gguf import GGUF as GGUFFile, gguf_config, load_gemma4_gguf
    from isa_coverage import traffic

    seen = []                                    # values assigned to _dram_cursor: [0 (init), staging_base, ...]

    class Recording(gemma4_model.NPUCompiler):
        def __setattr__(self, k, v):
            if k == "_dram_cursor" and v:
                seen.append(int(v))
            object.__setattr__(self, k, v)

    gemma4_model.NPUCompiler = Recording
    src = load_gemma4_gguf(GGUF, 6)
    stats = {}
    gemma4_model.generate_gemma4(src, [2], 1, os.path.join(ROOT, "build", "rtv_sim"),
                                 os.path.join(ROOT, "toolchain", "hal_config.json"), int4_group=32, stats=stats,
                                 image_dir=os.path.expanduser("~/.cache/rtv_accel"))
    staging_base = seen[0]
    weights_from = staging_base + STAGING_RESERVE
    is_weight = lambda addr: addr >= np.uint64(weights_from)                    # noqa: E731
    prog = {k: traffic(v, is_weight) for k, v in stats["programs"].items()}

    cfg = gguf_config(GGUFFile(GGUF))
    types = cfg["layer_types"]
    n_s, n_f = types.count("sliding_attention"), types.count("full_attention")
    E, K = cfg["num_experts"], cfg["top_k_experts"]
    A_s, A_f, B = prog["A_sliding_attention"], prog["A_full_attention"], prog["B_experts"]

    print("## DRAM bytes per program (real Gemma-4-26B-A4B, position 0, one-row activation loads)\n")
    print("| program | weight loads | other loads | stores |")
    print("|---|---|---|---|")
    for name, t in (("A, sliding layer", A_s), ("A, full-attention layer", A_f), (f"B, {K} experts + norms", B)):
        print(f"| {name} | {t['weights'] / 1e6:.1f} MB | {t['other_loads'] / 1e6:.1f} MB | {t['stores'] / 1e6:.1f} MB |")

    per_expert = B["weights"] / K
    exp_tok = B["weights"] * len(types)
    dense_tok = A_s["weights"] * n_s + A_f["weights"] * n_f
    res = dict(staging_base=staging_base, weights_from=weights_from, programs=prog, layers=len(types), sliding=n_s,
               full=n_f, experts=E, top_k=K, per_expert_bytes=per_expert, expert_weights_per_token=exp_tok,
               nonexpert_weights_per_token=dense_tok)
    tok_w = exp_tok + dense_tok
    tok_o = (A_s["other_loads"] + B["other_loads"]) * n_s + (A_f["other_loads"] + B["other_loads"]) * n_f
    tok_s = (A_s["stores"] + B["stores"]) * n_s + (A_f["stores"] + B["stores"]) * n_f
    all_exp_tok = per_expert * E * len(types)
    total_w = all_exp_tok + dense_tok
    res.update(token_weights=tok_w, token_other_loads=tok_o, token_stores=tok_s, all_experts_per_token=all_exp_tok,
               total_weight_bytes=total_w)
    json.dump(res, open(args.out, "w"), indent=1)

    print(f"\n## Per decoded token, {len(types)} layers ({n_s} sliding + {n_f} full-attention)\n")
    print("| quantity | bytes |")
    print("|---|---|")
    print(f"| weights read, {K} of {E} experts chosen per layer (what the chip does) | {tok_w / 1e9:.2f} GB |")
    print(f"|   of which expert weights ({K} experts x {len(types)} layers) | {exp_tok / 1e9:.2f} GB |")
    print(f"|   of which attention + dense MLP weights | {dense_tok / 1e9:.2f} GB |")
    print(f"| other loads (activations, KV cache, constants) | {tok_o / 1e9:.2f} GB |")
    print(f"| stores | {tok_s / 1e9:.2f} GB |")
    print(f"| if every layer read all {E} experts instead | {(all_exp_tok + dense_tok) / 1e9:.2f} GB of weights |")
    print(f"\nOne expert's weights: {per_expert / 1e6:.2f} MB. The model's weight bytes in total (all {E} experts in "
          f"every layer + the dense parts): {total_w / 1e9:.1f} GB, so a token touches {tok_w / total_w:.1%} of them "
          f"({total_w / tok_w:.1f}x less weight traffic than a dense model of the same size would need).")
    print(f"Weights are {tok_w / (tok_w + tok_o + tok_s):.0%} of all bytes moved per token; the rest is activation, KV and constant traffic.")


if __name__ == "__main__":
    main()

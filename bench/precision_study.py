#!/usr/bin/env python3
"""
bench/precision_study.py -- how much do reduced-precision ACTIVATIONS change the real Gemma-4-26B-A4B?

An EMULATION in PyTorch, layer by layer like toolchain/gemma4_gguf_reference.py: the weights are the exact Q4_0 values
the chip uses, all maths stays FP32, and only activation VALUES are rounded to a narrower format and widened again.
Seven activation streams run through each layer together (so each layer is dequantised once):
  fp32 (baseline) | bf16 / fp16 / fp8-e4m3  x  "inputs" (every matmul input rounded)
                                            or "storage" (inputs plus every tensor written back, incl. the residual)
FP8 uses one dynamic scale per tensor (amax / 448). Accumulation stays FP32 here (a real FP8 datapath often uses FP16).
Reported against the FP32 stream: perplexity, KL, top-1 / top-5 agreement, logit error, and how many router decisions
(layers x positions) pick a different set of 8 experts.

Needs torch + transformers (not the .venv-tvm env) and the Q4_0 GGUF; about 3 minutes and 17 GB of RAM:

    /opt/ai-inference/venv-ov/bin/python bench/precision_study.py --gguf ~/models/gguf/gemma-4-26B_q4_0-it.gguf \
        [--ids bench/data/wikitext2_test_48_ids.json] [--out bench/data/precision_study.json]

This is NOT a validation of the chip (the chip runs FP32 activations); it is a what-if study about the design.
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "toolchain"))
from transformers import Gemma4TextConfig                                                     # noqa: E402
from transformers.models.gemma4.modeling_gemma4 import (Gemma4TextDecoderLayer,               # noqa: E402
                                                        Gemma4TextRotaryEmbedding)
from gemma4_gguf import load_gemma4_gguf, hf_layer_tensors                                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp8": "fp8"}
VARIANTS = [("fp32", None), ("bf16", "inputs"), ("bf16", "storage"), ("fp16", "inputs"), ("fp16", "storage"),
            ("fp8", "inputs"), ("fp8", "storage")]


def rnd(x, dt):
    if not (torch.is_tensor(x) and x.is_floating_point()):
        return x
    if dt == "fp8":                                   # e4m3, one dynamic scale per tensor (amax / 448)
        sc = x.abs().max().clamp(min=1e-30) / 448.0
        return (x / sc).to(torch.float8_e4m3fn).to(torch.float32) * sc
    return x.to(dt).to(torch.float32)


def install(layer, dt, level):
    hs = []
    L = layer
    kin = (nn.Linear, type(L.experts))
    for mod in L.modules():
        if isinstance(mod, kin):
            hs.append(mod.register_forward_pre_hook(lambda mo, a: tuple(rnd(t, dt) for t in a)))
    if level == "storage":
        kout = (nn.Linear, type(L.input_layernorm), type(L.mlp), type(L.experts), type(L.mlp.act_fn))
        for mod in L.modules():
            if isinstance(mod, kout):
                hs.append(mod.register_forward_hook(
                    lambda mo, a, out: tuple(rnd(t, dt) for t in out) if isinstance(out, tuple) else rnd(out, dt)))
    return hs


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--ids", default=os.path.join(HERE, "data", "wikitext2_test_48_ids.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "precision_study.json"))
    args = ap.parse_args()
    ids = json.load(open(args.ids))
    T = len(ids)
    cfg_d, layers, embed, final_norm = load_gemma4_gguf(os.path.expanduser(args.gguf), None)
    cfg = Gemma4TextConfig(
        vocab_size=cfg_d["vocab_size"], hidden_size=cfg_d["hidden_size"], intermediate_size=cfg_d["intermediate_size"],
        moe_intermediate_size=cfg_d["moe_intermediate_size"], num_hidden_layers=cfg_d["num_hidden_layers"],
        num_attention_heads=cfg_d["num_attention_heads"], num_key_value_heads=cfg_d["num_key_value_heads"],
        head_dim=cfg_d["head_dim"], global_head_dim=cfg_d["global_head_dim"],
        num_global_key_value_heads=cfg_d["num_global_key_value_heads"], attention_k_eq_v=True,
        enable_moe_block=True, num_experts=cfg_d["num_experts"], top_k_experts=cfg_d["top_k_experts"],
        layer_types=cfg_d["layer_types"], sliding_window=cfg_d["sliding_window"], hidden_size_per_layer_input=0,
        final_logit_softcapping=cfg_d["final_logit_softcapping"], max_position_embeddings=4096,
        tie_word_embeddings=True, vocab_size_per_layer_input=cfg_d["vocab_size"], num_kv_shared_layers=0,
        rms_norm_eps=cfg_d["rms_norm_eps"],
        rope_parameters={"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": cfg_d["rope_theta_full"],
                                            "rope_type": "proportional"},
                         "sliding_attention": {"rope_theta": cfg_d["rope_theta_sliding"], "rope_type": "default"}})
    cfg._attn_implementation = "eager"
    x0 = torch.from_numpy(embed[ids] * np.float32(cfg_d["hidden_size"] ** 0.5)).unsqueeze(0)
    pos = torch.arange(T).unsqueeze(0)
    rot = Gemma4TextRotaryEmbedding(cfg)
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
    qi, kj = torch.arange(T)[:, None], torch.arange(T)[None, :]
    swa = torch.where((kj <= qi) & (kj > qi - cfg_d["sliding_window"]), 0.0, float("-inf"))[None, None]
    xs = {v: (rnd(x0, DT[v[0]]) if v[1] == "storage" else x0.clone()) if v[1] else x0.clone() for v in VARIANTS}
    routes = {v: [] for v in VARIANTS}
    t0 = time.time()
    with torch.no_grad():
        for li, lw in enumerate(layers):
            layer = Gemma4TextDecoderLayer(cfg, li).eval()
            sd = {k: torch.from_numpy(v) for k, v in hf_layer_tensors(lw).items()}
            miss = layer.load_state_dict(sd, strict=False)
            assert not miss.unexpected_keys, miss.unexpected_keys
            assert not [m for m in miss.missing_keys if m != "layer_scalar"], miss.missing_keys
            pe = rot(x0, pos, cfg_d["layer_types"][li])
            am = swa if cfg_d["layer_types"][li] == "sliding_attention" else mask
            for v in VARIANTS:
                hs = install(layer, DT[v[0]], v[1]) if v[1] else []
                cap = []
                hs.append(layer.router.register_forward_hook(lambda m, i, o, cap=cap: cap.append(o[2].clone())))
                out = layer(xs[v], shared_kv_states={}, position_embeddings=pe, attention_mask=am, position_ids=pos)
                xs[v] = rnd(out, DT[v[0]]) if v[1] == "storage" else out
                routes[v].append(cap[0])
                for h in hs:
                    h.remove()
            del layer, sd
            print(f"layer {li} done  {time.time() - t0:.0f}s", flush=True)

    cap = cfg_d["final_logit_softcapping"]
    E = torch.from_numpy(embed).float()
    logp, logits = {}, {}
    for v in VARIANTS:
        h = xs[v][0].double()
        n = h / torch.sqrt((h ** 2).mean(-1, keepdim=True) + cfg_d["rms_norm_eps"]) * torch.from_numpy(final_norm).double()
        n = n.float()
        if v[1]:
            n = rnd(n, DT[v[0]])
        Lg = (E @ n.T).T
        if cap:
            Lg = torch.tanh(Lg / cap) * cap
        logits[v] = Lg
        logp[v] = torch.log_softmax(Lg.double(), -1)
    base = VARIANTS[0]
    res = []
    for v in VARIANTS:
        lp, lq = logp[base], logp[v]
        nll = -lq[torch.arange(T - 1), torch.tensor(ids[1:])].mean().item()
        kl = (lp.exp() * (lp - lq)).sum(-1).mean().item()
        top1 = (logits[v].argmax(-1) == logits[base].argmax(-1)).float().mean().item()
        t5 = float(np.mean([len(set(a.topk(5).indices.tolist()) & set(b.topk(5).indices.tolist())) / 5
                            for a, b in zip(logits[v], logits[base])]))
        d = (logits[v] - logits[base]).abs()
        flips = dec = 0
        for a, b in zip(routes[base], routes[v]):
            flips += (a.sort(-1).values != b.sort(-1).values).any(-1).sum().item()
            dec += a.shape[0]
        res.append(dict(fmt=v[0], level=v[1] or "none", ppl=float(np.exp(nll)), kl=kl, top1=top1, top5=t5,
                        mean_dlogit=d.mean().item(), max_dlogit=d.max().item(), route_flips=flips, decisions=dec))
        print(res[-1], flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

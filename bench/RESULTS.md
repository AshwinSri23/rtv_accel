# Benchmark results

Everything here is **simulator cycles** from `rtv_sim`'s own timing model (`src/simulator.cpp`): one shared DMA engine,
a fixed DRAM latency, and a matrix-multiply charged `dim_m x dim_n` cycles per instruction. It is not wall-clock time,
not energy, and not silicon. Reproduce with `.venv-tvm/bin/python bench/matmul_sweep.py` (about 3 seconds; `--quick`
runs one configuration). Measured 2026-11-08 on the default `toolchain/hal_config.json` unless a column says otherwise.

The matrix is one Gemma-4-26B-A4B expert projection (K=2816, N=704, 4-bit weights with group-32 scales, FP32
activations, 7,744 output-tile steps), emitted by the same compiler path the real model uses.

## A. Prefetch depth x bandwidth x latency  (one expert GEMM, K=2816 N=704, batch 1, INT4W)

Cycles (db = overlapped). 'x vs depth 1' is the gain from prefetching deeper.

| bytes/cycle | DRAM latency | depth 1 | depth 2 | depth 3 | depth 4 | best / depth 1 |
|---|---|---|---|---|---|---|
| 1 | 30 | 2,146,044 | 2,146,044 | 2,032,228 | 2,033,252 | 1.06x |
| 1 | 120 | 2,494,704 | 2,494,704 | 2,036,368 | 2,037,392 | 1.23x |
| 1 | 480 | 3,889,344 | 3,889,344 | 2,545,664 | 2,053,952 | 1.89x |
| 4 | 30 | 1,995,684 | 1,995,684 | 1,995,940 | 1,996,196 | 1.00x |
| 4 | 120 | 1,999,824 | 1,999,824 | 2,000,080 | 2,000,336 | 1.00x |
| 4 | 480 | 3,118,848 | 3,118,848 | 2,078,576 | 2,016,896 | 1.55x |
| 16 | 30 | 1,986,804 | 1,986,804 | 1,986,868 | 1,986,932 | 1.00x |
| 16 | 120 | 1,990,944 | 1,990,944 | 1,991,008 | 1,991,072 | 1.00x |
| 16 | 480 | 2,926,224 | 2,926,224 | 2,007,568 | 2,007,632 | 1.46x |
| 64 | 30 | 1,984,584 | 1,984,584 | 1,984,600 | 1,984,616 | 1.00x |
| 64 | 120 | 1,988,724 | 1,988,724 | 1,988,740 | 1,988,756 | 1.00x |
| 64 | 480 | 2,884,088 | 2,884,088 | 2,005,300 | 2,005,316 | 1.44x |

## B. Batch size (rows sharing one load of the weights)  [16 B/cycle, 120-cycle latency, depth 3]

| live rows (tokens) | db cycles | cycles per token | per-token cost vs batch 1 |
|---|---|---|---|
| 1 | 1,991,008 | 1,991,008 | 1.00x |
| 2 | 1,991,012 | 995,506 | 0.50x |
| 4 | 1,991,020 | 497,755 | 0.25x |
| 8 | 1,991,036 | 248,880 | 0.13x |
| 16 | 1,990,756 | 124,422 | 0.06x |

## How to read these

**A. Prefetch depth.**
- With 4-bit weights each step moves only about 160 bytes but the model charges 256 cycles to multiply it, so at 4 B/cycle
  and above the matmul is **compute-bound in this model**: about 1.99 M cycles whatever the bandwidth or depth.
- Depth matters when DRAM latency is long. At 480 cycles, depth 1-2 costs 1.4x-1.9x more than depth 3-4, and depth 3 hides
  most of it. At 1 byte/cycle the DMA starts to limit as well (2-25% over the compute floor), and depth 4 helps most.
- This matches the earlier FP32 finding in `TODO.md` 5.5 (depth only helps when memory latency exceeds compute time), now
  on the 4-bit path.

**B. Batch size.**
- The cycle count is nearly flat from 1 to 16 live rows because the array is charged for a full 16-row tile whether or not
  the rows hold real data. At batch 1 (decode), 15 of 16 rows are padding. Cost per token falls 16x at 16 rows.
- This is the economics behind verifying several drafted tokens at once.

## Limits of these numbers

- One matmul, not a whole layer or token. Attention, norms and the router are not included.
- The batch result does **not** carry over to the expert layers as they are: each token chooses its own experts, so
  tokens do not share expert weights (see `TODO.md`: batched Gemma prefill was not done for this reason). It applies to
  the dense parts and to any case where the rows use the same weights.
- The compute charge is a modelling choice. A real array would have its own utilisation and clock.
- Weights are random 4-bit values: cycle counts do not depend on the data, and no accuracy is measured here.

# Reduced-precision activations on the real Gemma-4-26B-A4B (what-if study)

`bench/precision_study.py`, about 3 minutes, needs the Q4_0 GGUF, PyTorch and about 17 GB of RAM. Raw numbers:
`bench/data/precision_study.json`. **This is an emulation, not a chip result:** the chip runs FP32 activations. Weights
are the exact Q4_0 values, all maths is FP32, and only activation *values* are rounded to the narrower format and widened
again. "inputs" rounds every matmul input; "storage" also rounds every tensor written back, including the residual
stream. FP8 is e4m3 with one dynamic scale per tensor (amax / 448); accumulation stays FP32 (real FP8 hardware often
accumulates in FP16). Text: 48 wikitext-2 tokens. Everything is compared with the FP32 stream.

| Format | Level | Top-1 agrees | Top-5 overlap | KL vs FP32 | Router picks a different expert set |
|---|---|---|---|---|---|
| FP16 | inputs | 93.8% | 99.2% | 0.0045 | 15 / 1,440 (1.0%) |
| FP16 | storage | 93.8% | 97.5% | 0.0106 | 40 / 1,440 (2.8%) |
| BF16 | inputs | 91.7% | 97.1% | 0.0143 | 84 / 1,440 (5.8%) |
| BF16 | storage | 89.6% | 92.9% | 0.0305 | 209 / 1,440 (14.5%) |
| FP8 e4m3 | inputs | 87.5% | 88.7% | 0.0572 | 395 / 1,440 (27.4%) |
| FP8 e4m3 | storage | 68.8% | 71.2% | 0.3376 | 952 / 1,440 (66.1%) |

(1,440 router decisions = 30 layers x 48 positions.)

- FP16 stays closest; BF16 is several times further away; FP8 with a single per-tensor scale is clearly too coarse here.
- Rounding everything that is stored is worse than rounding only matmul inputs, for every format.
- Expert routing is the most sensitive part: the chosen set of 8 changes in 14.5% of decisions under BF16 storage and
  in two thirds under FP8 storage. A reduced-precision design would likely keep the router, or the activations that feed
  it, in higher precision (not tested here).
- The largest single-logit change is 4.5-5.8 in every format except FP8 storage (13.1).

Limits: 48 tokens of one text, so the percentages are rough. Perplexity is printed in the JSON but is **not** a quality
signal at this size (the FP32 baseline is 7,122 and the noisier variants happen to score lower, which is noise). Attention
internals and the values inside the experts are not separately rounded. No per-channel or per-block FP8 scaling was tried,
which would very likely do better.

## Gemma-4-26B-A4B decode step: cycles and compile time (`bench/gemma_moe_metrics.py`)

Real Q4_0 GGUF, first 6 layers (5 sliding-window + 1 full-attention), 4 decode positions, batch 1. Raw data:
`bench/data/gemma_moe_metrics.json`. Cycles are the simulator's own timing model (not wall-clock, not silicon).

| program | serial cycles | overlapped (db) cycles | prefetch gain |
|---|---|---|---|
| A, sliding layer (attention + dense MLP + router) | 127,819,952 | 61,690,328 | 2.07x |
| A, full-attention layer | 160,962,920 | 76,939,512 | 2.09x |
| B, 8 chosen experts + norms (every layer) | 124,447,600 | 63,551,920 | 1.96x |

- Over the 6 layers the whole step is 1.55 B serial vs 0.77 B overlapped cycles = **2.02x from prefetching**. The
  attention side and the experts are each about half of the cycles.
- All 30 layers were also run (below): 3,833,513,360 overlapped cycles per token (serial 7,733,741,400, gain 2.02x), exactly
  what extrapolating the 6-layer per-type means predicted, so the extrapolation holds in this model.
- Do not read that as speed. The model charges a full 16x16 tile per matmul step even when only one row is live
  (decode, batch 1), so most compute cycles are padding; the figure is for comparing programs, not for a tokens/s claim.

Compile time per decode step, host wall-clock on this machine, single-threaded (`RTV_COMPILE_WORKERS=0`):

| mode | step 0 (cold) | later steps (mean) |
|---|---|---|
| every program compiled for real (`RTV_NO_GEMMA_RELOC=1`) | 30.7 s | 28.1 s |
| with program reuse (default) | 9.6 s | 1.8 s |

Over these 4 steps: 115.0 s vs 15.0 s = 7.7x less compile time (about 15x per step once warm, 3.2x on the cold step).
The ratio grows with more positions because the cold cost is paid once. Simulated cycles are identical in both modes.
6 layers only: with 30 layers more programs are reused, so the saving is larger, but that is not measured here.

All 30 layers, 3 positions, same settings (`bench/data/gemma_moe_metrics_30layers.json`):

| mode | step 0 (cold) | later steps (mean) |
|---|---|---|
| every program compiled for real | 142.2 s | 139.4 s |
| with program reuse (default) | 12.5 s | 4.2 s |

Over the 3 steps: 420.9 s vs 20.9 s = 20.1x less compile time (about 33x per step on later steps, 11x on the cold step).
The saving grows with layer count (7.7x at 6 layers over 4 steps) because the cold cost is paid once per layer type.
Positions 0-2 only, so the context is very short; longer contexts make the attention programs cost more cycles.

## Mixture of experts: bytes moved per token (`bench/gemma_moe_traffic.py`)

Counted from the compiled instruction streams of the real Gemma-4-26B-A4B (bytes every LOAD_TILE / STORE_TILE asks the DMA
engine to move; nothing timed). A load counts as a weight load if its DRAM address is in the weight region. Position 0,
one-row activation loads. Raw numbers: `bench/data/gemma_moe_traffic.json`.

| program | weight loads | other loads | stores |
|---|---|---|---|
| A, sliding layer | 32.8 MB | 41.4 MB | 14.4 MB |
| A, full-attention layer | 41.8 MB | 47.8 MB | 15.9 MB |
| B, 8 experts + norms | 29.7 MB | 57.8 MB | 26.0 MB |

Per decoded token over the 30 layers (25 sliding + 5 full-attention):

| quantity | bytes |
|---|---|
| weights read, 8 of 128 experts per layer (what the chip does) | 1.92 GB |
| - expert weights (8 x 30 layers) | 0.89 GB |
| - attention + dense MLP weights | 1.03 GB |
| other loads (activations, KV cache, constants) | 3.01 GB |
| stores | 1.22 GB |
| weights if every layer read all 128 experts | 15.30 GB |

- One expert is 3.72 MB. The model holds 15.3 GB of weights in total, so a token touches 12.6% of them: **8.0x less
  weight traffic than a dense model of the same size** would need. This is arithmetic on counted bytes (128/8 on the expert
  part), not a run with all 128 experts.
- Weights are only 31% of all bytes moved per token; activation, KV and constant traffic is the rest, which is why the
  one-row activation fix mattered.
- These match the table in ARCHITECTURE.md (same counting method), reproduced by a committed script.
- Bytes, not time: it says nothing about how long the DMA takes, and the MoE saving here is on weight reads only.

## A second chip size: 8x8 instead of 16x16 (`toolchain/rtv_tvm/test_retarget_8x8.py`)

The array size is one number in the chip config (`pe_array_dim`). `RTV_HAL=toolchain/hal_config_8x8.json` points the
whole toolchain at an 8x8 config; no compiler source is edited between the two sizes.

One INT4-weight matmul at the real Gemma-4-26B expert shape (1 x 2816 -> 704, group 32), run on the simulator and
compared with numpy on the dequantised weights:

| array | max error (values up to 25.5) | instructions | simulated cycles (overlapped) |
|---|---|---|---|
| 16x16 | 3.53e-05 | 46,514 | 1,991,008 |
| 8x8 | 3.53e-05 | 170,462 | 1,994,726 |

Under the 8x8 config the tiny random Gemma-4 still matches Hugging Face token for token (7/7 checks), and the chat
session, GGUF quant types, MoE routing (host-segmented and on-device), INT4-weight whole models, schedule relocation,
staging reuse and stream cache tests pass unchanged (12 test files, re-run by the test above on every CI run).

- What it took: the size was written down in five places (two TVM-side constants, two model drivers, one relocation
  helper). They now all read the chip config. Before that, an 8x8 config compiled without complaint for the matmul but
  the model drivers still laid out 16-row buffers.
- Whole suite under the 8x8 config: 31 of the 50 test files that run there pass. The other 19 write 16-row inputs into
  their own shapes (attention unit tests, BYOC graph tests, prefill batching, weight-format unit tests) and have not
  been ported, so they say nothing either way about the compiler at 8x8.
- 32x32 does not work, and is now refused with an error instead of compiling to a program that returns wrong numbers.
  A 32x32 FP32 tile is 4 KiB; the SRAM map gives a tile 1 KiB and SRAM addresses are 16 bits, so a larger array needs
  a new memory map in the ISA and the simulator. That is a hardware change, not a compiler one.
- The cycle counts are nearly equal because the simulator charges a matmul by output elements and decode uses one live
  row; it does not price the array itself. This shows the compiler retargets, not that a 4x smaller array is as fast.
- 3.7x more instructions at 8x8 (smaller tiles, and the ISA has no loop instruction).

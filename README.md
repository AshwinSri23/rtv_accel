# rtv_accel

[![CI](https://github.com/AshwinSri23/rtv_accel/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/AshwinSri23/rtv_accel/actions/workflows/ci.yml)

A simulated AI chip, together with a compiler that allows a real language model to run on it.

The chip does not exist as silicon, and instead exists as a C++ program (a *simulator*) that behaves exactly as the chip
would, one instruction at a time. The compiler translates a real, downloaded language model into the chip's own machine
language. Together, they allow us to show that the chip design works by running real software on it. The largest model
we have run so far is **Gemma-4-26B-A4B**, a 26-billion-parameter mixture-of-experts model, which holds a conversation
across several turns.

For readers who are new to this area, "The ideas you need" covers the background that the rest of this document builds
on.

## Contents

1. [The ideas you need](#the-ideas-you-need)
2. [How the project fits together](#how-the-project-fits-together)
3. [How a model runs: dense and mixture-of-experts](#how-a-model-runs-dense-and-mixture-of-experts)
4. [Making the weights small: quantisation](#making-the-weights-small-quantisation)
5. [Try it](#try-it)
6. [What has been verified, and what has not](#what-has-been-verified-and-what-has-not)
7. [Speed](#speed)
8. [Where things are](#where-things-are)

## The ideas you need

**A language model is mostly large tables of numbers and one operation.** Models such as Gemma or Qwen are built as a
stack of *layers*, and each layer mostly multiplies the current token's vector of numbers by large matrices of learned
values, known as the *weights*. As a result, matrix multiplication (a *GEMM*) accounts for nearly all of the work, and a
chip designed to perform it quickly and cheaply is known as an *NPU* (neural processing unit).

**Text is generated one token at a time.** A *token* is a piece of a word, and in order to produce each new token the
model runs every layer once for that token, a step known as *decode*. Each token also looks back at all of the earlier
tokens through *attention*, which uses stored results called the *KV cache* (the "keys" and "values" kept for every
earlier token).

**Two kinds of model appear in this project.**
- A **dense** model uses all of its weights for every token. Qwen3-0.6B is the small dense model that the project
  started with.
- A **mixture-of-experts (MoE)** model contains many separate smaller networks ("experts") in each layer, and a small
  *router* looks at each token and selects only a few experts for it. Gemma-4-26B-A4B has 128 experts per layer and uses
  8 per token, which means only about 4 billion of its 26 billion weights are used for any one token. Since the choice
  of experts depends on the data, MoE models are harder to compile than dense ones, because the program cannot be fixed
  ahead of time.

**Weights are stored in fewer bits to save memory.** The Gemma file used here keeps each weight in 4 bits rather than
32, which is known as *quantisation* (described below), and the chip multiplies directly with the 4-bit weights.

**A simulator differs from real hardware.** The simulator counts the cycles that each instruction would take, so it also
provides a rough estimate of performance. However, it runs on an ordinary computer and is therefore much slower than a
real chip would be.

## How the project fits together

```
  A downloaded model            THE COMPILER                  THE SIMULATED CHIP
  (weights on disk)             (Python, uses Apache TVM)     (C++ program: rtv_sim)

  Qwen3-0.6B  ──┐                                             ┌──────────────────────┐
  Gemma-4 GGUF ─┴─►  turns the model's math  ──►  a stream  ─►│ runs each instruction│─► the model's
                     into the chip's own          of 16-byte    │ exactly as silicon   │   output
                     instructions                 instructions  │ would                │
                                                                └──────────────────────┘
```

- **The chip (`inc/`, `src/`).** The chip is a C++ program with a 128-bit instruction format, a large but slow **DRAM**,
  a small but fast 64 KiB **SRAM** that is managed by software, and a 16×16 grid of multiply-add units that performs the
  matrix maths. It has no knowledge of language models and only follows instructions. This separation is important
  because it allows the compiler and the simulator to check each other independently.
- **The compiler (`toolchain/`).** The compiler takes a model and produces the instruction stream along with a memory
  image of the weights. It uses *Apache TVM* to schedule the maths onto the chip's operations, and then walks through
  the result and writes out the instructions. One rule guides the design, which is that **the hardware will keep
  changing, but the compiler should stay the same.** When part of a model does not fit the chip, we change the compiler
  rather than the instruction set.
- **The host.** A small number of tasks remain on the ordinary CPU, namely looking up a token's embedding, choosing the
  next token and, for MoE models, choosing the experts. These tasks involve decisions or table lookups that the chip's
  simple instructions are unable to express. The Python program that performs them also launches the simulator and
  communicates with it.

## How a model runs: dense and mixture-of-experts

**One program per layer is reused across layers.** Layers of the same shape have the same instructions apart from *where
their weights are stored in memory*. As a result, the compiler builds the program once and patches the memory addresses
for each further layer, a process known as *relocation*, which avoids recompiling the program 30 times.

**Attention depends on position.** Token number 40 reads a different set of cache entries from token number 41. Since
the cache is stored in tiles of 16 tokens, the compiler compiles two positions in each tile and *derives* the rest by
shifting addresses.

**Dense layer.** Each layer is a single program, with attention first and then the feed-forward network. The host feeds
in the token's vector, runs the layers in order and applies the final output projection (the "lm head") to choose the
next word.

**MoE layer (Gemma-4).** Each layer is made up of *two* programs, with a decision between them:

1. **Program A** runs attention, the dense part of the feed-forward network and the router, which scores all 128
   experts.
2. **The host** converts the scores into probabilities and selects the 8 best experts.
3. **Program B** runs those 8 experts. Its instruction stream is always the same, and only the memory addresses of the
   chosen experts' weights are patched in.

As a result, the chip only ever receives programs of a fixed shape, while the choice that depends on the data is made
on the host in between. We also built an experimental variant in which the chip selects one expert itself using a
special "argmax and add an offset" instruction (top-1 routing, with no round trip to the host). This variant works,
including with the more complex quantisation formats, but Gemma uses the host path because it requires the top 8
experts.

## Making the weights small: quantisation

The Gemma file stores its weights in the **Q4_0** format, in which every 32 weights share one scale and each weight is a
4-bit whole number. The chip has a matching mode (known as **INT4W**), which means the weights load with no loss of
precision. Activations, the numbers that flow through the model, remain as 32-bit floats.

Other common formats (Q8_0, Q6_K and Q4_K) also work without any new hardware. The compiler splits each of these weights
into one or two 4-bit *planes* plus a small correction term, and the chip then adds them back together. This approach
has been tested on small models and is exact to about one part in ten million, although no real file in those formats
was available to test.

## Try it

To run the project, you will need a C++17 compiler and CMake, as well as Python with Apache TVM in a virtual environment
at `.venv-tvm` in the repository root. Running the large model additionally requires the Q4_0 GGUF file, about 16 GB of
free disk space for the memory image (`~/.cache/rtv_accel`) and roughly 24 GB of free RAM while it runs.

**One-time setup of the Python environment.** The compiler runs inside a virtual environment named `.venv-tvm` in the
repository root. Since the repository has no install script, the steps used to create the current environment
(Python 3.14) are recorded below:

```
python3 -m venv --system-site-packages .venv-tvm
.venv-tvm/bin/pip install apache-tvm==0.26.0 "apache-tvm-ffi<0.1.15" ml_dtypes numpy scipy tokenizers safetensors jinja2 transformers psutil
```

`apache-tvm-ffi` is deliberately pinned below 0.1.15, because version 0.1.15 and later cause TVM 0.26.0 to crash (a
segmentation fault in `Tensorize`). The environment needs `apache-tvm` (the compiler framework), `numpy`, `tokenizers`
and `jinja2` (for the chat prompt template), `safetensors` (for reading Hugging Face checkpoints) and `transformers`,
which is used only for its tokenizer, so PyTorch is neither needed nor installed. Comparisons against Hugging Face's
reference model do require PyTorch and therefore run in a separate environment. These steps were written from the
existing environment and have not been tested on a clean machine, so a version may need to be adjusted if it is no
longer available.

**See it work in one command.** `./demo.sh` builds the simulator if needed and checks a tiny Gemma-4 on the chip against
Hugging Face, which takes about a minute. When given the real GGUF (`./demo.sh path/to/gemma-4-26B_q4_0-it.gguf`, or
the default `~/models/gguf/` location), it then compares all 30 layers of Gemma-4-26B-A4B against Hugging Face one layer
at a time and has the chip answer a question. The full run takes about 5 minutes and should print 7/7 and 4/4 passed,
followed by "The capital of France is Paris."

**Build the simulator and run the tests**

```
cmake -B build && cmake --build build
cd build && ctest
```

The suite contains 55 tests and takes about three and a half minutes. It compares the chip's results with independent
calculations, including a small random Gemma-4 against Hugging Face's reference.

GitHub Actions runs the same suite on every push and pull request, with each test as its own parallel job, and it also
checks a few things that the suite alone does not. The C++ has to build without warnings under both GCC and Clang, and
the whole suite is run a second time with AddressSanitizer and UndefinedBehaviorSanitizer, which catch out-of-bounds
memory accesses and undefined behaviour inside the simulator. Python is checked with `ruff` and C++ with `clang-format`
(the rules are in `ruff.toml` and `.clang-format`). It is worth noting that CI also guards speed, not only correctness.
Since the simulator's timing model is deterministic, the same program always takes the same number of cycles on any
machine, and as a result `bench/perf_gate.py` can compare a few benchmark programs against the counts saved in
`bench/data/perf_baseline.json` and fail if any of them changes by even one cycle. When a change is meant to alter the
counts, `bench/perf_gate.py --update` rewrites the baseline, and the new numbers are committed together with the change
that caused them.

**Chat with Gemma-4-26B-A4B (multi-turn)**

```
.venv-tvm/bin/python toolchain/gemma4_model.py --gguf /path/to/gemma-4-26B_q4_0-it.gguf \
    --chat --max-ctx 512 --max-new 40
```

The model takes a minute or two to load and then generates about one token every 3.4 seconds. The model and KV cache
remain loaded between turns, so each turn only processes the tokens that it has not already seen. An empty line ends
the chat.

**One-shot prompt, or just the first few layers (quick check)**

```
.venv-tvm/bin/python toolchain/gemma4_model.py --gguf /path/to/gemma-4-26B_q4_0-it.gguf \
    --prompt "What is the capital of France?" --steps 8
.venv-tvm/bin/python toolchain/gemma4_model.py --gguf /path/to/gemma-4-26B_q4_0-it.gguf --layers 6 \
    --prompt-ids 2,3,4,5 --steps 2
```

**The small dense model:** `.venv-tvm/bin/python toolchain/generate.py --prompt "The capital of France is"` runs
Qwen3-0.6B. It requires the checkpoint to be downloaded and is very slow when running all 28 layers.

**Memory note.** The simulator holds the whole 16 GB image, and the compiler can also use additional worker processes to
compile ahead of time (`RTV_COMPILE_WORKERS`). By default, their number is chosen based on the free memory (1 for the
full model on a 31 GB machine, and up to 3 for small models), and setting `RTV_COMPILE_WORKERS=0` turns them off when
memory is limited.

**Try it in a container, with no setup.** `docker build -t rtv_accel . && docker run --rm rtv_accel` builds the simulator
and runs the small random Gemma-4, checking it against the saved Hugging Face reference with no download, followed by a
short cycle sweep. The tiny model produces random text, while the real 26B model requires the GGUF file as described
above.

**Benchmarks.** `bench/matmul_sweep.py` measures the effect of prefetch depth, memory bandwidth and latency, and batch
size on one real Gemma expert matrix multiplication, while `bench/precision_study.py` estimates what BF16, FP16 and FP8
activations would do to the real model. All of these numbers are simulator cycles or an emulation, not measurements on
silicon.

**Another array size.** The size of the PE array is a single number in the chip configuration, and
`RTV_HAL=toolchain/hal_config_8x8.json` runs the same compiler for an 8x8 array (`toolchain/rtv_tvm/test_retarget_8x8.py`).
Sizes above 16x16 are refused, because the SRAM layout is unable to hold their tiles.

## What has been verified, and what has not

**Verified**
- The real Gemma-4-26B-A4B on the simulated chip agrees with the Hugging Face reference after every layer. Across three
  chat prompts of eight tokens each, the top-5 token ids match in 24 of 24 cases, with logits within 5e-5. Perplexity on
  47 WikiText tokens is 994.158 on the chip and 994.154 for the reference. This value is high because an
  instruction-tuned model is scoring raw text, so it shows that the two agree rather than that the model performs well
  on the text.
- A scripted three-turn chat on the full 30-layer model gave correct answers, including recalling a name from the first
  turn, and reused the saved KV cache between turns.
- Sliding-window attention on the real model matches the reference when the window is shrunk to 5 and 21 tokens.
- All 55 automated tests pass, including exact comparisons of each speedup against the plain version.

**Not verified**
- The real 1024-token sliding window has not been run past 1024 tokens, since this takes hours on the simulator.
- Q4_K, Q8_0 and Q6_K have not been run on a real model file, since none was available, and have only been tested on
  small random models.
- Nothing has been run on real silicon, as this project is simulation only.

## Speed

On a laptop with 8 cores, generation takes about **3.4 seconds per token** for the full 30-layer model once it is running
(the mean over positions 1 to 19, measured on 2026-11-28), while the first token takes about 12 s. Of this time, about
2.6 s is spent in the simulator, which runs on a single core, and 0.8 s is spent in the Python driver patching the
compiled programs for each layer. The figure was 4.8 s per token before two changes were made. First, each layer type's
program is now analysed once and reused for all 30 layers, and second, the SwiGLU activation now moves one row rather
than a 16-row tile during decode, which reduced DRAM traffic from 6.15 to 3.94 GB per token. It is worth noting that
this is the speed of the *simulator* on a laptop rather than the speed of the chip. The chip's own timing is given by
the simulator's cycle model, at about 3.5 billion cycles per token (2.11x fewer than without prefetching). However, this
model charges every decode matrix multiplication for a full 16x16 tile even when only one row holds data, so the figure
is useful for comparing programs but should not be read as a claim about speed.

## Where things are

| Path | What it is |
|---|---|
| `inc/`, `src/` | The simulated chip: instruction decoder, memory model, 16×16 math array, the `rtv_sim` program |
| `toolchain/tvm_backend.py`, `toolchain/rtv_tvm/` | The compiler, and its tests (`test_*.py`) |
| `toolchain/gemma4_model.py` | Runs Gemma-4: weight placement, relocation, MoE routing, multi-turn chat |
| `toolchain/gemma4_gguf.py`, `gguf_reader.py` | Read the GGUF file and its quantisation formats |
| `toolchain/quant_planes.py` | Splits Q4_K / Q8_0 / Q6_K weights into 4-bit planes plus a correction |
| `toolchain/gemma4_validate.py` | Compares the chip with Hugging Face for validation |
| `toolchain/generate.py` | The small Qwen3 text-generation demo |
| `bench/` | Benchmarks, the cycle-count gate (`perf_gate.py`) and their saved results (`data/`) |
| `.github/workflows/ci.yml` | CI: lint, GCC and Clang builds, the test matrix, sanitizers and the cycle-count gate |
| `driver/` | An early Linux kernel driver for the chip |

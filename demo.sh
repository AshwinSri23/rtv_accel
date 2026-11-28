#!/usr/bin/env bash
# demo.sh -- show the project working, end to end, in one command.
#
#   ./demo.sh                       # small check only if the GGUF is not found (about 1 minute)
#   ./demo.sh path/to/gemma-4-26B_q4_0-it.gguf
#
# 1. Builds the simulator if it is not built yet.
# 2. A tiny random Gemma-4 (same architecture, a few layers) on the simulated chip vs Hugging Face's saved reference.
# 3. With the real Gemma-4-26B-A4B GGUF: all 30 layers on the chip vs Hugging Face, layer by layer (~24 GB RAM).
# 4. With the GGUF: the chip answers a question, streamed token by token. Steps 1-4 take about 5 minutes.
#
# Needs the .venv-tvm environment described in README.md. Everything runs on the simulator; nothing here is silicon.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv-tvm/bin/python
export TRANSFORMERS_VERBOSITY=error      # hides "PyTorch was not found": only the tokenizer is used
GGUF="${1:-$HOME/models/gguf/gemma-4-26B_q4_0-it.gguf}"

step() { printf '\n=== %s ===\n' "$1"; }

if [ ! -x build/rtv_sim ]; then
    step "Building the simulator"
    cmake -B build >/dev/null && cmake --build build -j"$(nproc)" >/dev/null
fi

step "1/3  Tiny Gemma-4 on the chip vs Hugging Face"
$PY toolchain/rtv_tvm/test_gemma4_model.py

if [ ! -f "$GGUF" ]; then
    printf '\nReal model not found at %s; pass the Q4_0 GGUF path to run steps 2 and 3.\n' "$GGUF"
    exit 0
fi

step "2/3  Real Gemma-4-26B-A4B, 30 layers, vs Hugging Face layer by layer"
RTV_REAL_GEMMA4=1 $PY toolchain/rtv_tvm/test_gemma4_26b.py "$GGUF"

step "3/3  Real Gemma-4-26B-A4B answering a question on the chip"
$PY toolchain/gemma4_model.py --gguf "$GGUF" --prompt "What is the capital of France? Answer in one sentence." --steps 12

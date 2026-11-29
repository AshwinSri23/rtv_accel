# Try rtv_accel without installing anything locally:
#
#   docker build -t rtv_accel .
#   docker run --rm rtv_accel                      # tiny Gemma-4 on the simulated chip + the cycle sweep
#   docker run --rm rtv_accel ctest --test-dir build --output-on-failure -R test_int4w   # any single test
#
# The default run uses the small random Gemma-4 that ships in the repo (no download). It is checked against the saved
# Hugging Face reference, but it is a tiny test model: it produces random text. The real 26B model needs a 14 GB GGUF
# file and about 24 GB of RAM (see README.md). Python 3.12 and requirements-ci.txt match .github/workflows/ci.yml.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake && rm -rf /var/lib/apt/lists/*

WORKDIR /rtv_accel
COPY . .

RUN python -m venv .venv-tvm \
 && .venv-tvm/bin/pip install --quiet --upgrade pip \
 && .venv-tvm/bin/pip install --quiet -r requirements-ci.txt \
 && cmake -B build && cmake --build build -j"$(nproc)"

CMD ["sh", "-c", ".venv-tvm/bin/python toolchain/rtv_tvm/test_gemma4_model.py && .venv-tvm/bin/python bench/matmul_sweep.py --quick"]

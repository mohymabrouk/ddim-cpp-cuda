#!/usr/bin/env bash
set -euo pipefail

python3 -m pip install --upgrade pip
python3 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python3 -m pip install -r requirements.txt
python3 -m pip install -e . --no-build-isolation
python3 -m pytest -q
python3 benchmarks/benchmark_colab.py --batch 8 --channels 4 --height 256 --width 256 --dtype float16 --iters 400

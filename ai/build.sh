#!/usr/bin/env bash
# Build the CPU-only Punto Grandmaster AI binary (`ai/punto_ai`) against pip-installed PyTorch/LibTorch.
# Usage:
#   ./ai/build.sh                           # uses PUNTO_PY or active python3
#   PUNTO_PY=/path/to/venv/bin/python ./ai/build.sh
set -euo pipefail
cd "$(dirname "$0")"

PY="${PUNTO_PY:-python3}"
if ! "$PY" -c "import torch" 2>/dev/null; then
    echo "ERROR: '$PY' does not have PyTorch installed." >&2
    echo "Install CPU PyTorch (pip install torch --index-url https://download.pytorch.org/whl/cpu)" >&2
    echo "or point PUNTO_PY=/path/to/venv/bin/python ./ai/build.sh" >&2
    exit 1
fi

TORCH=$("$PY" -c "import torch, os; print(os.path.dirname(torch.__file__))")
ABI=$("$PY" -c "import torch; print(1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0)")

g++ -std=c++20 -O3 -march=native -pthread \
    -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
    punto_ai.cpp \
    -I. \
    -I"$TORCH/include" \
    -I"$TORCH/include/torch/csrc/api/include" \
    -L"$TORCH/lib" \
    -Wl,--no-as-needed -ltorch_cpu -ltorch -lc10 -Wl,--as-needed \
    -Wl,-rpath,"$TORCH/lib" \
    -o punto_ai

echo "Built ai/punto_ai (CPU-only, ABI=$ABI, TORCH=$TORCH)"

#!/usr/bin/env bash
# Build the unified exact Punto solver (`solver/psolve` + specialized 4x4 L=3 targets).
# Usage: ./solver/build.sh [all | general | s3r6 | s3r7 | s3r8 | verify8]
set -euo pipefail
cd "$(dirname "$0")"

CXX="${CXX:-g++}"
CXXFLAGS="-std=c++17 -O3 -march=native -pthread -I."
TARGET="${1:-all}"

build_one() {
    local out="$1"; shift
    echo "Building solver/$out ..."
    "$CXX" $CXXFLAGS "$@" psolve.cpp -o "$out"
}

case "$TARGET" in
    all)
        build_one psolve &
        build_one psolve_s3r6 -DPS_SMALL3_RANKS=6 &
        build_one psolve_s3r7 -DPS_SMALL3_RANKS=7 &
        build_one psolve_s3r8 -DPS_SMALL3_RANKS=8 -DPS_COMPACT_EIGHT &
        wait
        ;;
    general) build_one psolve ;;
    s3r6)    build_one psolve_s3r6 -DPS_SMALL3_RANKS=6 ;;
    s3r7)    build_one psolve_s3r7 -DPS_SMALL3_RANKS=7 ;;
    s3r8)    build_one psolve_s3r8 -DPS_SMALL3_RANKS=8 -DPS_COMPACT_EIGHT ;;
    verify8) build_one psolve_verify8 -DPS_SMALL3_RANKS=8 -DPS_VERIFY_PAIRS ;;
    *) echo "Unknown target: $TARGET" >&2; exit 1 ;;
esac
echo "Done."

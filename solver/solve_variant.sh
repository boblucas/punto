#!/usr/bin/env bash
# Convenience wrapper to solve any Punto variant (V L B K C) using the unified solver.
# Usage: ./solve_variant.sh V L B K C [LG=28] [THREADS=16]
set -euo pipefail
cd "$(dirname "$0")"

if [ "$#" -lt 5 ]; then
    echo "Usage: $0 V L B K C [LG=28] [THREADS=16]"
    echo "Examples:"
    echo "  $0 5 4 5 1 1 24 8     # (5,4,5,1,1) -> 163/7200 (<1s)"
    echo "  $0 6 3 4 2 1 29 16    # (6,3,4,2,1) -> 12295250142269/56016243360000 (~11s)"
    echo "  $0 7 3 4 2 1 30 16    # (7,3,4,2,1) -> 488800757799329/2366686281960000 (~15-25m)"
    echo "  $0 4 4 5 1 2 32 32    # (4,4,5,1,2) -> 71401/67737600 (hours)"
    exit 1
fi

V="$1"; L="$2"; B="$3"; K="$4"; C="$5"
LG="${6:-28}"
THREADS="${7:-16}"

BIN="./psolve"
EXTRA_ENV=()

# Automatically pick the specialized 4x4 L=3 binary when applicable (same source file!)
if [ "$L" = "3" ] && [ "$B" = "4" ] && [ "$K" = "2" ] && [ "$C" = "1" ]; then
    if [ "$V" = "6" ] && [ -x ./psolve_s3r6 ]; then BIN="./psolve_s3r6"; fi
    if [ "$V" = "7" ] && [ -x ./psolve_s3r7 ]; then BIN="./psolve_s3r7"; fi
    if [ "$V" = "8" ] && [ -x ./psolve_s3r8 ]; then BIN="./psolve_s3r8"; fi
    PROOF="${PS_PROOF_FILE:-/tmp/punto_${V}${L}${B}${K}${C}.proof}"
    EXTRA_ENV+=(
        PS_OPEN_PAIRS=1 PS_PROOF_FILE="$PROOF" PS_PAIR_FINISH=1 PS_PAIR_HELPERS=1 PS_PAIR_ORDER=2 PS_PAIR_WINDOW=0
        PS_HBOUND=20 PS_HBOUND_DEPTH=5 PS_MIXED_REM=24
        PS_PROBE_MIN=10 PS_PROBE=1 PS_NOSTORE=4 PS_TT_ALWAYS=2 PS_TT_PROTECT=14
        PS_SIX_CEIL=0 PS_FIVE_PROBE=12 PS_FIVE_MOVES=2 PS_OPP_FORK_SEARCH=8 PS_LAZY_FORK=5
        PS_INERT_KEY=1 PS_CAP_PERM=1 PS_END3=2 PS_END4=1 PS_ETC_MIN=4
        PS_ORD_OWN=4 PS_ORD_OPP=0 PS_HIST_AGE=1 PS_HIST_MALUS=12 PS_DRAW_ORDER=1
        PS_FORK_MIN=5 PS_FORK_MOVES=1 PS_FORK_WINDOW=1 PS_KILL=0
    )
elif [ "$((V * K * C * 2))" -ge 14 ]; then
    # Multi-pair opening search with exact direct end3/end4 and 2-tier protected TT
    PROOF="${PS_PROOF_FILE:-/tmp/punto_${V}${L}${B}${K}${C}.proof}"
    EXTRA_ENV+=(
        PS_OPEN_PAIRS=1 PS_PROOF_FILE="$PROOF" PS_PAIR_FINISH=1 PS_PAIR_HELPERS=1 PS_PAIR_ORDER=2
        PS_PROBE=1 PS_END3=2 PS_END4=1 PS_ETC_MIN=4 PS_NOSTORE=4 PS_TT_ALWAYS=2
        PS_ORD_OWN=4 PS_ORD_OPP=0 PS_HIST_AGE=1 PS_HIST_MALUS=12 PS_DRAW_ORDER=1
    )
    if [ "$C" = "2" ]; then
        EXTRA_ENV+=(PS_INTERVAL_TT=1)
    fi
fi

exec env PS_THREADS="$THREADS" PS_MULTISET_SCALE=1 PS_PROGRESS=30 "${EXTRA_ENV[@]}" \
    "$BIN" "$V" "$L" "$B" "$K" "$C" "$LG"

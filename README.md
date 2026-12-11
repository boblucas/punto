# Punto

Punto is a conceptually simple card game. Take some set of playing cards (eg: 1..9, twice each all colors). Give one player all the diamonds and hearts and one player all the spades and clovers. Shuffle your cards.

Then alternately put down a card in an imaginary BxB grid. You must be adjacent to an existing card (initial move excluded). And can only cover an existing card if your cards value is higher. Get L cards in a row of the same suit to win.

![Example 13-move Punto game ending in a 5-in-a-row win](docs/punto_demo.gif)

You can vary B and L. But also the amount of values V, how often each value is duplicated K, and the amount of suits each player has C. The canonical game uses 72 cards: 9 values each duplicated in 4 colors. The goal is 5 in a row on a 6x6 board.

Since there are so many variants of increasing difficulty the game is a nice benchmark for LLM's to solve. Can you completely solve any given variant within some compute allotement. Currently I had most success with Gemini Neon. You can see all the solved variants so far below.

![First-mover advantage across the 84 generalized Punto variants](docs/fma_heatmap.png)

Furthermore this repo contains a very strong player for the full game. And a web UI to play the game.

The rest of the README is AI slop, as is all of the code.

---

> **Research Notes:** See [`RESEARCH.md`](RESEARCH.md) for the mathematical details behind the exact solver, certified 72-card bounds & impossibility proofs (Focus-Fire Obstruction, Quad-4 Fork ALP Impossibility), Brown–Smith–Sun Information Relaxation regret bounds, and what was tried vs. what shipped.

## Detailed Rules & Notation `(V, L, B, K, C)`

A generalized 2-player Punto ruleset is parameterized by five integers `(V, L, B, K, C)`:
- **`V`**: card ranks `1..V`
- **`L`**: number of visible cards of the **same suit** in a horizontal, vertical, or diagonal row required to win
- **`B`**: maximum bounding-box width and height of the played grid (`B × B`, typically `B = L + 1`)
- **`K`**: number of identical copies of each `(suit, rank)` card in a player's deck
- **`C`**: number of suits owned by each player (`2·C` total suits in the game)

Each player starts with a uniformly shuffled deck of `V · K · C` cards (`2 · V · K · C` cards total; canonical full Punto `(9, 5, 6, 2, 2)` has `36` cards per player = `72` cards total).

### Turn Flow
1. **First turn**: Player 1 draws the top card of their shuffled deck and places it at the origin `(0, 0)`.
2. **Subsequent turns**: The active player draws the top card of their own deck (the drawn card is revealed before choosing where to place it) and must choose one legal square:
   - An **empty square** orthogonally or diagonally adjacent (8-neighbor) to any occupied square, such that the axis-aligned bounding box of all occupied squares remains at most `B × B`, **or**
   - An **occupied square** (either player's suit) whose currently visible top card has a **strictly lower** rank (`top.value < card.value`). Covering replaces the visible top card of that stack (hidden cards underneath never reappear).
3. **Win condition**: Immediately after placing, if there are `L` contiguous visible cards of the placed card's suit horizontally, vertically, or diagonally, the owner of that suit wins (`+1` for Player 1, `-1` for Player 2). With `C = 2`, a winning line must be **single-suited** (matching real Punto).
4. **No legal move / Empty deck / Draw**: If the drawn card has no legal placement, it is discarded and the player passes. If a player's deck is empty, they pass. Two consecutive passes end the game in a draw (`0`, house rules without stalemate tie-break).
5. **Game-theoretic value**: Because card draws are random, each variant has an exact rational expected value $V \in [-1, +1]$ for Player 1 under optimal play by both seats (equivalently, expected score $(1 + V)/2 \in [0\%, 100\%]$ counting a draw as `0.5`).

---

## 1. Exact Rational Solver (`solver/`)

All **32 solved variants** in the 84-ruleset space (`V ∈ 3..9, L ∈ 3..5, B = L+1, K ∈ 1..2, C ∈ 1..2`) are handled by a **single unified C++17 solver** (`solver/psolve.cpp`):
- Exact 128-bit rational arithmetic (`w64` inner / `w128` outer mixed-width search)
- Non-recursive 3-/4-/5-ply tactical bound hierarchy + two-sided short-horizon certifier (`PS_HBOUND`)
- 2-tier depth+demotion+protected-recency transposition table (`PS_TT_PROTECT`, `PS_TT_ALWAYS`) + AVX-512 bucket probing
- Parallel opening-rank pair splitting with Lazy-SMP helpers (`PS_OPEN_PAIRS=1`, `PS_PAIR_HELPERS=1`)
- Compile-time specialization (`-DPS_SMALL3_RANKS=V`) for `4×4, L=3` variants and full-key zero-pooling verification (`-DPS_VERIFY_PAIRS`)

### Build & Run
```bash
./solver/build.sh      # builds solver/psolve + specialized psolve_s3r6, psolve_s3r7, psolve_s3r8
                       # (or `make -C solver -j` if make is installed)
```

Use `solver/solve_variant.sh V L B K C [LG] [THREADS]` (`2^LG` transposition-table slots):
```bash
./solver/solve_variant.sh 5 4 5 1 1 24 8     # (5,4,5,1,1) -> 163/7200 (<1s)
./solver/solve_variant.sh 6 3 4 2 1 29 16    # (6,3,4,2,1) -> 12295250142269/56016243360000 (~11-20s)
./solver/solve_variant.sh 7 3 4 2 1 30 16    # (7,3,4,2,1) -> 488800757799329/2366686281960000 (~15-25 min)
./solver/solve_variant.sh 4 4 5 1 2 32 32    # (4,4,5,1,2) -> 71401/67737600 (~6h on 44 cores)
./solver/solve_variant.sh 8 3 4 2 1 33 44    # (8,3,4,2,1) -> 439333717861465601123/2226578454067968000000
```

### Selected Exact Results
All **32 exact rational solutions** and **4 proven intervals** are tabulated in [`results/solved_variants.tsv`](results/solved_variants.tsv), with complete per-opening-pair tables in [`results/83421-solution.pairs`](results/83421-solution.pairs) and [`results/44512-solution.pairs`](results/44512-solution.pairs):

| Variant `(V, L, B, K, C)` | Cards | Exact Signed Value (P1) | P1 Expected Score |
|---|---:|---|---:|
| `(9, 3, 4, 1, 1)` | 18 | `9282712079 / 43893964800` (`+0.211480`) | `60.574018%` |
| `(7, 4, 5, 1, 1)` | 14 | `1492769 / 25401600` (`+0.058767`) | `52.938337%` |
| `(7, 5, 6, 1, 1)` | 14 | `1877 / 362880` (`+0.005173`) | `50.258625%` |
| `(7, 3, 4, 2, 1)` | 28 | `488800757799329 / 2366686281960000` (`+0.206534`) | `60.326691%` |
| `(8, 3, 4, 2, 1)` | 32 | `439333717861465601123 / 2226578454067968000000` (`+0.197313`) | `59.865669%` |
| `(4, 4, 5, 2, 1)` | 16 | `152171 / 1270080` (`+0.119812`) | `55.990607%` |
| `(4, 3, 4, 1, 2)` | 16 | `196883 / 2322432` (`+0.084774`) | `54.238725%` |
| `(4, 4, 5, 1, 2)` | 16 | `71401 / 67737600` (`+0.001054`) | `50.052704%` |
| `(9, 5, 6, 2, 2)` *(Full Punto)* | 72 | Certified in `[-8899169/9000000, +223069/225000]` | `[0.56%, 99.57%]` |

---

## 2. Full-Punto Grandmaster CPU AI & Web UI (`ai/`, `web/`, `server.py`)

The full 72-card Punto AI (`ai/punto_ai`) runs **strictly on CPU** (no GPU required):
- **QAT-Distilled Selective INT8 Neural Network** (`models/full_E_qat_int8.ts`, `3.4 MB`): `~2,180 pos/s` on 4 Zen4 CPU threads (`4,100+` NN evals in `~2.2s`).
- **Rao-Blackwellized Stratified-CRN Search (`gmr3`)** with exact 1-ply `oppWinProb` control variate, exact 2-ply `forcedWin2` detection, dead-draw / forced-loss / transposition cache shortcuts, and **adaptive dynamic timing (`/dyn`)** (finishes clear moves in `~0.4–1.0s` while reserving the full budget for sharp positions).
- **Bit-Exact Star2 Endgame Solver (`endgame_exact.h`)**: solves `100%` of `rem <= 6` exact (`0.000 pp` error, `1.3 ms` median) and solves `rem <= 10..12` exact within its time guard.

### Build the AI Binary
Requires `g++` (C++20) and Python with CPU PyTorch (`pip install torch --index-url https://download.pytorch.org/whl/cpu`):
```bash
./ai/build.sh
# Or point to a virtualenv Python explicitly:
PUNTO_PY=/path/to/venv/bin/python ./ai/build.sh
```

### Start the Web UI (Desktop & Phone on LAN)
```bash
python3 server.py --threads 8 --time 3000
# Example on a 24-core machine with 5s max dynamic thinking time and move recording:
python3 server.py --threads 24 --time 5000 --record games.jsonl
```
Open the printed URL (`http://localhost:8000/` or `http://<your-lan-ip>:8000/` on your phone on the same Wi-Fi) and play directly against **Grandmaster AI**.

---

## Repository Layout

```text
punto-public/
├── README.md
├── RESEARCH.md                    # Math, solver theorems, certified bounds, AI & regret research notes
├── server.py                      # Zero-dependency web server & AI backend
├── solver/
│   ├── build.sh / Makefile        # Builds unified psolve + specialized 4x4 L=3 builds
│   ├── psolve.cpp                 # Single unified exact rational solver
│   ├── solve_variant.sh           # Convenience launcher with tuned presets
│   └── *.hpp                      # Proof store, bounds, and table headers
├── ai/
│   ├── build.sh                   # CPU-only LibTorch build script
│   ├── punto_ai.cpp               # Grandmaster search engine (serve / arena / selftest)
│   ├── nn_cpu.h                   # Multi-worker CPU INT8/BF16 inference pool
│   ├── endgame_exact.h            # Exact Star2 + alpha-beta endgame solver
│   ├── punto_core.h               # Fast 13x13 board & move generator
│   └── punto_rules.h              # Exact dead-line, forced-win, and TT keys
├── models/
│   └── full_E_qat_int8.ts         # 3.4 MB QAT-distilled INT8 neural model
├── web/
│   └── index.html                 # Clean responsive desktop/mobile Punto UI
├── results/
│   ├── solved_variants.tsv        # All 32 exact rational solutions + 4 certified intervals
│   ├── 83421-solution.pairs       # All 64 exact opening-rank values for (8,3,4,2,1)
│   └── 44512-solution.pairs       # All 16 exact opening-rank values for (4,4,5,1,2)
└── docs/
    └── fma_heatmap.png            # 84-variant exact & bounded first-mover advantage plot
```

# Punto Research Notes: Mathematics, Exact Solving, Certified Bounds & Regret vs. Perfect Play

This document summarizes the mathematical ideas, exact-solver techniques, certified full-game bounds, impossibility proofs, and AI evaluation methods developed in this project — explicitly separating **what ended up in the production codebase** (`solver/psolve.cpp` and `ai/punto_ai.cpp`) from **what was tried, measured, and rejected or proven blocked**.

---

## Executive Map: What Shipped vs. What Was Tried

| Area | Idea / Theorem | Verdict | Where / Why |
|---|---|---:|---|
| **Exact Solver** | $D_4$ + bounding-box + suit symmetry + rank order-isomorphism (`VCOMP`) | **Shipped** | `solver/psolve.cpp` |
| **Exact Solver** | Full-box live-hypergraph & dump-truncation key (`PS_HYPER=7`, Thms 1–2) | **Shipped** | `solver/psolve.cpp` (`9–18×` faster on real 9–10 card endgames) |
| **Exact Solver** | Dead-cell owner stripping (`inertKey`) & private cover-pool cap (`capPerm`) | **Shipped** | `solver/psolve.cpp` (exact in full-box threshold mode) |
| **Exact Solver** | Mixed `w64`/`w128` exact 128-bit rational Star2 expectiminimax | **Shipped** | `solver/psolve.cpp` (`PS_MIXED_REM=24`) |
| **Exact Solver** | Non-recursive 3-/4-/5-ply tactical certifiers (`end3`, `end4`, `oppFork`, `fiveProbe`, `lazyFork`) | **Shipped** | `solver/psolve.cpp` (`end4` placed ahead of `NOSTORE`) |
| **Exact Solver** | Two-sided short-horizon exact certifier (`PS_HBOUND=20, DEPTH=5`) | **Shipped** | `solver/psolve.cpp` (`4,875×` speedup on stalled `rem=24` boards) |
| **Exact Solver** | 2-tier 75%/25% depth+demotion+protected-recency TT (`PS_TT_PROTECT=14`) + AVX-512 probing | **Shipped** | `solver/psolve.cpp` (eliminated `2.6×` TT-full slowdown, `2×` fewer nodes) |
| **Exact Solver** | Unrounded 128-bit RAM proof cache & cross-variant previous-rank proof index | **Shipped** | `solver/proof_store.hpp`, `PS_PREVIOUS_RANK_INDEX` (`2.96M` hits from 7→8 ranks) |
| **Exact Solver** | Parallel opening-pair splitting + Lazy-SMP helpers + zero-pooling verifier (`-DPS_VERIFY_PAIRS`) | **Shipped** | `solver/opening_frontier.hpp`, `solver/psolve.cpp` |
| **Exact Solver** | Dominant-card / dump-capacity / cover monotonicity assumptions | **Disproved** | Exact counterexamples constructed (Section 1.3) |
| **Exact Solver** | `PS_SIX_CEIL`, `PS_THRESHOLD_BELOW`, `PS_PVS_FROM`, frontier cuts, `PS_DEL`, closed-form races, component decomposition | **Rejected** | Measured neutral/negative or too rare at frontier (Section 2.4) |
| **Full-72 Bounds** | Optimal-Stopping Hybrid `OptC` (`2L → 1L`) Layered DP + `WasteContain` + `own_floor[9]=8` | **Certified** | `results/solved_variants.tsv`: `[-8899169/9000000, +223069/225000]` (`100%` exact) |
| **Full-72 Bounds** | Zero-residual Factored Product `2L` super-solution ($U = -1 + 2 q_0 q_1$) | **Proved / Limited** | Breaks $S_0 \times S_1$ memory wall, but Cauchy-Schwarz double-counts focus-fire |
| **Full-72 Bounds** | 1-step globally verified 2D `6×6` ALP (`LineAdd` & `BQ-Occ(G=30)`) | **Impossibility** | Killed at $H \ge 15$ by 14-stone `Atk_Quad4_Fork_P100` witness (Thm R7-2) |
| **Full-72 AI** | Rollout-Q trained ResNet (`full_E`) + QAT-distilled selective INT8-VNNI | **Shipped** | `models/full_E_qat_int8.ts` (`3.4 MB`, `2.19×` faster, `r=0.9925`) |
| **Full-72 AI** | Rao-Blackwellized Stratified-CRN (`gmr3 /t4/z1.5/dyn`) + exact Star2 endgame | **Shipped** | `ai/punto_ai.cpp`, `ai/endgame_exact.h` (`0.000 pp` at `rem <= 6`) |
| **Full-72 AI** | Small-scale CPU `/t4` soft-Q net iteration (`full_F`, `full_F2`, `full_E_vhead`) | **Rejected** | Lowered held-out MSE but compressed value contrast (`44.8%` in search gates) |
| **Full-72 AI** | Shallow multi-ply CPU trees (`gm2r`, `gmp`, `gmx`) at `<= 3s` CPU | **Rejected** | `45.6–48.8%` vs `gmr3` over 18-way chance branching at `<= 2.4k` evals |
| **Regret Audit** | 4-line methodology: BT scaling + exact EG/tactical + Solved-Twin Calibration + Brown–Smith–Sun IR Dual | **Completed** | Estimates `punto_ai` (`3s`, 4T CPU) at `~12.5–13.5 pp` regret vs. God |

---

## 1. The Generalized Punto Space & Exact Game-Theoretic Structure

We study the **84-variant grid** parameterized by $(V, L, B, K, C)$ with $V \in \{3..9\}$, $L \in \{3, 4, 5\}$, $B = L+1$, $K \in \{1, 2\}$, $C \in \{1, 2\}$ under house rules (discard+pass when no legal square exists, pass on empty deck, two consecutive passes = draw `0`, single-suited winning lines). Signed value $V^* \in [-1, +1]$ maps to Player 1 expected score $(1 + V^*)/2 \in [0\%, 100\%]$.

Currently **32 of 84 variants are solved 100% exactly** (plus 4 certified intervals and 1 estimate; see `results/solved_variants.tsv`).

### 1.1 Why Exact Solving Hits an Exponential Wall on 72 Cards

To understand whether cleverer search alone could solve canonical 72-card Punto `(9, 5, 6, 2, 2)`, we measured the size of a **minimal verification proof object** (`PS_CERT=1`: following one optimal move for Player 1 and all replies/draws for Player 2, plus the mirror proof for Player 2):

| Variant | Cards | Solver Positions | Optimal-Move Proof Positions | Solver / Proof |
|---|---:|---:|---:|---:|
| `(4,3,4,1,1)` | 8 | `3,924` | `4,687` | `0.84×` |
| `(5,3,4,1,1)` | 10 | `115,507` | `76,511` | `1.51×` |
| `(6,3,4,1,1)` | 12 | `3,539,943` | `1,036,831` | `3.41×` |
| `(7,3,4,1,1)` | 14 | `86,259,481` | `13,330,867` | `6.47×` |
| `(3,3,4,2,1)` | 12 | `69,335` | `29,646` | `2.34×` |
| `(4,3,4,2,1)` | 16 | `26,827,058` | `3,735,893` | `7.18×` |

Three structural barriers emerge immediately:
1. **Even the proof object grows exponentially:** Adding one rank multiplies the proof size by **`×13–16`** at $K=1, C=1$ and **`×126`** at $K=2, C=1$. The solver-to-proof overhead (`~7×` at 16 cards) comes from Star2 computing exact values for refutation probes where one-sided per-card targets would suffice — yet choosing per-card targets requires knowing the solution.
2. **Card types, not board size, dominate:** Path-weighted Knuth sampling shows that merely switching the deck from `(9,3,4,1,1)` (solved, `1.7e10` positions) to the real 72-card deck on the *smallest* board `(9,3,4,2,2)` increases the tree by at least **`5 × 10⁶×`** (`1.9e15` vs `>= 1.05e22` path-weighted nodes).
3. **Exact deck-state floor:** At ply 36 of full 72-card Punto, each player's remaining multiset is one of $[x^{18}](1+x+x^2)^{18} = 44{,}152{,}809$ multisets, yielding **$1.9 \times 10^{15}$ deck pairs** before counting any board state. Symmetries ($D_4 \times$ colour swap) compress this by at most $32\times$, leaving $\ge 10^{13}$ distinct midgame equivalence classes — and in real midgame positions (`rem = 40..50`), `80–111` winning segments remain live with `< 0.4` dead cells per board, so structural liveness compression only activates in the last `~16` cards.

### 1.2 Exact Game-Theoretic Discoveries on Frontier Variants

#### 32-Card `(8, 3, 4, 2, 1)` — Exact Solution (`1.886T` nodes, `25.34h` on 44 cores)
$$V^*(8, 3, 4, 2, 1) = \frac{439{,}333{,}717{,}861{,}465{,}601{,}123}{2{,}226{,}578{,}454{,}067{,}968{,}000{,}000} \approx +0.1973133788 \quad (59.8657\%\text{ P1 score}).$$

Every one of its 64 opening-rank pairs `(a, b)` (stored in `results/83421-solution.pairs`) obeys two striking exact laws:
- **Exact Sign Law (`64/64`):** Player 2 has the advantage ($V^*(a,b) < 0$) **if and only if $b \ge 5$ and $b > a$** (`22` pairs); all other `42` pairs favor Player 1.
- **Conditional Monotonicity (`56/56`):** Holding Player 2's opener $b$ fixed, raising Player 1's opener $a \to a+1$ strictly *hurts* Player 1 whenever $a+1 < b$ (`21/21` cover pairs — Player 1 wastes a higher card only to get covered immediately!) and strictly *helps* Player 1 whenever $a+1 \ge b$ (`35/35` non-cover/tie pairs).

#### 14-Card `(7, 5, 6, 1, 1)` — Exact Solution (`1.356T` nodes, `7.88h` on 32 cores)
$$V^*(7, 5, 6, 1, 1) = \frac{1{,}877}{362{,}880} = \frac{1{,}877}{9!} \approx +0.0051725088 \quad (50.2586\%\text{ P1 score}).$$

Solved independently by our clean-room `punto_exact_v7` engine (Section 2.3) and cross-checked bit-exact against `v6`:
- **100% Cover Optimality (`21/21`):** Whenever $b > a$, covering at `(0, 0)` is strictly optimal.
- **Surprise Orthogonal Optima:** On `(6,5,6,1,1)`, diagonal `(1,1)` beat orthogonal `(1,0)` on every non-cover pair. On `(7,5,6,1,1)`, two pairs break diagonal dominance and strictly prefer orthogonal `(1,0)`: **`(6,1)`** (`-37/2400 = -0.015417` vs `-391/25920 = -0.015085`) and **`(6,2)`** (`-353/64800 = -0.005448` vs `-89/17280 = -0.005150`).
- **U-Shaped Opener Value:** Opening with `7` (uncoverable: `+0.01719` avg) or `1` (conserving high cards: `+0.01659`) dominates mid-high openers `4, 5, 6`, all of which have *negative* average value for Player 1 (`-0.00225`, `-0.00392`, `-0.00197`).

### 1.3 Intuitive Monotonicity Laws That Are Actually False

Before adding any reduction to an exact solver, we tested intuitive dominance claims against exhaustive small-game oracles and found three natural-sounding claims to be **unsound**:

1. ***"Covering an opponent's sole card is always optimal"*** — **Proved TRUE** for $L=2, C=1$ (all $B \ge 2$), but **FALSE** in general. Constructive counterexample (**T1**, $L=2, B=2, C=2$, draw rule): Player 2 opens `G1` (`D_2 = {B1, B1}` left), Player 1 draws `R2` (`D_1 = {O1}` left). Covering `G1` leaves a 3-cell empty box where Player 2 wins with `B1, B1` (`V = -1`); playing adjacent leaves `G1` as a *dead blocker* that fills the `2×2` box on Player 1's `O1`, forcing Player 2 to discard their second `B1` for a draw (`V = 0`).
2. ***"Replacing a card in your deck with a higher rank can only help"*** — **FALSE**. Because placement is mandatory whenever any legal square exists, a higher rank can force a player to cover their own threat square (killing a winning line with their other suit) or fill the last box square, whereas a lower card would have legally passed.
3. ***"More dump capacity is better" / "Dumping on the highest legal threshold is dominant"*** — **FALSE**. Consuming low-threshold dead squares is an offensive weapon: stripping low cover targets forces an opponent's low card to play into live lines or pass.

What **is** universally sound (Theorem 5, *Colour Switch*): changing an opponent's visible stone to your colour (or making future opponent cards colourless) cannot lower your value, because legality depends only on ranks and occupancy while your winning events expand and theirs shrink.

---

## 2. Exact Solver Architecture (`solver/psolve.cpp`)

All 32 solved variants are handled by a single unified C++17 solver (`solver/psolve.cpp`). Reaching `(8,3,4,2,1)` in `25.3h` (a `15–47×` speedup over the earlier `psolve15` baseline) required four cumulative waves of exact algorithmic and systems engineering.

### 2.1 Exact Symmetries & State-Space Reductions (All Shipped)

1. **Geometric & Deck Canonization (`PS_SYM`, `PS_CSYM`, `PS_VCOMP`):**
   - Full $D_4$ dihedral board symmetry + axis-aligned bounding-box translation + per-player suit permutation (`CSYM`).
   - **Order-preserving rank compression (`VCOMP`):** Only the relative order of ranks remaining across board tops and decks affects legality; gaps in the active rank spectrum are collapsed losslessly.
2. **Relevance Key v2 (`PS_HYPER=7`, Theorems 1 & 2):**
   - Once the bounding box reaches full $B \times B$, the set of in-box squares is fixed and occupancy only grows.
   - **Theorem 1 (Full-Box Sufficient Statistic):** The game value depends only on (i) the labelled **live hypergraph** $H$ (vertices on at least one still-completable segment, plus any *illegal* empty cells and their empty neighbours), (ii) the multiset $M$ of **dump thresholds** of all dead cells outside $H$ (`0` for dead empties, top rank for dead occupied cells), and (iii) the compressed decks, mover, and pass count.
   - **Theorem 2 (Dump Truncation):** With $n$ cards remaining in total, $V$ depends on $M$ only through $T_n(M)$ — the **$n$ smallest thresholds in $M$ strictly below the highest remaining card**. This holds by exact bisimulation (not move dominance!). On real 72-card `9–10` card endgames, `PS_HYPER=7` cut nodes by **`9–15×`**, stored states by **`17–30×`**, and wall time by **`9–18×`** with `0` mismatches across `167` test positions. (On dense $4 \times 4, L=3$ games where almost every square stays on a live segment, its gain is `~1.0×`.)
3. **Inert-Cell Owner Stripping (`inertKey`) & Private Cover-Pool Truncation (`capPerm`):**
   - In full-box single-colour threshold mode (`solver/psolve.cpp:1317-1365`), any occupied square `ci` off all live segments (`occ & ~live`) has its owner stripped:
     - If `top[ci] >= max(hi0, hi2)`, it becomes a permanent uncoverable wall (`32 | 15`).
     - If only Player 0 can cover it (`top[ci] >= hi2`), it becomes a wall on the board and (if originally owned by Player 1) contributes its threshold rank to Player 0's private cover-threshold multiset (and symmetrically for Player 1).
   - `capPerm` then truncates each player's private threshold multiset to at most `above[t]` copies at threshold $t$ (the number of remaining cards strictly beating $t$, cumulatively bounded by `above[t_min]`).

### 2.2 Exact Arithmetic, Tactical Bound Hierarchy & `PS_HBOUND` (All Shipped)

- **Exact 128-Bit Rational Search with Mixed-Width Inner Loops:**
  - Values are scaled by `ONE = a0! · b0!` (or exact multiset-permutation scale), making every expectation an exact integer sum with zero floating-point rounding.
  - Because subtrees with `rem <= 24` fit inside signed 64-bit integers (`w64`), `PS_MIXED_REM=24` runs inner subtrees in 64-bit arithmetic and promotes cleanly to `__int128` (`w128`) only at upper plies.
- **Star2 Expectiminimax + Non-Recursive 3-/4-/5-Ply Tactical Certifiers:**
  - Exact Star2 chance-node window narrowing with `*ubOut` tightening and dead-side (`USE_DEAD`) pruning.
  - Non-recursive exact endgame/tactical evaluators run *before* transposition-table stores (`NOSTORE`): `end3`, `end4` (placed ahead of `NOSTORE=4`), opponent-fork upper bounds (`oppForkSearch=8`), 5-ply lower-bound probes (`fiveProbe=11, fiveMoves=3`), and lazy fork tightening (`lazyFork=5`), cached per-ply inside `oppForkPool` / `fiveForkPool`.
  - Exact `__int128` `2*m.lb + m.ub` move ordering.
- **Two-Sided Short-Horizon Exact Certifier (`PS_HBOUND=20, PS_HBOUND_DEPTH=5`):**
  - Instead of recursing blindly into deep `rem = 20..26` nodes with wide Star2 windows, `HBOUND` runs an exact depth-limited (`hdep = 5`) two-sided search returning a certified `[floor, ceiling]` interval. Whenever `floor >= beta` or `ceiling <= alpha`, the node cuts off immediately without expanding the deep subtree.
  - **Measured impact:** Smashed our pathological stalled `rem=24` benchmark (`stall_r24.pos`) from **`195.0s → 0.04s` (`4,875×` speedup)**!

### 2.3 Transposition Tables, Proof Reuse, Parallelism & Independent Verification

- **2-Tier Protected-Recency TT (`PS_TT_PROTECT=14`, `PS_TT_ALWAYS=2`):**
  - Classic single-tier replacement suffered a `2.6×` slowdown once the 128 GiB TT filled during `(8,3,4,2,1)` because shallow leaves evicted expensive `rem >= 14` internal nodes.
  - Partitioning each bucket into a 75% depth-protected tier (`rem >= 14` with demotion and non-weakening same-flag updates) plus a 25% always-replace recency tier **completely eliminated the TT-full slowdown** and cut total nodes by `~2×`.
- **Zen4 Microarchitecture Tuning (`+1.63×–1.72×`):**
  - AVX-512 `ttProbe`/`ttStore`/`minPacked8`, 2.5 KB `deckCode4` LUT, `DivMagic` reciprocal division, 5-cycle `wymix` secondary hash, hardware `divq` in `w128`, `< 1 KiB` stack `Ctx`, and dual-mode GCC PGO.
- **Cross-Variant Exact Proof Indexing (`proof_store.hpp`, `PS_PREVIOUS_RANK_INDEX`):**
  - Completed exact proofs from a smaller-rank variant remain valid whenever the highest rank is absent or inert in a larger variant. During the `(8,3,4,2,1)` solve, indexing exact `(7,3,4,2,1)` proofs generated **`2.96M` hits (`1.41M` exact, `98.3%` tightened)** alongside `65.86M` hits (`10.20M` exact) from 8-rank checkpoint indexes.
- **Parallel Opening-Pair Splitting (`PS_OPEN_PAIRS=1`, `PS_PAIR_HELPERS=1`):**
  - Splits all $V^2$ opening pairs dynamically across worker pools with Lazy-SMP helpers sharing the 128 GiB TT (including an early-abort fix when a helper certifies a pair before the primary worker).
- **Independent Clean-Room Solver (`punto_exact_v7` for `(7,5,6,1,1)`):**
  - To conquer 14-card `(7,5,6,1,1)`, we also built an independent exact engine (`punto_exact_v7`, not shipped to keep the public repo unified) featuring a 64 GiB lockless `SharedTT64`, YBWC ply-4 work-stealing, and parallel wave-by-wave Star2 refutation with wave-0 hold-back, dynamic `liveRootAlpha`, and `< 1 ms` `cancelPtr` cancellation — achieving **`30.11×` speedup on 32 cores (`94.1%` efficiency)** and solving all `49/49` pairs in `7.88h` (with `(6,5,6,1,1)` dropping from `~8h` to `3.98s`).
- **Bit-Exact Verification Ledger (Zero Mismatches):**
  - `(5,3,4,2,1)` (`4.78s`), `(6,3,4,2,1)` (`11.5s`, `46.7×` speedup), and `(7,3,4,2,1)` (`25.9 min`, `>30×` CPU / `73×` fewer nodes) matched all previously published solutions bit-for-bit.
  - On `(8,3,4,2,1)`, an independent **unmodified full-key zero-pooling** build (`-DPS_VERIFY_PAIRS`, no `inertKey`/`capPerm`, no shortcuts) matched the champion solver **`17/17` bit-exact** across `rem = 18, 20, 24` (`388.1s` / `471.75M` nodes unmodified vs `25.5s` / `18.88M` nodes champion = `15.2×` wall / `25.0×` nodes, `0` mismatches).

### 2.4 Exact-Search Ideas Tried & Rejected

| Idea Tested | Outcome & Reason Dropped |
|---|---|
| `PS_SIX_CEIL > 0` at high `rem` | 6-ply ceiling probe overhead exceeded pruning savings on deep `4×4` trees |
| `PS_THRESHOLD_BELOW = 18/20`, `PS_PVS_FROM`, `PS_FRONTIER_CUT` (`frontOpening`) | Hurt node counts or wall time in controlled `scale_8_r18/r20` ablations |
| `m.ub >= hi` primary move sort, `PS_S2_ORD=1`, `PS_MAX_FLYING=10` | Degraded Star2 cutoff rate vs `2*m.lb + m.ub` ordering |
| `PS_PROBE=1` (capping Star2 probes at node bound) | Sound, but only saved `5–13%` of positions (`REPORT15.md` §6) |
| Monotone line-deletion relaxations (`PS_DEL=m`, Thm 3) | Sound intervals (`0–0.004` width on 9–10 cards), but cost stays exponential at `rem >= 12` |
| Coarse rank-bucket partitioning (`RANK_BUCKETS.md`) | Proved `(4,4,5,1,1)=0` and `(5,5,6,1,1)=1/14400` with grouped ranks, but closed `0/90` opening pairs on `(7,5,6,1,1)`, `(4,4,5,1,2)`, `(5,5,6,1,2)` |
| Closed-form pure races (`COMPRESSION_IDEAS.md` §4) | Exact formula verified, but almost never triggers at `rem >= 3` (`<= 1.2×` gain) |
| Independent component decomposition (§5) | **Mathematically invalid** as exact decomposition (shared tempo stream + shared deck) |

---

## 3. Certified Bounds & Formal Obstructions for Full 72-Card `(9,5,6,2,2)`

Because exact tree search on 72 cards is $\ge 10^{22}$ nodes, we investigated **100% mathematically certified lower and upper bounds** `[-w, +u]` on $V^*(9,5,6,2,2)$ by constructing sound abstract MDPs (giving the Opponent extra powers, or restricting the Defender to a constructive policy, and solving the resulting abstract game exactly).

### 3.1 Evolution of Certified Full 72-Card Bounds

| Milestone / Method | Certified Interval `[-w, +u]` on $V^*(9,5,6,2,2)$ | Margin `1 - w` / `1 - u` | Type |
|---|---|---:|---|
| Exact two-row combinatorial counting (`SQUARE_BOUNDS.md`) | `[-0.998068, +0.998548]` | `0.193%` / `0.145%` | 100% Exact |
| Round-1 Rook MDP (`rook_mdp3`) | `[-1 + 5.1e-17, +1 - 5.1e-17]` | `5.1e-17` | 100% Exact |
| Round-3 Column-Isolated DP (`S7/T9/S8`) | `[-0.995904, +0.996770]` | `0.410%` / `0.323%` | 100% Exact |
| Round-4 1-Line `A{5,4} D{2,2,1..1} H=10` | `[-0.991120, +0.993180]` | `0.888%` / `0.682%` | 100% Exact |
| Round-5 Hybrid Fixed-Commit `C2/C3` | `[-0.989257, +0.991809]` | `1.074%` / `0.819%` | 100% Exact |
| **Round-6 Optimal-Stopping Hybrid `OptC5/OptC4` (`2.69B` states)** | **`[-0.98879656, +0.99141778]`** | **`1.120%` / `0.858%`** | **100% Exact Uncapped** |

Verified in exact rational arithmetic (`+1e-6` outward padding per opening rank):
$$-\frac{8{,}899{,}169}{9{,}000{,}000} \;\le\; V^*(9, 5, 6, 2, 2) \;\le\; +\frac{223{,}069}{225{,}000}.$$
(For Turn-1 Defender rank `8`, the exact bound reaches `w(8) <= 0.981878`, i.e., `1.812%` guaranteed win margin.)

### 3.2 Sound Theorems Behind the Certified Layered DP

All mechanisms below passed an automated **126/126 soundness test suite** across **all 6 known exact $C=1$ games** (`(4,4,5,1,1)`, `(5,5,6,1,1)`, `(5,4,5,1,1)`, `(3,5,6,2,1)`, `(6,5,6,1,1)`, `(4,5,6,2,1)`):

1. **Optimal-Stopping Hybrid `OptC` (`2L(<= T_c) -> 1L(H)`):** Rather than forcing Defender to abandon one of two defended columns at a fixed turn $T_c$, Defender takes $\min\{\text{stay } 2L,\; \text{commit } \Lambda_0,\; \text{commit } \Lambda_1\}$ at every ply $t < T_c$. Surprisingly, this also unlocks **Cross-Colour `dvert` Immunity**: abandoning a dead-weight column early freezes the opponent's conservative vertical-blocker counter so their second colour cannot inflate it for free (`+0.10%` states for `-0.00064` bound gain across all 9 ranks).
2. **1-Column Waste-Containment Lemma:** Whenever one column is live and `span_ub >= 1`, at least one off-column square is already occupied inside the horizontal span. By 1D induction along that column, as long as `< B = 6` off-column cards of rank $\ge d$ have been played, Defender always has a legal off-column waste move with **zero** expansion of `span_ub`.
3. **Lossless `own_floor[9] = 8`:** No opponent card $\le 8$ can cover either an `8` or a `9`, while an opponent `9` kills the column regardless of Defender's ranks; collapsing Defender's on-column `9 -> 8` is bit-exact and cuts state count by up to `2.15×` on coarse abstractions.
4. **Distance-5 Column-Exclusion (Fixed $6 \times 6$):** Every non-vertical 5-line has $x$-span $= 4$, so no non-vertical 5-line hits both Column `0` and Column `5`. Replacing `hit[0] + hit[1]` with `max(hit[0], hit[1])` yields a `+42.4%` relative margin gain on full-horizon `2L` with zero extra state bits.
5. **Post-Lock Pigeonhole Pivot (`B`-Column Unkillable Relay):** Once `span_ub == B - 1`, tracking unused columns and non-top-rank off-column stones guarantees a pivot column with at most $\lfloor u_{\text{atk,non9}} / (U - u_{\text{blk9}}) \rfloor$ non-9 blockers — tightening exact small-game certified bounds by up to `-0.191` (`(5,5,6,1,1)`: `-0.4302 -> -0.2638`).

### 3.3 Three Formal Mathematical Obstructions on Full 72-Card Bounds

Why haven't certified bounds broken `< 0.90` or `< 0.50` on `(9,5,6,2,2)`? Our research established **three crisp mathematical obstructions**:

#### Obstruction 1 — Zero-Residual Factored Product `2L` & Attacker Focus-Fire Double-Counting (Theorem R7-1)
To escape the $S_0 \times S_1$ Cartesian-product memory explosion of 2-column DP ($> 10^{11}$ states), we proved **Theorem R7-1**: defining $q_p(s_c, G) \in [0, 1]$ on a *single* line factor $S_0$ via:
- **Defender turn:** $q_p(s_c, G) = \frac{m_c}{d}\bar{q}_c + \frac{d-m_c}{d}\max(q_{c,\text{stay}}, \bar{q}_c)$, where mutual exclusivity of colour draws yields the exact zero-residual identity $q_p(s_0)q_p(s_1) - (\frac{m_0}{d}\bar{q}_0 q_{1,\text{stay}} + \frac{m_1}{d}q_{0,\text{stay}}\bar{q}_1) \ge \frac{m_0 m_1}{d^2}(S_0 - \bar{q}_0)(S_1 - \bar{q}_1) \ge 0$;
- **Attacker turn:** $q_p(s_c, G) = \sqrt{\max_P \mathbb{E}_P[M_c^2]}$, where Cauchy-Schwarz guarantees $\mathbb{E}_P[M_0 M_1] \le q_p(s_0) q_p(s_1)$;

gives an **exact zero-residual super-solution** $U_p(s_0, s_1, G) = -1 + 2 q_p(s_0, G) q_p(s_1, G)$ (`maxViol = 0.0` verified exhaustively across `12/12` exact `2L` MDPs!). It smashed the memory wall — solving **exact 9-bin `D{1..1}` + `B0/O0` to `H = 12`** in just `344M` states (`231.7s`, certifying `w <= 0.991935`). **However**, it could not beat tabular `OptC5` (`0.988797`) because Cauchy-Schwarz lets Attacker spend 100% of their attacks on $\Lambda_0$ inside $q_0$ *and simultaneously* 100% on $\Lambda_1$ inside $q_1$ (**Focus-Fire Double-Counting**).

#### Obstruction 2 — The 2D Guard-Set Phase Transition (`G = 26..30`)
Testing sound draw-aware abstractions (`BQ-Occ(G)`: exact owner & rank on $|G|$ guard cells, per-$2\times 2$-block counts elsewhere) on fixed $6\times 6$ proved that **every coordinate-free or low-dimensional (`G <= 14`) abstraction suffers `~0%` draws** (because Attacker concentrates cards into one unguarded band). True Pure-Defence draws undergo a sharp **phase transition at `minHit = 3` (`G = 26..30` exact guard cells)** — precisely where Attacker's two `9`s per colour can no longer neutralize all guard cells on any 5-line — jumping **`535×`** from `0.048%` (`G = 0`) $\to$ `1.9%` (`G = 14`) $\to$ `7.9%` (`G = 22`) $\to$ `19.5%` (`G = 26`) $\to$ **`25.7%`** (`G = 30`, `w = 0.7428`, saturating the full 36-cell Pure-Defence ceiling `0.7400`).

#### Obstruction 3 — Universal 1-Step Local Bellman / ALP Impossibility via the 14-Stone Quad-4 Fork (Theorem R7-2)
Could Approximate Linear Programming (ALP) with a feature-based potential $U_t(b) = \theta_t^\top \phi(b)$ bypass tabular state spaces and certify a sub-`1.0` bound on the full 32-line $6 \times 6$ board?

We proved **Theorem R7-2: NO 1-step locally verified monotone `LineAdd` or `BQ-Occ(G=30)` potential can certify $U_0(b_0) + \sum_{t=0}^{H-1} \varepsilon_t < 1.0000$ for ANY horizon $H \ge 15$**, even when enforcing *every* local inductive invariant simultaneously (`no 5-in-a-row`, `stones <= t`, `<= 2` copies per `(suit, rank)`, `<= 4` nines, 8-connectivity, `deg_max = 7`):

- **Constructive Witness (`Atk_Quad4_Fork_P100`, legal at all $t \ge 14$):**
  - Attacker Suit 0 (7 stones): `(1,0):9, (1,1):9, (1,2):8, (1,3):8, (0,0):7, (2,0):7, (3,0):6` (open 4-in-a-rows on Row 1 and Col 0 sharing rank-`9` corner `(1,0)`).
  - Attacker Suit 1 (7 stones): `(4,5):9, (4,4):9, (4,3):8, (4,2):8, (2,5):7, (3,5):7, (5,5):6` (open 4-in-a-rows on Row 4 and Col 5 sharing rank-`9` corner `(4,5)`).
  - Defender connectors (2 stones): `(2,3):1`, `(3,2):1` (8-connects both L-shapes into a single component).
- Exhaustive verification across **all 428 legal `(Defender card, cell)` moves** proves Defender can disrupt at most 1 of the 4 disjoint winning lines, leaving $\ge 1$ open 4-in-a-row of *each* Attacker suit — so Attacker wins immediately on **`18/18` draws (`P = 1.000000`) against every Defender policy in existence!**
- **Exact 80-bit Cutting-Plane LP Audit (`alp_2d_6x6_lp.cpp`):**

| Potential Family | Horizon `H` | `Inv-0` (Unconstrained) | `Inv-2` (`Stone<=t` + CardCap + Connected) | `Inv-3` (Sampled Trajectories ONLY — **INVALID!**) |
|---|---:|---:|---:|---:|
| `LineAdd` (32 lines) | `H = 6` | `0.7100` | `0.2222` (`2/9`) | `0.3272` |
| `LineAdd` (32 lines) | `H = 10` | `0.9145` | `0.7222` (`13/18`) | `0.5000` |
| `LineAdd` (32 lines) | `H = 14` | `1.0000` | `0.7222` (`13/18`) | `0.5000` |
| `LineAdd` & `BQ-Occ30` | **`H >= 15`** | **`1.0000`** | **`1.0000` (VACUOUS!)** | `0.4167` (**`-0.583` fake mirage!**) |

**Lesson:** `Atk_Quad4_Fork_P100` is *locally legal* yet *dynamically unreachable* against a reactive Defender. Any 1-step local Bellman certifier is blind to multi-step trajectory reachability — and optimizing ALP on self-play samples (`Inv-3`) produces wildly invalid fake bounds (`0.4167` vs true `1.0000`). Breaking `< 0.50` rigorously requires **trajectory-coupled dual methods** (such as Brown–Smith–Sun Information Relaxation).

---

## 4. Full-Punto CPU Grandmaster AI (`ai/punto_ai.cpp`) & Measuring Regret vs. "God"

Since full 72-card Punto cannot be solved exactly, two practical questions arise:
1. **How strong a CPU opponent can we engineer at `~1–3 s/move`?**
2. **How far is it from perfect play ("God"), measured in percentage points (pp) of expected score?**

### 4.1 What Shipped in `ai/punto_ai.cpp`

1. **Rollout-Q Supervised ResNet (`full_E.ts`, 3.08M params):**
   - Training with rollout-Q value targets (`vmae = 0.219`, `full_E`) rather than pure game-outcome targets (`vmae = 0.330`, `full_Cc`) eliminated the value-head winner's curse during search (`+7 to +10 pp` in value-backed search at identical compute).
2. **QAT-Distilled Selective INT8-oneDNN (`models/full_E_qat_int8.ts`, `3.4 MB`):**
   - Quantizing the 10-block ResNet tower (`stem + tower`, 99% of FLOPs) to static INT8 (AVX-512 VNNI) while keeping `deck_fc` and policy/value heads in FP32 fits the model in L2/L3 cache and boosts 4-thread CPU throughput from **`995.1 pos/s` (BF16-CL) → `2,182.7 pos/s` (INT8-VNNI)** (`2.19×` faster than BF16, `3.6×` faster than FP32).
   - 8 epochs of CPU Quantization-Aware Teacher-Student Distillation (`16,384` positions) cut policy KL vs FP32 by **`-57%`** (`0.0065 → 0.0028`), cut value MAE by **`-18.4%`** (`0.02016 → 0.01645`), and reached **`r = 0.9925`** with zero strength loss (`50.50% ± 2.73%` vs BF16 over 200 games).
   - A persistent multi-worker C++ thread pool (`nn_cpu.h`, 1 intra-op thread per worker) avoids OpenMP barrier stalls under multi-core load.
3. **Rao-Blackwellized Stratified-CRN Search (`gmr3 /t4/z1.5/M8/dyn`):**
   - **Exact 1-ply `oppWinProb` control variate:** Computes the exact probability that the opponent wins immediately on their next draw analytically, removing 1-ply immediate-win variance completely.
   - **Stratified first-opponent-draw cycling + Common Random Numbers (CRN):** Pairs candidate moves against identical future shuffle streams in 64-rollout lockstep waves (`2,162 pos/s` sustained live in search).
   - **Paired-CRN $Z$-gating (`z1.5`)** + per-search exact transposition cache (`/C`) + dead-line draw stop (`/D`) + forced-loss stop (`/F`) + exact 2-ply `forcedWin2` detection.
   - **Adaptive dynamic timing (`/dyn`):** Stops early once the top move clears a paired-SE margin (halving mean move time from `3.5s → 1.70s`, finishing obvious moves in `0.37–0.96s` while reserving the full budget for sharp positions, with `11/12` move agreement vs fixed `5s`).
4. **Bit-Exact Star2 Endgame Solver (`ai/endgame_exact.h`):**
   - Verified **`0 / 16,544`** move-value mismatches against zero-pruning naive Expectimax across `1,300` random endgames (`rem = 1..5`).
   - Solves `100%` of `rem <= 6` positions exact (`1.31 ms` median, **`0.0000 pp` regret across `349/349` audited live decisions**) and solves `rem <= 10..12` exact within a strict latency guard (`0.178 ± 0.065 pp/gm` across `rem <= 10` — **`2.3×` cleaner than GPU `roll:4096/t8/D/F/C`**!).

**Verified Tournament Strength (4 CPU Threads, Zero GPU, Paired-CRN Swapped Seats, `920` rule-verified games):**

| `punto_ai` Budget (4T CPU) | Live `nn/mv` | Mean / Max Latency | Score vs `full_Cc greedy` | Estimated Regret vs. God |
|---|---:|---:|---:|---:|
| `0.5s` (`gmr3:500`) | `535` | `411 ms / 493 ms` | **`58.50% ± 2.62%`** (`z=+3.25`) | `~16–18 pp` |
| `2.0s` (`gmr3:2000`) | `2,469` | `1,552 ms / 1,887 ms` | **`59.50% ± 2.95%`** (`z=+3.22`) | `~15 pp` |
| **`3.0s` (`gmr3:3000`)** | **`4,098`** | **`2,241 ms / 2,864 ms`** | **`62.25% ± 2.53%`** (`z=+4.85`) | **`~12.5–13.5 pp`** |

At `3.0s/move` on 4 CPU threads, `punto_ai` beats legacy GPU `roll:1024` (`60.2% ± 2.5%` at `26,500 NN/mv`) by `+2.0 pp` using **`6.5×` fewer NN evaluations**, while maintaining `0` missed 1-ply wins, `0` missed `forcedWin2`s, and `0.0000 pp` regret at `rem <= 6`.

### 4.2 Four Independent Lines of Evidence for Measuring Regret vs. God

Because $V^*(9,5,6,2,2)$ is unknown, we triangulated distance to perfect play using **four independent methods**:

1. **Line 1 — Compute-Scaling Bradley-Terry Ladder:** Pooling `12,700+` paired-CRN games across `1` to `412,000` NN evals/move yielded a smooth power law $\Delta S(C \to 4C) = 125.46 \cdot C^{-0.455}$ ($\chi^2 = 0.51$). However, compute-scaling alone only measures *within-family* search regret and is blind to architectural floors.
2. **Line 2 — Exact Endgame (`rem <= 12`) & Full-Game Tactical Audits (`260,305` decisions):**
   - Explicit 1-ply and 2-ply tactical blunders are nearly eliminated (`< 0.5 pp/gm` net loss) by all search engines (`0.65–0.71 pp` raw 1-ply threat exposure for `punto_ai`, vs `9.89 pp` for pure-C `punto_mcts 10k`).
   - On exact-solved `rem = 11..12` boards, `roll:4096/t8` still loses `0.47 pp/decision`, which across `~21` active midgame decisions directly implies `~8.5–12.5 pp` of midgame strategic regret.
3. **Line 3 — The Solved-Twin Calibration Law (`22,400` exact-audited games vs. True God):**
   - We ran exact Performance-Difference regret $\frac{1}{2}\mathbb{E}[\sum_t (Q^*(a^*) - Q^*(a_t))]$ against True God on 4 structurally diverse solved twins (`(3,3,4,2,1)`, `(5,3,4,1,1)`, `(5,4,5,1,1)`, `(3,3,4,1,2)`) and compared true regret $R^*$ against Line-1 power-law extrapolation $\hat{R}_\infty$:

| Variant | Search Family | Budget | Power-Law $\hat{R}_\infty$ (pp) | **TRUE Regret $R^*$ (pp)** | Ratio $R^* / \hat{R}_\infty$ |
|---|---|---|---:|---:|---:|
| `(5,4,5,1,1)` 4-in-row | `roll` (1-dec) | `roll:4096` | `0.32` | **`12.31`** | **`38.9×`** (hidden floor!) |
| `(3,3,4,1,2)` 2-colour | `roll` (1-dec) | `roll:4096` | `1.84` | **`19.60`** | **`10.64×`** (hidden floor!) |
| `(3,3,4,2,1)` 2-copy | `mcts` (tree) | `mcts:6400` | `0.84` | **`0.94`** | **`1.12×`** (calibrated!) |
| `(3,3,4,1,2)` 2-colour | `mcts` (tree) | `mcts:6400` | `2.73` | **`2.18`** | **`0.80×`** (calibrated!) |

   - **Key Law:** 1-decision-deep rollout search (`roll:B`) plateaus at a large continuation-policy floor (`12–24 pp` on solved twins), causing naive power-law extrapolation to underestimate true regret by **`6.3×–39×`**. Convergent multi-ply tree search (`mcts`) drives regret toward zero and matches extrapolation within **`0.80×–1.12×`**.
4. **Line 4 — 2-Player Zero-Sum Brown–Smith–Sun Information Relaxation Dual Bounds:**
   - Giving *both* seats clairvoyance does not bound $V^*(s)$. Instead, fixing one seat to a non-anticipative baseline $\hat{\pi}$ reduces the opponent's best response to a 1-player exogenous-deck MDP. Subtracting a zero-mean neural martingale penalty $M_t(s_t, c_t) = \hat{V}_{\text{NN}}(s_t, c_t) - \mathbb{E}_c[\hat{V}_{\text{NN}}(s_t, c)]$ along each clairvoyant shuffle $\omega$ yields a **rigorous two-sided sandwich on God's value**:
     $$L(s) = \mathbb{E}_\omega\!\left[\min_{\text{clair. opp}}\Big(R - \sum_t M_t\Big)\right] \;\le\; V^*(s) \;\le\; \mathbb{E}_\omega\!\left[\max_{\text{clair. me}}\Big(R - \sum_t M_t\Big)\right] = U(s),$$
     bounding $\hat{\pi}$'s seat-averaged regret by $25 \cdot (U(s) - L(s))$ pp.
   - **Verified `19/19 (100%)`** against known exact $V^*$ on real 72-card `rem = 6..12` boards (cutting Monte Carlo SE by up to `9×`), certifying a rigorous game-weighted upper bound of **`9.17 pp`** on `rem <= 12` regret.
   - Applying Information Relaxation to full-game abstract MDPs also uncovered two scaling laws: the **Projection-Leakage Law** ($\hat{V}$ must live on the exact same board space as the clairvoyant DP, or the clairvoyant player harvests tier-rounding error) and the **Linear Horizon-Accumulation Law** (omitting deck-depletion coordinates causes dual gap $\propto H$). Using exact `B0/O0` with `(a9, d_c0)` yielded the first non-vacuous `< 1.000` statistical dual bound (`[-0.99800, +0.99910]` at `99.99%` CI, `H=7`, in `1.9s`).

### 4.3 Honest Negative Results in AI Iteration (`v3` Ablations)

Two natural upgrades were carefully implemented, benchmarked, and **rejected** because they lost in paired-CRN search gates:

1. **Small-Scale CPU Self-Play Iteration (`full_F`, `full_F2`, `full_E_vhead`):**
   - We generated `36,905` rich `L2` records across `800` `gmr /t4` games (`17.17M` evals, including `548` bit-exact Star2 endgames) and trained three warm-started recipes — including a frozen-trunk value-head-only refinement (`full_E_vhead`) on `259k` combined records.
   - Although `full_F2` cut held-out exact-endgame `vmae` by `-20.7%` (`0.1139 → 0.0903`) and `full_E_vhead` improved *every* held-out value metric with zero policy drift, **all three lost to `full_E` in `gmr/e500` search gates (`44.8% ± 2.1%` pooled over 320 games, `z = -2.4`)**.
   - **Root cause:** Pure truncated `/t4` soft-Q targets compress value-head variance (`std(v) = 0.2264` vs `0.2560`), weakening candidate contrast inside `/t4` search relative to `full_E`'s outcome-anchored training mixture (`195k` terminal `roll:1024` + `218k` self-play games).
2. **Shallow Multi-Ply CPU Trees at `<= 3s` (`e2400`):**
   - Across `480` paired INT8-VNNI search games against `gmr3 /t4/z1.5`, 2-ply Exact-Chance Minimax (`gm2r`: `48.12% ± 5.02%`), wave-batched Chance-Exact PUCT (`gmp`: `48.75% ± 5.44%`), and lockstep Expectimax (`gmx`: `45.62% ± 3.68%`) all trailed `gmr3` slightly while running `8–10%` slower per eval. Over Punto's `18`-way chance branching factor, breaking past `gmr3`'s continuation-policy floor requires **both** a sharper GPU-iterated policy/value net and deeper multi-ply search (`>= 10k–50k` evals/move).

---

## 5. Open Problems & Next Frontier

1. **Easiest Open Exact Variants:**
   - Single-copy `4×4` / `5×5` / `6×6` frontier: `(8, 4, 5, 1, 1)` (16 cards), `(8, 5, 6, 1, 1)` (16 cards), `(5, 3, 4, 1, 2)` (20 cards), and `(4, 5, 6, 2, 1)` (16 cards).
   - Real-deck structure frontier: `(3, 3, 4, 2, 2)` and `(3, 5, 6, 2, 2)` (24 cards, first open $K=2, C=2$ variants) and `(9, 3, 4, 2, 1)` (36 cards, currently certified inside `[+0.1427, +0.2187]`).
2. **Breaking `< 0.90` / `< 0.50` Certified Bounds on Full 72-Card Punto:**
   - Theorem R7-2 rules out 1-step local ALP. The cleanest viable mathematical paths are: (a) disk-streamed 256-shard `OptC` / `Smart-2L` DP (`50B–100B` states on NVMe), (b) adding `OFF_RMIN` + a 1-variable Attacker-budget split (`O(H)` min-convolution) to `FactProd2L` (Theorem R7-1) to remove Focus-Fire Double-Counting, and (c) **trajectory-coupled Brown–Smith–Sun Information Relaxation** using a strong 2D neural $\hat{V}(b)$ plus exact clairvoyant alpha-beta search.
3. **Sub-`5 pp` Full-Punto Play:**
   - By the Solved-Twin Calibration Law (Section 4.2), pushing full-Punto play from `~10–13 pp` down toward `~2–5 pp` requires iterating a stronger neural network on **multi-ply Chance-UCT** self-play (on GPU) rather than 1-decision-deep rollouts.

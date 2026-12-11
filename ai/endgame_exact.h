/* endgame_exact.h — Fast exact Expectimax + Star2 + Alpha-Beta + Flat-TT endgame solver
 * for full 72-card Punto (L=5, B=6, C=2, K=2, house rules: no legal cell -> discard+pass,
 * empty deck -> pass, 2 consecutive passes -> draw 0.0).
 *
 * Exactness guarantees:
 *   - All bounds are strictly sound (zero approximation).
 *   - Clean node/time abort: if budget is exceeded, returns aborted=true with zero corruption
 *     (TT entries from aborted branches are NEVER stored).
 */
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>
#include "punto_core.h"
#include "punto_rules.h"

namespace eg_fast {

static inline uint64_t cellH(int cell, int col, int val) {
    return rules::mix64(0xC311ULL ^ ((uint64_t)cell << 8) ^ ((uint64_t)col << 4) ^ (uint64_t)val);
}
static inline uint64_t cntH(int col, int v, int n) {
    return rules::mix64(0xCA2DULL ^ ((uint64_t)(col * 16 + v) << 8) ^ (uint64_t)n);
}

struct TTEntry {
    uint64_t key;
    float lo, hi;
    uint32_t gen;
};

struct Solver {
    std::vector<TTEntry> tt;
    size_t mask = 0;
    uint32_t gen = 1;
    uint64_t nodes = 0;
    uint64_t nodeLimit = 5000000ULL;
    bool aborted = false;
    bool useDeadline = false;
    std::chrono::steady_clock::time_point deadline;

    explicit Solver(int log2Slots = 20) { // default 1M entries = 24 MB
        size_t sz = (size_t)1 << log2Slots;
        tt.assign(sz, {0, -1.f, 1.f, 0});
        mask = sz - 1;
    }

    void newSearch(uint64_t maxNodes, double maxSec = 0.0) {
        gen++;
        if (gen == 0) {
            for (auto& e : tt) e.gen = 0;
            gen = 1;
        }
        nodes = 0;
        nodeLimit = maxNodes;
        aborted = false;
        useDeadline = (maxSec > 0.0);
        if (useDeadline) {
            deadline = std::chrono::steady_clock::now() +
                       std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                           std::chrono::duration<double>(maxSec));
        }
    }

    static uint64_t hashOf(const GS& g, const int cnt[5][10]) {
        uint64_t h = 0;
        for (int i = 0; i < g.nocc; i++) {
            int c = g.occ[i];
            h ^= cellH(c, g.color[c], g.value[c]);
        }
        for (int c = 1; c <= 4; c++)
            for (int v = 1; v <= 9; v++)
                h ^= cntH(c, v, cnt[c][v]);
        return h;
    }

    static inline int totalRem(const int cnt[5][10]) {
        int t = 0;
        for (int c = 1; c <= 4; c++)
            for (int v = 1; v <= 9; v++) t += cnt[c][v];
        return t;
    }

    static inline bool checkAbort(Solver* S) {
        if (S->aborted) return true;
        if (S->nodes >= S->nodeLimit) { S->aborted = true; return true; }
        if (S->useDeadline && (S->nodes & 4095ULL) == 0) {
            if (std::chrono::steady_clock::now() >= S->deadline) {
                S->aborted = true;
                return true;
            }
        }
        return false;
    }

    // Fast heuristic score for move ordering inside endgame MAX node (exactness unaffected!)
    static inline int moveOrderScore(const GS& g, int cell, int col, int val) {
        int r = cell / GRID, c = cell % GRID;
        int sc = 0;
        // Prefer extending own lines and blocking opponent lines
        int oppA = (col <= 2) ? 3 : 1;
        for (int d = 0; d < 4; d++) {
            int own = 0, opp0 = 0, opp1 = 0;
            for (int s : {-1, 1}) {
                int nr = r + s * DR[d], nc = c + s * DC[d];
                for (int k = 0; k < 4 && nr >= 0 && nr < GRID && nc >= 0 && nc < GRID; k++) {
                    int cc = g.color[nr * GRID + nc];
                    if (cc == col) own++;
                    else if (cc == oppA) opp0++;
                    else if (cc == oppA + 1) opp1++;
                    else break;
                    nr += s * DR[d]; nc += s * DC[d];
                }
            }
            sc += own * own * 20;
            int op = std::max(opp0, opp1);
            if (op >= 3) sc += 200;
            else if (op == 2) sc += 30;
        }
        if (g.color[cell] != 0) {
            // Covering opponent card is strong
            if (rules::ownerOf(g.color[cell]) != rules::ownerOf(col)) sc += 25 + g.value[cell] * 3;
            else sc -= 5;
        }
        return sc;
    }

    /* Exact chance-node alpha-beta search:
     * Returns value in [lo, hi] for `mover` who DRAWS next, accurate w.r.t. window [alpha, beta]:
     *   - if true value <= alpha -> returns <= alpha (fail-low)
     *   - if true value >= beta  -> returns >= beta  (fail-high)
     *   - otherwise              -> returns exact true value.
     */
    double search(const GS& g, int cnt[5][10], int mover, int passes,
                  uint64_t h, int dead, double alpha, double beta) {
        if (checkAbort(this)) return 0.0;
        nodes++;

        dead = rules::deadMask(g, cnt, 0, 0, dead);
        if (dead == 3) return 0.0;

        const double gLo = (dead >> (mover ^ 1) & 1) ? 0.0 : -1.0;
        const double gHi = (dead >> mover & 1) ? 0.0 : 1.0;
        if (gLo >= beta - 1e-12) return gLo;
        if (gHi <= alpha + 1e-12) return gHi;
        alpha = std::max(alpha, gLo);
        beta  = std::min(beta, gHi);

        const uint64_t key = rules::mix64(h ^ ((uint64_t)(mover * 2 + passes) * 0x9E3779B97F4A7C15ULL));
        TTEntry& te = tt[key & mask];
        double ttLo = gLo, ttHi = gHi;
        if (te.gen == gen && te.key == key) {
            ttLo = std::max(ttLo, (double)te.lo);
            ttHi = std::min(ttHi, (double)te.hi);
            if (ttLo >= ttHi - 1e-11) return 0.5 * (ttLo + ttHi);
            if (ttLo >= beta - 1e-11) return ttLo;
            if (ttHi <= alpha + 1e-11) return ttHi;
            alpha = std::max(alpha, ttLo);
            beta  = std::min(beta, ttHi);
        }

        const int q = mover ^ 1;
        const int aCol = rules::colA(mover);
        int tot = 0;
        struct DrawItem { int col, v, n; };
        DrawItem items[18];
        int nItems = 0;
        for (int X = aCol; X <= aCol + 1; X++) {
            for (int v = 9; v >= 1; v--) {
                int n = cnt[X][v];
                if (n > 0) {
                    items[nItems++] = {X, v, n};
                    tot += n;
                }
            }
        }

        const double origAlpha = alpha, origBeta = beta;
        double res = 0.0;

        if (tot == 0) {
            if (passes + 1 >= 2) {
                res = 0.0;
            } else {
                res = -search(g, cnt, q, passes + 1, h, dead, -beta, -alpha);
                if (aborted) return 0.0;
            }
        } else {
            // Order draw items: larger multiplicity first, then higher rank (most decisive first!)
            std::sort(items, items + nItems, [](const DrawItem& x, const DrawItem& y) {
                if (x.n != y.n) return x.n > y.n;
                return x.v > y.v;
            });

            // Pre-pass: detect immediate wins & zero-move discards cheaply!
            // Store non-immediate-win items in todo[].
            double knownSum = 0.0;
            int remW = tot;
            int todoIdx[18];
            int todoNl[18];
            int todoLm[18][MAXMV];
            int nTodo = 0;

            for (int ii = 0; ii < nItems; ii++) {
                int X = items[ii].col, v = items[ii].v, n = items[ii].n;
                int lm[MAXMV];
                int nl = genMoves(g, v, lm);
                bool win = false;
                if (nl > 0) {
                    for (int j = 0; j < nl; j++) {
                        if (findWin(g, lm[j], X)) { win = true; break; }
                    }
                }
                if (win) {
                    knownSum += n * 1.0;
                    remW -= n;
                } else {
                    todoIdx[nTodo] = ii;
                    todoNl[nTodo] = nl;
                    if (nl > 0) memcpy(todoLm[nTodo], lm, sizeof(int) * nl);
                    nTodo++;
                }
            }

            // Star0 bound check right after immediate wins!
            if (knownSum + remW * gHi <= alpha * tot + 1e-11) {
                res = (knownSum + remW * gHi) / tot;
                // Fail-low: store upper bound
                if (!aborted) storeTT(te, key, ttLo, std::min(ttHi, res));
                return res;
            }
            if (knownSum + remW * gLo >= beta * tot - 1e-11) {
                res = (knownSum + remW * gLo) / tot;
                // Fail-high: store lower bound
                if (!aborted) storeTT(te, key, std::max(ttLo, res), ttHi);
                return res;
            }

            // Evaluate remaining draw items with exact Star2 window narrowing
            double curSum = knownSum;
            bool failedLow = false, failedHigh = false;
            for (int ti = 0; ti < nTodo; ti++) {
                int ii = todoIdx[ti];
                int X = items[ii].col, v = items[ii].v, n = items[ii].n;
                remW -= n;

                // Exact window [childA, childB] for this card's value r in [gLo, gHi]
                double childA = (alpha * tot - curSum - remW * gHi) / n;
                double childB = (beta  * tot - curSum - remW * gLo) / n;
                childA = std::max(gLo, childA);
                childB = std::min(gHi, childB);

                uint64_t h2 = h ^ cntH(X, v, n) ^ cntH(X, v, n - 1);
                cnt[X][v]--;

                double r = 0.0;
                int nl = todoNl[ti];
                if (nl == 0) {
                    if (passes + 1 >= 2) {
                        r = 0.0;
                    } else {
                        r = -search(g, cnt, q, passes + 1, h2, dead, -childB, -childA);
                    }
                } else {
                    // Order moves heuristically for fast MAX alpha-beta cutoffs
                    const int* lm = todoLm[ti];
                    int ord[MAXMV], sc[MAXMV];
                    for (int j = 0; j < nl; j++) {
                        ord[j] = j;
                        sc[j] = moveOrderScore(g, lm[j], X, v);
                    }
                    if (nl > 1) {
                        std::sort(ord, ord + nl, [&](int a, int b) { return sc[a] > sc[b]; });
                    }
                    double best = -2.0;
                    double locA = childA;
                    for (int jj = 0; jj < nl; jj++) {
                        int cell = lm[ord[jj]];
                        GS g2 = g;
                        uint64_t h3 = h2;
                        if (g.color[cell]) h3 ^= cellH(cell, g.color[cell], g.value[cell]);
                        h3 ^= cellH(cell, X, v);
                        applyMove(g2, cell, X, v);
                        double val = -search(g2, cnt, q, 0, h3, dead, -childB, -locA);
                        if (aborted) { cnt[X][v]++; return 0.0; }
                        if (val > best) {
                            best = val;
                            if (best > locA) locA = best;
                            if (best >= childB - 1e-11) break;
                        }
                    }
                    r = best;
                }

                cnt[X][v]++;
                if (aborted) return 0.0;

                curSum += n * r;
                if (curSum + remW * gHi <= alpha * tot + 1e-11) {
                    res = (curSum + remW * gHi) / tot;
                    failedLow = true;
                    break;
                }
                if (curSum + remW * gLo >= beta * tot - 1e-11) {
                    res = (curSum + remW * gLo) / tot;
                    failedHigh = true;
                    break;
                }
            }
            if (!failedLow && !failedHigh) res = curSum / tot;
            if (failedLow) {
                storeTT(te, key, ttLo, std::min(ttHi, res));
                return res;
            }
            if (failedHigh) {
                storeTT(te, key, std::max(ttLo, res), ttHi);
                return res;
            }
        }

        if (aborted) return 0.0;
        if (res <= origAlpha + 1e-11) {
            storeTT(te, key, ttLo, std::min(ttHi, res));
        } else if (res >= origBeta - 1e-11) {
            storeTT(te, key, std::max(ttLo, res), ttHi);
        } else {
            storeTT(te, key, (float)res, (float)res);
        }
        return res;
    }

    inline void storeTT(TTEntry& te, uint64_t key, double lo, double hi) {
        // Keep widest valid intersection if same key & gen
        if (te.gen == gen && te.key == key) {
            te.lo = std::max(te.lo, (float)lo);
            te.hi = std::min(te.hi, (float)hi);
            if (te.lo > te.hi) { float m = 0.5f * (te.lo + te.hi); te.lo = te.hi = m; }
        } else {
            te.key = key;
            te.lo = (float)lo;
            te.hi = (float)hi;
            te.gen = gen;
        }
    }

    // Exact value of every legal move (no root AB pruning; used for oracle verification & analysis)
    bool rootValuesExact(const GS& g, const int cnt[5][10], int player, int cc, int cv,
                         const int* legal, int nl, double* out,
                         uint64_t maxNodes = 5000000ULL, double maxSec = 0.0) {
        newSearch(maxNodes, maxSec);
        int c[5][10]; memcpy(c, cnt, sizeof c);
        uint64_t h = hashOf(g, c);
        int dead = rules::deadMask(g, c, cc, cv, 0);
        for (int i = 0; i < nl; i++) {
            if (findWin(g, legal[i], cc)) { out[i] = 1.0; continue; }
            if (dead == 3) { out[i] = 0.0; continue; }
            GS g2 = g;
            int cell = legal[i];
            uint64_t h3 = h;
            if (g.color[cell]) h3 ^= cellH(cell, g.color[cell], g.value[cell]);
            h3 ^= cellH(cell, cc, cv);
            applyMove(g2, cell, cc, cv);
            out[i] = -search(g2, c, player ^ 1, 0, h3, dead, -1.0, 1.0);
            if (aborted) return false;
        }
        return true;
    }

    // Fast optimal root move selection using root alpha-beta pruning!
    // `legal` should be pre-ordered best-first (e.g. by NN policy logits) for maximum pruning.
    // Returns true if proven optimal (sets bestMove, bestVal), false if aborted by budget.
    bool solveBestMove(const GS& g, const int cnt[5][10], int player, int cc, int cv,
                       const int* legal, int nl, int& bestMove, double& bestVal,
                       uint64_t maxNodes = 4000000ULL, double maxSec = 0.8) {
        if (nl <= 0) { bestMove = -1; bestVal = 0.0; return true; }
        for (int i = 0; i < nl; i++) {
            if (findWin(g, legal[i], cc)) { bestMove = legal[i]; bestVal = 1.0; return true; }
        }
        if (nl == 1) { bestMove = legal[0]; bestVal = 0.0; return true; }

        int dead0 = rules::deadMask(g, cnt, cc, cv, 0);
        if (dead0 == 3) { bestMove = legal[0]; bestVal = 0.0; return true; }

        newSearch(maxNodes, maxSec);
        int c[5][10]; memcpy(c, cnt, sizeof c);
        uint64_t h = hashOf(g, c);
        double hi = (dead0 >> player & 1) ? 0.0 : 1.0;

        bestMove = legal[0];
        bestVal = -2.0;
        double alpha = -1.0;

        for (int i = 0; i < nl; i++) {
            int cell = legal[i];
            GS g2 = g;
            uint64_t h3 = h;
            if (g.color[cell]) h3 ^= cellH(cell, g.color[cell], g.value[cell]);
            h3 ^= cellH(cell, cc, cv);
            applyMove(g2, cell, cc, cv);
            // We want to know if this move beats `alpha` (bestVal)
            double val = -search(g2, c, player ^ 1, 0, h3, 0, -hi, -alpha);
            if (aborted) return false;
            if (val > bestVal + 1e-11) {
                bestVal = val;
                bestMove = cell;
                if (bestVal > alpha) alpha = bestVal;
                if (bestVal >= hi - 1e-11) break; // Reached proven ceiling!
            }
        }
        return true;
    }
};

} // namespace eg_fast

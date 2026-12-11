/* punto_gm.cpp — Full-Punto (72-card, V=9, L=5, B=6, K=2, C=2) CPU Grandmaster Engine & Arena.
 *
 * Strictly CPU-only (torch::kCPU, zero CUDA), <= 4 threads (persistent BF16/CL worker pool),
 * exact house rules matching az/punto_core.h & referee.py.
 *
 * Modes:
 *   ./punto_gm selftest MODEL.ts [--threads 4]
 *   ./punto_gm nnbench MODEL.ts [--threads 4]
 *   ./punto_gm serve MODEL.ts ENGINE [--threads 4]
 *       (stdin/stdout protocol matching server.py & az/punto_az)
 *   ./punto_gm arena MODEL.ts ENGINE_A ENGINE_B NPAIRS [options]
 *       --model2 MODEL2.ts     optional second model (prefix engine with "n2:")
 *       --seed0 S              starting pair seed [10000]
 *       --threads T            CPU worker threads (1..4) [4]
 *       --dump FILE.jsonl      dump complete games (decks + moves + per-move stats)
 *       --out FILE.jsonl       pair results jsonl
 *       --fp32                 use fp32 instead of bf16 (ablation)
 *
 * Engine specs:
 *   greedy                     policy argmax (+ immediate win)
 *   gm[:MS][/OPT...]           Grandmaster hybrid: Tactical + Exact Endgame + Lockstep Chance-Exact Expectimax D1->D2->D3
 *       MS = time budget in ms per move (default 2000; supports 50, 200, 500, 2000, 8000, etc.)
 *       /eN      fixed NN eval budget N instead of wall-clock ms
 *       /noeg    disable exact endgame solver
 *       /d1      cap search at depth 1 (ablation)
 *       /kK      D1 candidate count K [auto]
 *       /fF      D2 finalist count F [auto]
 *       /bB      D2 max opp reply breadth B [3]
 *       /pL      policy log-prior tie-break weight L [0.004]
 *   puct[:MS]                  Batched Chance-Exact PUCT-MCTS with tactical terminals + NN leaves
 *   rollopt:BUDGET[:tK]        Faithful CPU port of az/punto_arena_opt (CRN sequential halving + /D/F/C/tK)
 *   ext:CMD                    External serve-protocol subprocess (e.g. "ext:/home/bob/programming/punto/sim/punto_mcts serve 8000 4")
 */

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <ctime>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <memory>
#include <numeric>
#include <sstream>
#include <unistd.h>
#include <sys/wait.h>

#include "punto_core.h"
#include "punto_rules.h"
#include "endgame_exact.h"
#include "nn_cpu.h"

/* ================= Utilities ================= */
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static void initGS(GS& g) {
    memset(&g, 0, sizeof g);
    for (int c = 1; c <= 4; c++)
        for (int v = 1; v <= 9; v++) g.cnt[c][v] = 2;
}

static void pairDecks(uint64_t seed, int8_t dcol[2][36], int8_t dval[2][36]) {
    RNG r{splitmix64(seed ^ 0xDEC0DEDULL) | 1};
    for (int p = 0; p < 2; p++) {
        int c0 = (p == 0) ? 1 : 3, k = 0;
        for (int col = c0; col <= c0 + 1; col++)
            for (int v = 1; v <= 9; v++)
                for (int q = 0; q < 2; q++) { dcol[p][k] = (int8_t)col; dval[p][k] = (int8_t)v; k++; }
        for (int i = 35; i > 0; i--) {
            int j = rng_int(r, i + 1);
            std::swap(dcol[p][i], dcol[p][j]);
            std::swap(dval[p][i], dval[p][j]);
        }
    }
}

static inline int argmaxLegal(const float* pol, const int* legal, int nl) {
    int best = legal[0];
    float bz = pol[best];
    for (int i = 1; i < nl; i++) {
        float z = pol[legal[i]];
        if (z > bz) { bz = z; best = legal[i]; }
    }
    return best;
}

static double oppWinProb(const GS& gs, int opp) {
    int c0 = (opp == 0) ? 1 : 3, c1 = c0 + 1, total = 0;
    double win = 0.0;
    for (int v = 1; v <= 9; v++) total += gs.cnt[c0][v] + gs.cnt[c1][v];
    if (!total) return 0.0;
    int cols[2] = {c0, c1};
    for (int ci = 0; ci < 2; ci++) {
        for (int v = 1; v <= 9; v++) {
            int q = gs.cnt[cols[ci]][v];
            if (!q) continue;
            int lm[MAXMV]; int ln = genMoves(gs, v, lm);
            for (int j = 0; j < ln; j++) {
                if (findWin(gs, lm[j], cols[ci])) { win += q; break; }
            }
        }
    }
    return win / total;
}

/* ================= Per-search exact NN Cache ================= */
struct NNCacheEntry {
    uint64_t key;
    float val;
    uint8_t topN;
    uint8_t topCells[6];
    float topProbs[6];
    uint32_t gen;
};

struct NNCache {
    std::vector<NNCacheEntry> tab;
    size_t mask = 0;
    uint32_t gen = 1;
    uint64_t hits = 0, misses = 0;

    explicit NNCache(int log2Sz = 16) { // 65536 entries ~ 3 MB
        size_t sz = (size_t)1 << log2Sz;
        tab.resize(sz);
        for (auto& e : tab) e.gen = 0;
        mask = sz - 1;
    }

    void clear() {
        gen++;
        if (gen == 0) {
            for (auto& e : tab) e.gen = 0;
            gen = 1;
        }
    }

    const NNCacheEntry* find(uint64_t key) {
        if (!key) key = 1;
        for (size_t i = (key * 0x9E3779B97F4A7C15ULL >> 16) & mask, step = 0; step < 8; i = (i + 1) & mask, step++) {
            if (tab[i].gen != gen) return nullptr;
            if (tab[i].key == key) { hits++; return &tab[i]; }
        }
        return nullptr;
    }

    void put(uint64_t key, float val, const float* pol, const int* legal, int nl) {
        misses++;
        if (!key) key = 1;
        size_t idx = (key * 0x9E3779B97F4A7C15ULL >> 16) & mask;
        size_t slot = idx;
        for (size_t step = 0; step < 8; step++) {
            size_t i = (idx + step) & mask;
            if (tab[i].gen != gen || tab[i].key == key) { slot = i; break; }
        }
        auto& e = tab[slot];
        e.key = key;
        e.val = val;
        e.gen = gen;
        int ord[MAXMV];
        float mx = -1e30f;
        for (int i = 0; i < nl; i++) { ord[i] = legal[i]; if (pol[legal[i]] > mx) mx = pol[legal[i]]; }
        double z = 0.0;
        for (int i = 0; i < nl; i++) z += exp((double)pol[legal[i]] - mx);
        int k = std::min(nl, 6);
        std::partial_sort(ord, ord + k, ord + nl, [&](int a, int b) { return pol[a] > pol[b]; });
        e.topN = (uint8_t)k;
        for (int i = 0; i < k; i++) {
            e.topCells[i] = (uint8_t)ord[i];
            e.topProbs[i] = (float)(exp((double)pol[ord[i]] - mx) / z);
        }
    }
};

/* ================= Move stats ================= */
struct MoveStats {
    int move = -1;
    double ms = 0.0;
    int nnEvals = 0;
    int depthReached = 0; // 0=trivial/greedy, 1=D1, 2=D2, 3=D2+, 99=exact EG
    double bestQ = 0.0;
    int ptop = -1;
    bool overridden = false;
    bool solvedExact = false;
};

/* ================= Engine Config ================= */
enum class EngType { GREEDY, GM, GMR, GMR3, GM2R, GMP, PUCT, ROLLOPT, EXT };

struct EngCfg {
    std::string raw;
    EngType type = EngType::GMR3;
    int netIdx = 0; // 0 = model1, 1 = model2
    double ms = 3000.0;
    int evalCap = 0; // >0 overrides ms budget with fixed NN eval cap
    bool useEG = true;
    bool capD1 = false;
    bool useD3 = false;
    int forceK1 = 0;
    int forceF = 0;
    int maxB = 2;
    int egRem = 10;
    double priorW = 0.004;
    double ovrMargin = 0.0; // override margin vs cand0 for gm/gmp
    double cPuct = 1.4;
    // rollopt / gmr / gm2r params
    int rollBudget = 128;
    int rollTrunc = 4;
    int rollM = 6;
    double rollZ = 1.5;
    double oppZ = 1.0;        // paired-SE gate for opponent ply-1 refutation in gm2r
    double oppPThresh = 0.10; // min prior prob for opp #2/#3 reply in gm2r
    double s1Frac = 0.30;     // Stage-1 budget fraction in gm2r
    bool dynTime = false;     // dynamic early-stopping on clear/converged moves
    // external command
    std::string extCmd;
};

static bool parseEngCfg(const std::string& spec, EngCfg& cfg) {
    cfg = EngCfg{};
    cfg.raw = spec;
    std::string s = spec;
    if (s.rfind("n2:", 0) == 0) { cfg.netIdx = 1; s = s.substr(3); }
    if (s == "greedy") { cfg.type = EngType::GREEDY; return true; }
    if (s.rfind("ext:", 0) == 0) { cfg.type = EngType::EXT; cfg.extCmd = s.substr(4); return true; }
    if (s.rfind("puct", 0) == 0) {
        cfg.type = EngType::PUCT;
        cfg.ms = 2000.0;
        if (s.size() > 4 && s[4] == ':') cfg.ms = atof(s.c_str() + 5);
        return true;
    }
    if (s.rfind("rollopt:", 0) == 0) {
        cfg.type = EngType::ROLLOPT;
        cfg.rollTrunc = 8;
        cfg.rollZ = 2.0;
        const char* p = s.c_str() + 8;
        char* end = nullptr;
        cfg.rollBudget = (int)strtol(p, &end, 10);
        if (end && *end == ':') {
            p = end + 1;
            if (*p == 't') p++;
            cfg.rollTrunc = (int)strtol(p, &end, 10);
        }
        return cfg.rollBudget > 0;
    }
    if (s.rfind("gm2r", 0) == 0 || s.rfind("gmr3", 0) == 0 || s.rfind("gmx", 0) == 0 || s.rfind("gmr", 0) == 0 || s.rfind("gmp", 0) == 0 || s.rfind("gm", 0) == 0) {
        size_t pos = 2;
        if (s.rfind("gm2r", 0) == 0) { cfg.type = EngType::GM2R; pos = 4; cfg.rollTrunc = 4; cfg.rollZ = 1.5; cfg.rollM = 8; cfg.maxB = 2; cfg.forceF = 2; cfg.oppZ = 1.0; cfg.oppPThresh = 0.16; cfg.s1Frac = 0.30; }
        else if (s.rfind("gmr3", 0) == 0) { cfg.type = EngType::GMR3; pos = 4; cfg.rollTrunc = 4; cfg.rollZ = 1.5; cfg.rollM = 8; }
        else if (s.rfind("gmx", 0) == 0) { cfg.type = EngType::GM; pos = 3; cfg.ovrMargin = 0.05; cfg.maxB = 3; }
        else if (s.rfind("gmr", 0) == 0) { cfg.type = EngType::GMR; pos = 3; cfg.rollTrunc = 4; cfg.rollZ = 1.5; cfg.rollM = 6; }
        else if (s.rfind("gmp", 0) == 0) { cfg.type = EngType::GMP; pos = 3; cfg.ovrMargin = 0.025; cfg.cPuct = 1.4; }
        else { cfg.type = EngType::GMR3; pos = 2; cfg.rollTrunc = 4; cfg.rollZ = 1.5; cfg.rollM = 8; } // v3 default (will be set to ablation winner!)

        if (pos < s.size() && s[pos] == ':') {
            pos++;
            size_t slash = s.find('/', pos);
            std::string num = (slash == std::string::npos) ? s.substr(pos) : s.substr(pos, slash - pos);
            if (!num.empty()) cfg.ms = atof(num.c_str());
            pos = (slash == std::string::npos) ? s.size() : slash;
        }
        while (pos < s.size() && s[pos] == '/') {
            pos++;
            size_t next = s.find('/', pos);
            std::string tok = (next == std::string::npos) ? s.substr(pos) : s.substr(pos, next - pos);
            pos = (next == std::string::npos) ? s.size() : next;
            if (tok == "noeg") cfg.useEG = false;
            else if (tok == "dyn") cfg.dynTime = true;
            else if (tok == "d1") cfg.capD1 = true;
            else if (tok == "d3") cfg.useD3 = true;
            else if (tok.size() > 1 && tok[0] == 'e') cfg.evalCap = atoi(tok.c_str() + 1);
            else if (tok.size() > 1 && tok[0] == 'k') cfg.forceK1 = atoi(tok.c_str() + 1);
            else if (tok.size() > 1 && tok[0] == 'f') cfg.forceF = atoi(tok.c_str() + 1);
            else if (tok.size() > 1 && tok[0] == 'b') cfg.maxB = atoi(tok.c_str() + 1);
            else if (tok.size() > 1 && tok[0] == 'p') cfg.priorW = atof(tok.c_str() + 1);
            else if (tok.size() > 1 && tok[0] == 'm') cfg.ovrMargin = atof(tok.c_str() + 1);
            else if (tok.size() > 1 && tok[0] == 't') cfg.rollTrunc = atoi(tok.c_str() + 1);
            else if (tok.size() > 1 && tok[0] == 'z') cfg.rollZ = atof(tok.c_str() + 1);
            else if (tok.size() > 1 && tok[0] == 'c') cfg.cPuct = atof(tok.c_str() + 1);
            else if (tok.size() > 1 && tok[0] == 'M') cfg.rollM = atoi(tok.c_str() + 1);
            else if (tok.size() > 2 && tok[0] == 'r' && tok[1] == 'e') cfg.egRem = atoi(tok.c_str() + 2);
            else if (tok.size() > 2 && tok[0] == 'o' && tok[1] == 'z') cfg.oppZ = atof(tok.c_str() + 2);
            else if (tok.size() > 2 && tok[0] == 'o' && tok[1] == 'p') cfg.oppPThresh = atof(tok.c_str() + 2);
            else if (tok.size() > 2 && tok[0] == 's' && tok[1] == '1') cfg.s1Frac = atof(tok.c_str() + 2);
            else { fprintf(stderr, "Unknown engine option: /%s\n", tok.c_str()); return false; }
        }
        return true;
    }
    return false;
}

/* ================= External Subprocess Engine (`serve` protocol) ================= */
struct ExtProc {
    pid_t pid = -1;
    FILE* toChild = nullptr;
    FILE* fromChild = nullptr;

    bool start(const std::string& cmd) {
        int inPipe[2], outPipe[2];
        if (pipe(inPipe) != 0 || pipe(outPipe) != 0) return false;
        pid = fork();
        if (pid == 0) {
            dup2(inPipe[0], STDIN_FILENO);
            dup2(outPipe[1], STDOUT_FILENO);
            close(inPipe[0]); close(inPipe[1]);
            close(outPipe[0]); close(outPipe[1]);
            execl("/bin/sh", "sh", "-c", cmd.c_str(), (char*)nullptr);
            _exit(127);
        }
        close(inPipe[0]); close(outPipe[1]);
        toChild = fdopen(inPipe[1], "w");
        fromChild = fdopen(outPipe[0], "r");
        return toChild && fromChild;
    }

    int query(const GS& gs, int player, int cc, int cv) {
        fprintf(toChild, "%d %d %d %d", player, cc, cv, gs.nocc);
        for (int i = 0; i < gs.nocc; i++) {
            int cell = gs.occ[i];
            fprintf(toChild, " %d %d %d", cell, (int)gs.color[cell], (int)gs.value[cell]);
        }
        for (int c = 1; c <= 4; c++)
            for (int v = 1; v <= 9; v++) fprintf(toChild, " %d", gs.cnt[c][v]);
        fprintf(toChild, "\n");
        fflush(toChild);
        int mv = -1;
        if (fscanf(fromChild, "%d", &mv) != 1) return -1;
        return mv;
    }

    void stop() {
        if (toChild) { fclose(toChild); toChild = nullptr; }
        if (fromChild) { fclose(fromChild); fromChild = nullptr; }
        if (pid > 0) { waitpid(pid, nullptr, 0); pid = -1; }
    }
    ~ExtProc() { stop(); }
};

/* ================= Grandmaster Hybrid Search Engine ================= */
struct GMSearcher {
    nn_cpu::CPUModelPool* nn = nullptr;
    eg_fast::Solver eg;
    NNCache cache;

    // Reusable batch buffers
    std::vector<float> bufP, bufD, bufPol, bufVal;

    explicit GMSearcher(nn_cpu::CPUModelPool* pool) : nn(pool), eg(20), cache(16) {}

    // Evaluate a batch of unique uncached positions and populate cache; returns NN eval count
    struct EvalJob {
        GS gs;
        int player, cc, cv;
        int legal[MAXMV], nl;
        uint64_t key;
    };

    int runBatchJobs(std::vector<EvalJob>& jobs) {
        if (jobs.empty()) return 0;
        // Deduplicate within batch AND against cache
        std::vector<int> uniqueIdx;
        uniqueIdx.reserve(jobs.size());
        std::vector<uint64_t> seenKeys;
        seenKeys.reserve(jobs.size());
        for (size_t i = 0; i < jobs.size(); i++) {
            if (cache.find(jobs[i].key) != nullptr) continue;
            bool dup = false;
            for (uint64_t k : seenKeys) if (k == jobs[i].key) { dup = true; break; }
            if (!dup) {
                seenKeys.push_back(jobs[i].key);
                uniqueIdx.push_back((int)i);
            }
        }
        int n = (int)uniqueIdx.size();
        if (n == 0) return 0;

        bufP.resize((size_t)n * 9 * NCELL);
        bufD.resize((size_t)n * 36);
        bufPol.resize((size_t)n * NCELL);
        bufVal.resize((size_t)n);

        for (int k = 0; k < n; k++) {
            const auto& jb = jobs[uniqueIdx[k]];
            nn_cpu::encode_into(&bufP[(size_t)k * 9 * NCELL], &bufD[(size_t)k * 36],
                                jb.gs, jb.player, jb.cc, jb.cv, jb.legal, jb.nl);
        }
        nn->evalBatch(bufP.data(), bufD.data(), n, bufPol.data(), bufVal.data());
        for (int k = 0; k < n; k++) {
            const auto& jb = jobs[uniqueIdx[k]];
            cache.put(jb.key, bufVal[k], &bufPol[(size_t)k * NCELL], jb.legal, jb.nl);
        }
        return n;
    }

    // Exact clamp of NN value using deadMask bounds (mover's perspective)
    static inline double clampDead(double v, int dm, int mover) {
        if (dm == 3) return 0.0;
        if (dm >> mover & 1) v = std::min(v, 0.0);
        if (dm >> (mover ^ 1) & 1) v = std::max(v, 0.0);
        return std::max(-1.0, std::min(1.0, v));
    }

    // Represent one chance outcome after a board `gAfter` when `drawer` is about to draw (with `passes` prior passes)
    struct ChanceLeaf {
        int col, val, mult;
        int drawer;      // who actually acts (drawer, or drawer^1 if drawer passed)
        int signForRoot; // +1 if drawer == rootPlayer, -1 if drawer == rootPlayer^1
        bool terminal;
        double termVal;  // from rootPlayer's perspective!
        int deadMask;
        uint64_t key;
        GS gsAfterDraw;  // cnt decremented for (col, val)
        int nl;
        int legal[MAXMV];
    };

    // Build exact chance distribution for board `g` where `nextP` draws next (after 0 passes).
    // Returns total weight `tot` (0 => immediate draw).
    int buildChanceLeaves(const GS& g, int nextP, int rootP, int passes, int knownDead,
                          std::vector<ChanceLeaf>& out, std::vector<EvalJob>& jobs, bool useMicroEG) {
        out.clear();
        int dm0 = rules::deadMask(g, g.cnt, 0, 0, knownDead);
        if (dm0 == 3) return 0; // exact draw

        int remAll = eg_fast::Solver::totalRem(g.cnt);
        if (useMicroEG && remAll <= 4) {
            // Solve exact endgame leaf in <0.1ms with ZERO NN evals!
            int c[5][10]; memcpy(c, g.cnt, sizeof c);
            eg.newSearch(20000ULL, 0.0);
            uint64_t h = eg_fast::Solver::hashOf(g, c);
            double v = eg.search(g, c, nextP, passes, h, dm0, -1.0, 1.0);
            if (!eg.aborted) {
                ChanceLeaf cl{};
                cl.mult = 1; cl.terminal = true;
                cl.termVal = (nextP == rootP) ? v : -v;
                out.push_back(cl);
                return 1;
            }
        }

        int a = rules::colA(nextP);
        int tot = 0;
        for (int X = a; X <= a + 1; X++)
            for (int v = 1; v <= 9; v++) tot += g.cnt[X][v];

        if (tot == 0) {
            // nextP passes!
            if (passes + 1 >= 2) return 0; // exact draw
            return buildChanceLeaves(g, nextP ^ 1, rootP, passes + 1, dm0, out, jobs, useMicroEG);
        }

        int sign = (nextP == rootP) ? +1 : -1;
        for (int X = a; X <= a + 1; X++) {
            for (int v = 9; v >= 1; v--) {
                int n = g.cnt[X][v];
                if (!n) continue;
                ChanceLeaf cl{};
                cl.col = X; cl.val = v; cl.mult = n;
                cl.drawer = nextP; cl.signForRoot = sign;
                cl.gsAfterDraw = g;
                cl.gsAfterDraw.cnt[X][v]--;

                cl.nl = genMoves(cl.gsAfterDraw, v, cl.legal);
                if (cl.nl == 0) {
                    // Discard + pass
                    if (passes + 1 >= 2) {
                        cl.terminal = true; cl.termVal = 0.0;
                    } else {
                        // Rare: opponent gets to draw next; approximate cleanly via exact check or neutral
                        int dm2 = rules::deadMask(cl.gsAfterDraw, cl.gsAfterDraw.cnt, 0, 0, dm0);
                        if (dm2 == 3) { cl.terminal = true; cl.termVal = 0.0; }
                        else {
                            // Evaluate opponent's immediate win prob after discard
                            double ow = oppWinProb(cl.gsAfterDraw, nextP ^ 1);
                            cl.terminal = true;
                            cl.termVal = sign * (-ow); // conservative exact immediate threat
                        }
                    }
                    out.push_back(cl);
                    continue;
                }

                // Check immediate win for drawer
                bool immWin = false;
                for (int j = 0; j < cl.nl; j++) {
                    if (findWin(cl.gsAfterDraw, cl.legal[j], X)) { immWin = true; break; }
                }
                if (immWin) {
                    cl.terminal = true;
                    cl.termVal = (double)sign; // +1 for drawer
                    out.push_back(cl);
                    continue;
                }

                // Check deadMask with card in hand
                cl.deadMask = rules::deadMask(cl.gsAfterDraw, cl.gsAfterDraw.cnt, X, v, dm0);
                if (cl.deadMask == 3) {
                    cl.terminal = true; cl.termVal = 0.0;
                    out.push_back(cl);
                    continue;
                }

                // Check forcedLossAll (drawer loses no matter what)
                if (cl.nl <= 12 && rules::forcedLossAll(cl.gsAfterDraw, cl.gsAfterDraw.cnt, nextP, cl.legal, cl.nl, X, v)) {
                    cl.terminal = true;
                    cl.termVal = (double)(-sign);
                    out.push_back(cl);
                    continue;
                }

                // Queue for batched NN eval
                cl.terminal = false;
                cl.key = rules::nnKey(cl.gsAfterDraw, nextP, X, v);
                if (cache.find(cl.key) == nullptr) {
                    EvalJob jb;
                    jb.gs = cl.gsAfterDraw;
                    jb.player = nextP; jb.cc = X; jb.cv = v;
                    jb.nl = cl.nl;
                    memcpy(jb.legal, cl.legal, sizeof(int) * cl.nl);
                    jb.key = cl.key;
                    jobs.push_back(jb);
                }
                out.push_back(cl);
            }
        }
        return tot;
    }

    // Score chance leaves from cache (all non-terminal leaves must be in cache!)
    double scoreChanceLeaves(const std::vector<ChanceLeaf>& leaves, int tot) {
        if (tot <= 0) return 0.0;
        double sum = 0.0;
        for (const auto& cl : leaves) {
            double r = 0.0;
            if (cl.terminal) {
                r = cl.termVal;
            } else {
                const auto* ce = cache.find(cl.key);
                double v = ce ? (double)ce->val : 0.0;
                v = clampDead(v, cl.deadMask, cl.drawer);
                r = cl.signForRoot * v;
            }
            sum += cl.mult * r;
        }
        return sum / tot;
    }

    // Select up to `maxR` opponent replies for a non-terminal D1 leaf (policy top + defensive/threat reply)
    static int selectOppReplies(const ChanceLeaf& cl, const NNCacheEntry* ce, int maxR, int* outReplies) {
        int nr = 0;
        if (ce) {
            for (int i = 0; i < ce->topN && nr < maxR; i++) {
                outReplies[nr++] = ce->topCells[i];
            }
        } else {
            for (int i = 0; i < cl.nl && nr < maxR; i++) outReplies[nr++] = cl.legal[i];
        }
        // Tactical check: if root player has an immediate winning threat on the board,
        // ensure opponent's safest defensive move is included in the reply list!
        if (cl.nl > nr && maxR >= 2) {
            double baseRisk = oppWinProb(cl.gsAfterDraw, cl.drawer ^ 1);
            if (baseRisk > 0.04) {
                double bestRisk = 2.0;
                int bestSafe = -1;
                for (int i = 0; i < cl.nl; i++) {
                    GS g3 = cl.gsAfterDraw;
                    applyMove(g3, cl.legal[i], cl.col, cl.val);
                    double r = oppWinProb(g3, cl.drawer ^ 1);
                    if (r < bestRisk - 1e-9) { bestRisk = r; bestSafe = cl.legal[i]; }
                }
                if (bestSafe >= 0 && bestRisk < baseRisk - 1e-9) {
                    bool present = false;
                    for (int i = 0; i < nr; i++) if (outReplies[i] == bestSafe) present = true;
                    if (!present) {
                        if (nr < maxR) outReplies[nr++] = bestSafe;
                        else outReplies[maxR - 1] = bestSafe;
                    }
                }
            }
        }
        return nr;
    }

    /* ============ GREEDY MOVE ============ */
    MoveStats greedyMove(const GS& rootGS, int player, int cc, int cv) {
        auto t0 = std::chrono::steady_clock::now();
        MoveStats st;
        int legal[MAXMV]; int nl = genMoves(rootGS, cv, legal);
        if (nl == 0) { st.move = -1; return st; }
        for (int i = 0; i < nl; i++) {
            if (findWin(rootGS, legal[i], cc)) { st.move = legal[i]; st.bestQ = 1.0; return st; }
        }
        if (nl == 1) { st.move = legal[0]; return st; }
        float planes[9 * NCELL], deck[36], pol[NCELL], val = 0.f;
        nn_cpu::encode_into(planes, deck, rootGS, player, cc, cv, legal, nl);
        nn->eval1(planes, deck, pol, val);
        st.move = argmaxLegal(pol, legal, nl);
        st.ptop = st.move;
        st.bestQ = val;
        st.nnEvals = 1;
        st.ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0;
        return st;
    }

    /* ============ GRANDMASTER HYBRID MOVE (`gm`) ============ */
    MoveStats gmMove(const GS& rootGS, int player, int cc, int cv, const EngCfg& cfg) {
        auto tStart = std::chrono::steady_clock::now();
        auto elapsedMs = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count() * 1000.0;
        };

        MoveStats st;
        int legal[MAXMV]; int nl = genMoves(rootGS, cv, legal);
        if (nl == 0) { st.move = -1; return st; }
        for (int i = 0; i < nl; i++) {
            if (findWin(rootGS, legal[i], cc)) {
                st.move = legal[i]; st.bestQ = 1.0; st.solvedExact = true; st.depthReached = 99;
                st.ms = elapsedMs();
                return st;
            }
        }
        if (nl == 1) {
            st.move = legal[0]; st.ms = elapsedMs();
            return st;
        }

        int dead0 = rules::deadMask(rootGS, rootGS.cnt, cc, cv, 0);
        if (dead0 == 3) {
            // Both players dead -> exact draw regardless of move
            st.move = legal[0]; st.bestQ = 0.0; st.solvedExact = true; st.depthReached = 99;
            st.ms = elapsedMs();
            return st;
        }

        // Step 1: Root NN eval (policy priors + root value)
        cache.clear();
        float rP[9 * NCELL], rD[36], rPol[NCELL], rVal = 0.f;
        nn_cpu::encode_into(rP, rD, rootGS, player, cc, cv, legal, nl);
        nn->eval1(rP, rD, rPol, rVal);
        st.nnEvals = 1;

        // Sort legal moves by policy logit descending
        std::vector<int> ord(nl);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return rPol[legal[a]] > rPol[legal[b]]; });
        int ordLegal[MAXMV];
        float mxLogit = rPol[legal[ord[0]]];
        double sumExp = 0.0;
        for (int i = 0; i < nl; i++) {
            ordLegal[i] = legal[ord[i]];
            sumExp += exp((double)rPol[ordLegal[i]] - mxLogit);
        }
        st.ptop = ordLegal[0];

        // Compute log-priors + exact oppWinProb + check forcedWin2 for all legal moves
        std::vector<double> risk(nl), logP(nl);
        double minRisk = 2.0;
        for (int i = 0; i < nl; i++) {
            int cell = ordLegal[i];
            logP[i] = ((double)rPol[cell] - mxLogit) - log(sumExp);
            GS g2 = rootGS;
            applyMove(g2, cell, cc, cv);
            risk[i] = oppWinProb(g2, player ^ 1);
            if (risk[i] < minRisk) minRisk = risk[i];
            if (risk[i] < 1e-9 && rules::forcedWin2(g2, rootGS.cnt, player)) {
                // Proven 100% forced win in 2 plies!
                st.move = cell; st.bestQ = 1.0; st.solvedExact = true; st.depthReached = 99;
                st.overridden = (cell != st.ptop);
                st.ms = elapsedMs();
                return st;
            }
        }

        // Step 2: Time-bounded exact endgame solver!
        int remCards = eg_fast::Solver::totalRem(rootGS.cnt);
        int egThresh = cfg.egRem;
        if (dead0 != 0) egThresh += 2;
        else if (rootGS.nocc >= 30) egThresh += 1;
        double egBudgetSec = (cfg.evalCap > 0) ? 0.35 : std::min(0.45, (cfg.ms * 0.35) / 1000.0);
        if (cfg.useEG && remCards <= egThresh && egBudgetSec >= 0.015) {
            int bm = -1; double bv = 0.0;
            uint64_t nodeCap = (cfg.ms >= 1000.0 || cfg.evalCap >= 500) ? 2500000ULL : 400000ULL;
            if (eg.solveBestMove(rootGS, rootGS.cnt, player, cc, cv, ordLegal, nl, bm, bv, nodeCap, egBudgetSec)) {
                st.move = bm; st.bestQ = bv; st.solvedExact = true; st.depthReached = 99;
                st.overridden = (bm != st.ptop);
                st.ms = elapsedMs();
                return st;
            }
        }

        // Check budget helper
        auto budgetLeft = [&]() -> bool {
            if (cfg.evalCap > 0) return st.nnEvals < cfg.evalCap;
            return elapsedMs() < cfg.ms * 0.90;
        };
        auto availEvalsEst = [&]() -> int {
            if (cfg.evalCap > 0) return std::max(0, cfg.evalCap - st.nnEvals);
            double remMs = std::max(0.0, cfg.ms * 0.88 - elapsedMs());
            return (int)(remMs * std::max(0.05, nn->emaEvalsPerMs));
        };

        // Count distinct opponent card types remaining
        int oppA = rules::colA(player ^ 1), nOppTypes = 0;
        for (int X = oppA; X <= oppA + 1; X++)
            for (int v = 1; v <= 9; v++) if (rootGS.cnt[X][v] > 0) nOppTypes++;
        int estPerCand = std::max(1, nOppTypes);

        // Step 3: Build D1 candidate set C
        int K1 = cfg.forceK1;
        if (K1 <= 0) {
            if (cfg.evalCap > 0) K1 = std::min(12, std::max(2, cfg.evalCap / std::max(12, estPerCand * 2)));
            else if (cfg.ms <= 80.0) K1 = 3;
            else if (cfg.ms <= 300.0) K1 = 6;
            else if (cfg.ms <= 1000.0) K1 = 8;
            else if (cfg.ms <= 3000.0) K1 = 9;
            else K1 = 12;
        }
        // Adapt K1 if very tight budget so D1 completes cleanly within budget!
        int av0 = availEvalsEst();
        if (av0 < K1 * estPerCand && cfg.forceK1 <= 0) {
            K1 = std::max(2, av0 / std::max(1, estPerCand));
        }

        std::vector<int> cands; // indices into ordLegal[]
        for (int i = 0; i < nl && (int)cands.size() < K1; i++) {
            if (risk[i] >= 1.0 - 1e-9 && minRisk < 1.0 - 1e-9) continue; // skip guaranteed instant loss!
            cands.push_back(i);
        }
        if (cands.empty()) cands.push_back(0);

        // Add up to 2 safest defensive moves (lower oppWinProb than cand 0)
        if (cands.size() < (size_t)nl && risk[cands[0]] > minRisk + 1e-9) {
            std::vector<int> byRisk(nl);
            std::iota(byRisk.begin(), byRisk.end(), 0);
            std::sort(byRisk.begin(), byRisk.end(), [&](int a, int b) {
                if (fabs(risk[a] - risk[b]) > 1e-9) return risk[a] < risk[b];
                return a < b;
            });
            int added = 0;
            for (int idx : byRisk) {
                if (added >= 2) break;
                if (risk[idx] >= risk[cands[0]] - 1e-9) break;
                if (std::find(cands.begin(), cands.end(), idx) == cands.end()) {
                    cands.push_back(idx);
                    added++;
                }
            }
        }

        // Add up to 1 sharp threat move (creates own winning cells) if budget allows
        if ((cfg.ms >= 400.0 || cfg.evalCap >= 180) && cands.size() < (size_t)nl) {
            double bestMyWin = 0.0;
            int bestThreat = -1;
            for (int i = 0; i < std::min(nl, 18); i++) {
                if (risk[i] > 0.35) continue;
                if (std::find(cands.begin(), cands.end(), i) != cands.end()) continue;
                GS g2 = rootGS;
                applyMove(g2, ordLegal[i], cc, cv);
                double mw = oppWinProb(g2, player); // probability my own next draw wins!
                if (mw > bestMyWin + 1e-9) { bestMyWin = mw; bestThreat = i; }
            }
            if (bestThreat >= 0 && bestMyWin >= 0.08) cands.push_back(bestThreat);
        }

        const int C = (int)cands.size();
        std::vector<GS> afterGS(C);
        std::vector<std::vector<ChanceLeaf>> d1Leaves(C);
        std::vector<int> d1Tot(C, 0);
        std::vector<EvalJob> d1Jobs;
        d1Jobs.reserve((size_t)C * 18);

        for (int ci = 0; ci < C; ci++) {
            afterGS[ci] = rootGS;
            applyMove(afterGS[ci], ordLegal[cands[ci]], cc, cv);
            d1Tot[ci] = buildChanceLeaves(afterGS[ci], player ^ 1, player, 0, dead0,
                                          d1Leaves[ci], d1Jobs, cfg.useEG);
        }

        // ONE batched 4-thread NN forward pass for ALL D1 leaves!
        st.nnEvals += runBatchJobs(d1Jobs);
        st.depthReached = 1;

        std::vector<double> Q1(C, 0.0);
        for (int ci = 0; ci < C; ci++) {
            Q1[ci] = scoreChanceLeaves(d1Leaves[ci], d1Tot[ci]);
        }

        auto pickBest = [&](const std::vector<int>& idxs, const std::vector<double>& Qs) -> int {
            int bi = idxs[0];
            double bsc = Qs[0] + cfg.priorW * logP[cands[idxs[0]]];
            for (size_t k = 1; k < idxs.size(); k++) {
                double sc = Qs[k] + cfg.priorW * logP[cands[idxs[k]]];
                if (sc > bsc) { bsc = sc; bi = idxs[k]; }
            }
            return bi;
        };

        // Rank D1 candidates by Q1 + tiny prior tie-break
        std::vector<int> d1Order(C);
        std::iota(d1Order.begin(), d1Order.end(), 0);
        std::sort(d1Order.begin(), d1Order.end(), [&](int a, int b) {
            return (Q1[a] + cfg.priorW * logP[cands[a]]) > (Q1[b] + cfg.priorW * logP[cands[b]]);
        });

        int bestCi = d1Order[0];
        double bestQ = Q1[bestCi];

        // Step 4: Lockstep Card-by-Card Depth-2 Chance-Exact Expectimax (`D2`)!
        // Only run if !capD1, C >= 2, and enough remaining budget to make meaningful D2 progress.
        int remEst = availEvalsEst();
        int myA = rules::colA(player), nMyTypes = 0;
        for (int X = myA; X <= myA + 1; X++)
            for (int v = 1; v <= 9; v++) if (rootGS.cnt[X][v] > 0) nMyTypes++;
        int estPerD2Leaf = std::max(2, nMyTypes);

        if (!cfg.capD1 && C >= 2 && budgetLeft() && remEst >= 2 * estPerD2Leaf) {
            // Select finalist set F of top contenders from D1
            int maxF = cfg.forceF;
            if (maxF <= 0) {
                if (cfg.evalCap > 0) {
                    if (cfg.evalCap >= 2500) maxF = 5;
                    else if (cfg.evalCap >= 600) maxF = 3;
                    else maxF = 2;
                } else {
                    if (cfg.ms >= 5000.0) maxF = 5;
                    else if (cfg.ms >= 1200.0) maxF = 3;
                    else maxF = 2;
                }
            }
            maxF = std::min(maxF, C);
            std::vector<int> F;
            F.push_back(d1Order[0]);
            double qTop = Q1[d1Order[0]];
            double margin = (cfg.ms >= 4000.0 || cfg.evalCap >= 2000) ? 0.30 : 0.22;
            for (int r = 1; r < C && (int)F.size() < maxF; r++) {
                int ci = d1Order[r];
                // Always include at least top-2 contenders; include more if within margin
                if (F.size() < 2 || (qTop - Q1[ci]) <= margin) {
                    F.push_back(ci);
                }
            }

            const int NF = (int)F.size();
            // Build common ordered list of opponent card keys (col*16+val) sorted by multiplicity desc, rank desc!
            // Every contender ci in F will expand the EXACT SAME opponent card types in lockstep -> ZERO BIAS!
            struct CardSpec { int col, val, mult; };
            std::vector<CardSpec> oppCards;
            for (int X = oppA; X <= oppA + 1; X++) {
                for (int v = 9; v >= 1; v--) {
                    if (rootGS.cnt[X][v] > 0) oppCards.push_back({X, v, rootGS.cnt[X][v]});
                }
            }
            std::sort(oppCards.begin(), oppCards.end(), [](const CardSpec& a, const CardSpec& b) {
                if (a.mult != b.mult) return a.mult > b.mult;
                return a.val > b.val;
            });

            // Per (fi, cardIdx): track current best opponent reply value (from root's perspective = min over opp replies!)
            // Initialize from D1 leaf values!
            const int NC = (int)oppCards.size();
            std::vector<std::vector<int>> leafMap(NF, std::vector<int>(NC, -1));
            std::vector<std::vector<double>> curCardVal(NF, std::vector<double>(NC, 0.0));
            std::vector<std::vector<bool>> cardDoneD2(NF, std::vector<bool>(NC, false));
            std::vector<std::vector<int>> oppRepCnt(NF, std::vector<int>(NC, 0));
            std::vector<std::vector<std::array<int, 4>>> oppReplies(NF, std::vector<std::array<int, 4>>(NC));
            std::vector<std::vector<double>> bestOppValSoFar(NF, std::vector<double>(NC, 2.0)); // root wants max, opp minimizes root val!

            for (int fi = 0; fi < NF; fi++) {
                int ci = F[fi];
                for (size_t li = 0; li < d1Leaves[ci].size(); li++) {
                    const auto& cl = d1Leaves[ci][li];
                    if (cl.drawer != (player ^ 1)) continue;
                    for (int k = 0; k < NC; k++) {
                        if (oppCards[k].col == cl.col && oppCards[k].val == cl.val) {
                            leafMap[fi][k] = (int)li;
                            if (cl.terminal) {
                                curCardVal[fi][k] = cl.termVal;
                                cardDoneD2[fi][k] = true;
                            } else {
                                const auto* ce = cache.find(cl.key);
                                double v = ce ? (double)ce->val : 0.0;
                                v = clampDead(v, cl.deadMask, cl.drawer);
                                curCardVal[fi][k] = cl.signForRoot * v;
                                int reps[4];
                                int nr = selectOppReplies(cl, ce, std::min(4, cfg.maxB), reps);
                                oppRepCnt[fi][k] = nr;
                                for (int r = 0; r < nr; r++) oppReplies[fi][k][r] = reps[r];
                            }
                            break;
                        }
                    }
                }
            }

            // Iterative breadth widening:
            //   pass b = 0: opponent's #1 reply (gives exact D1.5 / 2-ply with greedy opp)
            //   pass b = 1: opponent's #2 reply (exact 2-ply minimax over top-2 opp replies!)
            //   pass b = 2: opponent's #3 reply (exact 2-ply minimax over top-3 opp replies!)
            // Within each pass b, process opponent cards in small lockstep chunks across ALL fi in F!
            int completedCardsP0 = 0;
            int maxPass = std::min(3, std::max(1, cfg.maxB));

            for (int bPass = 0; bPass < maxPass && budgetLeft(); bPass++) {
                // Chunk size: process 2–3 cards per batch to fill 4-worker GPU/CPU pool (~40-80 pos/batch)
                // while staying strictly responsive to the time budget!
                int cardsPerChunk = std::max(1, std::min(4, 48 / std::max(1, NF * estPerD2Leaf)));
                for (int k0 = 0; k0 < NC && budgetLeft(); k0 += cardsPerChunk) {
                    int k1 = std::min(NC, k0 + cardsPerChunk);
                    // Build all D2 leaves for (fi in 0..NF-1, k in k0..k1-1, reply bPass)
                    struct PendingD2 {
                        int fi, k;
                        int tot;
                        std::vector<ChanceLeaf> leaves;
                    };
                    std::vector<PendingD2> pending;
                    std::vector<EvalJob> jobs;
                    pending.reserve((size_t)NF * (k1 - k0));
                    jobs.reserve((size_t)NF * (k1 - k0) * 16);

                    for (int k = k0; k < k1; k++) {
                        for (int fi = 0; fi < NF; fi++) {
                            int li = leafMap[fi][k];
                            if (li < 0 || cardDoneD2[fi][k]) continue;
                            if (bPass >= oppRepCnt[fi][k]) continue;
                            const auto& cl = d1Leaves[F[fi]][li];
                            int repCell = oppReplies[fi][k][bPass];
                            GS g3 = cl.gsAfterDraw;
                            applyMove(g3, repCell, cl.col, cl.val);
                            PendingD2 pd;
                            pd.fi = fi; pd.k = k;
                            pd.tot = buildChanceLeaves(g3, player, player, 0, cl.deadMask,
                                                       pd.leaves, jobs, cfg.useEG);
                            pending.push_back(std::move(pd));
                        }
                    }

                    // Check if executing this chunk would massively overshoot fixed evalCap
                    if (cfg.evalCap > 0 && st.nnEvals + (int)jobs.size() > cfg.evalCap + 24 && completedCardsP0 > 0) {
                        goto finish_d2;
                    }

                    st.nnEvals += runBatchJobs(jobs);

                    // Back up exact minimax values (opponent minimizes root's value!)
                    for (const auto& pd : pending) {
                        double valForRoot = scoreChanceLeaves(pd.leaves, pd.tot);
                        if (bPass == 0) {
                            bestOppValSoFar[pd.fi][pd.k] = valForRoot;
                            curCardVal[pd.fi][pd.k] = valForRoot;
                        } else {
                            if (valForRoot < bestOppValSoFar[pd.fi][pd.k]) {
                                bestOppValSoFar[pd.fi][pd.k] = valForRoot;
                                curCardVal[pd.fi][pd.k] = valForRoot;
                            }
                        }
                    }
                    if (bPass == 0) completedCardsP0 = k1;
                }
                if (bPass == 0) st.depthReached = 2;
                else st.depthReached = 2 + bPass;
            }
            finish_d2:;

            // Recompute exact finalist Q2 values (every fi in F expanded the EXACT SAME cards -> zero bias!)
            if (completedCardsP0 > 0) {
                std::vector<double> Q2(NF, 0.0);
                for (int fi = 0; fi < NF; fi++) {
                    int ci = F[fi];
                    if (d1Tot[ci] <= 0) { Q2[fi] = 0.0; continue; }
                    // If opp had 0 cards (passed), keep Q1[ci]
                    bool oppActed = false;
                    double sum = 0.0;
                    for (int k = 0; k < NC; k++) {
                        if (leafMap[fi][k] >= 0) {
                            oppActed = true;
                            sum += oppCards[k].mult * curCardVal[fi][k];
                        }
                    }
                    Q2[fi] = oppActed ? (sum / d1Tot[ci]) : Q1[ci];
                }
                bestCi = pickBest(F, Q2);
                for (int fi = 0; fi < NF; fi++) if (F[fi] == bestCi) bestQ = Q2[fi];
            }
        }

        // Apply override margin discipline against cand0 (policy top move, if present at cands[0]==0)
        if (cfg.ovrMargin > 0.0 && bestCi != 0 && cands[0] == 0) {
            double q0 = Q1[0];
            // If D2 ran, compare on Q2 if both are in F!
            if (bestQ < q0 + cfg.ovrMargin && risk[cands[0]] <= risk[cands[bestCi]] + 1e-9) {
                bestCi = 0;
                bestQ = q0;
            }
        }

        st.move = ordLegal[cands[bestCi]];
        st.bestQ = bestQ;
        st.overridden = (st.move != st.ptop);
        st.ms = elapsedMs();
        return st;
    }

    /* ============ BATCHED CHANCE-EXACT PUCT-MCTS (`puct`) ============ */
    // Clean, fair implementation of NN-guided PUCT with exact chance-node expectation backup
    // for scientific head-to-head comparison against `gm`!
    struct PNode {
        GS gs;
        int player, cc, cv, dead;
        int nA = 0;
        int aCell[MAXMV];
        float P[MAXMV];
        int N[MAXMV];
        double W[MAXMV];
        int Ntot = 0;
        bool expanded = false;
        double vInit = 0.0;
        // Per action: exact chance children (at most 18 opp cards)
        struct ChanceEdge {
            int col, val, mult;
            bool terminal;
            double termVal;
            int childIdx; // -1 if not yet created
        };
        std::vector<std::vector<ChanceEdge>> ch;
        std::vector<int> chTot;
    };

    MoveStats puctMove(const GS& rootGS, int player, int cc, int cv, const EngCfg& cfg) {
        auto tStart = std::chrono::steady_clock::now();
        auto elapsedMs = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count() * 1000.0;
        };

        MoveStats st;
        int legal[MAXMV]; int nl = genMoves(rootGS, cv, legal);
        if (nl == 0) { st.move = -1; return st; }
        for (int i = 0; i < nl; i++) {
            if (findWin(rootGS, legal[i], cc)) { st.move = legal[i]; st.bestQ = 1.0; st.ms = elapsedMs(); return st; }
        }
        if (nl == 1) { st.move = legal[0]; st.ms = elapsedMs(); return st; }

        int dead0 = rules::deadMask(rootGS, rootGS.cnt, cc, cv, 0);
        if (dead0 == 3) { st.move = legal[0]; st.bestQ = 0.0; st.ms = elapsedMs(); return st; }

        cache.clear();
        std::vector<PNode> pool;
        pool.reserve(4096);

        auto expandBatch = [&](const std::vector<int>& nidxs) {
            std::vector<EvalJob> jobs;
            jobs.reserve(nidxs.size());
            std::vector<uint64_t> keys(nidxs.size());
            for (size_t i = 0; i < nidxs.size(); i++) {
                auto& nd = pool[nidxs[i]];
                int lm[MAXMV]; int n = genMoves(nd.gs, nd.cv, lm);
                keys[i] = rules::nnKey(nd.gs, nd.player, nd.cc, nd.cv);
                if (cache.find(keys[i]) == nullptr) {
                    EvalJob jb;
                    jb.gs = nd.gs; jb.player = nd.player; jb.cc = nd.cc; jb.cv = nd.cv;
                    jb.nl = n; memcpy(jb.legal, lm, sizeof(int) * n); jb.key = keys[i];
                    jobs.push_back(jb);
                }
            }
            st.nnEvals += runBatchJobs(jobs);
            for (size_t i = 0; i < nidxs.size(); i++) {
                auto& nd = pool[nidxs[i]];
                if (nd.expanded) continue;
                int lm[MAXMV]; int n = genMoves(nd.gs, nd.cv, lm);
                const auto* ce = cache.find(keys[i]);
                nd.vInit = clampDead(ce ? (double)ce->val : 0.0, nd.dead, nd.player);
                nd.expanded = true;
                nd.nA = 0;
                if (ce && ce->topN > 0) {
                    // Use top-6 cached moves (plus any extra up to 6)
                    float psum = 0.f;
                    for (int k = 0; k < ce->topN; k++) {
                        nd.aCell[k] = ce->topCells[k];
                        nd.P[k] = ce->topProbs[k];
                        nd.N[k] = 0; nd.W[k] = 0.0;
                        psum += nd.P[k];
                    }
                    nd.nA = ce->topN;
                    if (psum > 0) for (int k = 0; k < nd.nA; k++) nd.P[k] /= psum;
                } else {
                    nd.nA = std::min(n, 6);
                    for (int k = 0; k < nd.nA; k++) {
                        nd.aCell[k] = lm[k]; nd.P[k] = 1.f / nd.nA; nd.N[k] = 0; nd.W[k] = 0.0;
                    }
                }
                nd.ch.resize(nd.nA);
                nd.chTot.assign(nd.nA, -1);
            }
        };

        PNode root;
        root.gs = rootGS; root.player = player; root.cc = cc; root.cv = cv; root.dead = dead0;
        pool.push_back(std::move(root));
        expandBatch({0});
        st.ptop = pool[0].aCell[0];

        // Also run exact endgame if enabled and small
        int remCards = eg_fast::Solver::totalRem(rootGS.cnt);
        if (cfg.useEG && remCards <= cfg.egRem && cfg.ms >= 30.0) {
            int ordLegal[MAXMV];
            int k = 0;
            for (int i = 0; i < pool[0].nA; i++) ordLegal[k++] = pool[0].aCell[i];
            for (int i = 0; i < nl; i++) {
                bool f = false; for (int j = 0; j < k; j++) if (ordLegal[j] == legal[i]) f = true;
                if (!f) ordLegal[k++] = legal[i];
            }
            int bm = -1; double bv = 0.0;
            if (eg.solveBestMove(rootGS, rootGS.cnt, player, cc, cv, ordLegal, nl, bm, bv, 1500000ULL, std::min(0.4, cfg.ms * 0.35 / 1000.0))) {
                st.move = bm; st.bestQ = bv; st.solvedExact = true; st.depthReached = 99;
                st.overridden = (bm != st.ptop); st.ms = elapsedMs(); return st;
            }
        }

        RNG rng{splitmix64((uint64_t)cc * 131 + (uint64_t)cv * 17 + (uint64_t)rootGS.nocc * 997) | 1};
        const double C_PUCT = 1.5;
        const int BATCH = 16;

        while (elapsedMs() < cfg.ms * 0.90 && (cfg.evalCap <= 0 || st.nnEvals < cfg.evalCap)) {
            struct SimPath {
                std::vector<std::pair<int, int>> steps; // (nodeIdx, actIdx)
                int leafNode = -1;
                int leafPlayer = 0;
                double termVal = 0.0;
                bool isTerm = false;
            };
            std::vector<SimPath> sims(BATCH);
            std::vector<int> toExpand;
            toExpand.reserve(BATCH);

            for (int s = 0; s < BATCH; s++) {
                int cur = 0;
                auto& sp = sims[s];
                for (int depth = 0; depth < 40; depth++) {
                    auto& nd = pool[cur];
                    if (!nd.expanded) {
                        sp.leafNode = cur; sp.leafPlayer = nd.player; sp.isTerm = false;
                        toExpand.push_back(cur);
                        break;
                    }
                    if (nd.nA == 0) {
                        sp.isTerm = true; sp.termVal = 0.0; sp.leafPlayer = nd.player;
                        break;
                    }
                    // Select action via PUCT with virtual loss
                    double sq = sqrt((double)nd.Ntot + 1.0);
                    int ba = 0; double bestU = -1e30;
                    for (int a = 0; a < nd.nA; a++) {
                        double q = nd.N[a] > 0 ? nd.W[a] / nd.N[a] : nd.vInit;
                        double u = q + C_PUCT * nd.P[a] * sq / (1.0 + nd.N[a]);
                        if (u > bestU) { bestU = u; ba = a; }
                    }
                    sp.steps.push_back({cur, ba});
                    // Apply virtual loss for batch diversity
                    nd.N[ba]++; nd.Ntot++; nd.W[ba] -= 0.15;

                    // Lazily build exact chance edges for (cur, ba)
                    if (nd.chTot[ba] < 0) {
                        GS g2 = nd.gs;
                        applyMove(g2, nd.aCell[ba], nd.cc, nd.cv);
                        int opp = nd.player ^ 1;
                        int aCol = rules::colA(opp), tot = 0;
                        for (int X = aCol; X <= aCol + 1; X++)
                            for (int v = 1; v <= 9; v++) tot += g2.cnt[X][v];
                        nd.chTot[ba] = tot;
                        if (tot > 0) {
                            for (int X = aCol; X <= aCol + 1; X++) {
                                for (int v = 1; v <= 9; v++) {
                                    int q = g2.cnt[X][v]; if (!q) continue;
                                    PNode::ChanceEdge ce{X, v, q, false, 0.0, -1};
                                    int lm[MAXMV]; int n = genMoves(g2, v, lm);
                                    if (n == 0) { ce.terminal = true; ce.termVal = 0.0; }
                                    else {
                                        for (int j = 0; j < n; j++) if (findWin(g2, lm[j], X)) { ce.terminal = true; ce.termVal = 1.0; break; }
                                    }
                                    nd.ch[ba].push_back(ce);
                                }
                            }
                        }
                    }

                    if (nd.chTot[ba] == 0) {
                        sp.isTerm = true; sp.termVal = 0.0; sp.leafPlayer = nd.player;
                        break;
                    }
                    // Sample chance edge proportionally to exact multiplicity
                    int r = rng_int(rng, nd.chTot[ba]);
                    int ei = 0;
                    for (size_t i = 0; i < nd.ch[ba].size(); i++) {
                        r -= nd.ch[ba][i].mult;
                        if (r < 0) { ei = (int)i; break; }
                    }
                    auto& edge = nd.ch[ba][ei];
                    if (edge.terminal) {
                        sp.isTerm = true; sp.termVal = edge.termVal; sp.leafPlayer = nd.player ^ 1;
                        break;
                    }
                    if (edge.childIdx < 0) {
                        PNode child;
                        child.gs = nd.gs;
                        applyMove(child.gs, nd.aCell[ba], nd.cc, nd.cv);
                        child.gs.cnt[edge.col][edge.val]--;
                        child.player = nd.player ^ 1;
                        child.cc = edge.col; child.cv = edge.val;
                        child.dead = rules::deadMask(child.gs, child.gs.cnt, child.cc, child.cv, nd.dead);
                        if (child.dead == 3) {
                            edge.terminal = true; edge.termVal = 0.0;
                            sp.isTerm = true; sp.termVal = 0.0; sp.leafPlayer = child.player;
                            break;
                        }
                        int cid = (int)pool.size();
                        edge.childIdx = cid;
                        pool.push_back(std::move(child));
                    }
                    cur = edge.childIdx;
                }
            }

            if (!toExpand.empty()) expandBatch(toExpand);

            for (int s = 0; s < BATCH; s++) {
                auto& sp = sims[s];
                double lv = sp.isTerm ? sp.termVal : (sp.leafNode >= 0 ? pool[sp.leafNode].vInit : 0.0);
                int lp = sp.leafPlayer;
                for (auto& pr : sp.steps) {
                    auto& nd = pool[pr.first];
                    int a = pr.second;
                    nd.W[a] += 0.15; // undo virtual loss
                    nd.W[a] += (nd.player == lp) ? lv : -lv;
                }
            }
        }

        // Choose most-visited (or highest Q among high-visit) root move
        auto& rt = pool[0];
        int ba = 0;
        for (int a = 1; a < rt.nA; a++) {
            if (rt.N[a] > rt.N[ba] || (rt.N[a] == rt.N[ba] && rt.W[a] > rt.W[ba])) ba = a;
        }
        st.move = rt.aCell[ba];
        st.bestQ = rt.N[ba] > 0 ? rt.W[ba] / rt.N[ba] : rt.vInit;
        st.overridden = (st.move != st.ptop);
        st.depthReached = 2;
        st.ms = elapsedMs();
        return st;
    }

    /* ============ FAITHFUL CPU PORT OF `az/punto_arena_opt` (`rollopt:B:tK/D/F/C`) ============ */
    struct Fut { int8_t col[2][36], val[2][36]; int n[2]; };
    static void makeFuture(const GS& gs, Fut& F, RNG& r) {
        for (int p = 0; p < 2; p++) {
            int c0 = (p == 0) ? 1 : 3, c1 = c0 + 1, k = 0;
            for (int col : {c0, c1})
                for (int v = 1; v <= 9; v++)
                    for (int q = 0; q < gs.cnt[col][v]; q++) { F.col[p][k] = (int8_t)col; F.val[p][k] = (int8_t)v; k++; }
            F.n[p] = k;
            for (int i = k - 1; i > 0; i--) {
                int j = rng_int(r, i + 1);
                std::swap(F.col[p][i], F.col[p][j]);
                std::swap(F.val[p][i], F.val[p][j]);
            }
        }
    }
    struct Roll {
        GS gs; const Fut* F; int pos[2]; int cur, cc, cv, passes, rootP;
        int legal[MAXMV], nl; bool active; float out; int ci, fi;
        int steps = 0, dead = 0, wit[4] = {0, 0, 0, 0};
        uint64_t key = 0;
    };
    static int rollAdvance(Roll& R) {
        for (;;) {
            int p = R.cur;
            if (R.pos[p] >= R.F->n[p]) { R.passes++; if (R.passes >= 2) { R.out = 0.f; return 0; } R.cur ^= 1; continue; }
            int c = R.F->col[p][R.pos[p]], v = R.F->val[p][R.pos[p]]; R.pos[p]++;
            R.gs.cnt[c][v]--;
            R.nl = genMoves(R.gs, v, R.legal);
            if (R.nl == 0) { R.passes++; if (R.passes >= 2) { R.out = 0.f; return 0; } R.cur ^= 1; continue; }
            R.passes = 0; R.cc = c; R.cv = v;
            for (int i = 0; i < R.nl; i++) if (findWin(R.gs, R.legal[i], c)) { R.out = (p == R.rootP) ? 1.f : -1.f; return 0; }
            return 1;
        }
    }
    static int rollShortcut(Roll& R) {
        R.dead = rules::deadMask(R.gs, R.gs.cnt, R.cc, R.cv, R.dead, R.wit);
        if (R.dead == 3) { R.out = 0.f; return 1; }
        int q = R.cur ^ 1;
        if (R.pos[q] < R.F->n[q]) {
            int qc = R.F->col[q][R.pos[q]], qv = R.F->val[q][R.pos[q]];
            if (rules::forcedLossKnown(R.gs, R.legal, R.nl, R.cc, R.cv, qc, qv)) {
                R.out = (q == R.rootP) ? 1.f : -1.f; return 2;
            }
        }
        return 0;
    }

    MoveStats rolloptMove(const GS& rootGS, int player, int cc, int cv, const EngCfg& cfg) {
        auto tStart = std::chrono::steady_clock::now();
        auto elapsedMs = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count() * 1000.0;
        };
        MoveStats st;
        int legal[MAXMV]; int nl = genMoves(rootGS, cv, legal);
        if (nl == 0) { st.move = -1; return st; }
        if (nl == 1) { st.move = legal[0]; st.ms = elapsedMs(); return st; }
        for (int i = 0; i < nl; i++) if (findWin(rootGS, legal[i], cc)) { st.move = legal[i]; st.bestQ = 1.0; st.ms = elapsedMs(); return st; }

        cache.clear();
        float planes[9 * NCELL], deck[36], pol[NCELL], v0 = 0.f;
        nn_cpu::encode_into(planes, deck, rootGS, player, cc, cv, legal, nl);
        nn->eval1(planes, deck, pol, v0);
        st.nnEvals = 1;

        std::vector<int> order(nl);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return pol[legal[a]] > pol[legal[b]]; });
        std::vector<int> cands;
        for (int i = 0; i < nl && (int)cands.size() < cfg.rollM; i++) cands.push_back(legal[order[i]]);
        st.ptop = cands[0];

        std::vector<std::pair<double, int>> risk;
        for (int i = 0; i < nl; i++) { GS g = rootGS; applyMove(g, legal[i], cc, cv); risk.push_back({oppWinProb(g, player ^ 1), legal[i]}); }
        double r0 = 0; for (auto& x : risk) if (x.second == cands[0]) r0 = x.first;
        std::sort(risk.begin(), risk.end());
        for (int k = 0, added = 0; k < (int)risk.size() && added < 2; k++) {
            if (risk[k].first >= r0 - 1e-9) break;
            if (std::find(cands.begin(), cands.end(), risk[k].second) == cands.end()) { cands.push_back(risk[k].second); added++; }
        }

        const int C = (int)cands.size();
        int rounds = 0; for (int s = C; s > 2; s = (s + 2) / 2) rounds++;
        rounds += 1;

        // Deterministic posSeed matching punto_arena_opt
        uint64_t h = splitmix64(0x5EEDULL);
        h = splitmix64(h ^ (uint64_t)player); h = splitmix64(h ^ (uint64_t)cc); h = splitmix64(h ^ (uint64_t)cv);
        for (int cell = 0; cell < NCELL; cell++) if (rootGS.color[cell]) h = splitmix64(h ^ ((uint64_t)cell | ((uint64_t)rootGS.color[cell] << 8) | ((uint64_t)rootGS.value[cell] << 12)));
        for (int c = 1; c <= 4; c++) for (int v = 1; v <= 9; v++) h = splitmix64(h ^ ((uint64_t)(c * 16 + v) << 20) ^ (uint64_t)rootGS.cnt[c][v]);
        RNG rng{h ? h : 1};

        int rootDead = rules::deadMask(rootGS, rootGS.cnt, cc, cv, 0);
        std::vector<Fut> futs;
        futs.reserve(cfg.rollBudget + 64);
        std::vector<std::vector<float>> out(C, std::vector<float>(cfg.rollBudget + 64, 0.f));
        std::vector<int> alive(C);
        std::iota(alive.begin(), alive.end(), 0);
        int nf = 0; long used = 0;

        for (int rd = 0; rd < rounds; rd++) {
            int S = (int)alive.size();
            long left = cfg.rollBudget - used;
            int roundsLeft = rounds - rd;
            int per = (int)std::max<long>(1, left / ((long)roundsLeft * S));
            for (int k = 0; k < per; k++) { Fut F; makeFuture(rootGS, F, rng); futs.push_back(F); }

            std::vector<Roll> R;
            R.reserve((size_t)S * per);
            for (int s = 0; s < S; s++) {
                int ci = alive[s];
                for (int fi = nf; fi < nf + per; fi++) {
                    Roll r{};
                    r.gs = rootGS; applyMove(r.gs, cands[ci], cc, cv);
                    r.F = &futs[fi]; r.pos[0] = r.pos[1] = 0;
                    r.cur = player ^ 1; r.passes = 0; r.rootP = player;
                    r.ci = ci; r.fi = fi; r.dead = rootDead;
                    if (findWin(r.gs, cands[ci], cc)) { r.out = 1.f; r.active = false; }
                    else if (!rollAdvance(r)) r.active = false;
                    else if (rollShortcut(r)) r.active = false;
                    else r.active = true;
                    R.push_back(r);
                }
            }

            // Batched rollout execution with /C cache + /D + /F + /tK
            for (;;) {
                std::vector<EvalJob> jobs;
                std::vector<int> activeIdx;
                for (size_t i = 0; i < R.size(); i++) {
                    auto& r = R[i];
                    while (r.active) {
                        r.key = rules::nnKey(r.gs, r.cur, r.cc, r.cv);
                        const auto* ce = cache.find(r.key);
                        if (!ce) break;
                        // Cached step!
                        if (cfg.rollTrunc >= 0 && r.steps >= cfg.rollTrunc) {
                            r.out = (r.cur == r.rootP) ? ce->val : -ce->val;
                            r.active = false;
                            break;
                        }
                        applyMove(r.gs, ce->topCells[0], r.cc, r.cv);
                        r.cur ^= 1; r.steps++;
                        if (!rollAdvance(r) || rollShortcut(r)) { r.active = false; break; }
                    }
                    if (r.active) {
                        activeIdx.push_back((int)i);
                        EvalJob jb;
                        jb.gs = r.gs; jb.player = r.cur; jb.cc = r.cc; jb.cv = r.cv;
                        jb.nl = r.nl; memcpy(jb.legal, r.legal, sizeof(int) * r.nl);
                        jb.key = r.key;
                        jobs.push_back(jb);
                    }
                }
                if (activeIdx.empty()) break;
                st.nnEvals += runBatchJobs(jobs);
                for (int idx : activeIdx) {
                    auto& r = R[idx];
                    const auto* ce = cache.find(r.key);
                    if (!ce) { r.active = false; continue; }
                    if (cfg.rollTrunc >= 0 && r.steps >= cfg.rollTrunc) {
                        r.out = (r.cur == r.rootP) ? ce->val : -ce->val;
                        r.active = false;
                    } else {
                        applyMove(r.gs, ce->topCells[0], r.cc, r.cv);
                        r.cur ^= 1; r.steps++;
                        if (!rollAdvance(r) || rollShortcut(r)) r.active = false;
                    }
                }
            }

            for (auto& r : R) out[r.ci][r.fi] = r.out;
            nf += per; used += (long)per * S;
            if (S <= 2) continue;

            std::vector<std::pair<double, int>> m;
            for (int a : alive) { double s = 0; for (int f = 0; f < nf; f++) s += out[a][f]; m.push_back({s / nf, a}); }
            std::sort(m.begin(), m.end(), [](auto& x, auto& y) { return x.first > y.first; });
            int keep = (S + 1) / 2;
            std::vector<int> na;
            for (int k = 0; k < keep; k++) na.push_back(m[k].second);
            if (std::find(na.begin(), na.end(), 0) == na.end()) na.push_back(0);
            if ((int)na.size() > 2 && rd == rounds - 2) {
                int ch = -1; for (auto& x : m) if (x.second != 0) { ch = x.second; break; }
                na = {0, ch};
            }
            alive = na;
        }

        int bestA = -1; double bestM = -1e9;
        for (int a : alive) if (a != 0) {
            double s = 0; for (int f = 0; f < nf; f++) s += out[a][f];
            if (s / nf > bestM) { bestM = s / nf; bestA = a; }
        }
        int chosen = cands[0];
        if (bestA >= 0) {
            double s = 0, s2 = 0;
            for (int f = 0; f < nf; f++) { double d = out[bestA][f] - out[0][f]; s += d; s2 += d * d; }
            double dmean = s / nf, var = std::max(0.0, s2 / nf - dmean * dmean);
            double se = sqrt(var / std::max(1, nf - 1));
            if (nf >= 4 && dmean > cfg.rollZ * se && dmean > 0) chosen = cands[bestA];
        }
        st.move = chosen;
        st.overridden = (chosen != st.ptop);
        st.ms = elapsedMs();
        return st;
    }

    /* ============ GRANDMASTER RAO-BLACKWELLIZED STRATIFIED CRN ROLLOUT + EXACT TACTICAL & EG (`gmr`) ============ */
    static void makeStratifiedFuture(const GS& gs, int opp, int firstOppCol, int firstOppVal, Fut& F, RNG& r) {
        for (int p = 0; p < 2; p++) {
            int c0 = (p == 0) ? 1 : 3, c1 = c0 + 1, k = 0;
            bool placedFirst = (p != opp || firstOppCol == 0);
            if (!placedFirst) {
                F.col[p][k] = (int8_t)firstOppCol;
                F.val[p][k] = (int8_t)firstOppVal;
                k++;
            }
            for (int col : {c0, c1}) {
                for (int v = 1; v <= 9; v++) {
                    int q = gs.cnt[col][v];
                    if (!placedFirst && col == firstOppCol && v == firstOppVal && q > 0) {
                        q--; placedFirst = true;
                    }
                    for (int t = 0; t < q; t++) { F.col[p][k] = (int8_t)col; F.val[p][k] = (int8_t)v; k++; }
                }
            }
            F.n[p] = k;
            int startIdx = (p == opp && firstOppCol != 0) ? 1 : 0;
            for (int i = k - 1; i > startIdx; i--) {
                int j = startIdx + rng_int(r, i - startIdx + 1);
                std::swap(F.col[p][i], F.col[p][j]);
                std::swap(F.val[p][i], F.val[p][j]);
            }
        }
    }

    MoveStats gmrMove(const GS& rootGS, int player, int cc, int cv, const EngCfg& cfg) {
        auto tStart = std::chrono::steady_clock::now();
        auto elapsedMs = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count() * 1000.0;
        };
        MoveStats st;
        int legal[MAXMV]; int nl = genMoves(rootGS, cv, legal);
        if (nl == 0) { st.move = -1; return st; }
        for (int i = 0; i < nl; i++) {
            if (findWin(rootGS, legal[i], cc)) {
                st.move = legal[i]; st.bestQ = 1.0; st.solvedExact = true; st.depthReached = 99;
                st.ms = elapsedMs(); return st;
            }
        }
        if (nl == 1) { st.move = legal[0]; st.ms = elapsedMs(); return st; }

        int dead0 = rules::deadMask(rootGS, rootGS.cnt, cc, cv, 0);
        if (dead0 == 3) {
            st.move = legal[0]; st.bestQ = 0.0; st.solvedExact = true; st.depthReached = 99;
            st.ms = elapsedMs(); return st;
        }

        // Step 1: Root NN eval
        cache.clear();
        float planes[9 * NCELL], deck[36], pol[NCELL], v0 = 0.f;
        nn_cpu::encode_into(planes, deck, rootGS, player, cc, cv, legal, nl);
        nn->eval1(planes, deck, pol, v0);
        st.nnEvals = 1;

        std::vector<int> order(nl);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return pol[legal[a]] > pol[legal[b]]; });
        int ordLegal[MAXMV];
        for (int i = 0; i < nl; i++) ordLegal[i] = legal[order[i]];
        st.ptop = ordLegal[0];

        // Exact 1-ply oppWinProb + 2-ply forcedWin2 across all legal moves
        std::vector<double> risk(nl);
        double minRisk = 2.0;
        for (int i = 0; i < nl; i++) {
            GS g2 = rootGS; applyMove(g2, ordLegal[i], cc, cv);
            risk[i] = oppWinProb(g2, player ^ 1);
            if (risk[i] < minRisk) minRisk = risk[i];
            if (risk[i] < 1e-9 && rules::forcedWin2(g2, rootGS.cnt, player)) {
                st.move = ordLegal[i]; st.bestQ = 1.0; st.solvedExact = true; st.depthReached = 99;
                st.overridden = (st.move != st.ptop); st.ms = elapsedMs(); return st;
            }
        }

        // Step 2: World-class exact endgame solver (`rem <= egRem`)
        int remCards = eg_fast::Solver::totalRem(rootGS.cnt);
        int egThresh = cfg.egRem;
        if (dead0 != 0) egThresh += 2;
        else if (rootGS.nocc >= 30) egThresh += 1;
        double egBudgetSec = (cfg.evalCap > 0) ? 0.35 : std::min(0.45, (cfg.ms * 0.35) / 1000.0);
        if (cfg.useEG && remCards <= egThresh && egBudgetSec >= 0.015) {
            int bm = -1; double bv = 0.0;
            uint64_t nodeCap = (cfg.ms >= 1000.0 || cfg.evalCap >= 400) ? 2500000ULL : 500000ULL;
            if (eg.solveBestMove(rootGS, rootGS.cnt, player, cc, cv, ordLegal, nl, bm, bv, nodeCap, egBudgetSec)) {
                st.move = bm; st.bestQ = bv; st.solvedExact = true; st.depthReached = 99;
                st.overridden = (bm != st.ptop); st.ms = elapsedMs(); return st;
            }
        }

        // Step 3: Build candidates (top-M policy + up to 2 safest defensive + skip sure-loss moves!)
        int maxM = cfg.rollM;
        if ((cfg.evalCap > 0 && cfg.evalCap <= 40) || (cfg.evalCap == 0 && cfg.ms <= 80.0)) maxM = std::min(maxM, 3);
        else if ((cfg.evalCap > 0 && cfg.evalCap <= 120) || (cfg.evalCap == 0 && cfg.ms <= 280.0)) maxM = std::min(maxM, 4);
        else if ((cfg.evalCap > 0 && cfg.evalCap >= 1400) || (cfg.evalCap == 0 && cfg.ms >= 5000.0)) maxM = std::max(maxM, 8);
        std::vector<int> cands;
        std::vector<double> candRisk;
        for (int i = 0; i < nl && (int)cands.size() < maxM; i++) {
            if (risk[i] >= 1.0 - 1e-9 && minRisk < 1.0 - 1e-9) continue;
            cands.push_back(ordLegal[i]);
            candRisk.push_back(risk[i]);
        }
        if (cands.empty()) { cands.push_back(ordLegal[0]); candRisk.push_back(risk[0]); }
        if (candRisk[0] > minRisk + 1e-9) {
            std::vector<int> byRisk(nl);
            std::iota(byRisk.begin(), byRisk.end(), 0);
            std::sort(byRisk.begin(), byRisk.end(), [&](int a, int b) {
                if (fabs(risk[a] - risk[b]) > 1e-9) return risk[a] < risk[b];
                return a < b;
            });
            int added = 0;
            for (int idx : byRisk) {
                if (added >= 2 || risk[idx] >= candRisk[0] - 1e-9) break;
                if (std::find(cands.begin(), cands.end(), ordLegal[idx]) == cands.end()) {
                    cands.push_back(ordLegal[idx]);
                    candRisk.push_back(risk[idx]);
                    added++;
                }
            }
        }
        const int C = (int)cands.size();
        if (C == 1) { st.move = cands[0]; st.overridden = (st.move != st.ptop); st.ms = elapsedMs(); return st; }

        // Compute masked softmax probabilities for dynamic time budgeting
        double p0Prob = 0.0, p1Prob = 0.0;
        {
            double maxL = -1e18;
            for (int i = 0; i < nl; i++) if (pol[legal[i]] > maxL) maxL = pol[legal[i]];
            double sumE = 0.0;
            for (int i = 0; i < nl; i++) sumE += exp((double)pol[legal[i]] - maxL);
            if (sumE > 0.0) {
                p0Prob = exp((double)pol[cands[0]] - maxL) / sumE;
                p1Prob = (C > 1) ? (exp((double)pol[cands[1]] - maxL) / sumE) : 0.0;
            }
        }
        double effMs = cfg.ms;
        bool dynSoftCap = false;
        if (cfg.dynTime && cfg.evalCap == 0) {
            bool safeTop = (candRisk[0] <= minRisk + 1e-9);
            if (safeTop && p0Prob >= 0.90) {
                effMs = std::min(cfg.ms, 450.0);
                dynSoftCap = true;
            } else if (safeTop && p0Prob >= 0.70 && p0Prob >= 3.5 * std::max(1e-6, p1Prob)) {
                effMs = std::min(cfg.ms, 1200.0);
                dynSoftCap = true;
            }
        }

        // Step 4: Stratified CRN futures + Rao-Blackwellized exact 1-ply win correction + Sequential Halving
        // Build opponent's remaining card multiset for stratified first-draw cycling (zero first-draw imbalance!)
        int opp = player ^ 1;
        int oppA = rules::colA(opp);
        std::vector<std::pair<int, int>> oppDeck;
        for (int X = oppA; X <= oppA + 1; X++)
            for (int v = 1; v <= 9; v++)
                for (int q = 0; q < rootGS.cnt[X][v]; q++) oppDeck.push_back({X, v});

        uint64_t h = splitmix64(0x5EEDULL);
        h = splitmix64(h ^ (uint64_t)player); h = splitmix64(h ^ (uint64_t)cc); h = splitmix64(h ^ (uint64_t)cv);
        for (int cell = 0; cell < NCELL; cell++) if (rootGS.color[cell]) h = splitmix64(h ^ ((uint64_t)cell | ((uint64_t)rootGS.color[cell] << 8) | ((uint64_t)rootGS.value[cell] << 12)));
        for (int c = 1; c <= 4; c++) for (int v = 1; v <= 9; v++) h = splitmix64(h ^ ((uint64_t)(c * 16 + v) << 20) ^ (uint64_t)rootGS.cnt[c][v]);
        RNG rng{h ? h : 1};

        // Estimate target total NN eval budget for this move
        int targetEvals = cfg.evalCap;
        if (targetEvals <= 0) {
            double remMs = std::max(10.0, cfg.ms * 0.88 - elapsedMs());
            targetEvals = std::max(12, (int)(remMs * std::max(0.06, nn->emaEvalsPerMs)));
        }
        // Average NN evals per truncated rollout (empirical with /C cache + /D + /F)
        double evalsPerRoll = (cfg.rollTrunc >= 0) ? std::max(1.5, 0.72 * (cfg.rollTrunc + 1)) : 20.0;
        int estRollBudget = std::max(C * 2, (int)(targetEvals / evalsPerRoll));

        int rounds = 0; for (int s = C; s > 2; s = (s + 2) / 2) rounds++;
        rounds += 1;

        std::vector<Fut> futs;
        std::vector<std::vector<float>> out(C);
        std::vector<std::vector<uint8_t>> immLoss(C);
        std::vector<int> alive(C);
        std::iota(alive.begin(), alive.end(), 0);
        int nf = 0;
        size_t stratPos = 0;
        std::vector<std::pair<int, int>> stratCycle = oppDeck;

        auto nextStratCard = [&](int& oc, int& ov) {
            if (stratCycle.empty()) { oc = 0; ov = 0; return; }
            if (stratPos == 0 || stratPos >= stratCycle.size()) {
                stratPos = 0;
                for (int i = (int)stratCycle.size() - 1; i > 0; i--) {
                    int j = rng_int(rng, i + 1);
                    std::swap(stratCycle[i], stratCycle[j]);
                }
            }
            oc = stratCycle[stratPos].first;
            ov = stratCycle[stratPos].second;
            stratPos++;
        };

        auto timeOk = [&]() -> bool {
            if (cfg.evalCap > 0) return st.nnEvals < cfg.evalCap;
            return elapsedMs() < cfg.ms * 0.90;
        };

        for (int rd = 0; rd < rounds && (rd == 0 || timeOk()); rd++) {
            int S = (int)alive.size();
            int roundsLeft = rounds - rd;
            // Re-estimate remaining rollout budget from live clock/evals!
            int remEv = (cfg.evalCap > 0)
                ? std::max(0, cfg.evalCap - st.nnEvals)
                : std::max(0, (int)(std::max(0.0, cfg.ms * 0.88 - elapsedMs()) * std::max(0.06, nn->emaEvalsPerMs)));
            int remRolls = std::max(S, (int)(remEv / evalsPerRoll));
            int per = std::max(2, remRolls / (roundsLeft * S));
            if (rd == 0 && per > 64) per = std::min(per, 64);

            // Execute round in responsive chunks of <= 8 futures so we never blow wall-clock!
            int doneInRd = 0;
            while (doneInRd < per && (doneInRd == 0 || timeOk())) {
                int chunkF = std::min(per - doneInRd, std::max(2, 16 / std::max(1, S)));
                for (int k = 0; k < chunkF; k++) {
                    int fc = 0, fv = 0;
                    nextStratCard(fc, fv);
                    Fut F;
                    makeStratifiedFuture(rootGS, opp, fc, fv, F, rng);
                    futs.push_back(F);
                }
                for (int c = 0; c < C; c++) { out[c].resize(nf + chunkF, 0.f); immLoss[c].resize(nf + chunkF, 0); }

                std::vector<Roll> R;
                R.reserve((size_t)S * chunkF);
                for (int s = 0; s < S; s++) {
                    int ci = alive[s];
                    for (int fi = nf; fi < nf + chunkF; fi++) {
                        Roll r{};
                        r.gs = rootGS; applyMove(r.gs, cands[ci], cc, cv);
                        r.F = &futs[fi]; r.pos[0] = r.pos[1] = 0;
                        r.cur = opp; r.passes = 0; r.rootP = player;
                        r.ci = ci; r.fi = fi; r.dead = dead0;
                        if (findWin(r.gs, cands[ci], cc)) { r.out = 1.f; r.active = false; }
                        else if (!rollAdvance(r)) {
                            r.active = false;
                            if (r.out < -0.5f && r.pos[opp] == 1 && r.pos[player] == 0) immLoss[ci][fi] = 1;
                        } else if (rollShortcut(r)) r.active = false;
                        else r.active = true;
                        R.push_back(r);
                    }
                }

                for (;;) {
                    std::vector<EvalJob> jobs;
                    std::vector<int> activeIdx;
                    for (size_t i = 0; i < R.size(); i++) {
                        auto& r = R[i];
                        while (r.active) {
                            // Micro-endgame exact leaf inside rollout when rem <= 3!
                            if (cfg.useEG && (r.F->n[0] - r.pos[0] + r.F->n[1] - r.pos[1]) <= 3) {
                                int dm = rules::deadMask(r.gs, r.gs.cnt, r.cc, r.cv, r.dead, r.wit);
                                if (dm == 3) { r.out = 0.f; r.active = false; break; }
                            }
                            r.key = rules::nnKey(r.gs, r.cur, r.cc, r.cv);
                            const auto* ce = cache.find(r.key);
                            if (!ce) break;
                            if (cfg.rollTrunc >= 0 && r.steps >= cfg.rollTrunc) {
                                double v = clampDead((double)ce->val, r.dead, r.cur);
                                r.out = (float)((r.cur == r.rootP) ? v : -v);
                                r.active = false;
                                break;
                            }
                            applyMove(r.gs, ce->topCells[0], r.cc, r.cv);
                            r.cur ^= 1; r.steps++;
                            if (!rollAdvance(r) || rollShortcut(r)) { r.active = false; break; }
                        }
                        if (r.active) {
                            activeIdx.push_back((int)i);
                            EvalJob jb;
                            jb.gs = r.gs; jb.player = r.cur; jb.cc = r.cc; jb.cv = r.cv;
                            jb.nl = r.nl; memcpy(jb.legal, r.legal, sizeof(int) * r.nl);
                            jb.key = r.key;
                            jobs.push_back(jb);
                        }
                    }
                    if (activeIdx.empty()) break;
                    st.nnEvals += runBatchJobs(jobs);
                    for (int idx : activeIdx) {
                        auto& r = R[idx];
                        const auto* ce = cache.find(r.key);
                        if (!ce) { r.active = false; continue; }
                        if (cfg.rollTrunc >= 0 && r.steps >= cfg.rollTrunc) {
                            double v = clampDead((double)ce->val, r.dead, r.cur);
                            r.out = (float)((r.cur == r.rootP) ? v : -v);
                            r.active = false;
                        } else {
                            applyMove(r.gs, ce->topCells[0], r.cc, r.cv);
                            r.cur ^= 1; r.steps++;
                            if (!rollAdvance(r) || rollShortcut(r)) r.active = false;
                        }
                    }
                }
                for (auto& r : R) out[r.ci][r.fi] = r.out;
                nf += chunkF;
                doneInRd += chunkF;
                if (cfg.evalCap > 0 && st.nnEvals >= cfg.evalCap) break;
            }

            if (S <= 2) continue;

            // Rao-Blackwellized candidate score (exact oppWinProb + non-win rollout mean!)
            auto rbMean = [&](int a) -> double {
                double nwSum = 0.0; int nwCnt = 0;
                for (int f = 0; f < nf; f++) if (!immLoss[a][f]) { nwSum += out[a][f]; nwCnt++; }
                if (nwCnt == 0) return -1.0;
                return -candRisk[a] + (1.0 - candRisk[a]) * (nwSum / nwCnt);
            };

            std::vector<std::pair<double, int>> m;
            for (int a : alive) m.push_back({rbMean(a), a});
            std::sort(m.begin(), m.end(), [](auto& x, auto& y) { return x.first > y.first; });
            int keep = (S + 1) / 2;
            std::vector<int> na;
            for (int k = 0; k < keep; k++) na.push_back(m[k].second);
            if (std::find(na.begin(), na.end(), 0) == na.end()) na.push_back(0);
            if ((int)na.size() > 2 && rd == rounds - 2) {
                int ch = -1; for (auto& x : m) if (x.second != 0) { ch = x.second; break; }
                na = {0, ch};
            }
            alive = na;
        }

        // Final Rao-Blackwellized paired-CRN Z-test against cand 0!
        auto rbVec = [&](int a, std::vector<double>& y) {
            y.resize(nf);
            double nwSum = 0.0; int nwCnt = 0;
            for (int f = 0; f < nf; f++) if (!immLoss[a][f]) { nwSum += out[a][f]; nwCnt++; }
            double muNW = (nwCnt > 0) ? (nwSum / nwCnt) : 0.0;
            // Control-variate adjusted paired score: E[y_f] = -risk + (1-risk)*muNW (exact!), zero 1-ply win variance!
            double coeff = -1.0 - muNW;
            for (int f = 0; f < nf; f++) {
                y[f] = (double)out[a][f] - ((double)immLoss[a][f] - candRisk[a]) * coeff;
            }
        };

        std::vector<double> y0;
        rbVec(0, y0);
        double m0 = 0.0; for (double x : y0) m0 += x; m0 /= std::max(1, nf);

        int bestA = -1; double bestM = -1e9;
        std::vector<double> yBest;
        for (int a : alive) if (a != 0) {
            std::vector<double> ya;
            rbVec(a, ya);
            double ma = 0.0; for (double x : ya) ma += x; ma /= std::max(1, nf);
            if (ma > bestM) { bestM = ma; bestA = a; yBest = std::move(ya); }
        }

        int chosen = cands[0];
        double chosenQ = m0;
        if (bestA >= 0 && nf >= 4) {
            double s = 0, s2 = 0;
            for (int f = 0; f < nf; f++) { double d = yBest[f] - y0[f]; s += d; s2 += d * d; }
            double dmean = s / nf;
            double var = std::max(0.0, s2 / nf - dmean * dmean);
            double se = sqrt(var / std::max(1, nf - 1));
            if (dmean > cfg.rollZ * se && dmean > 0.0) {
                chosen = cands[bestA];
                chosenQ = bestM;
            }
        }

        st.move = chosen;
        st.bestQ = chosenQ;
        st.overridden = (chosen != st.ptop);
        st.depthReached = (cfg.rollTrunc >= 0) ? cfg.rollTrunc : 20;
        st.ms = elapsedMs();
        return st;
    }

    /* ============ GRANDMASTER CHANCE-EXACT PUCT (`gmp`) ============ */
    // Exact Rao-Blackwellized chance-node expectation backup + deterministic Webster-Sainte-Laguë
    // proportional chance selection (zero draw-sampling imbalance!) + Exact Tactical + Exact EG!
    struct GMPNode {
        GS gs;
        int player, cc, cv, dead;
        int nA = 0;
        int aCell[MAXMV];
        float P[MAXMV];
        int N[MAXMV];
        int Ntot = 0;
        bool expanded = false;
        double vInit = 0.0;
        double nodeVal = 0.0; // exact backed-up best-action value
        struct CEdge {
            int col, val, mult;
            bool terminal;
            double termVal; // from opp's perspective (+1 = opp wins)
            int childIdx;
            int visits;
        };
        std::vector<std::vector<CEdge>> ch;
        std::vector<int> chTot;
        std::vector<double> actQ; // exact Rao-Blackwellized Q(nd, a) from nd.player's perspective
    };

    MoveStats gmpMove(const GS& rootGS, int player, int cc, int cv, const EngCfg& cfg) {
        auto tStart = std::chrono::steady_clock::now();
        auto elapsedMs = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count() * 1000.0;
        };
        MoveStats st;
        int legal[MAXMV]; int nl = genMoves(rootGS, cv, legal);
        if (nl == 0) { st.move = -1; return st; }
        for (int i = 0; i < nl; i++) {
            if (findWin(rootGS, legal[i], cc)) {
                st.move = legal[i]; st.bestQ = 1.0; st.solvedExact = true; st.depthReached = 99;
                st.ms = elapsedMs(); return st;
            }
        }
        if (nl == 1) { st.move = legal[0]; st.ms = elapsedMs(); return st; }

        int dead0 = rules::deadMask(rootGS, rootGS.cnt, cc, cv, 0);
        if (dead0 == 3) {
            st.move = legal[0]; st.bestQ = 0.0; st.solvedExact = true; st.depthReached = 99;
            st.ms = elapsedMs(); return st;
        }

        cache.clear();
        std::vector<GMPNode> pool;
        pool.reserve(4096);

        auto recomputeActionQ = [&](int ni, int a) {
            auto& nd = pool[ni];
            if (nd.chTot[a] <= 0) { nd.actQ[a] = 0.0; return; }
            double sum = 0.0;
            // FPU for unvisited non-terminal chance edges: parent's value
            double fpu = nd.vInit;
            for (const auto& e : nd.ch[a]) {
                double valForMe = fpu;
                if (e.terminal) {
                    valForMe = -e.termVal; // termVal is opp's view
                } else if (e.childIdx >= 0 && pool[e.childIdx].expanded) {
                    valForMe = -pool[e.childIdx].nodeVal;
                }
                sum += e.mult * valForMe;
            }
            nd.actQ[a] = sum / nd.chTot[a];
        };

        auto recomputeNodeVal = [&](int ni) {
            auto& nd = pool[ni];
            if (nd.nA == 0) { nd.nodeVal = 0.0; return; }
            // Visit-weighted blend toward best visited action (robust to single-visit spikes)
            double bestQ = -2.0;
            bool anyV = false;
            for (int a = 0; a < nd.nA; a++) {
                if (nd.N[a] > 0) {
                    anyV = true;
                    if (nd.actQ[a] > bestQ) bestQ = nd.actQ[a];
                }
            }
            nd.nodeVal = anyV ? bestQ : nd.vInit;
        };

        auto expandBatch = [&](const std::vector<int>& nidxs) {
            std::vector<EvalJob> jobs;
            jobs.reserve(nidxs.size());
            std::vector<uint64_t> keys(nidxs.size());
            for (size_t i = 0; i < nidxs.size(); i++) {
                auto& nd = pool[nidxs[i]];
                int lm[MAXMV]; int n = genMoves(nd.gs, nd.cv, lm);
                keys[i] = rules::nnKey(nd.gs, nd.player, nd.cc, nd.cv);
                if (cache.find(keys[i]) == nullptr) {
                    EvalJob jb;
                    jb.gs = nd.gs; jb.player = nd.player; jb.cc = nd.cc; jb.cv = nd.cv;
                    jb.nl = n; memcpy(jb.legal, lm, sizeof(int) * n); jb.key = keys[i];
                    jobs.push_back(jb);
                }
            }
            st.nnEvals += runBatchJobs(jobs);
            for (size_t i = 0; i < nidxs.size(); i++) {
                int ni = nidxs[i];
                auto& nd = pool[ni];
                if (nd.expanded) continue;
                int lm[MAXMV]; int n = genMoves(nd.gs, nd.cv, lm);
                const auto* ce = cache.find(keys[i]);
                nd.vInit = clampDead(ce ? (double)ce->val : 0.0, nd.dead, nd.player);
                nd.nodeVal = nd.vInit;
                nd.expanded = true;
                nd.nA = 0;
                if (ce && ce->topN > 0) {
                    float psum = 0.f;
                    int lim = (ni == 0) ? ce->topN : std::min((int)ce->topN, 4);
                    for (int k = 0; k < lim; k++) {
                        nd.aCell[k] = ce->topCells[k];
                        nd.P[k] = ce->topProbs[k];
                        nd.N[k] = 0;
                        psum += nd.P[k];
                    }
                    nd.nA = lim;
                    if (psum > 0) for (int k = 0; k < nd.nA; k++) nd.P[k] /= psum;
                } else {
                    nd.nA = std::min(n, 4);
                    for (int k = 0; k < nd.nA; k++) { nd.aCell[k] = lm[k]; nd.P[k] = 1.f / nd.nA; nd.N[k] = 0; }
                }
                nd.ch.resize(nd.nA);
                nd.chTot.assign(nd.nA, -1);
                nd.actQ.assign(nd.nA, nd.vInit);
            }
        };

        auto ensureChance = [&](int ni, int a) {
            auto& nd = pool[ni];
            if (nd.chTot[a] >= 0) return;
            GS g2 = nd.gs;
            applyMove(g2, nd.aCell[a], nd.cc, nd.cv);
            int opp = nd.player ^ 1;
            int aCol = rules::colA(opp), tot = 0;
            for (int X = aCol; X <= aCol + 1; X++)
                for (int v = 1; v <= 9; v++) tot += g2.cnt[X][v];
            nd.chTot[a] = tot;
            if (tot > 0) {
                for (int X = aCol; X <= aCol + 1; X++) {
                    for (int v = 9; v >= 1; v--) {
                        int q = g2.cnt[X][v]; if (!q) continue;
                        GMPNode::CEdge ce{X, v, q, false, 0.0, -1, 0};
                        int lm[MAXMV]; int n = genMoves(g2, v, lm);
                        if (n == 0) { ce.terminal = true; ce.termVal = 0.0; }
                        else {
                            for (int j = 0; j < n; j++) if (findWin(g2, lm[j], X)) { ce.terminal = true; ce.termVal = 1.0; break; }
                        }
                        if (!ce.terminal) {
                            GS g3 = g2; g3.cnt[X][v]--;
                            int dm = rules::deadMask(g3, g3.cnt, X, v, nd.dead);
                            if (dm == 3) { ce.terminal = true; ce.termVal = 0.0; }
                        }
                        nd.ch[a].push_back(ce);
                    }
                }
            }
            recomputeActionQ(ni, a);
        };

        GMPNode root;
        root.gs = rootGS; root.player = player; root.cc = cc; root.cv = cv; root.dead = dead0;
        pool.push_back(std::move(root));
        expandBatch({0});
        st.ptop = pool[0].aCell[0];

        // Exact 2-ply forcedWin2 + exact endgame check at root
        std::vector<double> rootRisk(nl);
        for (int i = 0; i < nl; i++) {
            GS g2 = rootGS; applyMove(g2, legal[i], cc, cv);
            rootRisk[i] = oppWinProb(g2, player ^ 1);
            if (rootRisk[i] < 1e-9 && rules::forcedWin2(g2, rootGS.cnt, player)) {
                st.move = legal[i]; st.bestQ = 1.0; st.solvedExact = true; st.depthReached = 99;
                st.overridden = (st.move != st.ptop); st.ms = elapsedMs(); return st;
            }
        }
        int remCards = eg_fast::Solver::totalRem(rootGS.cnt);
        int egThresh = cfg.egRem + (dead0 != 0 ? 2 : 0);
        double egBudgetSec = (cfg.evalCap > 0) ? 0.35 : std::min(0.45, (cfg.ms * 0.35) / 1000.0);
        if (cfg.useEG && remCards <= egThresh && egBudgetSec >= 0.015) {
            int ordLegal[MAXMV]; int k = 0;
            for (int i = 0; i < pool[0].nA; i++) ordLegal[k++] = pool[0].aCell[i];
            for (int i = 0; i < nl; i++) {
                bool f = false; for (int j = 0; j < k; j++) if (ordLegal[j] == legal[i]) f = true;
                if (!f) ordLegal[k++] = legal[i];
            }
            int bm = -1; double bv = 0.0;
            if (eg.solveBestMove(rootGS, rootGS.cnt, player, cc, cv, ordLegal, nl, bm, bv, 2000000ULL, egBudgetSec)) {
                st.move = bm; st.bestQ = bv; st.solvedExact = true; st.depthReached = 99;
                st.overridden = (bm != st.ptop); st.ms = elapsedMs(); return st;
            }
        }

        // Ensure safest move is included in root actions & pre-init all root exact chance edges!
        {
            double r0 = 2.0, minR = 2.0; int bestSafe = -1;
            for (int i = 0; i < nl; i++) {
                if (legal[i] == pool[0].aCell[0]) r0 = rootRisk[i];
                if (rootRisk[i] < minR - 1e-9) { minR = rootRisk[i]; bestSafe = legal[i]; }
            }
            if (bestSafe >= 0 && minR < r0 - 1e-9) {
                bool found = false;
                for (int a = 0; a < pool[0].nA; a++) if (pool[0].aCell[a] == bestSafe) found = true;
                if (!found && pool[0].nA < MAXMV) {
                    int idx = pool[0].nA++;
                    pool[0].aCell[idx] = bestSafe;
                    pool[0].P[idx] = 0.08f;
                    pool[0].N[idx] = 0;
                    pool[0].ch.resize(pool[0].nA);
                    pool[0].chTot.push_back(-1);
                    pool[0].actQ.push_back(pool[0].vInit);
                }
            }
            for (int a = 0; a < pool[0].nA; a++) ensureChance(0, a);
        }

        const int BATCH = 32;
        auto timeOk = [&]() -> bool {
            if (cfg.evalCap > 0) return st.nnEvals < cfg.evalCap;
            return elapsedMs() < cfg.ms * 0.90;
        };

        int gmpIters = 0;
        while (timeOk() && gmpIters < 500) {
            gmpIters++;
            struct Path { std::vector<std::pair<int, int>> stp; };
            std::vector<Path> paths;
            std::vector<int> toExpand;
            toExpand.reserve(BATCH);

            for (int s = 0; s < BATCH; s++) {
                int cur = 0;
                Path path;
                for (int depth = 0; depth < 24; depth++) {
                    auto& nd = pool[cur];
                    if (!nd.expanded) { toExpand.push_back(cur); break; }
                    if (nd.nA == 0) break;

                    double sq = sqrt((double)nd.Ntot + 1.0);
                    int ba = 0; double bestU = -1e30;
                    for (int a = 0; a < nd.nA; a++) {
                        double u = nd.actQ[a] + cfg.cPuct * nd.P[a] * sq / (1.0 + nd.N[a]);
                        if (u > bestU) { bestU = u; ba = a; }
                    }
                    path.stp.push_back({cur, ba});
                    nd.N[ba]++; nd.Ntot++;
                    ensureChance(cur, ba);

                    // Pick non-terminal chance edge via Webster-Sainte-Laguë proportional quotient: mult / (2*v + 1)
                    auto& edges = pool[cur].ch[ba];
                    int bestE = -1; double bestScore = -1.0;
                    for (size_t ei = 0; ei < edges.size(); ei++) {
                        if (edges[ei].terminal) continue;
                        double sc = (double)edges[ei].mult / (double)(2 * edges[ei].visits + 1);
                        if (sc > bestScore) { bestScore = sc; bestE = (int)ei; }
                    }
                    if (bestE < 0) break; // all chance edges are exact terminals!
                    auto& edge = edges[bestE];
                    edge.visits++;
                    if (edge.childIdx < 0) {
                        GMPNode child;
                        child.gs = pool[cur].gs;
                        applyMove(child.gs, pool[cur].aCell[ba], pool[cur].cc, pool[cur].cv);
                        child.gs.cnt[edge.col][edge.val]--;
                        child.player = pool[cur].player ^ 1;
                        child.cc = edge.col; child.cv = edge.val;
                        child.dead = rules::deadMask(child.gs, child.gs.cnt, child.cc, child.cv, pool[cur].dead);
                        int cid = (int)pool.size();
                        edge.childIdx = cid;
                        pool.push_back(std::move(child));
                        toExpand.push_back(cid);
                        break;
                    }
                    cur = edge.childIdx;
                }
                paths.push_back(std::move(path));
            }

            if (toExpand.empty()) break;
            expandBatch(toExpand);

            // Exact Rao-Blackwellized bottom-up chance backup along every path!
            for (const auto& path : paths) {
                for (int i = (int)path.stp.size() - 1; i >= 0; i--) {
                    int ni = path.stp[i].first, a = path.stp[i].second;
                    recomputeActionQ(ni, a);
                    recomputeNodeVal(ni);
                }
            }
        }

        // Root move selection with override discipline
        auto& rt = pool[0];
        int bestA = 0;
        double bestQ = rt.actQ[0];
        for (int a = 1; a < rt.nA; a++) {
            if (rt.N[a] >= std::max(4, rt.N[0] / 3) && rt.actQ[a] > bestQ) {
                bestQ = rt.actQ[a];
                bestA = a;
            }
        }
        if (bestA != 0 && bestQ < rt.actQ[0] + cfg.ovrMargin) {
            bestA = 0;
            bestQ = rt.actQ[0];
        }
        st.move = rt.aCell[bestA];
        st.bestQ = bestQ;
        st.overridden = (st.move != st.ptop);
        st.depthReached = 3;
        st.ms = elapsedMs();
        return st;
    }

    /* ============ V3 SUPERCHARGED BATCHED RAO-BLACKWELLIZED STRATIFIED CRN (`gmr3`) ============ */
    MoveStats gmr3Move(const GS& rootGS, int player, int cc, int cv, const EngCfg& cfg) {
        auto tStart = std::chrono::steady_clock::now();
        auto elapsedMs = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count() * 1000.0;
        };
        MoveStats st;
        int legal[MAXMV]; int nl = genMoves(rootGS, cv, legal);
        if (nl == 0) { st.move = -1; return st; }
        for (int i = 0; i < nl; i++) {
            if (findWin(rootGS, legal[i], cc)) {
                st.move = legal[i]; st.bestQ = 1.0; st.solvedExact = true; st.depthReached = 99;
                st.ms = elapsedMs(); return st;
            }
        }
        if (nl == 1) { st.move = legal[0]; st.ms = elapsedMs(); return st; }

        int dead0 = rules::deadMask(rootGS, rootGS.cnt, cc, cv, 0);
        if (dead0 == 3) {
            st.move = legal[0]; st.bestQ = 0.0; st.solvedExact = true; st.depthReached = 99;
            st.ms = elapsedMs(); return st;
        }

        cache.clear();
        float planes[9 * NCELL], deck[36], pol[NCELL], v0 = 0.f;
        nn_cpu::encode_into(planes, deck, rootGS, player, cc, cv, legal, nl);
        nn->eval1(planes, deck, pol, v0);
        st.nnEvals = 1;

        std::vector<int> order(nl);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return pol[legal[a]] > pol[legal[b]]; });
        int ordLegal[MAXMV];
        for (int i = 0; i < nl; i++) ordLegal[i] = legal[order[i]];
        st.ptop = ordLegal[0];

        // Exact 1-ply oppWinProb + 2-ply forcedWin2
        std::vector<double> risk(nl);
        double minRisk = 2.0;
        for (int i = 0; i < nl; i++) {
            GS g2 = rootGS; applyMove(g2, ordLegal[i], cc, cv);
            risk[i] = oppWinProb(g2, player ^ 1);
            if (risk[i] < minRisk) minRisk = risk[i];
            if (risk[i] < 1e-9 && rules::forcedWin2(g2, rootGS.cnt, player)) {
                st.move = ordLegal[i]; st.bestQ = 1.0; st.solvedExact = true; st.depthReached = 99;
                st.overridden = (st.move != st.ptop); st.ms = elapsedMs(); return st;
            }
        }

        // Exact Star2 Endgame Solver (`rem <= 10..12`)
        int remCards = eg_fast::Solver::totalRem(rootGS.cnt);
        int egThresh = cfg.egRem;
        if (dead0 != 0) egThresh += 2;
        else if (rootGS.nocc >= 30) egThresh += 1;
        double egBudgetSec = (cfg.evalCap > 0) ? 0.35 : std::min(0.45, (cfg.ms * 0.30) / 1000.0);
        if (cfg.useEG && remCards <= egThresh && egBudgetSec >= 0.015) {
            int bm = -1; double bv = 0.0;
            uint64_t nodeCap = (cfg.ms >= 1000.0 || cfg.evalCap >= 400) ? 2500000ULL : 500000ULL;
            if (eg.solveBestMove(rootGS, rootGS.cnt, player, cc, cv, ordLegal, nl, bm, bv, nodeCap, egBudgetSec)) {
                st.move = bm; st.bestQ = bv; st.solvedExact = true; st.depthReached = 99;
                st.overridden = (bm != st.ptop); st.ms = elapsedMs(); return st;
            }
        }

        // Build candidate set: top-M policy + up to 2 safest defensive + 1 strongest own-threat!
        int maxM = cfg.rollM;
        if ((cfg.evalCap > 0 && cfg.evalCap <= 60) || (cfg.evalCap == 0 && cfg.ms <= 100.0)) maxM = std::min(maxM, 4);
        else if ((cfg.evalCap > 0 && cfg.evalCap <= 200) || (cfg.evalCap == 0 && cfg.ms <= 300.0)) maxM = std::min(maxM, 5);
        std::vector<int> cands;
        std::vector<double> candRisk;
        for (int i = 0; i < nl && (int)cands.size() < maxM; i++) {
            if (risk[i] >= 1.0 - 1e-9 && minRisk < 1.0 - 1e-9) continue;
            cands.push_back(ordLegal[i]);
            candRisk.push_back(risk[i]);
        }
        if (cands.empty()) { cands.push_back(ordLegal[0]); candRisk.push_back(risk[0]); }
        if (candRisk[0] > minRisk + 1e-9) {
            std::vector<int> byRisk(nl);
            std::iota(byRisk.begin(), byRisk.end(), 0);
            std::sort(byRisk.begin(), byRisk.end(), [&](int a, int b) {
                if (fabs(risk[a] - risk[b]) > 1e-9) return risk[a] < risk[b];
                return a < b;
            });
            int added = 0;
            for (int idx : byRisk) {
                if (added >= 2 || risk[idx] >= candRisk[0] - 1e-9) break;
                if (std::find(cands.begin(), cands.end(), ordLegal[idx]) == cands.end()) {
                    cands.push_back(ordLegal[idx]);
                    candRisk.push_back(risk[idx]);
                    added++;
                }
            }
        }
        // Own-threat move inclusion (never miss a lethal 2-ply setup!)
        if ((int)cands.size() < maxM + 2) {
            double bestMW = 0.08; int bestIdx = -1;
            for (int i = 0; i < std::min(nl, 18); i++) {
                if (risk[i] > 0.35) continue;
                if (std::find(cands.begin(), cands.end(), ordLegal[i]) != cands.end()) continue;
                GS g2 = rootGS; applyMove(g2, ordLegal[i], cc, cv);
                double mw = oppWinProb(g2, player);
                if (mw > bestMW + 1e-9) { bestMW = mw; bestIdx = i; }
            }
            if (bestIdx >= 0) { cands.push_back(ordLegal[bestIdx]); candRisk.push_back(risk[bestIdx]); }
        }
        const int C = (int)cands.size();
        if (C == 1) { st.move = cands[0]; st.overridden = (st.move != st.ptop); st.ms = elapsedMs(); return st; }

        // Compute masked softmax probabilities for dynamic time budgeting
        double p0Prob = 0.0, p1Prob = 0.0;
        {
            double maxL = -1e18;
            for (int i = 0; i < nl; i++) if (pol[legal[i]] > maxL) maxL = pol[legal[i]];
            double sumE = 0.0;
            for (int i = 0; i < nl; i++) sumE += exp((double)pol[legal[i]] - maxL);
            if (sumE > 0.0) {
                p0Prob = exp((double)pol[cands[0]] - maxL) / sumE;
                p1Prob = (C > 1) ? (exp((double)pol[cands[1]] - maxL) / sumE) : 0.0;
            }
        }
        double effMs = cfg.ms;
        bool dynSoftCap = false;
        if (cfg.dynTime && cfg.evalCap == 0) {
            bool safeTop = (candRisk[0] <= minRisk + 1e-9);
            if (safeTop && p0Prob >= 0.90) {
                effMs = std::min(cfg.ms, 450.0);
                dynSoftCap = true;
            } else if (safeTop && p0Prob >= 0.70 && p0Prob >= 3.5 * std::max(1e-6, p1Prob)) {
                effMs = std::min(cfg.ms, 1200.0);
                dynSoftCap = true;
            }
        }

        int opp = player ^ 1;
        int oppA = rules::colA(opp);
        std::vector<std::pair<int, int>> oppDeck;
        for (int X = oppA; X <= oppA + 1; X++)
            for (int v = 1; v <= 9; v++)
                for (int q = 0; q < rootGS.cnt[X][v]; q++) oppDeck.push_back({X, v});

        uint64_t h = splitmix64(0x5EEDULL);
        h = splitmix64(h ^ (uint64_t)player); h = splitmix64(h ^ (uint64_t)cc); h = splitmix64(h ^ (uint64_t)cv);
        for (int cell = 0; cell < NCELL; cell++) if (rootGS.color[cell]) h = splitmix64(h ^ ((uint64_t)cell | ((uint64_t)rootGS.color[cell] << 8) | ((uint64_t)rootGS.value[cell] << 12)));
        for (int c = 1; c <= 4; c++) for (int v = 1; v <= 9; v++) h = splitmix64(h ^ ((uint64_t)(c * 16 + v) << 20) ^ (uint64_t)rootGS.cnt[c][v]);
        RNG rng{h ? h : 1};

        double evalsPerRoll = (cfg.rollTrunc >= 0) ? std::max(1.3, 0.65 * (cfg.rollTrunc + 1)) : 20.0;
        int rounds = 0; for (int s = C; s > 2; s = (s + 2) / 2) rounds++;
        rounds += 1;

        std::vector<Fut> futs;
        std::vector<std::vector<float>> out(C);
        std::vector<std::vector<uint8_t>> immLoss(C);
        std::vector<int> alive(C);
        std::iota(alive.begin(), alive.end(), 0);
        int nf = 0;
        const int MAX_NF = 2048;
        size_t stratPos = 0;
        std::vector<std::pair<int, int>> stratCycle = oppDeck;

        auto nextStratCard = [&](int& oc, int& ov) {
            if (stratCycle.empty()) { oc = 0; ov = 0; return; }
            if (stratPos == 0 || stratPos >= stratCycle.size()) {
                stratPos = 0;
                for (int i = (int)stratCycle.size() - 1; i > 0; i--) {
                    int j = rng_int(rng, i + 1);
                    std::swap(stratCycle[i], stratCycle[j]);
                }
            }
            oc = stratCycle[stratPos].first; ov = stratCycle[stratPos].second; stratPos++;
        };

        auto timeOk = [&]() -> bool {
            if (nf >= MAX_NF) return false;
            if (cfg.evalCap > 0) return st.nnEvals < cfg.evalCap;
            return elapsedMs() < effMs * 0.92;
        };

        auto rbVecDyn = [&](int a, std::vector<double>& y) {
            y.resize(nf);
            double nwSum = 0.0; int nwCnt = 0;
            for (int f = 0; f < nf; f++) if (!immLoss[a][f]) { nwSum += out[a][f]; nwCnt++; }
            double muNW = (nwCnt > 0) ? (nwSum / nwCnt) : 0.0;
            double coeff = -1.0 - muNW;
            for (int f = 0; f < nf; f++) y[f] = (double)out[a][f] - ((double)immLoss[a][f] - candRisk[a]) * coeff;
        };

        bool dynConverged = false;
        for (int rd = 0; rd < rounds && !dynConverged && (rd == 0 || timeOk()); rd++) {
            int S = (int)alive.size();
            int roundsLeft = rounds - rd;
            int remEv = (cfg.evalCap > 0)
                ? std::max(0, cfg.evalCap - st.nnEvals)
                : std::max(0, (int)(std::max(0.0, effMs * 0.88 - elapsedMs()) * std::max(0.20, nn->emaEvalsPerMs)));
            int remRolls = std::max(S * 2, (int)(remEv / evalsPerRoll));
            int per = std::max(4, remRolls / (roundsLeft * S));
            if (rd == 0) per = std::min(per, 96);
            per = std::min(per, MAX_NF - nf);

            int doneInRd = 0;
            int zeroEvalWaves = 0;
            while (doneInRd < per && !dynConverged && (doneInRd == 0 || timeOk())) {
                // High-throughput batch scaling cleanly with worker count (4T -> 64, 24T -> 192), shrinking near deadline
                double remMs = (cfg.evalCap > 0) ? 1000.0 : (effMs * 0.90 - elapsedMs());
                int baseWave = std::max(64, nn->nWorkers * 8);
                int targetWave = (remMs > 300.0) ? baseWave : (remMs > 120.0 ? std::max(32, baseWave / 2) : 16);
                int chunkF = std::min(per - doneInRd, std::max(2, targetWave / std::max(1, S)));
                chunkF = std::min(chunkF, MAX_NF - nf);
                if (chunkF <= 0) break;

                for (int k = 0; k < chunkF; k++) {
                    int fc = 0, fv = 0;
                    nextStratCard(fc, fv);
                    Fut F;
                    makeStratifiedFuture(rootGS, opp, fc, fv, F, rng);
                    futs.push_back(F);
                }
                for (int c = 0; c < C; c++) { out[c].resize(nf + chunkF, 0.f); immLoss[c].resize(nf + chunkF, 0); }

                std::vector<Roll> R;
                R.reserve((size_t)S * chunkF);
                for (int s = 0; s < S; s++) {
                    int ci = alive[s];
                    for (int fi = nf; fi < nf + chunkF; fi++) {
                        Roll r{};
                        r.gs = rootGS; applyMove(r.gs, cands[ci], cc, cv);
                        r.F = &futs[fi]; r.pos[0] = r.pos[1] = 0;
                        r.cur = opp; r.passes = 0; r.rootP = player;
                        r.ci = ci; r.fi = fi; r.dead = dead0;
                        if (findWin(r.gs, cands[ci], cc)) { r.out = 1.f; r.active = false; }
                        else if (!rollAdvance(r)) {
                            r.active = false;
                            if (r.out < -0.5f && r.pos[opp] == 1 && r.pos[player] == 0) immLoss[ci][fi] = 1;
                        } else if (rollShortcut(r)) r.active = false;
                        else r.active = true;
                        R.push_back(r);
                    }
                }

                int beforeEv = st.nnEvals;
                bool waveAborted = false;
                for (;;) {
                    if (cfg.evalCap <= 0 && nf >= 4 && elapsedMs() >= effMs * 0.96) { waveAborted = true; break; }
                    std::vector<EvalJob> jobs;
                    std::vector<int> activeIdx;
                    for (size_t i = 0; i < R.size(); i++) {
                        auto& r = R[i];
                        while (r.active) {
                            r.key = rules::nnKey(r.gs, r.cur, r.cc, r.cv);
                            const auto* ce = cache.find(r.key);
                            if (!ce) break;
                            if (cfg.rollTrunc >= 0 && r.steps >= cfg.rollTrunc) {
                                double v = clampDead((double)ce->val, r.dead, r.cur);
                                r.out = (float)((r.cur == r.rootP) ? v : -v);
                                r.active = false;
                                break;
                            }
                            applyMove(r.gs, ce->topCells[0], r.cc, r.cv);
                            r.cur ^= 1; r.steps++;
                            if (!rollAdvance(r) || rollShortcut(r)) { r.active = false; break; }
                        }
                        if (r.active) {
                            activeIdx.push_back((int)i);
                            EvalJob jb;
                            jb.gs = r.gs; jb.player = r.cur; jb.cc = r.cc; jb.cv = r.cv;
                            jb.nl = r.nl; memcpy(jb.legal, r.legal, sizeof(int) * r.nl);
                            jb.key = r.key;
                            jobs.push_back(jb);
                        }
                    }
                    if (activeIdx.empty()) break;
                    st.nnEvals += runBatchJobs(jobs);
                    for (int idx : activeIdx) {
                        auto& r = R[idx];
                        const auto* ce = cache.find(r.key);
                        if (!ce) { r.active = false; continue; }
                        if (cfg.rollTrunc >= 0 && r.steps >= cfg.rollTrunc) {
                            double v = clampDead((double)ce->val, r.dead, r.cur);
                            r.out = (float)((r.cur == r.rootP) ? v : -v);
                            r.active = false;
                        } else {
                            applyMove(r.gs, ce->topCells[0], r.cc, r.cv);
                            r.cur ^= 1; r.steps++;
                            if (!rollAdvance(r) || rollShortcut(r)) r.active = false;
                        }
                    }
                }
                if (waveAborted) {
                    // Discard incomplete wave cleanly so all candidates keep exact CRN parity!
                    futs.resize(nf);
                    for (int c = 0; c < C; c++) { out[c].resize(nf); immLoss[c].resize(nf); }
                    break;
                }
                for (auto& r : R) out[r.ci][r.fi] = r.out;
                nf += chunkF;
                doneInRd += chunkF;
                if (st.nnEvals == beforeEv) { if (++zeroEvalWaves >= 3 && nf >= 36) break; }
                else zeroEvalWaves = 0;
                if (cfg.evalCap > 0 && st.nnEvals >= cfg.evalCap) break;

                // Dynamic paired-CRN early-convergence check inside final shootout (S <= 2)
                if (cfg.dynTime && cfg.evalCap == 0 && S <= 2 && nf >= 64 && elapsedMs() >= 350.0) {
                    std::vector<double> y0d, y1d;
                    rbVecDyn(0, y0d);
                    int oppIdx = (alive[0] == 0) ? (S > 1 ? alive[1] : -1) : alive[0];
                    if (oppIdx > 0) {
                        rbVecDyn(oppIdx, y1d);
                        double sd = 0.0, s2d = 0.0;
                        for (int f = 0; f < nf; f++) { double df = y1d[f] - y0d[f]; sd += df; s2d += df * df; }
                        double dm = sd / nf;
                        double vr = std::max(0.0, s2d / nf - dm * dm);
                        double se = sqrt(vr / std::max(1, nf - 1));
                        // Early stop if policy move clearly ahead OR challenger decisively locked in override
                        if (se > 1e-9) {
                            double zLead0 = -dm / se;
                            double zLead1 = dm / se;
                            if ((zLead0 >= 2.2) || (nf >= 128 && zLead0 >= 1.8) || (nf >= 96 && zLead1 >= cfg.rollZ + 1.5)) {
                                dynConverged = true;
                                break;
                            }
                        } else if (fabs(dm) > 1e-6) {
                            dynConverged = true;
                            break;
                        }
                    }
                }
            }

            // Dynamic budget check after Round 0: uncap soft budget if any challenger is close, or stop early if cands[0] dominates all!
            if (cfg.dynTime && cfg.evalCap == 0 && !dynConverged && rd == 0 && nf >= 48) {
                std::vector<double> y0d;
                rbVecDyn(0, y0d);
                double maxZCh = -1e9;
                for (int a : alive) if (a != 0) {
                    std::vector<double> yad;
                    rbVecDyn(a, yad);
                    double sd = 0.0, s2d = 0.0;
                    for (int f = 0; f < nf; f++) { double df = yad[f] - y0d[f]; sd += df; s2d += df * df; }
                    double dm = sd / nf;
                    double vr = std::max(0.0, s2d / nf - dm * dm);
                    double se = sqrt(vr / std::max(1, nf - 1));
                    double z = (se > 1e-9) ? (dm / se) : (dm > 0 ? 10.0 : -10.0);
                    if (z > maxZCh) maxZCh = z;
                }
                if (dynSoftCap && maxZCh > -0.5) {
                    // Challenger is actually competitive: lift the soft cap back to full cfg.ms!
                    effMs = cfg.ms;
                    dynSoftCap = false;
                } else if (maxZCh <= -2.4 && elapsedMs() >= 300.0) {
                    // cands[0] already dominates EVERY challenger by >= 2.4 SE -> done!
                    dynConverged = true;
                    break;
                }
            }

            if (S <= 2) continue;

            auto rbMean = [&](int a) -> double {
                double nwSum = 0.0; int nwCnt = 0;
                for (int f = 0; f < nf; f++) if (!immLoss[a][f]) { nwSum += out[a][f]; nwCnt++; }
                if (nwCnt == 0) return -1.0;
                return -candRisk[a] + (1.0 - candRisk[a]) * (nwSum / nwCnt);
            };

            std::vector<std::pair<double, int>> m;
            for (int a : alive) m.push_back({rbMean(a), a});
            std::sort(m.begin(), m.end(), [](auto& x, auto& y) { return x.first > y.first; });
            int keep = (S + 1) / 2;
            std::vector<int> na;
            for (int k = 0; k < keep; k++) na.push_back(m[k].second);
            if (std::find(na.begin(), na.end(), 0) == na.end()) na.push_back(0);
            if ((int)na.size() > 2 && rd == rounds - 2) {
                int ch = -1; for (auto& x : m) if (x.second != 0) { ch = x.second; break; }
                na = {0, ch};
            }
            alive = na;
        }

        auto rbVec = [&](int a, std::vector<double>& y) {
            y.resize(nf);
            double nwSum = 0.0; int nwCnt = 0;
            for (int f = 0; f < nf; f++) if (!immLoss[a][f]) { nwSum += out[a][f]; nwCnt++; }
            double muNW = (nwCnt > 0) ? (nwSum / nwCnt) : 0.0;
            double coeff = -1.0 - muNW;
            for (int f = 0; f < nf; f++) y[f] = (double)out[a][f] - ((double)immLoss[a][f] - candRisk[a]) * coeff;
        };

        std::vector<double> y0;
        rbVec(0, y0);
        double m0 = 0.0; for (double x : y0) m0 += x; m0 /= std::max(1, nf);

        int bestA = -1; double bestM = -1e9;
        std::vector<double> yBest;
        for (int a : alive) if (a != 0) {
            std::vector<double> ya;
            rbVec(a, ya);
            double ma = 0.0; for (double x : ya) ma += x; ma /= std::max(1, nf);
            if (ma > bestM) { bestM = ma; bestA = a; yBest = std::move(ya); }
        }

        int chosen = cands[0];
        double chosenQ = m0;
        if (bestA >= 0 && nf >= 4) {
            double s = 0, s2 = 0;
            for (int f = 0; f < nf; f++) { double d = yBest[f] - y0[f]; s += d; s2 += d * d; }
            double dmean = s / nf;
            double var = std::max(0.0, s2 / nf - dmean * dmean);
            double se = sqrt(var / std::max(1, nf - 1));
            if (dmean > cfg.rollZ * se && dmean > 0.0) {
                chosen = cands[bestA];
                chosenQ = bestM;
            }
        }

        st.move = chosen;
        st.bestQ = chosenQ;
        st.overridden = (chosen != st.ptop);
        st.depthReached = (cfg.rollTrunc >= 0) ? cfg.rollTrunc : 20;
        st.ms = elapsedMs();
        return st;
    }

    /* ============ V3 2-PLY EXACT-CHANCE MINIMAX-OPPONENT CRN ROLLOUTS (`gm2r`) ============ */
    // Stage 1 (~s1Frac of budget): Fast stratified CRN `gmr3` screening of C <= 8 candidates -> top F finalists!
    // Stage 2 (~1-s1Frac): Exact enumeration of ALL NC <= 18 opponent card types weighted by exact mult/tot!
    //   For each (finalist, oppCard), expand opponent's top B replies (B=1 if forced, B=2..3 if contested or tactical),
    //   roll out each reply on SHARED CRN continuation futures (/t{K-1} + /C + /D + /F),
    //   then take paired-SE guarded opponent minimax (zero Jensen bias!) and exact chance expectation!
    MoveStats gm2rMove(const GS& rootGS, int player, int cc, int cv, const EngCfg& cfg) {
        auto tStart = std::chrono::steady_clock::now();
        auto elapsedMs = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count() * 1000.0;
        };
        MoveStats st;
        int legal[MAXMV]; int nl = genMoves(rootGS, cv, legal);
        if (nl == 0) { st.move = -1; return st; }
        for (int i = 0; i < nl; i++) {
            if (findWin(rootGS, legal[i], cc)) {
                st.move = legal[i]; st.bestQ = 1.0; st.solvedExact = true; st.depthReached = 99;
                st.ms = elapsedMs(); return st;
            }
        }
        if (nl == 1) { st.move = legal[0]; st.ms = elapsedMs(); return st; }

        int dead0 = rules::deadMask(rootGS, rootGS.cnt, cc, cv, 0);
        if (dead0 == 3) {
            st.move = legal[0]; st.bestQ = 0.0; st.solvedExact = true; st.depthReached = 99;
            st.ms = elapsedMs(); return st;
        }

        cache.clear();
        float planes[9 * NCELL], deck[36], pol[NCELL], v0 = 0.f;
        nn_cpu::encode_into(planes, deck, rootGS, player, cc, cv, legal, nl);
        nn->eval1(planes, deck, pol, v0);
        st.nnEvals = 1;

        std::vector<int> order(nl);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return pol[legal[a]] > pol[legal[b]]; });
        int ordLegal[MAXMV];
        for (int i = 0; i < nl; i++) ordLegal[i] = legal[order[i]];
        st.ptop = ordLegal[0];

        // Exact 1-ply oppWinProb + 2-ply forcedWin2
        std::vector<double> risk(nl);
        double minRisk = 2.0;
        for (int i = 0; i < nl; i++) {
            GS g2 = rootGS; applyMove(g2, ordLegal[i], cc, cv);
            risk[i] = oppWinProb(g2, player ^ 1);
            if (risk[i] < minRisk) minRisk = risk[i];
            if (risk[i] < 1e-9 && rules::forcedWin2(g2, rootGS.cnt, player)) {
                st.move = ordLegal[i]; st.bestQ = 1.0; st.solvedExact = true; st.depthReached = 99;
                st.overridden = (st.move != st.ptop); st.ms = elapsedMs(); return st;
            }
        }

        // Exact Star2 Endgame Solver (`rem <= 10..12`)
        int remCards = eg_fast::Solver::totalRem(rootGS.cnt);
        int egThresh = cfg.egRem + (dead0 != 0 ? 2 : (rootGS.nocc >= 30 ? 1 : 0));
        double egBudgetSec = (cfg.evalCap > 0) ? 0.35 : std::min(0.45, (cfg.ms * 0.30) / 1000.0);
        if (cfg.useEG && remCards <= egThresh && egBudgetSec >= 0.015) {
            int bm = -1; double bv = 0.0;
            uint64_t nodeCap = (cfg.ms >= 1000.0 || cfg.evalCap >= 400) ? 2500000ULL : 500000ULL;
            if (eg.solveBestMove(rootGS, rootGS.cnt, player, cc, cv, ordLegal, nl, bm, bv, nodeCap, egBudgetSec)) {
                st.move = bm; st.bestQ = bv; st.solvedExact = true; st.depthReached = 99;
                st.overridden = (bm != st.ptop); st.ms = elapsedMs(); return st;
            }
        }

        // Build candidate list (top-M policy + safest defensive + own threat)
        int maxM = cfg.rollM;
        std::vector<int> cands;
        std::vector<double> candRisk;
        for (int i = 0; i < nl && (int)cands.size() < maxM; i++) {
            if (risk[i] >= 1.0 - 1e-9 && minRisk < 1.0 - 1e-9) continue;
            cands.push_back(ordLegal[i]);
            candRisk.push_back(risk[i]);
        }
        if (cands.empty()) { cands.push_back(ordLegal[0]); candRisk.push_back(risk[0]); }
        if (candRisk[0] > minRisk + 1e-9) {
            std::vector<int> byRisk(nl);
            std::iota(byRisk.begin(), byRisk.end(), 0);
            std::sort(byRisk.begin(), byRisk.end(), [&](int a, int b) {
                if (fabs(risk[a] - risk[b]) > 1e-9) return risk[a] < risk[b];
                return a < b;
            });
            int added = 0;
            for (int idx : byRisk) {
                if (added >= 2 || risk[idx] >= candRisk[0] - 1e-9) break;
                if (std::find(cands.begin(), cands.end(), ordLegal[idx]) == cands.end()) {
                    cands.push_back(ordLegal[idx]); candRisk.push_back(risk[idx]); added++;
                }
            }
        }
        if ((int)cands.size() < maxM + 2) {
            double bestMW = 0.08; int bestIdx = -1;
            for (int i = 0; i < std::min(nl, 18); i++) {
                if (risk[i] > 0.35) continue;
                if (std::find(cands.begin(), cands.end(), ordLegal[i]) != cands.end()) continue;
                GS g2 = rootGS; applyMove(g2, ordLegal[i], cc, cv);
                double mw = oppWinProb(g2, player);
                if (mw > bestMW + 1e-9) { bestMW = mw; bestIdx = i; }
            }
            if (bestIdx >= 0) { cands.push_back(ordLegal[bestIdx]); candRisk.push_back(risk[bestIdx]); }
        }
        const int C = (int)cands.size();
        if (C == 1) { st.move = cands[0]; st.overridden = (st.move != st.ptop); st.ms = elapsedMs(); return st; }

        // Compute masked softmax probabilities for dynamic time budgeting
        double p0Prob = 0.0, p1Prob = 0.0;
        {
            double maxL = -1e18;
            for (int i = 0; i < nl; i++) if (pol[legal[i]] > maxL) maxL = pol[legal[i]];
            double sumE = 0.0;
            for (int i = 0; i < nl; i++) sumE += exp((double)pol[legal[i]] - maxL);
            if (sumE > 0.0) {
                p0Prob = exp((double)pol[cands[0]] - maxL) / sumE;
                p1Prob = (C > 1) ? (exp((double)pol[cands[1]] - maxL) / sumE) : 0.0;
            }
        }
        double effMs = cfg.ms;
        bool dynSoftCap = false;
        if (cfg.dynTime && cfg.evalCap == 0) {
            bool safeTop = (candRisk[0] <= minRisk + 1e-9);
            if (safeTop && p0Prob >= 0.90) {
                effMs = std::min(cfg.ms, 450.0);
                dynSoftCap = true;
            } else if (safeTop && p0Prob >= 0.70 && p0Prob >= 3.5 * std::max(1e-6, p1Prob)) {
                effMs = std::min(cfg.ms, 1200.0);
                dynSoftCap = true;
            }
        }

        int opp = player ^ 1;
        int oppA = rules::colA(opp);
        struct OppCard { int col, val, mult; };
        std::vector<OppCard> oppCards;
        std::vector<std::pair<int, int>> oppDeck;
        int totOppCards = 0;
        for (int X = oppA; X <= oppA + 1; X++) {
            for (int v = 9; v >= 1; v--) {
                int q = rootGS.cnt[X][v];
                if (q > 0) {
                    oppCards.push_back({X, v, q});
                    totOppCards += q;
                    for (int t = 0; t < q; t++) oppDeck.push_back({X, v});
                }
            }
        }
        // If opponent has 0 remaining cards, fall back to gmr3
        if (totOppCards == 0) return gmr3Move(rootGS, player, cc, cv, cfg);

        uint64_t h = splitmix64(0x2B10CULL);
        h = splitmix64(h ^ (uint64_t)player); h = splitmix64(h ^ (uint64_t)cc); h = splitmix64(h ^ (uint64_t)cv);
        for (int cell = 0; cell < NCELL; cell++) if (rootGS.color[cell]) h = splitmix64(h ^ ((uint64_t)cell | ((uint64_t)rootGS.color[cell] << 8) | ((uint64_t)rootGS.value[cell] << 12)));
        for (int c = 1; c <= 4; c++) for (int v = 1; v <= 9; v++) h = splitmix64(h ^ ((uint64_t)(c * 16 + v) << 20) ^ (uint64_t)rootGS.cnt[c][v]);
        RNG rng{h ? h : 1};

        // ========== STAGE 1: Fast Stratified CRN Screening of all C candidates ==========
        int NF = std::min(C, std::max(2, cfg.forceF > 0 ? cfg.forceF : 3));
        std::vector<int> finalists;
        std::vector<double> s1Score(C, 0.0);

        if (C <= NF) {
            for (int i = 0; i < C; i++) finalists.push_back(i);
        } else {
            double s1Ms = cfg.ms * cfg.s1Frac;
            int s1EvCap = (cfg.evalCap > 0) ? std::max(80, (int)(cfg.evalCap * cfg.s1Frac)) : 0;
            std::vector<Fut> s1Futs;
            std::vector<std::vector<float>> s1Out(C);
            std::vector<std::vector<uint8_t>> s1Imm(C);
            int s1Nf = 0;
            size_t stratPos = 0;
            std::vector<std::pair<int, int>> stratCycle = oppDeck;
            auto nextStrat = [&](int& oc, int& ov) {
                if (stratPos == 0 || stratPos >= stratCycle.size()) {
                    stratPos = 0;
                    for (int i = (int)stratCycle.size() - 1; i > 0; i--) {
                        int j = rng_int(rng, i + 1);
                        std::swap(stratCycle[i], stratCycle[j]);
                    }
                }
                oc = stratCycle[stratPos].first; ov = stratCycle[stratPos].second; stratPos++;
            };

            auto s1Ok = [&]() -> bool {
                if (s1Nf >= 96) return false;
                if (s1EvCap > 0) return st.nnEvals < s1EvCap;
                return elapsedMs() < s1Ms;
            };

            int zeroWaves = 0;
            while (s1Nf == 0 || s1Ok()) {
                int chunkF = std::max(4, 64 / std::max(1, C));
                chunkF = std::min(chunkF, 96 - s1Nf);
                if (chunkF <= 0) break;
                for (int k = 0; k < chunkF; k++) {
                    int fc = 0, fv = 0; nextStrat(fc, fv);
                    Fut F; makeStratifiedFuture(rootGS, opp, fc, fv, F, rng);
                    s1Futs.push_back(F);
                }
                for (int c = 0; c < C; c++) { s1Out[c].resize(s1Nf + chunkF, 0.f); s1Imm[c].resize(s1Nf + chunkF, 0); }

                std::vector<Roll> R;
                R.reserve((size_t)C * chunkF);
                for (int ci = 0; ci < C; ci++) {
                    for (int fi = s1Nf; fi < s1Nf + chunkF; fi++) {
                        Roll r{};
                        r.gs = rootGS; applyMove(r.gs, cands[ci], cc, cv);
                        r.F = &s1Futs[fi]; r.pos[0] = r.pos[1] = 0;
                        r.cur = opp; r.passes = 0; r.rootP = player;
                        r.ci = ci; r.fi = fi; r.dead = dead0;
                        if (findWin(r.gs, cands[ci], cc)) { r.out = 1.f; r.active = false; }
                        else if (!rollAdvance(r)) {
                            r.active = false;
                            if (r.out < -0.5f && r.pos[opp] == 1 && r.pos[player] == 0) s1Imm[ci][fi] = 1;
                        } else if (rollShortcut(r)) r.active = false;
                        else r.active = true;
                        R.push_back(r);
                    }
                }
                int bEv = st.nnEvals;
                for (;;) {
                    std::vector<EvalJob> jobs;
                    std::vector<int> activeIdx;
                    for (size_t i = 0; i < R.size(); i++) {
                        auto& r = R[i];
                        while (r.active) {
                            r.key = rules::nnKey(r.gs, r.cur, r.cc, r.cv);
                            const auto* ce = cache.find(r.key);
                            if (!ce) break;
                            if (cfg.rollTrunc >= 0 && r.steps >= cfg.rollTrunc) {
                                double v = clampDead((double)ce->val, r.dead, r.cur);
                                r.out = (float)((r.cur == r.rootP) ? v : -v);
                                r.active = false; break;
                            }
                            applyMove(r.gs, ce->topCells[0], r.cc, r.cv);
                            r.cur ^= 1; r.steps++;
                            if (!rollAdvance(r) || rollShortcut(r)) { r.active = false; break; }
                        }
                        if (r.active) {
                            activeIdx.push_back((int)i);
                            EvalJob jb; jb.gs = r.gs; jb.player = r.cur; jb.cc = r.cc; jb.cv = r.cv;
                            jb.nl = r.nl; memcpy(jb.legal, r.legal, sizeof(int) * r.nl); jb.key = r.key;
                            jobs.push_back(jb);
                        }
                    }
                    if (activeIdx.empty()) break;
                    st.nnEvals += runBatchJobs(jobs);
                    for (int idx : activeIdx) {
                        auto& r = R[idx];
                        const auto* ce = cache.find(r.key);
                        if (!ce) { r.active = false; continue; }
                        if (cfg.rollTrunc >= 0 && r.steps >= cfg.rollTrunc) {
                            double v = clampDead((double)ce->val, r.dead, r.cur);
                            r.out = (float)((r.cur == r.rootP) ? v : -v);
                            r.active = false;
                        } else {
                            applyMove(r.gs, ce->topCells[0], r.cc, r.cv);
                            r.cur ^= 1; r.steps++;
                            if (!rollAdvance(r) || rollShortcut(r)) r.active = false;
                        }
                    }
                }
                for (auto& r : R) s1Out[r.ci][r.fi] = r.out;
                s1Nf += chunkF;
                if (st.nnEvals == bEv) { if (++zeroWaves >= 2) break; }
                else zeroWaves = 0;
            }

            std::vector<std::pair<double, int>> rk;
            for (int a = 0; a < C; a++) {
                double nwS = 0.0; int nwC = 0;
                for (int f = 0; f < s1Nf; f++) if (!s1Imm[a][f]) { nwS += s1Out[a][f]; nwC++; }
                s1Score[a] = (nwC > 0) ? (-candRisk[a] + (1.0 - candRisk[a]) * (nwS / nwC)) : -1.0;
                rk.push_back({s1Score[a], a});
            }
            std::sort(rk.begin(), rk.end(), [](auto& x, auto& y) { return x.first > y.first; });
            finalists.push_back(0); // always include cand 0 = ptop at index 0!
            for (auto& pr : rk) {
                if ((int)finalists.size() >= NF) break;
                if (pr.second != 0) finalists.push_back(pr.second);
            }
        }

        // ========== STAGE 2: Exact-Ply-1 Chance × Opponent-Minimax × CRN Continuation Rollouts ==========
        const int F = (int)finalists.size();
        const int NC = (int)oppCards.size();
        const int maxB = std::max(1, std::min(3, cfg.maxB));

        struct BranchInfo {
            GS gsAfterDraw;
            int deadAfterDraw = 0;
            bool terminal = false;
            double termVal = 0.0; // root's perspective
            bool oppPass = false;
            int nRep = 0;
            int repCells[3] = {0, 0, 0};
            uint64_t key = 0;
        };

        std::vector<std::vector<BranchInfo>> br(F, std::vector<BranchInfo>(NC));
        std::vector<EvalJob> p1Jobs;
        p1Jobs.reserve((size_t)F * NC);

        for (int fi = 0; fi < F; fi++) {
            GS gAfter = rootGS;
            applyMove(gAfter, cands[finalists[fi]], cc, cv);
            for (int k = 0; k < NC; k++) {
                auto& b = br[fi][k];
                b.gsAfterDraw = gAfter;
                b.gsAfterDraw.cnt[oppCards[k].col][oppCards[k].val]--;
                int lm[MAXMV]; int n = genMoves(b.gsAfterDraw, oppCards[k].val, lm);
                if (n == 0) {
                    b.oppPass = true;
                    b.deadAfterDraw = rules::deadMask(b.gsAfterDraw, b.gsAfterDraw.cnt, 0, 0, dead0);
                    if (b.deadAfterDraw == 3) { b.terminal = true; b.termVal = 0.0; }
                    else { b.nRep = 1; b.repCells[0] = -1; }
                } else {
                    bool oppWins = false;
                    for (int j = 0; j < n; j++) if (findWin(b.gsAfterDraw, lm[j], oppCards[k].col)) { oppWins = true; break; }
                    if (oppWins) {
                        b.terminal = true; b.termVal = -1.0;
                    } else {
                        b.deadAfterDraw = rules::deadMask(b.gsAfterDraw, b.gsAfterDraw.cnt, oppCards[k].col, oppCards[k].val, dead0);
                        if (b.deadAfterDraw == 3) { b.terminal = true; b.termVal = 0.0; }
                        else if (n == 1) { b.nRep = 1; b.repCells[0] = lm[0]; }
                        else {
                            b.key = rules::nnKey(b.gsAfterDraw, opp, oppCards[k].col, oppCards[k].val);
                            if (cache.find(b.key) == nullptr) {
                                EvalJob jb;
                                jb.gs = b.gsAfterDraw; jb.player = opp; jb.cc = oppCards[k].col; jb.cv = oppCards[k].val;
                                jb.nl = n; memcpy(jb.legal, lm, sizeof(int) * n); jb.key = b.key;
                                p1Jobs.push_back(jb);
                            }
                        }
                    }
                }
            }
        }

        // ONE batched 4T forward pass evaluates ALL non-terminal (F x NC) ply-1 opponent positions!
        st.nnEvals += runBatchJobs(p1Jobs);

        // Select opponent's selective minimax replies (B=1 when forced, B=2..3 when contested/tactical!)
        int totalBranches = 0;
        for (int fi = 0; fi < F; fi++) {
            for (int k = 0; k < NC; k++) {
                auto& b = br[fi][k];
                if (b.terminal || b.nRep > 0) { if (!b.terminal) totalBranches += b.nRep; continue; }
                const auto* ce = cache.find(b.key);
                if (!ce || ce->topN == 0) {
                    int lm[MAXMV]; int n = genMoves(b.gsAfterDraw, oppCards[k].val, lm);
                    b.nRep = 1; b.repCells[0] = lm[0];
                } else {
                    b.repCells[0] = ce->topCells[0];
                    b.nRep = 1;
                    if (maxB > 1 && ce->topN > 1) {
                        // Compute my threat after opp's top-0 reply to detect defensive/tactical alt replies
                        GS gR0 = b.gsAfterDraw;
                        applyMove(gR0, ce->topCells[0], oppCards[k].col, oppCards[k].val);
                        double myWinAfterR0 = oppWinProb(gR0, player);

                        for (int j = 1; j < ce->topN && b.nRep < maxB; j++) {
                            bool take = (ce->topProbs[j] >= (float)cfg.oppPThresh);
                            if (!take && ce->topProbs[j] >= 0.03f) {
                                GS gRj = b.gsAfterDraw;
                                applyMove(gRj, ce->topCells[j], oppCards[k].col, oppCards[k].val);
                                // Take tactical reply if it cuts root's threat OR creates a strong opp threat!
                                if (oppWinProb(gRj, player) < myWinAfterR0 - 1e-6 || oppWinProb(gRj, opp) >= 0.08) {
                                    take = true;
                                }
                            }
                            if (take) b.repCells[b.nRep++] = ce->topCells[j];
                        }
                    }
                }
                totalBranches += b.nRep;
            }
        }

        // Storage for per-future rollout outcomes: vals[fi][k][j][f]
        std::vector<std::vector<std::vector<std::vector<float>>>> vals(
            F, std::vector<std::vector<std::vector<float>>>(NC));
        for (int fi = 0; fi < F; fi++)
            for (int k = 0; k < NC; k++)
                vals[fi][k].resize(std::max(1, br[fi][k].nRep));

        int nF = 0;
        const int MAX_STAGE2_F = 192;
        const int contTrunc = std::max(1, cfg.rollTrunc - 1); // after opp's ply-1 reply -> total depth = rollTrunc!

        auto s2Ok = [&]() -> bool {
            if (nF >= MAX_STAGE2_F) return false;
            if (cfg.evalCap > 0) return st.nnEvals < cfg.evalCap;
            return elapsedMs() < cfg.ms * 0.89;
        };

        // Helper: make a continuation future AFTER opponent already drew (oppCol, oppVal)
        auto makeContFuture = [&](int oppCol, int oppVal, Fut& Fu) {
            GS gTmp = rootGS;
            gTmp.cnt[oppCol][oppVal]--;
            makeFuture(gTmp, Fu, rng);
        };

        int zeroEvalWaves = 0;
        while ((nF == 0 || s2Ok()) && totalBranches > 0) {
            // Wave size: 1..4 continuation futures per card type k!
            // Each future generates `totalBranches` (~50-90) rollouts -> 1..2 futures already fills 64-128 batch!
            double remMs = (cfg.evalCap > 0) ? 1000.0 : (cfg.ms * 0.89 - elapsedMs());
            int chunkF = (totalBranches <= 45 && remMs > 250.0) ? 2 : 1;
            chunkF = std::min(chunkF, MAX_STAGE2_F - nF);
            if (chunkF <= 0) break;

            // Build shared continuation futures: contFuts[k][cf] is shared across ALL fi in F AND ALL opp replies j!
            std::vector<std::vector<Fut>> contFuts(NC, std::vector<Fut>(chunkF));
            for (int k = 0; k < NC; k++) {
                for (int cf = 0; cf < chunkF; cf++) {
                    makeContFuture(oppCards[k].col, oppCards[k].val, contFuts[k][cf]);
                }
            }

            struct R2 {
                Roll r;
                int fi, k, j, fIdx;
            };
            std::vector<R2> R;
            R.reserve((size_t)totalBranches * chunkF);

            for (int fi = 0; fi < F; fi++) {
                for (int k = 0; k < NC; k++) {
                    const auto& b = br[fi][k];
                    if (b.terminal) continue;
                    for (int j = 0; j < b.nRep; j++) {
                        vals[fi][k][j].resize(nF + chunkF, 0.f);
                        for (int cf = 0; cf < chunkF; cf++) {
                            R2 item;
                            item.fi = fi; item.k = k; item.j = j; item.fIdx = nF + cf;
                            auto& r = item.r;
                            r = Roll{};
                            r.gs = b.gsAfterDraw;
                            r.F = &contFuts[k][cf];
                            r.pos[0] = r.pos[1] = 0;
                            r.rootP = player;
                            r.dead = b.deadAfterDraw;
                            if (b.oppPass) {
                                r.cur = player; r.passes = 1;
                            } else {
                                applyMove(r.gs, b.repCells[j], oppCards[k].col, oppCards[k].val);
                                r.cur = player; r.passes = 0;
                            }
                            if (!rollAdvance(r) || rollShortcut(r)) r.active = false;
                            else r.active = true;
                            R.push_back(std::move(item));
                        }
                    }
                }
            }

            int bEv = st.nnEvals;
            for (;;) {
                std::vector<EvalJob> jobs;
                std::vector<int> activeIdx;
                for (size_t i = 0; i < R.size(); i++) {
                    auto& r = R[i].r;
                    while (r.active) {
                        r.key = rules::nnKey(r.gs, r.cur, r.cc, r.cv);
                        const auto* ce = cache.find(r.key);
                        if (!ce) break;
                        if (r.steps >= contTrunc) {
                            double v = clampDead((double)ce->val, r.dead, r.cur);
                            r.out = (float)((r.cur == r.rootP) ? v : -v);
                            r.active = false; break;
                        }
                        applyMove(r.gs, ce->topCells[0], r.cc, r.cv);
                        r.cur ^= 1; r.steps++;
                        if (!rollAdvance(r) || rollShortcut(r)) { r.active = false; break; }
                    }
                    if (r.active) {
                        activeIdx.push_back((int)i);
                        EvalJob jb; jb.gs = r.gs; jb.player = r.cur; jb.cc = r.cc; jb.cv = r.cv;
                        jb.nl = r.nl; memcpy(jb.legal, r.legal, sizeof(int) * r.nl); jb.key = r.key;
                        jobs.push_back(jb);
                    }
                }
                if (activeIdx.empty()) break;
                st.nnEvals += runBatchJobs(jobs);
                for (int idx : activeIdx) {
                    auto& r = R[idx].r;
                    const auto* ce = cache.find(r.key);
                    if (!ce) { r.active = false; continue; }
                    if (r.steps >= contTrunc) {
                        double v = clampDead((double)ce->val, r.dead, r.cur);
                        r.out = (float)((r.cur == r.rootP) ? v : -v);
                        r.active = false;
                    } else {
                        applyMove(r.gs, ce->topCells[0], r.cc, r.cv);
                        r.cur ^= 1; r.steps++;
                        if (!rollAdvance(r) || rollShortcut(r)) r.active = false;
                    }
                }
            }

            for (const auto& item : R) {
                vals[item.fi][item.k][item.j][item.fIdx] = item.r.out;
            }
            nF += chunkF;
            if (st.nnEvals == bEv) { if (++zeroEvalWaves >= 2 && nF >= 6) break; }
            else zeroEvalWaves = 0;
        }

        // Aggregate exact ply-1 chance expectation with Zero-Jensen-Bias paired-SE opponent minimax!
        std::vector<std::vector<double>> Q2vec(F, std::vector<double>(std::max(1, nF), 0.0));
        std::vector<double> Q2mean(F, 0.0);

        for (int fi = 0; fi < F; fi++) {
            for (int k = 0; k < NC; k++) {
                double w = (double)oppCards[k].mult / (double)totOppCards;
                const auto& b = br[fi][k];
                if (b.terminal || nF == 0) {
                    double tv = b.terminal ? b.termVal : 0.0;
                    for (int f = 0; f < std::max(1, nF); f++) Q2vec[fi][f] += w * tv;
                    continue;
                }
                // Pick opponent's best reply j (minimizing root's value!) with paired-SE guard against Jensen bias!
                int bestJ = 0;
                double mean0 = 0.0;
                for (int f = 0; f < nF; f++) mean0 += vals[fi][k][0][f];
                mean0 /= nF;
                double bestMean = mean0;

                for (int j = 1; j < b.nRep; j++) {
                    double s = 0.0, s2 = 0.0;
                    for (int f = 0; f < nF; f++) {
                        double d = (double)vals[fi][k][j][f] - (double)vals[fi][k][0][f];
                        s += d; s2 += d * d;
                    }
                    double dm = s / nF;
                    double vr = std::max(0.0, s2 / nF - dm * dm);
                    double se = (nF > 1) ? sqrt(vr / (nF - 1)) : 0.0;
                    double mj = mean0 + dm;
                    // Opponent switches to j if it strictly hurts root beyond oppZ * SE!
                    if (mj < bestMean && dm < -cfg.oppZ * se && dm < -1e-6) {
                        bestMean = mj;
                        bestJ = j;
                    }
                }
                for (int f = 0; f < nF; f++) Q2vec[fi][f] += w * (double)vals[fi][k][bestJ][f];
            }
            double s = 0.0;
            for (double x : Q2vec[fi]) s += x;
            Q2mean[fi] = s / Q2vec[fi].size();
        }

        // Final root selection: paired-CRN Z-test over exact-chance-averaged futures against cand 0 (fi == 0)!
        int bestFi = 0;
        double bestQ = Q2mean[0];
        for (int fi = 1; fi < F; fi++) {
            if (Q2mean[fi] > bestQ) { bestQ = Q2mean[fi]; bestFi = fi; }
        }

        int chosen = cands[finalists[0]];
        double chosenQ = Q2mean[0];
        if (bestFi > 0 && nF >= 2) {
            double s = 0.0, s2 = 0.0;
            for (int f = 0; f < nF; f++) {
                double d = Q2vec[bestFi][f] - Q2vec[0][f];
                s += d; s2 += d * d;
            }
            double dm = s / nF;
            double vr = std::max(0.0, s2 / nF - dm * dm);
            double se = sqrt(vr / std::max(1, nF - 1));
            if (dm > cfg.rollZ * se && dm > 0.0) {
                chosen = cands[finalists[bestFi]];
                chosenQ = Q2mean[bestFi];
            }
        } else if (bestFi > 0 && Q2mean[bestFi] > Q2mean[0] + 0.05) {
            chosen = cands[finalists[bestFi]];
            chosenQ = Q2mean[bestFi];
        }

        st.move = chosen;
        st.bestQ = chosenQ;
        st.overridden = (chosen != st.ptop);
        st.depthReached = 20 + cfg.rollTrunc; // marker for 2-ply minimax + rollout
        st.ms = elapsedMs();
        return st;
    }

    MoveStats chooseMove(const GS& gs, int player, int cc, int cv, const EngCfg& cfg, ExtProc* ext) {
        switch (cfg.type) {
            case EngType::GREEDY: return greedyMove(gs, player, cc, cv);
            case EngType::GM:     return gmMove(gs, player, cc, cv, cfg);
            case EngType::GMR:    return gmrMove(gs, player, cc, cv, cfg);
            case EngType::GMR3:   return gmr3Move(gs, player, cc, cv, cfg);
            case EngType::GM2R:   return gm2rMove(gs, player, cc, cv, cfg);
            case EngType::GMP:    return gmpMove(gs, player, cc, cv, cfg);
            case EngType::PUCT:   return puctMove(gs, player, cc, cv, cfg);
            case EngType::ROLLOPT:return rolloptMove(gs, player, cc, cv, cfg);
            case EngType::EXT: {
                auto t0 = std::chrono::steady_clock::now();
                MoveStats st;
                int lm[MAXMV]; int nl = genMoves(gs, cv, lm);
                if (nl == 0) { st.move = -1; return st; }
                for (int i = 0; i < nl; i++) if (findWin(gs, lm[i], cc)) { st.move = lm[i]; return st; }
                if (nl == 1) { st.move = lm[0]; return st; }
                st.move = ext->query(gs, player, cc, cv);
                st.ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0;
                return st;
            }
        }
        return {};
    }
};

/* ================= Game Runner (Exact House Rules) ================= */
struct GameLog {
    uint64_t seed = 0;
    int pairIdx = 0, gi = 0, startPlayer = 0;
    int seatA = 0; // which seat (0 or 1) is Engine A
    int winner = -1; // 0, 1, or -1 draw
    int plies = 0;
    int8_t dcol[2][36], dval[2][36];
    struct MoveRec { int player, cc, cv, cell; double ms; int nnEvals, depth; double q; };
    std::vector<MoveRec> moves;
};

static void playOneGame(GMSearcher* S0, const EngCfg& cfg0, ExtProc* ext0,
                        GMSearcher* S1, const EngCfg& cfg1, ExtProc* ext1,
                        uint64_t seed, int pairIdx, int gi, int startPlayer, int seatA,
                        GameLog& log,
                        std::vector<double>& msAcc0, std::vector<double>& msAcc1,
                        long& nnAcc0, long& nnAcc1, long& ovr0, long& ovr1, long& eg0, long& eg1) {
    log = GameLog{};
    log.seed = seed; log.pairIdx = pairIdx; log.gi = gi; log.startPlayer = startPlayer; log.seatA = seatA;
    pairDecks(seed, log.dcol, log.dval);

    GS gs; initGS(gs);
    int pos[2] = {0, 0}, cur = startPlayer, passes = 0, plies = 0;

    for (;;) {
        if (plies >= 72) { log.winner = -1; break; }
        if (pos[cur] >= 36) {
            passes++;
            if (passes >= 2) { log.winner = -1; break; }
            cur ^= 1;
            continue;
        }
        int cc = log.dcol[cur][pos[cur]], cv = log.dval[cur][pos[cur]];
        pos[cur]++;
        gs.cnt[cc][cv]--;

        int lm[MAXMV]; int nl = genMoves(gs, cv, lm);
        if (nl == 0) {
            passes++;
            if (passes >= 2) { log.winner = -1; break; }
            cur ^= 1;
            continue;
        }
        passes = 0;

        GMSearcher* S = (cur == 0) ? S0 : S1;
        const EngCfg& cfg = (cur == 0) ? cfg0 : cfg1;
        ExtProc* ext = (cur == 0) ? ext0 : ext1;

        MoveStats st = S->chooseMove(gs, cur, cc, cv, cfg, ext);
        // Strict legality check!
        bool legalOk = false;
        for (int i = 0; i < nl; i++) if (lm[i] == st.move) { legalOk = true; break; }
        if (!legalOk) {
            fprintf(stderr, "ILLEGAL MOVE %d by engine %s at pair=%d gi=%d ply=%d!\n",
                    st.move, cfg.raw.c_str(), pairIdx, gi, plies);
            exit(9);
        }

        if (cur == 0) {
            msAcc0.push_back(st.ms); nnAcc0 += st.nnEvals;
            if (st.overridden) ovr0++;
            if (st.solvedExact) eg0++;
        } else {
            msAcc1.push_back(st.ms); nnAcc1 += st.nnEvals;
            if (st.overridden) ovr1++;
            if (st.solvedExact) eg1++;
        }

        log.moves.push_back({cur, cc, cv, st.move, st.ms, st.nnEvals, st.depthReached, st.bestQ});
        applyMove(gs, st.move, cc, cv);
        plies++;

        if (findWin(gs, st.move, cc)) { log.winner = cur; break; }
        cur ^= 1;
    }
    log.plies = plies;
}

static void writeGameJsonl(FILE* f, const GameLog& g, const std::string& engA, const std::string& engB) {
    if (!f) return;
    const std::string& p0 = (g.seatA == 0) ? engA : engB;
    const std::string& p1 = (g.seatA == 0) ? engB : engA;
    fprintf(f, "{\"pair\":%d,\"gi\":%d,\"seed\":%llu,\"start\":%d,\"p0\":\"%s\",\"p1\":\"%s\",\"winner\":%d,\"plies\":%d,\"d0\":[",
            g.pairIdx, g.gi, (unsigned long long)g.seed, g.startPlayer, p0.c_str(), p1.c_str(), g.winner, g.plies);
    for (int i = 0; i < 36; i++) fprintf(f, "%s[%d,%d]", i ? "," : "", (int)g.dcol[0][i], (int)g.dval[0][i]);
    fprintf(f, "],\"d1\":[");
    for (int i = 0; i < 36; i++) fprintf(f, "%s[%d,%d]", i ? "," : "", (int)g.dcol[1][i], (int)g.dval[1][i]);
    fprintf(f, "],\"moves\":[");
    for (size_t i = 0; i < g.moves.size(); i++) {
        const auto& m = g.moves[i];
        fprintf(f, "%s[%d,%d,%d,%d]", i ? "," : "", m.player, m.cc, m.cv, m.cell);
    }
    fprintf(f, "]}\n");
    fflush(f);
}

static void printLatencyStats(const char* tag, std::vector<double> ms, long nnTot, long ovr, long egSolved) {
    if (ms.empty()) return;
    std::sort(ms.begin(), ms.end());
    double sum = 0; for (double x : ms) sum += x;
    auto pc = [&](double q) { return ms[(size_t)(q * (ms.size() - 1) + 0.5)]; };
    printf("  %s: moves=%zu  mean=%.1fms p50=%.1fms p90=%.1fms p99=%.1fms max=%.1fms | nn/move=%.1f | ovr=%.1f%% | exactEG=%ld\n",
           tag, ms.size(), sum / ms.size(), pc(0.50), pc(0.90), pc(0.99), ms.back(),
           (double)nnTot / ms.size(), 100.0 * ovr / ms.size(), egSolved);
}

/* ================= Main ================= */
int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage:\n"
                        "  %s selftest MODEL.ts [--threads 4]\n"
                        "  %s nnbench  MODEL.ts [--threads 4] [--fp32]\n"
                        "  %s serve    MODEL.ts ENGINE [--threads 4]\n"
                        "  %s arena    MODEL.ts ENG_A ENG_B NPAIRS [--model2 M2] [--seed0 S] [--threads 4] [--dump F] [--out F] [--fp32]\n",
                argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    std::string mode = argv[1];
    std::string model1 = argv[2];
    int threads = 4;
    bool useBF16 = true;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fp32")) useBF16 = false;
    }
    threads = std::max(1, std::min(threads, 4)); // Strictly <= 4 CPU threads!

    if (mode == "nnbench") {
        nn_cpu::CPUModelPool pool;
        pool.load(model1.c_str(), threads, useBF16, true);
        printf("CPUModelPool loaded %s (threads=%d, %s, CL+BNfold+freeze)\n",
               model1.c_str(), threads, useBF16 ? "BF16" : "FP32");
        RNG rng{777ULL};
        std::vector<float> P(128 * 9 * NCELL), D(128 * 36), pol(128 * NCELL), val(128);
        for (int i = 0; i < 128; i++) {
            GS g; initGS(g);
            for (int k = 0; k < 12; k++) {
                int lm[MAXMV]; int nl = genMoves(g, 5, lm);
                if (nl > 0) applyMove(g, lm[rng_int(rng, nl)], (k & 1) ? 3 : 1, 5);
            }
            int lm[MAXMV]; int nl = genMoves(g, 6, lm);
            nn_cpu::encode_into(&P[i * 9 * NCELL], &D[i * 36], g, 0, 1, 6, lm, nl);
        }
        for (int B : {1, 8, 16, 32, 64, 128}) {
            for (int w = 0; w < 2; w++) pool.evalBatch(P.data(), D.data(), B, pol.data(), val.data());
            int iters = B <= 16 ? 20 : 10;
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; it++) pool.evalBatch(P.data(), D.data(), B, pol.data(), val.data());
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
            printf("  B=%3d: %6.2f ms/batch  (%7.1f pos/s, %.3f ms/pos)\n", B, dt * 1e3, B / dt, dt * 1e3 / B);
        }
        return 0;
    }

    if (mode == "selftest") {
        nn_cpu::CPUModelPool pool;
        pool.load(model1.c_str(), threads, useBF16, true);
        GMSearcher gm(&pool);
        // Check selftest with v2 champion default (gm:500)
        EngCfg cfg; parseEngCfg("gm:500", cfg);
        int fails = 0;

        // Test 1: Immediate 5-in-a-row win
        {
            GS gs; initGS(gs);
            for (int k = 0; k < 4; k++) { applyMove(gs, CENTER + k, 1, k + 1); gs.cnt[1][k + 1]--; }
            gs.cnt[1][9]--;
            auto st = gm.chooseMove(gs, 0, 1, 9, cfg, nullptr);
            bool ok = findWin(gs, st.move, 1);
            printf("selftest 1 (win-in-1): %s (cell=%d, %.1fms)\n", ok ? "PASS" : "FAIL", st.move, st.ms);
            if (!ok) fails++;
        }
        // Test 2: Must block opponent's closed 4-in-a-row
        {
            GS gs; initGS(gs);
            applyMove(gs, CENTER - 1, 1, 9); gs.cnt[1][9]--;
            for (int k = 0; k < 4; k++) { applyMove(gs, CENTER + k, 3, k + 1); gs.cnt[3][k + 1]--; }
            gs.cnt[1][9]--;
            auto st = gm.chooseMove(gs, 0, 1, 9, cfg, nullptr);
            GS g2 = gs; applyMove(g2, st.move, 1, 9);
            double r = oppWinProb(g2, 1);
            bool ok = (r < 1e-9);
            printf("selftest 2 (must-block): %s (cell=%d, oppWinProb=%.4f, %.1fms)\n", ok ? "PASS" : "FAIL", st.move, r, st.ms);
            if (!ok) fails++;
        }
        // Test 3: Exact endgame trigger & optimality check (open 3-in-a-row -> double-ended 4 = proven +1.0!)
        {
            GS gs; initGS(gs);
            for (int c = 1; c <= 4; c++) for (int v = 1; v <= 9; v++) gs.cnt[c][v] = 0;
            for (int k = 0; k < 3; k++) applyMove(gs, CENTER + k, 1, 7);
            applyMove(gs, CENTER + GRID, 3, 5);
            applyMove(gs, CENTER + GRID + 1, 3, 5);
            gs.cnt[1][8] = 1; gs.cnt[3][6] = 1; gs.cnt[3][5] = 1;
            auto st = gm.chooseMove(gs, 0, 1, 9, cfg, nullptr);
            bool ok = st.solvedExact && st.bestQ > 0.99 && (st.move == CENTER - 1 || st.move == CENTER + 3);
            printf("selftest 3 (exact-EG): %s (cell=%d, solved=%d, Q=%.4f, %.1fms)\n",
                   ok ? "PASS" : "FAIL", st.move, (int)st.solvedExact, st.bestQ, st.ms);
            if (!ok) fails++;
        }
        printf("selftest: %s\n", fails ? "FAILED" : "ALL PASS");
        return fails ? 1 : 0;
    }

    if (mode == "serve") {
        if (argc < 4) { fprintf(stderr, "serve needs MODEL.ts ENGINE\n"); return 1; }
        EngCfg cfg;
        if (!parseEngCfg(argv[3], cfg)) { fprintf(stderr, "Bad engine spec: %s\n", argv[3]); return 1; }
        nn_cpu::CPUModelPool pool;
        pool.load(model1.c_str(), threads, useBF16, true);
        GMSearcher gm(&pool);

        char* line = nullptr; size_t capl = 0; ssize_t len;
        setvbuf(stdout, nullptr, _IOLBF, 0);
        while ((len = getline(&line, &capl, stdin)) > 0) {
            char* p = line;
            int player = (int)strtol(p, &p, 10);
            int cc = (int)strtol(p, &p, 10);
            int cv = (int)strtol(p, &p, 10);
            int nb = (int)strtol(p, &p, 10);
            GS gs; memset(&gs, 0, sizeof gs);
            for (int i = 0; i < nb; i++) {
                int cell = (int)strtol(p, &p, 10), col = (int)strtol(p, &p, 10), val = (int)strtol(p, &p, 10);
                applyMove(gs, cell, col, val);
            }
            for (int c = 1; c <= 4; c++)
                for (int v = 1; v <= 9; v++) gs.cnt[c][v] = (int)strtol(p, &p, 10);
            auto st = gm.chooseMove(gs, player, cc, cv, cfg, nullptr);
            printf("%d\n", st.move);
            fflush(stdout);
        }
        free(line);
        return 0;
    }

    if (mode == "arena") {
        if (argc < 6) { fprintf(stderr, "arena needs MODEL.ts ENG_A ENG_B NPAIRS\n"); return 1; }
        EngCfg cfgA, cfgB;
        if (!parseEngCfg(argv[3], cfgA) || !parseEngCfg(argv[4], cfgB)) {
            fprintf(stderr, "Bad engine spec(s): %s / %s\n", argv[3], argv[4]);
            return 1;
        }
        int npairs = atoi(argv[5]);
        std::string model2, dumpPath, outPath;
        uint64_t seed0 = 10000;
        for (int i = 6; i < argc; i++) {
            if (!strcmp(argv[i], "--model2") && i + 1 < argc) model2 = argv[++i];
            else if (!strcmp(argv[i], "--seed0") && i + 1 < argc) seed0 = strtoull(argv[++i], nullptr, 10);
            else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dumpPath = argv[++i];
            else if (!strcmp(argv[i], "--out") && i + 1 < argc) outPath = argv[++i];
        }

        nn_cpu::CPUModelPool pool1, pool2;
        bool need1 = (cfgA.type != EngType::EXT && cfgA.netIdx == 0) || (cfgB.type != EngType::EXT && cfgB.netIdx == 0);
        bool need2 = (cfgA.type != EngType::EXT && cfgA.netIdx == 1) || (cfgB.type != EngType::EXT && cfgB.netIdx == 1);
        if (need1) pool1.load(model1.c_str(), threads, useBF16, true);
        if (need2) {
            if (model2.empty()) { fprintf(stderr, "n2: engine requires --model2\n"); return 1; }
            pool2.load(model2.c_str(), threads, useBF16, true);
        }

        GMSearcher sA(cfgA.netIdx ? &pool2 : &pool1);
        GMSearcher sB(cfgB.netIdx ? &pool2 : &pool1);
        ExtProc extA, extB;
        if (cfgA.type == EngType::EXT && !extA.start(cfgA.extCmd)) { fprintf(stderr, "Failed extA: %s\n", cfgA.extCmd.c_str()); return 1; }
        if (cfgB.type == EngType::EXT && !extB.start(cfgB.extCmd)) { fprintf(stderr, "Failed extB: %s\n", cfgB.extCmd.c_str()); return 1; }

        FILE* fdump = dumpPath.empty() ? nullptr : fopen(dumpPath.c_str(), "w");
        FILE* fout  = outPath.empty()  ? nullptr : fopen(outPath.c_str(), "w");

        printf("ARENA: A=%s (%s)  vs  B=%s (%s)  | %d pairs (seed0=%llu, threads=%d, %s)\n",
               cfgA.raw.c_str(), cfgA.netIdx ? model2.c_str() : model1.c_str(),
               cfgB.raw.c_str(), cfgB.netIdx ? model2.c_str() : model1.c_str(),
               npairs, (unsigned long long)seed0, threads, useBF16 ? "BF16" : "FP32");
        fflush(stdout);

        int aw = 0, bw = 0, dr = 0;
        std::vector<double> pairPts;
        std::vector<double> msA, msB;
        long nnA = 0, nnB = 0, ovrA = 0, ovrB = 0, egA = 0, egB = 0;
        auto tAll = std::chrono::steady_clock::now();

        for (int p = 0; p < npairs; p++) {
            uint64_t sd = seed0 + (uint64_t)p;
            int start = p & 1;
            double pScoreA = 0.0;
            char r1 = 'D', r2 = 'D';

            // Game 0: A is seat 0, B is seat 1
            GameLog g0;
            playOneGame(&sA, cfgA, &extA, &sB, cfgB, &extB, sd, p, 0, start, 0, g0,
                        msA, msB, nnA, nnB, ovrA, ovrB, egA, egB);
            if (g0.winner == 0) { aw++; pScoreA += 1.0; r1 = 'A'; }
            else if (g0.winner == 1) { bw++; r1 = 'B'; }
            else { dr++; pScoreA += 0.5; r1 = 'D'; }
            writeGameJsonl(fdump, g0, cfgA.raw, cfgB.raw);

            // Game 1: B is seat 0, A is seat 1 (swapped seats, identical decks & start player!)
            GameLog g1;
            playOneGame(&sB, cfgB, &extB, &sA, cfgA, &extA, sd, p, 1, start, 1, g1,
                        msB, msA, nnB, nnA, ovrB, ovrA, egB, egA);
            if (g1.winner == 1) { aw++; pScoreA += 1.0; r2 = 'A'; }
            else if (g1.winner == 0) { bw++; r2 = 'B'; }
            else { dr++; pScoreA += 0.5; r2 = 'D'; }
            writeGameJsonl(fdump, g1, cfgA.raw, cfgB.raw);

            pairPts.push_back(pScoreA * 0.5); // in {0, 0.25, 0.5, 0.75, 1.0}
            if (fout) {
                fprintf(fout, "{\"pair\":%d,\"seed\":%llu,\"r1\":\"%c\",\"r2\":\"%c\",\"scoreA\":%.2f}\n",
                        p, (unsigned long long)sd, r1, r2, pScoreA * 0.5);
                fflush(fout);
            }

            if ((p + 1) % std::max(1, npairs / 10) == 0 || p + 1 == npairs) {
                double mean = 0.0;
                for (double x : pairPts) mean += x;
                mean /= pairPts.size();
                double var = 0.0;
                for (double x : pairPts) var += (x - mean) * (x - mean);
                double se = (pairPts.size() > 1) ? sqrt(var / (pairPts.size() * (pairPts.size() - 1))) : 0.0;
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tAll).count();
                printf("  [%3d/%3d pairs, %.1fs] A=%d B=%d D=%d | scoreA=%.1f%% +- %.1f%% (z=%+.2f)\n",
                       p + 1, npairs, dt, aw, bw, dr, 100.0 * mean, 100.0 * se, se > 1e-9 ? (mean - 0.5) / se : 0.0);
                fflush(stdout);
            }
        }

        double mean = 0.0; for (double x : pairPts) mean += x; mean /= std::max(1, (int)pairPts.size());
        double var = 0.0; for (double x : pairPts) var += (x - mean) * (x - mean);
        double se = (pairPts.size() > 1) ? sqrt(var / (pairPts.size() * (pairPts.size() - 1))) : 0.0;
        double dec = (aw + bw > 0) ? 100.0 * aw / (aw + bw) : 50.0;
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tAll).count();
        printf("FINAL (%d pairs = %d games, %.1fs): A=%d (%.1f%%) B=%d (%.1f%%) D=%d | decA=%.1f%% | scoreA=%.2f%% +- %.2f%% (z=%+.2f)\n",
               npairs, 2 * npairs, dt, aw, 50.0 * aw / npairs, bw, 50.0 * bw / npairs, dr, dec,
               100.0 * mean, 100.0 * se, se > 1e-9 ? (mean - 0.5) / se : 0.0);
        printLatencyStats("A", msA, nnA, ovrA, egA);
        printLatencyStats("B", msB, nnB, ovrB, egB);
        if (fdump) fclose(fdump);
        if (fout) fclose(fout);
        return 0;
    }

    fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}

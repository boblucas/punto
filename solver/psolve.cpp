/* psolve14.cpp -- exact Punto solver, bitboard re-engineering of psolve13 (same rules, same search, same values).
 * K in {1,2} copies of every card, C in {1,2} colours per player. Rules: see SPACE.md / psolve13.cpp.
 *
 * Board: absolute 11x11 window (the first card is at the centre, the box is at most 6x6, so every card and every
 * segment that can still fit a box lies inside it), bit index x*11+y in an unsigned __int128.
 * Incremental per-segment colour counts (segment = L consecutive cells in one of 4 directions): a cell completes a
 * colour-X line iff it is the missing cell of a segment holding L-1 visible X cards ("near-full" bitset per colour).
 * Hence wins, threat cells, sure wins and the opponent's sure win after a move are a few mask operations, and the
 * threat analysis of psolve13 (survival of threat cells after a move) is replaced by an exact re-test on the child.
 *
 * PS_HYPER: 1 full-box hypergraph key (UNSOUND, kept for reference), 4 general structural key (exact), 7 = 4 plus,
 * once the box is full: adjacency kept only around illegal empty cells, cells on no live line reduced to their n lowest
 * non-inert dump thresholds (COMPRESSION_IDEAS.md, Theorems 1-2). 5/6 are intermediate steps of 7.
 * Search (env switches as psolve13, "0" disables): PS_THREAT, PS_PTHR, PS_DEAD (+PS_WITNESS), PS_VCOMP, PS_SYM,
 * PS_SIMDKEY, PS_CSYM, PS_ETC (PS_ETC_MIN), PS_STAR2, PS_ENDFAST, PS_HIST, PS_DESC, PS_NOSTORE, PS_HUGE,
 * PS_LINE_CAP (deck bounds for K=C=1, V<=6, V-L in {0,1}; also K=1, C=2, V=L<=5),
 * PS_LINE_MOVES, PS_NEUTRAL (tight two-colour search), PS_LINE_DEPTH (finite certificate, see LINE_CAPS_2.md),
 * PS_FORCE128, PS_THREADS, PS_SPLIT, PS_KILL (one-move kills, C == 1; see V6L5_STRUCTURE.md; PS_KILL_MIN).  Exact arithmetic as psolve13 (ONE = a0! b0!, int64 or __int128).
 *
 * Build: g++ -O3 -march=native -pthread -o psolve14 psolve14.cpp
 * Usage: [PS_THREADS=16] ./psolve14 V L B K C [log2_slots=26]
 *        ./psolve14 pos V L B K C [log2_slots] < positions   (format as ref_kc: value for the player to move)
 */
#ifndef PS14_CORE
#define PS14_CORE
#if defined(PS_VERIFY_PAIRS) && !defined(PS_SMALL3_RANKS)
#error "Pair verification requires a PS_SMALL3_RANKS specialized build"
#endif
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <chrono>
#include <atomic>
#include <array>
#include <thread>
#include <string>
#include <fstream>
#include <iostream>
#include <sstream>
#include <set>
#include <map>
#include <numeric>
#include <deque>
#include <utility>
#include <algorithm>
#include <type_traits>
#include <cmath>
#include <sys/mman.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <mutex>
#include <shared_mutex>
#include <memory>
#include <unordered_map>
#include <immintrin.h>

// Optional tight-line probability bounds. Build and runtime flags are in SQUARE_BOUNDS.md.
#ifdef PS_CORRIDOR_FFI
extern "C" void punto_corridor_bounds(uint8_t v, uint8_t b, uint8_t p, const uint8_t *grid,
                                     uint8_t width, const uint16_t *hands, const uint64_t *occupied,
                                     const uint8_t *box, size_t limit, bool cards, bool committed, uint64_t *out);
extern "C" void punto_corridor_stats(uint64_t *out);
#endif
#ifdef PS_SMALL3_RANKS
using BB = uint64_t;
#ifdef PS_SMALL3_TWO
static constexpr int K=1, C=2;
#else
static constexpr int K=2, C=1;
#endif
static constexpr int V=PS_SMALL3_RANKS, L=3, B=4;
#if PS_SMALL3_RANKS == 9 && !defined(PS_VERIFY_PAIRS)
#error "The nine-rank specialization requires full-key score storage (-DPS_VERIFY_PAIRS)"
#endif
static_assert(V >= 3 && V <= (C==1?9:6));
static constexpr int G=8, NCELL=64, CEN=3, MAXSEG=512;
#else
typedef unsigned __int128 BB;
static int V, L, B, K, C;
static const int G = 11, NCELL = 121, CEN = 5, MAXSEG = 512;
#endif
static BB BIT[NCELL], FULLM, NOTY0, NOTY10, XR[G][G], YR[G][G];
static int XOF[NCELL], YOF[NCELL]; static BB NB8[NCELL];
static int16_t SEGAT[NCELL][4];                                  /* segment starting at a cell in direction d, or -1 */
static int16_t NBI[NCELL][8];                                    /* neighbour in direction d forwards (2d) and backwards (2d+1), or -1 */
static int NSEG; static BB SEGM[MAXSEG]; static int8_t SX0[MAXSEG], SX1[MAXSEG], SY0[MAXSEG], SY1[MAXSEG];
static uint16_t SEGOF[NCELL][24]; static uint8_t NSEGOF[NCELL]; static int SEGSTART[NCELL + 1];
static BB PAIR3[NCELL][16]; static uint8_t NPAIR3[NCELL];
static BB NEAR2[NCELL]; static uint8_t TORUS_IDX[NCELL];
static int USE_THREAT = 1, USE_ETC = 1, ETC_MIN = 4, USE_STAR2 = 1, USE_DEAD = 1, USE_WITNESS = 1, USE_HIST = 1,
           CARD_DESC = 1, NOSTORE = 2, USE_HUGE = 1, THREADS = 1, SPLIT = 2, USE_VCOMP = 1, USE_CSYM = 1, USE_SYM = 1,
           ENDFAST = 1, SIMDKEY = 1, PROGSEC = 30, USE_PTHR = 1, EGFAST = 1, NOORD = 0, USE_KILL = 1, KILL_MIN = 3;
static uint8_t SYMW[6][6][6][6][8], SYMSH[6][6][6][6][8];
static uint8_t SYMIDX[6][6][8][6][6];
static uint32_t POWK[12];
#ifdef PS_SMALL3_RANKS
static inline int ctz128(BB b){return __builtin_ctzll(b);}
static inline int pop128(BB b){return __builtin_popcountll(b);}
#else
static inline int ctz128(BB b){ uint64_t lo = (uint64_t)b; return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll((uint64_t)(b >> 64)); }
static inline int pop128(BB b){ return __builtin_popcountll((uint64_t)b) + __builtin_popcountll((uint64_t)(b >> 64)); }
#endif
static void initTables(){
    FULLM = 0; NOTY0 = 0; NOTY10 = 0;
    for (int i = 0; i < NCELL; i++){
        BIT[i] = (BB)1 << i; XOF[i] = i / G; YOF[i] = i % G; FULLM |= BIT[i];
        if (YOF[i] != 0) NOTY0 |= BIT[i];
        if (YOF[i] != G - 1) NOTY10 |= BIT[i];
    }
    for (int i = 0; i < NCELL; i++){ NB8[i] = 0; for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++){
        int x = i / G + dx, y = i % G + dy; if ((dx || dy) && x >= 0 && y >= 0 && x < G && y < G) NB8[i] |= (BB)1 << (x * G + y); } }
    for (int lo = 0; lo < G; lo++) for (int hi = 0; hi < G; hi++){
        XR[lo][hi] = 0; YR[lo][hi] = 0;
        for (int i = 0; i < NCELL; i++){ if (XOF[i] >= lo && XOF[i] <= hi) XR[lo][hi] |= BIT[i]; if (YOF[i] >= lo && YOF[i] <= hi) YR[lo][hi] |= BIT[i]; }
    }
    static const int D[4][2] = {{1,0},{0,1},{1,1},{1,-1}};
    for (int i = 0; i < NCELL; i++) for (int d = 0; d < 4; d++) for (int s = 0; s < 2; s++){
        int x = i / G + (s ? -D[d][0] : D[d][0]), y = i % G + (s ? -D[d][1] : D[d][1]);
        NBI[i][2 * d + s] = (int16_t)(x < 0 || y < 0 || x >= G || y >= G ? -1 : x * G + y);
    }
    NSEG = 0; memset(NSEGOF, 0, sizeof NSEGOF);
    for (int x = 0; x < G; x++) for (int y = 0; y < G; y++) for (int d = 0; d < 4; d++){
        if (d == 0) SEGSTART[x * G + y] = NSEG;
        int ex = x + (L - 1) * D[d][0], ey = y + (L - 1) * D[d][1];
        SEGAT[x * G + y][d] = -1;
        if (ex < 0 || ex >= G || ey < 0 || ey >= G) continue;
        SEGAT[x * G + y][d] = (int16_t)NSEG;
        BB m = 0; for (int k = 0; k < L; k++) m |= BIT[(x + k * D[d][0]) * G + y + k * D[d][1]];
        SEGM[NSEG] = m; SX0[NSEG] = (int8_t)std::min(x, ex); SX1[NSEG] = (int8_t)std::max(x, ex);
        SY0[NSEG] = (int8_t)std::min(y, ey); SY1[NSEG] = (int8_t)std::max(y, ey);
        for (int k = 0; k < L; k++){ int c = (x + k * D[d][0]) * G + y + k * D[d][1]; SEGOF[c][NSEGOF[c]++] = (uint16_t)NSEG; }
        NSEG++;
    }
    SEGSTART[NCELL] = NSEG;
    memset(NPAIR3, 0, sizeof NPAIR3);
    memset(NEAR2, 0, sizeof NEAR2);
    for (int i = 0; i < NCELL; i++){
        TORUS_IDX[i] = (uint8_t)(4 * (XOF[i] & 3) + (YOF[i] & 3));
        for (int j = 0; j < NSEGOF[i]; j++){
            BB pair = SEGM[SEGOF[i][j]] & ~BIT[i];
            NEAR2[i] |= pair;
            if (NPAIR3[i] < 16) PAIR3[i][NPAIR3[i]++] = pair;
        }
    }
    for (int w = 0; w < 6; w++) for (int h = 0; h < 6; h++) for (int s = 0; s < 8; s++) for (int x = 0; x <= w; x++) for (int y = 0; y <= h; y++){
        int sx = (s & 1) ? w - x : x, sy = (s & 2) ? h - y : y, X, Y;
        if (s & 4){ X = sy; Y = sx; } else { X = sx; Y = sy; }
        int idx = X * B + Y;
        SYMIDX[w][h][s][x][y] = (uint8_t)idx;
        SYMW[w][h][x][y][s] = (uint8_t)(idx / 9); SYMSH[w][h][x][y][s] = (uint8_t)(7 * (idx % 9));
    }
    POWK[0] = 1; for (int i = 1; i < 12; i++) POWK[i] = POWK[i - 1] * (uint32_t)(K + 1);
}
static inline uint64_t mix(uint64_t x){ x ^= x >> 31; x *= 0x7fb5d329728ea185ULL; x ^= x >> 27; x *= 0x81dadef4bc2dd44dULL; x ^= x >> 33; return x; }
static std::atomic<uint64_t> stored{0}, replaced{0}, nodesAll{0};
static thread_local uint64_t locStored = 0, locReplaced = 0;
static inline void bumpStored(){ if (++locStored >= 256){ stored.fetch_add(locStored, std::memory_order_relaxed); locStored = 0; } }
static inline void bumpReplaced(){ if (++locReplaced >= 256){ replaced.fetch_add(locReplaced, std::memory_order_relaxed); locReplaced = 0; } }
static inline void flushTTStats(){
    if (locStored){ stored.fetch_add(locStored, std::memory_order_relaxed); locStored = 0; }
    if (locReplaced){ replaced.fetch_add(locReplaced, std::memory_order_relaxed); locReplaced = 0; }
}
static std::atomic<uint64_t> idxQueriesAll{0}, idxHitsAll{0}, idxExactAll{0};
static std::atomic<uint64_t> prevIdxQueriesAll{0}, prevIdxHitsAll{0}, prevIdxExactAll{0}, prevIdxTightAll{0};
static std::atomic<size_t> tDone{0}, tTotal{0};
static int POSQ = 0;                                            /* posq: position + drawn card + played move */
static int SERVE = 0;
static std::atomic<int> TTGEN{0};                              /* table generation (split mode): stale entries are replaced first */
static int PLAY = 0, NGAMES = 0; static uint64_t SEED = 1; static std::string POLS[2];   /* play mode */
static int envi(const char *k, int d){ const char *s = getenv(k); return s ? atoi(s) : d; }
struct Key { uint64_t a, b, c, e, d, h, h2; int neutral; };
enum { EXACT = 0, LOWER = 1, UPPER = 2 };
static std::string i2s(__int128 x){ if (x == 0) return "0"; bool neg = x < 0; if (neg) x = -x; std::string s; while (x){ s += char('0' + (int)(x % 10)); x /= 10; } if (neg) s += '-'; std::reverse(s.begin(), s.end()); return s; }
static __int128 gcd128(__int128 a, __int128 b){ if (a < 0) a = -a; if (b < 0) b = -b; while (b){ __int128 t = a % b; a = b; b = t; } return a; }

#if ((defined(PS_COMPACT_SEVEN) && PS_SMALL3_RANKS==7) || (defined(PS_COMPACT_EIGHT) && PS_SMALL3_RANKS==8)) && !defined(PS_VERIFY_PAIRS)
#define PS_COMPACT_INNER 1
static bool sevenShared;
static bool innerHasIndex;
static void initSevenInner();
static void sevenInnerProof(const Key&,long long&,long long&);
static void innerIndexProof(const Key&,long long&,long long&);
static void sevenSaveProof(const Key&,int,long long);
static __int128 searchSevenInner(int p,int passes,__int128 alpha,__int128 beta,int dead);
#endif

namespace w64 { typedef long long Val; static const bool WIDE = false;
#include __FILE__
}
namespace w128 { typedef __int128 Val; static const bool WIDE = true;
#include __FILE__
}

#if defined(PS_COMPACT_INNER) && !defined(PS_VERIFY_PAIRS)
static void initSevenInner(){
    w64::ONE=(long long)(w128::ONE/w128::sevenQuantum);
    w64::initDeckCodes();w64::initPacked();
    w64::thresholdBelow=w128::thresholdBelow;w64::poolPermanent=w128::poolPermanent;
    w64::forkMin=w128::forkMin;w64::useForkMoves=w128::useForkMoves;
    w64::forkWindow=w128::forkWindow;
    w64::PROBE=w128::PROBE;w64::decisionFrom=w128::decisionFrom;
    w64::progressiveFrom=w128::progressiveFrom;
    w64::proofRem=w128::proofRem;w64::proofFile=w128::proofFile;sevenShared=bool(w128::proofFile);
    innerHasIndex=w128::hasProofIndex();
    w64::indexRem=w128::indexRem;w64::indexDecisionFrom=w128::indexDecisionFrom;
    w64::ttAlways=w128::ttAlways;w64::fullKeys=w128::fullKeys;
    w64::histAge=w128::histAge;w64::histRank=w128::histRank;w64::histMalus=w128::histMalus;
    w64::drawOrder=w128::drawOrder;w64::probeMin=w128::probeMin;
    w64::END3=w128::END3;w64::END4=w128::END4;
    w64::hfloorFrom=w128::hfloorFrom;w64::hfloorDepth=w128::hfloorDepth;
    w64::hboundFrom=w128::hboundFrom;w64::hboundMax=w128::hboundMax;w64::hboundDepth=w128::hboundDepth;
    w64::useDeadlineLeaf=w128::useDeadlineLeaf;
    w64::ordOwn=w128::ordOwn;w64::ordOpp=w128::ordOpp;w64::ordScale=w128::ordScale;w64::ordCover=w128::ordCover;
    w64::inertKey=w128::inertKey;w64::capPerm=w128::capPerm;
    w64::oppForkSearch=w128::oppForkSearch;w64::lazyFork=w128::lazyFork;
    w64::fiveProbe=w128::fiveProbe;w64::fiveMoves=w128::fiveMoves;w64::sixCeil=w128::sixCeil;
    w64::oppForkMax=w128::oppForkMax;w64::fiveMax=w128::fiveMax;w64::sixMax=w128::sixMax;
    w64::ttProtect=w128::ttProtect;
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    for(size_t d=1;d<std::size(w64::pointUnit);d++)
        if(w64::ONE%(long long)d==0)w64::pointUnit[d]=w64::ONE/(long long)d;
#endif
    memcpy(w64::compatible,w128::compatible,sizeof(w64::compatible));
}
static void innerIndexProof(const Key &key,long long &lo,long long &hi){
    auto r=w128::indexedProof(key);
    lo=(long long)w128::cdiv(r.lo,w128::sevenQuantum);
    hi=(long long)w128::fdiv(r.hi,w128::sevenQuantum);
    if(lo>hi)std::abort();
}
static void sevenInnerProof(const Key &key,long long &lo,long long &hi){
    std::shared_lock<std::shared_mutex> guard(w128::proofMutex);
    auto r=w128::knownProof(key);
    lo=(long long)w128::cdiv(r.lo,w128::sevenQuantum);
    hi=(long long)w128::fdiv(r.hi,w128::sevenQuantum);
    if(lo>hi)std::abort();
}
static void sevenSaveProof(const Key &key,int flag,long long v){
    w128::saveProof(key,flag,(__int128)v*w128::sevenQuantum);
}
static __int128 searchSevenInner(int p,int passes,__int128 alpha,__int128 beta,int dead){
    constexpr long long unit=w128::sevenQuantum;
    w64::State s;
    memcpy(s.top,w128::top,sizeof(s.top));memcpy(s.cnt,w128::cnt,sizeof(s.cnt));
    s.p=p;s.passes=passes;w64::loadState(s);
    w64::TBL=w128::TBL;w64::NBUCKET=w128::NBUCKET;
    w64::tid=w128::tid;w64::helpGen=w128::helpGen;w64::helpGenSeen=w128::helpGenSeen;w64::aborted=false;
    uint64_t before=w64::nodes;
    w64::budgetEnd=w128::budgetEnd?before+w128::budgetEnd-w128::nodes:0;
    w64::openingSliceEnd=w128::openingSliceEnd?before+w128::openingSliceEnd-w128::nodes:0;
    long long result;
    try{
        result=w64::search(p,passes,(long long)w128::fdiv(alpha,unit),
                            (long long)w128::cdiv(beta,unit),dead);
    }catch(const w64::OpeningSliceExpired&){
        w128::nodes+=w64::nodes-before;w64::tid=0;w64::helpGen=nullptr;throw w128::OpeningSliceExpired{};
    }
    w128::nodes+=w64::nodes-before;w128::aborted=w64::aborted;
    w64::tid=0;w64::helpGen=nullptr;
    return (__int128)result*unit;
}
#endif
int main(int argc, char **argv){
    bool pos = argc > 1 && (!strcmp(argv[1], "pos") || !strcmp(argv[1], "posq") || !strcmp(argv[1], "posbest") || !strcmp(argv[1], "poslist"));
    if (pos){ POSQ = !strcmp(argv[1], "posq") ? 1 : !strcmp(argv[1], "posbest") ? 2 : !strcmp(argv[1], "poslist") ? 3 : 0; argv++; argc--; }
    if (argc > 1 && !strcmp(argv[1], "serve")){                /* serve V L B K C lg POLICY: az/referee.py protocol */
        SERVE = 1; argv++; argc--;
        if (argc < 8){ fprintf(stderr, "usage: %s serve V L B K C lg POLICY   (stdin: player cc cv nb (cell col val)*nb cnt[1..4][1..V])\n", argv[0]); return 1; }
        POLS[0] = POLS[1] = argv[7];
    }
    if (argc > 1 && !strcmp(argv[1], "play")){                 /* play V L B K C lg NGAMES SEED POL0 POL1 */
        PLAY = 1; argv++; argc--;
        if (argc < 11){ fprintf(stderr, "usage: %s play V L B K C lg NGAMES SEED POL0 POL1   (POL: opt rand greedy)\n", argv[0]); return 1; }
        NGAMES = atoi(argv[7]); SEED = strtoull(argv[8], 0, 10); POLS[0] = argv[9]; POLS[1] = argv[10];
    }
    if (argc < 6){ fprintf(stderr, "usage: %s [pos] V L B K C [log2_slots=26]\n", argv[0]); return 1; }
#ifdef PS_SMALL3_RANKS
    if (atoi(argv[1])!=V || atoi(argv[2])!=L || atoi(argv[3])!=B || atoi(argv[4])!=K || atoi(argv[5])!=C){
        fprintf(stderr,"this build requires V=%d L=3 B=4 K=%d C=%d\n",V,K,C);return 2;
    }
#else
    V = atoi(argv[1]); L = atoi(argv[2]); B = atoi(argv[3]); K = atoi(argv[4]); C = atoi(argv[5]);
#endif

    int lg = argc > 6 ? atoi(argv[6]) : 26;
    if (V < 1 || V > 9 || L < 2 || L > 6 || B < 1 || B > 6 || K < 1 || K > 2 || C < 1 || C > 2 || lg < 10 || lg > 36){
        fprintf(stderr, "need 1<=V<=9, 2<=L<=6, 1<=B<=6, K in 1..2, C in 1..2, 10<=log2_slots<=36\n"); return 1; }
    USE_THREAT = envi("PS_THREAT", 1); USE_ETC = envi("PS_ETC", 1);
    ETC_MIN = envi("PS_ETC_MIN", 4); USE_STAR2 = envi("PS_STAR2", 1);
    USE_DEAD = envi("PS_DEAD", 1); USE_WITNESS = envi("PS_WITNESS", 1); USE_HIST = envi("PS_HIST", 1);
    CARD_DESC = envi("PS_DESC", 1); NOSTORE = envi("PS_NOSTORE", 2); USE_HUGE = envi("PS_HUGE", 1);
    THREADS = envi("PS_THREADS", 1); SPLIT = envi("PS_SPLIT", 0); USE_VCOMP = envi("PS_VCOMP", 1);
    USE_CSYM = envi("PS_CSYM", 1); USE_SYM = envi("PS_SYM", 1); ENDFAST = envi("PS_ENDFAST", 1);
    SIMDKEY = envi("PS_SIMDKEY", 1); EGFAST = envi("PS_EGFAST", 1); NOORD = envi("PS_NOORD", 0); PROGSEC = envi("PS_PROGRESS", 30); USE_PTHR = envi("PS_PTHR", 1); USE_KILL = envi("PS_KILL", 1); KILL_MIN = envi("PS_KILL_MIN", 3);
    if (THREADS < 1) THREADS = 1;
    w64::PAR_MIN = w128::PAR_MIN = envi("PS_PARMIN", 8);
    initTables();
    /* ONE = a0! b0!: exact for every position whose decks hold <= a0 cards each. PS_ONEDECK=k sets a0 = b0 = k
       (positions with larger decks then get rounded chance averages: only for depth-limited search). */
    int a0 = envi("PS_ONEDECK", C * V * K);
    __int128 f = 1;
    if (K == 2 && a0 <= (C==1 && V==9 ? 18 : 16) && envi("PS_MULTISET_SCALE",0)){
        // Every suffix ordering has the same probability. Among n cards,
        // at least max(0,n-C*V) card types occur twice.
        long long orders=1, scale=1;
        for (int n=1; n<=a0; n++){
            orders=orders*n/(n>C*V ? 2:1);
            scale=std::lcm(scale,orders);
        }
        f=scale;
    } else for (int i=2; i<=a0; i++) f*=i;
    __int128 one = f * f;
    if (one <= ((__int128)1 << 50) && !envi("PS_FORCE128", 0)){ w64::ONE = (long long)one; return w64::run(pos, lg); }
    if (one <= ((__int128)1 << 120)){ w128::ONE = one; return w128::run(pos, lg); }
    fprintf(stderr, "ONE = (%d!)^2 is too large for exact __int128 arithmetic\n", C * V * K);
    return 1;
}

#else
/* ======================= core (compiled once per arithmetic type Val) ======================= */
static Val ONE;
static std::unordered_map<uint64_t, std::pair<uint64_t, Val>> STOREMAP;   /* split mode: h -> (h2, exact value) */
static uint64_t *TBLG; static uint64_t NBG;                     /* shared table */
static thread_local uint64_t *TBL; static thread_local uint64_t NBUCKET;   /* table this thread searches (TBLG, or TBLH in play mode) */
static uint64_t *ORC = nullptr;
static uint64_t *TBLH = nullptr; static uint64_t NBUCKETH = 0;   /* table for depth-limited searches (play mode) */                                  /* PS_ORACLE: frozen table of a previous solve, ordering only */
#if defined(PS_COMPACT_INNER)
static constexpr bool compactSeven=WIDE;
#else
static constexpr bool compactSeven=false;
#endif
static constexpr bool wideEntry=WIDE && !compactSeven;
static const int EPB = wideEntry ? 4 : 8, WPE = wideEntry ? 4 : 2;
#if defined(PS_COMPACT_EIGHT) && PS_SMALL3_RANKS==8
static constexpr int VBITS = 53, RBITS = 6;
static constexpr long long sevenQuantum = 1863225LL;
#else
static constexpr int VBITS = 52, RBITS = 7;
// Full seven-rank scale divided by the common scale for at most 12 cards per hand.
static constexpr long long sevenQuantum = 8281LL;
#endif
static constexpr uint64_t VMASK = (1ULL << VBITS) - 1;
static constexpr int RMASK = (1 << RBITS) - 1;
// Ratios to the largest seven-rank scale, used for outward-rounded proof records.
#if PS_SMALL3_RANKS == 9
static constexpr int proofUnit=84272400;
#elif PS_SMALL3_RANKS == 8
static constexpr int proofUnit=900;
#else
static constexpr int proofUnit=1;
#endif
static int mixedRem;

/* ---------------- per-thread game state ---------------- */
static thread_local uint8_t top[NCELL];                        /* 0 empty, colour*16 + value */
static thread_local BB occ, colBB[4];
struct alignas(64) ValBBLayout { BB pad[7]; BB arr[16]; };
static thread_local ValBBLayout valBBLayout;
static inline BB (&valBBRef())[16] { return valBBLayout.arr; }
#define valBB (valBBLayout.arr)
static thread_local int nocc, bx0, bx1, by0, by1;
static thread_local uint8_t sc[4][MAXSEG];                     /* visible cards of colour per segment */
static thread_local uint64_t nf[4][MAXSEG / 64];               /* segments with exactly L-1 cards of colour */
static thread_local uint8_t cnt[4][16];
static thread_local uint16_t vmk[4];
static thread_local int ncard[2];
static thread_local uint8_t rkv[16], slotv[16];
static thread_local uint32_t hist[2][NCELL];
static thread_local int wit[4] = {-1, -1, -1, -1};
static thread_local uint64_t nodes = 0;
static thread_local int tid = 0;                                /* Lazy SMP helper id (0 = main search) */
struct OpeningSliceExpired {};
static thread_local uint64_t openingSliceEnd;
static thread_local bool aborted = false;                       /* helper stopped: never store, results are garbage */
static std::atomic<bool> stopAll{false};
static int fullKeys = 0;                                        /* PS_FULL_KEYS: rank-multiset keys on full 4x4 boards */
static int inertKey = 1, capPerm = 1;
static int oppForkSearch = 8, lazyFork = 5, fiveProbe = 11, fiveMoves = 3, sixCeil = 14;
static int oppForkMax = 99, fiveMax = 99, sixMax = 99, ttProtect = 14;
static int ttAlways = 0;                                        /* PS_TT_ALWAYS: always-replace entries per bucket */
static int REMHIST = 0;                                         /* PS_REMHIST=1: new table keys (and dropped stores) by cards left */
static std::atomic<uint64_t> remNew[64], remDrop[64], remFull[64];
static thread_local const std::atomic<unsigned> *helpGen = nullptr;   /* PS_PAIR_HELPERS: probe generation of the opening pair this thread helps */
static thread_local unsigned helpGenSeen = 0;
static thread_local uint64_t budgetEnd = 0;                     /* serve mode: abort (no stores) after this many nodes */
static int STORE_REM = -1;                                       /* split mode: positions with this many cards left are in STOREMAP */

static inline Val fdiv(Val a, Val b){ Val q = a / b; if ((a % b != 0) && ((a < 0) != (b < 0))) q--; return q; }
static inline Val cdiv(Val a, Val b){ return -fdiv(-a, b); }
struct DivMagic { uint64_t inv; int64_t off, qoff; };
static constexpr DivMagic DIV_MAGIC[17] = {
    {0ULL, 0LL, 0LL},
    {0ULL, 0LL, 0LL},
    {9223372036854775808ULL, 288230376151711746LL, 144115188075855873LL},
    {6148914691236517206ULL, 288230376151711746LL, 96076792050570582LL},
    {4611686018427387904ULL, 288230376151711748LL, 72057594037927937LL},
    {3689348814741910324ULL, 288230376151711745LL, 57646075230342349LL},
    {3074457345618258603ULL, 288230376151711746LL, 48038396025285291LL},
    {2635249153387078803ULL, 288230376151711749LL, 41175768021673107LL},
    {2305843009213693952ULL, 288230376151711752LL, 36028797018963969LL},
    {2049638230412172402ULL, 288230376151711746LL, 32025597350190194LL},
    {1844674407370955162ULL, 288230376151711750LL, 28823037615171175LL},
    {1676976733973595602ULL, 288230376151711752LL, 26202761468337432LL},
    {1537228672809129302ULL, 288230376151711752LL, 24019198012642646LL},
    {1418980313362273202ULL, 288230376151711747LL, 22171567396285519LL},
    {1317624576693539402ULL, 288230376151711756LL, 20587884010836554LL},
    {1229782938247303442ULL, 288230376151711755LL, 19215358410114117LL},
    {1152921504606846976ULL, 288230376151711760LL, 18014398509481985LL},
};
static __attribute__((always_inline)) inline Val fastFdivPos(Val a, int n){
    if (n == 1) return a;
    if constexpr (!WIDE){
        if ((unsigned)n <= 16){
            const auto &m = DIV_MAGIC[n];
            return (int64_t)((unsigned __int128)(uint64_t)(a + m.off) * m.inv >> 64) - m.qoff;
        }
    }
#if defined(__x86_64__)
    else if ((unsigned)n <= 16){
        bool neg = a < 0;
        unsigned __int128 u = neg ? (unsigned __int128)(-a) : (unsigned __int128)a;
        uint64_t hi = (uint64_t)(u >> 64), lo = (uint64_t)u, d = (uint64_t)n;
        uint64_t qhi = hi / d, rhi = hi % d, qlo, rlo;
        __asm__("divq %4" : "=a"(qlo), "=d"(rlo) : "a"(lo), "d"(rhi), "rm"(d));
        unsigned __int128 q = ((unsigned __int128)qhi << 64) | qlo;
        if (neg) return rlo ? -(__int128)q - 1 : -(__int128)q;
        return (__int128)q;
    }
#endif
    return fdiv(a, n);
}
static __attribute__((always_inline)) inline Val fastCdivPos(Val a, int n){ return -fastFdivPos(-a, n); }
static __attribute__((always_inline)) inline Val fastDivPos(Val a, int n){
    if (n == 1) return a;
    if constexpr (!WIDE){
        if ((unsigned)n <= 16){
            const auto &m = DIV_MAGIC[n];
            if (a >= 0) return (int64_t)((unsigned __int128)(uint64_t)(a + m.off) * m.inv >> 64) - m.qoff;
            return -((int64_t)((unsigned __int128)(uint64_t)(-a + m.off) * m.inv >> 64) - m.qoff);
        }
    }
#if defined(__x86_64__)
    else if ((unsigned)n <= 16){
        bool neg = a < 0;
        unsigned __int128 u = neg ? (unsigned __int128)(-a) : (unsigned __int128)a;
        uint64_t hi = (uint64_t)(u >> 64), lo = (uint64_t)u, d = (uint64_t)n;
        uint64_t qhi = hi / d, rhi = hi % d, qlo, rlo;
        __asm__("divq %4" : "=a"(qlo), "=d"(rlo) : "a"(lo), "d"(rhi), "rm"(d));
        unsigned __int128 q = ((unsigned __int128)qhi << 64) | qlo;
        return neg ? -(__int128)q : (__int128)q;
    }
#endif
    return a / n;
}
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
static Val pointUnit[(2*V)*(2*V-1)*(2*V)+1];
#endif
static __attribute__((noinline, cold)) Val scaledFloorSlow(int points, int deals){
    if constexpr (!WIDE){
        __int128 num = (__int128)points * ONE;
        __int128 q = num / deals;
        if ((num % deals != 0) && (num < 0)) q--;
        return (Val)q;
    }
    return fdiv((Val)points * ONE, deals);
}
static inline Val scaledFloor(int points,int deals){
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    if(__builtin_expect((unsigned)deals<std::size(pointUnit) && pointUnit[deals], 1))return (Val)points*pointUnit[deals];
#endif
    return scaledFloorSlow(points, deals);
}
static inline int lowestV(uint32_t m){ return m ? __builtin_ctz(m) + 1 : 99; }
#ifdef PS_SMALL3_RANKS
static thread_local int handCode[4];
static thread_local uint8_t handLo[4], handHi[4];
static inline void adjustHand(int col,int rank,int delta){
    if ((unsigned)col >= 4) return;
    handCode[col]+=delta*(int)POWK[rank-1];
    if (rank <= 4) handLo[col] = (uint8_t)(handLo[col] + delta * (int)POWK[rank - 1]);
    else if (rank <= 8) handHi[col] = (uint8_t)(handHi[col] + delta * (int)POWK[rank - 5]);
}
#else
static inline void adjustHand(int,int,int){}
#endif
static __attribute__((always_inline)) inline void takeCard(int col, int v){ adjustHand(col,v,-1); if (--cnt[col][v] == 0) vmk[col] &= (uint16_t)~(1u << (v - 1)); ncard[col >> 1]--; }
static __attribute__((always_inline)) inline void putCard(int col, int v){ adjustHand(col,v,1); if (cnt[col][v]++ == 0) vmk[col] |= (uint16_t)(1u << (v - 1)); ncard[col >> 1]++; }
/* One-sided exact shuffle bounds for the signed game (LINE_DEFENCE.md).
   Each attacker rank is unseen, visible, or lost. The defender's own line
   is ignored. Store all suffix probabilities in the solver's exact units. */
static bool USE_LINE_CAP;
struct LineBounds { Val attack[2], defend[2]; };  /* indexed by prior guard */
static std::vector<LineBounds> lineTable;
static int lineCode[512];                                    /* indexed by rank mask, V <= 9 */
static inline LineBounds &lineEntry(int hand, int shown, int deck){
    return lineTable[((lineCode[hand] + 2 * lineCode[shown]) << V) + deck];
}
static inline int shownRanks(int p){
    int ranks = 0;
    for (BB m = colBB[2 * p]; m; m &= m - 1) ranks |= 1 << ((top[ctz128(m)] & 15) - 1);
    return ranks;
}
static Val afterDefence(int hand, int shown, int deck, int v, int guard){
    int visible = __builtin_popcount((unsigned)shown);
    if (visible >= L) return ONE;
    int lower = shown & ((1 << (v - 1)) - 1);
    if (lower) shown ^= 1 << (31 - __builtin_clz((unsigned)lower));
    else if (visible >= 2 && __builtin_popcount((unsigned)(hand | shown)) == L && (hand >> v) == 0){
        if (guard) return 0;
        guard = 1;
    }
    return lineEntry(hand, shown, deck).attack[guard];
}
static void initLineCap(){
    int states = 1, full = (1 << V) - 1;
    for (int v = 0; v < V; v++){
        for (int m = 0; m < (1 << v); m++) lineCode[m | (1 << v)] = lineCode[m] + states;
        states *= 3;
    }
    lineTable.resize(states * (1 << V));
    for (int a = 0; a <= full; a++) for (int d = 0; d <= full; d++){
        int played = full ^ a;
        for (int s = played; ; s = (s - 1) & played){
            LineBounds &e = lineEntry(a, s, d);
            bool won = __builtin_popcount((unsigned)s) >= L;
            if (won || __builtin_popcount((unsigned)(a | s)) < L){
                e.attack[0] = e.attack[1] = e.defend[0] = e.defend[1] = won ? ONE : 0;
            } else {
                for (int g = 0; g <= 1; g++){
                    Val sum = 0;
                    for (int m = a; m; m &= m - 1){
                        int bit = m & -m;
                        sum += lineEntry(a ^ bit, s | bit, d).defend[g];
                    }
                    e.attack[g] = sum / __builtin_popcount((unsigned)a);
                    sum = 0;
                    for (int m = d; m; m &= m - 1) sum += afterDefence(a, s, d ^ (m & -m), lowestV(m), g);
                    e.defend[g] = d ? sum / __builtin_popcount((unsigned)d) : e.attack[g];
                }
            }
            if (!s) break;
        }
    }
}
/* Two tight colours, K=1 and V=L. Each live colour needs all its drawn
   cards, so its visible ranks are the complement of its hand. Keep the
   actual hand of a spoiled colour too: its later draws still cost turns. */
static bool USE_PAIR_CAP, USE_PAIR_MOVES, USE_NEUTRAL;
enum ColourStatus { SPOILED, LIVE, GUARDED };
struct PairBounds { Val attack[9], defend[9]; }; // first status + 3 * second
static std::vector<PairBounds> pairTable;
static int ternaryHand[32], bagCount;
static inline PairBounds &pairEntry(int a, int b, int bag){
    return pairTable[(((a << V) | b) * bagCount) + bag];
}
static inline int afterGuard(int hand, int status, int rank){
    if (!hand || status == SPOILED) return status;
    int shown = ((1 << V) - 1) ^ hand;
    if (rank > lowestV(shown)) return SPOILED;
    if ((hand >> rank) == 0 && __builtin_popcount((unsigned)shown) >= 2)
        return status == LIVE ? GUARDED : SPOILED;
    return status;
}
static inline Val pairReply(int a, int b, int bag, int x, int y, int rank){
    const Val *next = pairEntry(a, b, bag).attack;
    // Only one defending card is available, even when both colours are vulnerable.
    return std::min(next[afterGuard(a, x, rank) + 3*y], next[x + 3*afterGuard(b, y, rank)]);
}
static inline Val pairDraw(int a, int b, int bag, int x, int y, int colour, int bit){
    if (colour == 0){
        if (a == bit && x != SPOILED) return ONE;
        a ^= bit;
    } else {
        if (b == bit && y != SPOILED) return ONE;
        b ^= bit;
    }
    return pairEntry(a, b, bag).defend[x + 3*y];
}
static void initPairCap(){
    const int hands = 1 << V;
    bagCount = 1;
    for (int i = 0; i < V; i++){
        for (int m = 0; m < (1 << i); m++) ternaryHand[m | (1 << i)] = ternaryHand[m] + bagCount;
        bagCount *= 3;
    }
    pairTable.resize(hands * hands * bagCount);
    for (int a = 0; a < hands; a++) for (int b = 0; b < hands; b++){
        int n = __builtin_popcount((unsigned)a) + __builtin_popcount((unsigned)b);
        for (int bag = 0; bag < bagCount; bag++){
            auto &e = pairEntry(a, b, bag);
            for (int x = 0; x <= GUARDED; x++) for (int y = 0; y <= GUARDED; y++){
                if ((!a || !x) && (!b || !y)) continue;
                Val sum = 0;
                for (int m = a; m; m &= m-1) sum += pairDraw(a,b,bag,x,y,0,m & -m);
                for (int m = b; m; m &= m-1) sum += pairDraw(a,b,bag,x,y,1,m & -m);
                e.attack[x+3*y] = sum / n;
                sum = 0;
                int defenceCards = 0;
                for (int digits = bag, i = 0; digits; digits /= 3, i++){
                    int copies = digits % 3;
                    if (!copies) continue;
                    sum += copies * pairReply(a,b,bag-ternaryHand[1<<i],x,y,i+1);
                    defenceCards += copies;
                }
                e.defend[x+3*y] = defenceCards ? sum / defenceCards : e.attack[x+3*y];
            }
        }
    }
}
struct PairSide { int a, b, bag, x, y; };
static inline PairSide pairSide(int p, int dead){
    int c = 2*p, a = vmk[c], b = vmk[c+1];
    return {a, b, ternaryHand[a] + ternaryHand[b], (dead >> c & 1) ? SPOILED : LIVE,
            (dead >> (c+1) & 1) ? SPOILED : LIVE};
}
#ifdef PS_CORRIDOR_FFI
static size_t corridorLimit;
#ifdef PS_CORRIDOR_CHECK
static thread_local bool inCorridorCheck = false; static int corridorCheckMax = 6; static std::atomic<uint64_t> corridorChecks{0};
struct CorrPrint { ~CorrPrint(){ fprintf(stderr, "corridor checks passed: %llu\n", (unsigned long long)corridorChecks.load()); } }; static CorrPrint corrPrint;
#endif
static bool committedLines;
static int corridorMin, corridorMoveMin;
static void corridorQuery(int p, bool cards, uint64_t *r){
    uint64_t halves[8];
    for (int c = 0; c < 4; c++){ halves[2*c] = (uint64_t)colBB[c]; halves[2*c+1] = (uint64_t)((unsigned __int128)colBB[c]>>64); }
    uint8_t box[] = {(uint8_t)bx0,(uint8_t)bx1,(uint8_t)by0,(uint8_t)by1};
    bool certifiedDump = committedLines && nocc+ncard[0]+ncard[1]+B-2 < B*B;
    punto_corridor_bounds(V,B,p,top,G,vmk,halves,box,corridorLimit,cards,certifiedDump,r);
}
static void corridorBounds(int p, Val &lower, Val &upper){
    uint64_t r[5];
    corridorQuery(p,false,r);
    Val unit = ONE / (Val)r[0];
    lower = std::max(lower,-unit*(Val)r[1]);
    upper = std::min(upper, unit*(Val)r[2]);
    if (r[3]) lower = std::max(lower,unit*(Val)r[3]);
    if (r[4]) upper = std::min(upper,-unit*(Val)r[4]);
}
#endif
static inline int pmask(int p){ return (C == 2 ? 3 : 1) << (2 * p); }

/* ---------------- board make / unmake ---------------- */
#ifdef PS_SMALL3_RANKS
alignas(16) static thread_local uint8_t torus[16];
static inline void storeTop(int i,uint8_t value){
    top[i]=value;
    torus[4*(XOF[i]&3)+(YOF[i]&3)]=value;
}
#else
static inline void storeTop(int i,uint8_t value){top[i]=value;}
#endif
struct Undo { uint8_t old; int8_t x0, x1, y0, y1; };
#ifdef PS_SMALL3_RANKS
static inline void segAdd(int,int){}
static inline void segSub(int,int){}
#else
static inline void segAdd(int col, int i){
    const uint16_t *s = SEGOF[i]; int n = NSEGOF[i];
    for (int k = 0; k < n; k++){ int sg = s[k]; uint8_t c = ++sc[col][sg];
        if (c == L - 1) nf[col][sg >> 6] |= 1ULL << (sg & 63); else if (c == L) nf[col][sg >> 6] &= ~(1ULL << (sg & 63)); }
}
static inline void segSub(int col, int i){
    const uint16_t *s = SEGOF[i]; int n = NSEGOF[i];
    for (int k = 0; k < n; k++){ int sg = s[k]; uint8_t c = --sc[col][sg];
        if (c == L - 1) nf[col][sg >> 6] |= 1ULL << (sg & 63); else if (c == L - 2) nf[col][sg >> 6] &= ~(1ULL << (sg & 63)); }
}
#endif
static inline void place(int i, uint8_t code, Undo &u){
    uint8_t old = top[i]; u.old = old; u.x0 = (int8_t)bx0; u.x1 = (int8_t)bx1; u.y0 = (int8_t)by0; u.y1 = (int8_t)by1;
    if (old){ int oc = old >> 4; colBB[oc] ^= BIT[i]; valBB[old & 15] ^= BIT[i]; segSub(oc, i); }
    else {
        occ |= BIT[i]; int x = XOF[i], y = YOF[i];
        if (!nocc){ bx0 = bx1 = x; by0 = by1 = y; }
        else { if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y; }
        nocc++;
    }
    int nc = code >> 4; storeTop(i,code); colBB[nc] |= BIT[i]; valBB[code & 15] |= BIT[i]; segAdd(nc, i);
}
static inline void unplace(int i, const Undo &u){
    uint8_t code = top[i]; int nc = code >> 4;
    colBB[nc] ^= BIT[i]; valBB[code & 15] ^= BIT[i]; segSub(nc, i);
    uint8_t old = u.old; storeTop(i,old);
    if (old){ int oc = old >> 4; colBB[oc] |= BIT[i]; valBB[old & 15] |= BIT[i]; segAdd(oc, i); }
    else { occ ^= BIT[i]; nocc--; }
    bx0 = u.x0; bx1 = u.x1; by0 = u.y0; by1 = u.y1;
}
/* light make/unmake for hashing only: top, occ, bbox (makeKey reads nothing else) */
static inline void placeLight(int i, uint8_t code, Undo &u){
    uint8_t old = top[i]; u.old = old; u.x0 = (int8_t)bx0; u.x1 = (int8_t)bx1; u.y0 = (int8_t)by0; u.y1 = (int8_t)by1;
    if (!old){
        occ |= BIT[i]; int x = XOF[i], y = YOF[i];
        if (!nocc){ bx0 = bx1 = x; by0 = by1 = y; }
        else { if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y; }
        nocc++;
    }
    storeTop(i,code);
}
static inline void unplaceLight(int i, const Undo &u){
    storeTop(i,u.old);
    if (!u.old){ occ ^= BIT[i]; nocc--; }
    bx0 = u.x0; bx1 = u.x1; by0 = u.y0; by1 = u.y1;
}
/* make/unmake of what the corridor query reads: top, occ, bounding box and the colour boards (no rank boards, no
   segment counts) */
static inline void placeMid(int i, uint8_t code, Undo &u){
    uint8_t old = top[i]; u.old = old; u.x0 = (int8_t)bx0; u.x1 = (int8_t)bx1; u.y0 = (int8_t)by0; u.y1 = (int8_t)by1;
    if (old) colBB[old >> 4] ^= BIT[i];
    else {
        occ |= BIT[i]; int x = XOF[i], y = YOF[i];
        if (!nocc){ bx0 = bx1 = x; by0 = by1 = y; }
        else { if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y; }
        nocc++;
    }
    storeTop(i,code); colBB[code >> 4] |= BIT[i];
}
static inline void unplaceMid(int i, const Undo &u){
    colBB[top[i] >> 4] ^= BIT[i];
    storeTop(i,u.old);
    if (u.old) colBB[u.old >> 4] |= BIT[i]; else { occ ^= BIT[i]; nocc--; }
    bx0 = u.x0; bx1 = u.x1; by0 = u.y0; by1 = u.y1;
}
/* cells whose top value is < v */
static inline BB ltMask(int v){ BB m = 0; for (int w = 1; w < v && w <= V; w++) m |= valBB[w]; return m; }
/* empty cells that are 8-adjacent to a card and fit the BxB box with the board */
static inline BB emptyLegal(){
    if (!nocc) return BIT[CEN * G + CEN];
    BB h = occ | ((occ & NOTY10) << 1) | ((occ & NOTY0) >> 1);
    BB a = (h | (h << G) | (h >> G)) & FULLM;
    int xl = bx1 - B + 1, xh = bx0 + B - 1, yl = by1 - B + 1, yh = by0 + B - 1;
    if (xl < 0) xl = 0; if (yl < 0) yl = 0; if (xh > G - 1) xh = G - 1; if (yh > G - 1) yh = G - 1;
    return a & ~occ & XR[xl][xh] & YR[yl][yh];
}
/* cells that complete a colour-col line when they hold a col card (empty or other-colour top) */
#ifdef PS_SMALL3_RANKS
template<int D> static inline BB targets(BB x){
    BB l = x << D, r = x >> D, p = x & l;
    return (l & r) | (p << D) | (p >> (2 * D));
}
static inline BB allTargets(BB x){ return targets<1>(x)|targets<G>(x)|targets<G-1>(x)|targets<G+1>(x); }
static inline BB threatCells(int col){BB x=colBB[col];return allTargets(x)&~x;}
#else
static inline BB threatCells(int col){
    BB t = 0, cb = colBB[col];
    for (int w = 0; w < (NSEG + 63) / 64; w++){ uint64_t m = nf[col][w]; while (m){ int sg = w * 64 + __builtin_ctzll(m); m &= m - 1; t |= SEGM[sg] & ~cb; } }
    return t;
}
#endif


/* One tight colour can still win, with one card left. On a finish square
   inside the occupied box, only a captured support or a sufficiently high
   blocker can deny the win. The other player's colours are already dead. */
static bool USE_LAST_RACE;
// With two cards to one, the first revelation fixes the remaining deal.
// Each tight colour needs every support. A threatened finish can only be
// stopped by covering a support, blocking the finish, or excluding its cell.
static BB compatible[NCELL];
static bool useTightEnd;
static inline BB stoppingMoves(BB finishes, int blockRank, int winRank){
    if (!(finishes & (finishes - 1))){
        int t = ctz128(finishes);
        return (~compatible[t] | (blockRank >= winRank ? BIT[t] : 0)) & FULLM;
    }
    BB moves = FULLM;
    for (BB m = finishes; m; m &= m-1){
        int t = ctz128(m);
        moves &= ~compatible[t] | (blockRank >= winRank ? BIT[t] : 0);
    }
    return moves;
}
static BB allowedBox(){
    return XR[std::max(0,bx1-B+1)][std::min(G-1,bx0+B-1)] &
           YR[std::max(0,by1-B+1)][std::min(G-1,by0+B-1)];
}
#ifdef PS_SMALL3_RANKS
// A legal reply stops each existing finish by excluding its square, raising
// its top, or breaking every supporting pair for the finish.
static inline BB safeLastMoves(BB moves,int v,BB stones,int last,BB finishes){
    if(!finishes)return moves;
    BB safe=moves&stoppingMoves(finishes,v,last);
    BB rem=moves&stones&~safe;
    if(rem){
        if(pop128(stones)<=2) return safe|rem;
        for(;rem;rem&=rem-1){
            BB stone=rem&-rem;
            if(!(allTargets(stones^stone)&finishes))safe|=stone;
        }
    }
    return safe;
}
// Returns -2 on pass (handled by search), otherwise -1, 0, or +1.
static inline int threeCardDrawFastWith(int c,int v,int enemy,int reply,int next,int last,BB empty,BB cTh,BB eTh){
    BB moves=empty|ltMask(v);
    if(!moves)return -2;
    if(cTh&moves)return 1;
    BB replyLow=ltMask(reply);
    BB qfinish=eTh&(empty|replyLow);
    BB safe=safeLastMoves(moves,v,colBB[enemy],reply,qfinish);
    if(!safe)return -1;
    if(next<0)return 0;
    BB own=colBB[next],nextLow=ltMask(last);
    if(next!=c && !(threatCells(next)&(empty|nextLow)))return 0;
    if(next==c && !own)return 0;
    BB growth=allowedBox()&~occ;
    BB cand=safe;
    if(next==c && !(cTh&(empty|nextLow))){
        BB near=0;
        for(int d:{1,G,G-1,G+1})
            near|=(own<<d)|(own>>d)|(own<<(2*d))|(own>>(2*d));
        cand&=near;
    }
    for(BB m=cand;m;m&=m-1){
        int i=ctz128(m);BB cell=BIT[i];
        BB stones=next==c?(own|cell):(own&~cell);
        BB free=(cell&occ)?empty:((empty|(NB8[i]&growth))&compatible[i]&~cell);
        BB future=(nextLow&~cell)|(v<last?cell:0);
        BB finishes=allTargets(stones)&~stones&(free|future);
        if(!finishes)continue;
        BB replies=free|(replyLow&~cell)|(v<reply?cell:0);
        if(!replies || !safeLastMoves(replies,reply,stones,last,finishes))return 1;
    }
    return 0;
}
static inline int threeCardDrawFast(int c,int v,int enemy,int reply,int next,int last,BB empty){
    return threeCardDrawFastWith(c,v,enemy,reply,next,last,empty,threatCells(c),threatCells(enemy));
}
#endif
#ifdef PS_SMALL3_TWO
static int smallEndCards;
static int threeCardDraw(int c,int v,int enemy,int reply,int next,int last){
    return threeCardDrawFast(c,v,enemy,reply,next,last,emptyLegal());
}
static Val threeCardEnd(int p){
    int q=1-p,enemy=2*q+!vmk[2*q],reply=lowestV(vmk[enemy]);
    int c[2],v[2],n=0;
    for(int col=2*p;col<2*p+2;col++)for(int m=vmk[col];m;m&=m-1){
        c[n]=col;v[n++]=lowestV(m);
    }
    if(n==1)return ONE*threeCardDraw(c[0],v[0],enemy,reply,-1,0);
    return (ONE/2)*(threeCardDraw(c[0],v[0],enemy,reply,c[1],v[1])+
                    threeCardDraw(c[1],v[1],enemy,reply,c[0],v[0]));
}
static Val fourCardEnd(int p,Val alpha,Val beta){
    int c[2][2],v[2][2];
    for(int d=0;d<2;d++){
        int k=0,side=p^d;
        for(int col=2*side;col<2*side+2;col++)for(int h=vmk[col];h;h&=h-1){
            c[d][k]=col;v[d][k++]=lowestV(h);
        }
    }
    const Val unit=ONE/4;
    BB empty=emptyLegal();int total=0;
    for(int k=0;k<2;k++){
        int col=c[0][k],rank=v[0][k],next=c[0][1-k],last=v[0][1-k];
        BB moves=empty|ltMask(rank);
        int best=threatCells(col)&moves?2:-2;
        for(BB m=moves;m && best<2;m&=m-1){
            int i=ctz128(m);Undo u;place(i,col*16+rank,u);
            int score=-threeCardDraw(c[1][0],v[1][0],next,last,c[1][1],v[1][1]);
            if(score+1>best){
                score-=threeCardDraw(c[1][1],v[1][1],next,last,c[1][0],v[1][0]);
                best=std::max(best,score);
            }
            unplace(i,u);
            if(unit*(total+best-2*(1-k))>=beta)return unit*(total+best-2*(1-k));
        }
        total+=best;
        if(unit*(total+2*(1-k))<=alpha)return unit*(total+2*(1-k));
    }
    return unit*total;
}
#endif
static __attribute__((noinline, cold)) Val tightEnd(int p){
    int q = 1-p, qc = 2*q + !vmk[2*q], qv = lowestV(vmk[qc]);
    BB empty = emptyLegal(), qLow = ltMask(qv), qSupport = colBB[qc];
    BB qThreat = threatCells(qc) & (empty | qLow);
    int col[2], rank[2], n = 0;
    for (int c = 2*p; c < 2*p+2; c++) for (int hand = vmk[c]; hand; hand &= hand-1){
        col[n] = c; rank[n++] = lowestV(hand);
    }
    if (n == 1){
        BB low = ltMask(rank[0]);
        if (threatCells(col[0]) & (empty | low)) return ONE;
        if (!qThreat || (low & qSupport) || ((empty | low) & stoppingMoves(qThreat,rank[0],qv))) return 0;
        return -ONE;
    }
    BB here = allowedBox();
    int sum = 0;
    for (int k = 0; k < 2; k++){
        int c = col[k], v = rank[k], next = col[1-k], last = rank[1-k];
        BB low = ltMask(v), moves = empty | low;
        if (threatCells(c) & moves){ sum++; continue; }
        BB own = colBB[next], nextLow = ltMask(last);
        bool same = c == next;
        bool canForce = pop128(own) == L-1-int(same) && !(own & qLow) && (!same || v >= qv);
        BB base = same ? 0 : threatCells(next) & (empty | nextLow);
        if (!same && !base) canForce = false;
        BB qStops = stoppingMoves(qThreat,v,qv) | qSupport;
        BB safe = moves & qStops;
        if (!safe){ sum--; continue; }
        if (!canForce) continue;
        BB after[NCELL] = {};
        if (same){
            int anchor = ctz128(own);
            for (int j = 0; j < NSEGOF[anchor]; j++){
                BB line = SEGM[SEGOF[anchor][j]];
                if ((own & ~line) || (line & ~here)) continue;
                BB holes = line & ~own;
                int i = ctz128(holes), t = ctz128(holes & (holes-1));
                if (!(BIT[t] & occ) || (BIT[t] & nextLow)) after[i] |= BIT[t];
                if (!(BIT[i] & occ) || (BIT[i] & nextLow)) after[t] |= BIT[i];
            }
        }
        for (BB m = safe & ~own; m; m &= m-1){
            int i = ctz128(m);
            BB ends = same ? after[i] : (base & compatible[i] & ~(v >= last ? BIT[i] : 0));
            if (!ends) continue;
            BB blocks = stoppingMoves(ends,qv,last);
            if (blocks){
                BB newEmpty = (empty | (NB8[i] & ~occ & here)) & compatible[i];
                BB replies = (newEmpty | qLow) & ~BIT[i];
                if (v < qv) replies |= BIT[i];
                if (replies & blocks) continue;
            }
            sum++; break;
        }
    }
    return sum * (ONE/2);
}
static Val lastRace[11][11][11][11][3][2];
#ifdef PS_SMALL3_TWO
static Val raceByDeadline[9][9][9][9][3][2][4];
#endif
static void initLastRace(){
    if (V>5) return;
    int choose[11][11] = {};
    for (int n = 0; n <= 2*V; n++){
        choose[n][0] = choose[n][n] = 1;
        for (int j = 1; j < n; j++) choose[n][j] = choose[n-1][j-1]+choose[n-1][j];
    }
    for (int a = 1; a <= 2*V; a++) for (int n = 0; n <= 2*V; n++)
    for (int kill = 0; kill <= n; kill++) for (int block = 0; block+kill <= n; block++)
    for (int slots = 1; slots <= 2; slots++) for (int first = 0; first <= 1; first++){
        Val sum = 0;
        for (int i = 0; i < a; i++){
            int d = std::min(n,i+1-first);
            Val term=0;
            for (int j = 0; j < slots && j <= block && j <= d; j++)
                term += ONE/a/choose[n][d] * choose[block][j]*choose[n-kill-block][d-j];
            sum+=term;
#ifdef PS_SMALL3_TWO
            if(V==4)for(int limit=d+1;limit<=3;limit++)
                raceByDeadline[a][n][kill][block][slots][first][limit]+=term;
#endif
        }
        lastRace[a][n][kill][block][slots][first] = sum;
    }
}

static __attribute__((noinline, cold)) bool lastRaceBound(int p, int dead, Val alpha, Val beta, Val &result){
    int live = 15 ^ dead;
    if (__builtin_popcount((unsigned)live) != 1) return false;
    int col = __builtin_ctz((unsigned)live), hand = vmk[col];
    if (__builtin_popcount((unsigned)hand) != 1 || pop128(colBB[col]) != V-1 ||
        nocc+ncard[0]+ncard[1]+2 >= B*B) return false;
    int side = col/2, enemy = 1-side, rank = lowestV(hand);
    BB ends = threatCells(col) & (emptyLegal() | (occ & ltMask(rank)));
    int slots = pop128(ends);
    if (slots > 2) return false;
    int interior = pop128(ends & XR[bx0][bx1] & YR[by0][by1]);
    int weakest = lowestV(((1<<V)-1)^hand);
    int kill = 0, block = 0;
    for (int r = 1; r <= V; r++){
        int n = cnt[2*enemy][r]+cnt[2*enemy+1][r];
        if (r > weakest) kill += n;
        else if (r >= rank) block += n;
    }
    auto &table = lastRace[ncard[side]][ncard[enemy]][kill][block];
    Val lo = table[interior][side==p], hi = table[slots][side==p];
    if (side != p){ Val t = lo; lo = -hi; hi = -t; }
    if (lo == hi || hi <= alpha){ result = hi; return true; }
    if (lo >= beta){ result = lo; return true; }
    return false;
}
#ifdef PS_SMALL3_RANKS
static inline bool winsAt(int i,int col){return (threatCells(col)&BIT[i])!=0;}
#else
static inline bool winsAt(int i, int col){
    if ((top[i] >> 4) == col && top[i]) return false;
    const uint16_t *s = SEGOF[i]; int n = NSEGOF[i];
    for (int k = 0; k < n; k++) if (sc[col][s[k]] == L - 1) return true;
    return false;
}
#endif
/* lowest required value over colour-col threat cells usable now (0: an empty legal cell), 99: none */
static inline int threatMin(int col, BB el){
    BB t = threatCells(col);
    if (t & el) return 0;
    t &= occ;
#if defined(PS_SMALL3_RANKS) && defined(__AVX512F__) && !defined(PS_NO_AVX512_MINVAL)
    if (!t) return 99;
    __mmask8 mk = _mm512_test_epi64_mask(_mm512_set1_epi64((long long)t), _mm512_load_si512((const void*)(valBB + 1)));
    if constexpr (V < 8) mk &= (__mmask8)((1U << V) - 1);
    if (mk) return __builtin_ctz((unsigned)mk) + 1;
    if constexpr (V == 9){ if (t & valBB[9]) return 9; }
    return 99;
#else
    for (int w = 1; w <= V; w++) if (t & valBB[w]) return w;
    return 99;
#endif
}
/* sure win of p (to move, before drawing): every card he can draw completes a line somewhere */
static bool sureWin(int p){
    if (!ncard[p] || !nocc) return false;
    BB el = emptyLegal();
    for (int pc = 0; pc < C; pc++){
        int col = 2 * p + pc; if (!vmk[col]) continue;
        if (threatMin(col, el) >= lowestV(vmk[col])) return false;
    }
    return true;
}

/* ---------------- key (as psolve13) ---------------- */
#ifdef PS_SMALL3_RANKS
alignas(16) static uint8_t rankCodes[1<<V][16];
alignas(16) static uint8_t thresholds[1<<V][16];
// Existing opening checkpoints retain their key layout above this boundary.
static int thresholdBelow;
static bool poolPermanent;
#ifdef PS_SMALL3_TWO
static bool ignoreSpent,poolFillers,groupDraws,poolOutside;
static thread_local bool rawPolicyKey;
#endif
#ifdef PS_SMALL3_TWO
static constexpr int deckCodesCount = V==9 ? 19683 : V==8 ? 6561 : V==7 ? 2187 : 729;
static uint16_t deckCodes[1<<V][deckCodesCount];
static uint8_t best3[deckCodesCount][3];
#else
static uint16_t deckCode4[16][81];
#endif
static void initDeckCodes(){
    for(int mask=0;mask<1<<V;mask++){
        int less=0;
        for(int v=1;v<=V;v++){
            rankCodes[mask][v]=USE_VCOMP?(2*less+1+bool(mask&(1<<(v-1)))):v;
            less+=bool(mask&(1<<(v-1)));
            thresholds[mask][v]=1+less;
        }
    }
#ifdef PS_SMALL3_TWO
    memset(deckCodes,0,sizeof(deckCodes));
    for(int mask=0;mask<1<<V;mask++){
        int slots[16]={},less=0;
        for(int v=1;v<=V;v++){
            slots[v]=USE_VCOMP?less:v-1;
            less+=bool(mask&(1<<(v-1)));
        }
        for(int n=0;n<(int)POWK[V];n++){
            int k=0;
            for(int v=V;v>0;v--){
                int copies=(n/POWK[v-1])%(K+1);
                deckCodes[mask][n]+=copies*POWK[slots[v]];
                for(int a=0;a<copies&&k<3;a++)best3[n][k++]=v;
            }
        }
    }
#else
    memset(deckCode4,0,sizeof(deckCode4));
    for(int mask=0;mask<16;mask++){
        int slots[5]={},less=0;
        for(int v=1;v<=4;v++){
            slots[v]=USE_VCOMP?less:v-1;
            less+=(mask>>(v-1))&1;
        }
        for(int n=0;n<(int)POWK[4];n++){
            int acc=0;
            for(int v=4;v>0;v--){
                int copies=(n/(int)POWK[v-1])%(K+1);
                acc+=copies*(int)POWK[slots[v]];
            }
            deckCode4[mask][n]=(uint16_t)acc;
        }
    }
#endif
}
static inline bool thresholdKey(){
#ifdef PS_SMALL3_TWO
    if(rawPolicyKey)return false;
#endif
    return USE_VCOMP && ncard[0]+ncard[1]<thresholdBelow;}
static inline void compressValues(){
#ifdef PS_SMALL3_TWO
    if(rawPolicyKey){for(int r=0;r<=V;r++)rkv[r]=r;return;}
#endif
    int mask=vmk[0]|vmk[1]|vmk[2]|vmk[3];
    memcpy(rkv,thresholdKey()?thresholds[mask]:rankCodes[mask],16);
}
#ifndef PS_SMALL3_TWO
static __attribute__((always_inline)) inline uint32_t fastDeckVec(int mask, int col){
    if constexpr (V <= 4){
        return deckCode4[mask & 15][handLo[col]];
    } else if constexpr (V <= 8){
        uint32_t lo = deckCode4[mask & 15][handLo[col]];
        uint32_t hi = deckCode4[(mask >> 4) & 15][handHi[col]];
        int s = USE_VCOMP ? __builtin_popcount((unsigned)(mask & 15)) : 4;
        return lo + hi * POWK[s];
    } else {
        uint32_t lo = deckCode4[mask & 15][handLo[col]];
        uint32_t hi = deckCode4[(mask >> 4) & 15][handHi[col]];
        int s1 = USE_VCOMP ? __builtin_popcount((unsigned)(mask & 15)) : 4;
        int s2 = USE_VCOMP ? __builtin_popcount((unsigned)(mask & 255)) : 8;
        return lo + hi * POWK[s1] + (uint32_t)cnt[col][9] * POWK[s2];
    }
}
#endif
static inline uint32_t deckVec(int col){
#ifdef PS_SMALL3_TWO
    if(rawPolicyKey)return handCode[col];
    return deckCodes[vmk[0]|vmk[1]|vmk[2]|vmk[3]][handCode[col]];
#else
    return fastDeckVec(vmk[0]|vmk[2], col);
#endif
}
#else
static inline void compressValues(){
    uint32_t dv = vmk[0] | vmk[1] | vmk[2] | vmk[3]; int less = 0;
    for (int v = 1; v <= V; v++){
        if (!USE_VCOMP){ rkv[v] = (uint8_t)v; slotv[v] = (uint8_t)(v - 1); continue; }
        if (dv & (1u << (v - 1))){ rkv[v] = (uint8_t)(2 * less + 2); slotv[v] = (uint8_t)less; less++; }
        else rkv[v] = (uint8_t)(2 * less + 1);
    }
}
static inline uint32_t deckVec(int col){
    uint32_t s = 0, m = vmk[col];
    while (m){ int v = __builtin_ctz(m) + 1; m &= m - 1; s += cnt[col][v] * POWK[slotv[v]]; }
    return s;
}
#endif
static inline bool lt4(const uint64_t *a, const uint64_t *b){
    for (int i = 0; i < 4; i++) if (a[i] != b[i]) return a[i] < b[i];
    return false;
}
static void boardMin(const uint64_t *codes, const int *rx, const int *ry, int n, int w, int h, uint64_t *best, bool &have){
    int nsym = USE_SYM ? 8 : 1;
#ifdef __AVX512F__
    if (SIMDKEY && nsym == 8){
        __m512i acc0 = _mm512_setzero_si512(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
        const __m512i k0 = _mm512_set1_epi64(0), k1 = _mm512_set1_epi64(1), k2 = _mm512_set1_epi64(2), k3 = _mm512_set1_epi64(3);
        for (int i = 0; i < n; i++){
            __m512i wd = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)SYMW[w][h][rx[i]][ry[i]]));
            __m512i sh = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)SYMSH[w][h][rx[i]][ry[i]]));
            __m512i val = _mm512_sllv_epi64(_mm512_set1_epi64((long long)codes[i]), sh);
            acc0 = _mm512_mask_or_epi64(acc0, _mm512_cmpeq_epi64_mask(wd, k0), acc0, val);
            acc1 = _mm512_mask_or_epi64(acc1, _mm512_cmpeq_epi64_mask(wd, k1), acc1, val);
            acc2 = _mm512_mask_or_epi64(acc2, _mm512_cmpeq_epi64_mask(wd, k2), acc2, val);
            acc3 = _mm512_mask_or_epi64(acc3, _mm512_cmpeq_epi64_mask(wd, k3), acc3, val);
        }
        alignas(64) uint64_t A[4][8];
        _mm512_store_si512(A[0], acc0); _mm512_store_si512(A[1], acc1); _mm512_store_si512(A[2], acc2); _mm512_store_si512(A[3], acc3);
        for (int t = 0; t < 8; t++){
            uint64_t w4[4] = {A[0][t], A[1][t], A[2][t], A[3][t]};
            if (!have || lt4(w4, best)){ memcpy(best, w4, sizeof w4); have = true; }
        }
        return;
    }
#endif
    for (int s = 0; s < nsym; s++){
        uint64_t w4[4] = {0, 0, 0, 0};
        const uint8_t (*T)[6] = SYMIDX[w][h][s];
        for (int i = 0; i < n; i++){ int idx = T[rx[i]][ry[i]]; w4[idx / 9] |= codes[i] << (7 * (idx % 9)); }
        if (!have || lt4(w4, best)){ memcpy(best, w4, sizeof w4); have = true; }
    }
}
#ifdef PS_SMALL3_RANKS
template<int D> static inline BB viableEarly(BB any,BB two,BB one){
    BB a=any, b=two>>D,c=two>>(2*D);
    return a & (a>>D) & (a>>(2*D)) & ((two&(b|c))|(b&c)) & (one|(one>>D)|(one>>(2*D)));
}
static inline BB liveCells(int col){
    if (!vmk[col]) return 0;
    if (!nocc) return FULLM;
    BB area = allowedBox() & 0x007f7f7f7f7f7f7fULL;
    BB own = colBB[col];
    int b0, b1, b2;
#ifdef PS_SMALL3_TWO
    const auto &best = best3[handCode[col]];
    b0 = best[0]; b1 = best[1]; b2 = best[2];
#else
    uint32_t m = vmk[col];
    b0 = 32 - __builtin_clz(m);
    if (cnt[col][b0] >= 2){
        b1 = b0; m ^= 1U << (b0 - 1);
        b2 = m ? 32 - __builtin_clz(m) : 0;
    } else {
        m ^= 1U << (b0 - 1);
        if (!m){ b1 = b2 = 0; }
        else {
            b1 = 32 - __builtin_clz(m);
            if (cnt[col][b1] >= 2){ b2 = b1; }
            else { m ^= 1U << (b1 - 1); b2 = m ? 32 - __builtin_clz(m) : 0; }
        }
    }
#endif
    BB r2 = b2 ? ((own | ~occ | ltMask(b2)) & area) : own;
    BB r1 = b1 == b2 ? r2 : (b1 ? ((own | ~occ | ltMask(b1)) & area) : own);
    BB r0 = b0 == b1 ? r1 : (b0 ? ((own | ~occ | ltMask(b0)) & area) : own);
    BB s1 = viableEarly<1>(r0, r1, r2), sg = viableEarly<G>(r0, r1, r2),
       sm = viableEarly<G-1>(r0, r1, r2), sp = viableEarly<G+1>(r0, r1, r2);
    return (s1 | (s1 << 1) | (s1 << 2))
         | (sg | (sg << G) | (sg << (2*G)))
         | (sm | (sm << (G-1)) | (sm << (2*(G-1))))
         | (sp | (sp << (G+1)) | (sp << (2*(G+1))));
}
alignas(64) static uint8_t shuffles[4][4][16][8][16];
static void initPacked(){
    memset(shuffles,0x80,sizeof(shuffles));
    for(int ox=0;ox<4;ox++)for(int oy=0;oy<4;oy++)
    for(int w=0;w<4;w++)for(int h=0;h<4;h++)for(int sym=0;sym<8;sym++)
    for(int x=0;x<=w;x++)for(int y=0;y<=h;y++){
        int d=SYMIDX[w][h][sym][x][y];
        shuffles[w][h][4*ox+oy][sym][d]=4*((ox+x)&3)+((oy+y)&3);
    }
}
static __attribute__((always_inline)) inline void minPacked8(__m128i flipped, const uint8_t (*masks)[16], uint64_t &best0, uint64_t &best1){
    constexpr uint64_t low7 = 0x7f7f7f7f7f7f7f7fULL;
    if (!USE_SYM){
        __m128i q = _mm_shuffle_epi8(flipped, _mm_load_si128((const __m128i*)masks[0]));
        uint64_t l = _pext_u64((uint64_t)_mm_cvtsi128_si64(q), low7), h = _pext_u64((uint64_t)_mm_extract_epi64(q, 1), low7);
        uint64_t a = l | ((h & 127) << 56), b = h >> 7;
        if (a < best0 || (a == best0 && b < best1)){ best0 = a; best1 = b; }
        return;
    }
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(PS_NO_AVX512_PACK)
    __m512i f4 = _mm512_broadcast_i32x4(flipped);
    __m512i q03 = _mm512_shuffle_epi8(f4, _mm512_load_si512(masks));
    __m512i q47 = _mm512_shuffle_epi8(f4, _mm512_load_si512(masks + 4));
    __m512i lo8 = _mm512_unpacklo_epi64(q03, q47);
    __m512i hi8 = _mm512_unpackhi_epi64(q03, q47);
    // Every byte is in 0..127, so packed (a, b) order is identical to lexicographic (q[8], lo8, hi8).
    __m128i q8w = _mm_and_si128(_mm512_cvtepi64_epi16(hi8), _mm_set1_epi16(0xFF));
    __m128i minPos = _mm_minpos_epu16(q8w);
    __mmask8 m = _mm_cmpeq_epi16_mask(q8w, _mm_broadcastw_epi16(minPos));
    const __m512i allOnes = _mm512_set1_epi64(-1);
    __m512i candLo = _mm512_mask_mov_epi64(allOnes, m, lo8);
    __m512i t = _mm512_min_epu64(candLo, _mm512_shuffle_i64x2(candLo, candLo, 0x4E));
    t = _mm512_min_epu64(t, _mm512_shuffle_i64x2(t, t, 0xB1));
    t = _mm512_min_epu64(t, _mm512_shuffle_epi32(t, (_MM_PERM_ENUM)0x4E));
    uint64_t minLo = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(t));
    __mmask8 m2 = _mm512_mask_cmpeq_epu64_mask(m, lo8, t);
    uint64_t minHi;
    if (__builtin_expect(!(m2 & (m2 - 1)), 1)){
        minHi = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(_mm512_maskz_compress_epi64(m2, hi8)));
    } else {
        __m512i candHi = _mm512_mask_mov_epi64(allOnes, m2, hi8);
        __m512i u = _mm512_min_epu64(candHi, _mm512_shuffle_i64x2(candHi, candHi, 0x4E));
        u = _mm512_min_epu64(u, _mm512_shuffle_i64x2(u, u, 0xB1));
        u = _mm512_min_epu64(u, _mm512_shuffle_epi32(u, (_MM_PERM_ENUM)0x4E));
        minHi = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(u));
    }
    uint64_t l = _pext_u64(minLo, low7), h = _pext_u64(minHi, low7);
    uint64_t a = l | ((h & 127) << 56), b = h >> 7;
    if (a < best0 || (a == best0 && b < best1)){ best0 = a; best1 = b; }
#elif defined(__AVX2__) && defined(PS_AVX2_PACK)
    __m256i f2 = _mm256_broadcastsi128_si256(flipped);
    uint64_t b0 = best0, b1 = best1;
    for (int i = 0; i < 8; i += 2){
        __m256i q = _mm256_shuffle_epi8(f2, _mm256_load_si256((const __m256i*)masks[i]));
        __m128i q0 = _mm256_castsi256_si128(q);
        __m128i q1 = _mm256_extracti128_si256(q, 1);
        uint64_t l0 = _pext_u64((uint64_t)_mm_cvtsi128_si64(q0), low7), h0 = _pext_u64((uint64_t)_mm_extract_epi64(q0, 1), low7);
        uint64_t a0 = l0 | ((h0 & 127) << 56), c0 = h0 >> 7;
        if (a0 < b0 || (a0 == b0 && c0 < b1)){ b0 = a0; b1 = c0; }
        uint64_t l1 = _pext_u64((uint64_t)_mm_cvtsi128_si64(q1), low7), h1 = _pext_u64((uint64_t)_mm_extract_epi64(q1, 1), low7);
        uint64_t a1 = l1 | ((h1 & 127) << 56), c1 = h1 >> 7;
        if (a1 < b0 || (a1 == b0 && c1 < b1)){ b0 = a1; b1 = c1; }
    }
    best0 = b0; best1 = b1;
#else
    uint64_t b0 = best0, b1 = best1;
    for (int i = 0; i < 8; i++){
        __m128i q = _mm_shuffle_epi8(flipped, _mm_load_si128((const __m128i*)masks[i]));
        uint64_t l = _pext_u64((uint64_t)_mm_cvtsi128_si64(q), low7), h = _pext_u64((uint64_t)_mm_extract_epi64(q, 1), low7);
        uint64_t a = l | ((h & 127) << 56), b = h >> 7;
        if (a < b0 || (a == b0 && b < b1)){ b0 = a; b1 = b; }
    }
    best0 = b0; best1 = b1;
#endif
}
static inline void packedBoard(int p,uint64_t *best,int smLo,int smHi,int soLo,int soHi,unsigned unused,BB dump){
    __m128i raw=_mm_load_si128((__m128i*)torus);
    __m128i ranks=_mm_shuffle_epi8(_mm_loadu_si128((__m128i*)rkv),_mm_and_si128(raw,_mm_set1_epi8(15)));
    __m128i owner=_mm_slli_epi16(_mm_and_si128(raw,_mm_set1_epi8(32)),1);
    if(p) owner=_mm_xor_si128(owner,_mm_andnot_si128(_mm_cmpeq_epi8(raw,_mm_setzero_si128()),_mm_set1_epi8(64)));
    // The owner may still spend a higher card on a permanent stone. Keep
    // those cover thresholds by owner, independent of their coordinates.
    if(C==1 && poolPermanent && thresholdKey()){
        const auto highest=[](int mask){return mask?32-__builtin_clz(mask):0;};
        __m128i heights=_mm_and_si128(raw,_mm_set1_epi8(15));
        __m128i side=_mm_cmpeq_epi8(_mm_and_si128(raw,_mm_set1_epi8(32)),_mm_set1_epi8(32));
        __m128i a=_mm_set1_epi8(highest(vmk[0])),b=_mm_set1_epi8(highest(vmk[2]));
        __m128i opp=_mm_blendv_epi8(b,a,side),own=_mm_blendv_epi8(a,b,side);
        __m128i perm=_mm_andnot_si128(_mm_cmpgt_epi8(opp,heights),_mm_cmpgt_epi8(heights,_mm_setzero_si128()));
        ranks=_mm_blendv_epi8(ranks,_mm_set1_epi8(15),perm);
        unsigned dumps=_mm_movemask_epi8(_mm_and_si128(perm,_mm_cmpgt_epi8(own,heights)));
        while(dumps){
            int i=__builtin_ctz(dumps);dumps&=dumps-1;
            int card=torus[i], relative=(card>>5)^p;
            best[2+relative]+=1ULL<<(5*rkv[card&15]);
        }
    }
    __m128i cards=_mm_or_si128(ranks,owner);
    if(C==1 && poolPermanent && thresholdKey() && (inertKey || capPerm)){
        const auto highest=[](int mask){return mask?32-__builtin_clz(mask):0;};
        int hi0=highest(vmk[0]),hi2=highest(vmk[2]);
        if(inertKey){
            BB live=liveCells(0)|liveCells(2);
            BB inert=occ&~live;
            if(inert){
                alignas(16) uint8_t ca[16];
                _mm_store_si128((__m128i*)ca,cards);
                for(BB m=inert;m;m&=m-1){
                    int ci=ctz128(m),idx=TORUS_IDX[ci];
                    int card=top[ci],h=card&15,origSide=card>>5;
                    if(h>=hi0 && h>=hi2){
                        ca[idx]=32|15;
                    } else if(h>=hi2){
                        if(origSide==1) best[2+(0^p)]+=1ULL<<(5*rkv[h]);
                        ca[idx]=32|15;
                    } else if(h>=hi0){
                        if(origSide==0) best[2+(1^p)]+=1ULL<<(5*rkv[h]);
                        ca[idx]=32|15;
                    } else {
                        ca[idx]=(uint8_t)(32|rkv[h]);
                    }
                }
                cards=_mm_load_si128((__m128i*)ca);
            }
        }
        if(capPerm && (best[2] || best[3])){
            for(int rel=0;rel<2;rel++){
                uint64_t w=best[2+rel];
                if(!w)continue;
                int side=rel^p, col=2*side;
                int above[16]={};
                int a=0;
                for(int r=V;r>=1;r--){
                    above[rkv[r]]=a;
                    a+=cnt[col][r];
                }
                uint64_t nw=0;
                int have=0, maxTot=-1;
                for(int t=1;t<=V+1;t++){
                    uint64_t c=(w>>(5*t))&31ULL;
                    if(c){
                        if(maxTot<0)maxTot=above[t];
                        int lim=std::min(above[t], maxTot-have);
                        if(lim<=0)break;
                        if((int)c>lim)c=(uint64_t)lim;
                        nw|=c<<(5*t);
                        have+=(int)c;
                    }
                }
                best[2+rel]=nw;
            }
        }
    }
#ifdef PS_SMALL3_TWO
    __m128i ignore=_mm_setzero_si128();
    __m128i outside=_mm_setzero_si128();
    if(dump){
        unsigned positions=0,hand=vmk[0]|vmk[1]|vmk[2]|vmk[3];
        best[2]=1ULL<<59;
        for(BB m=dump;m;m&=m-1){
            int i=ctz128(m),v=top[i]&15;
            positions|=1U<<(4*(XOF[i]&3)+(YOF[i]&3));
            if(hand>>v)best[2]+=1ULL<<(16+5*__builtin_popcount(hand&((1U<<v)-1)));
        }
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        outside=_mm_movm_epi8((__mmask16)positions);
#else
        alignas(16) uint8_t bits[16];for(int i=0;i<16;i++)bits[i]=-(int)((positions>>i)&1);
        outside=_mm_load_si128((__m128i*)bits);
#endif
    }
    if(unused){
        __m128i index=_mm_add_epi8(_mm_srli_epi16(_mm_and_si128(raw,_mm_set1_epi8(48)),2),
                                   _mm_sub_epi8(_mm_and_si128(raw,_mm_set1_epi8(15)),_mm_set1_epi8(1)));
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        __m128i table=_mm_movm_epi8((__mmask16)unused);
#else
        alignas(16) uint8_t flags[16];for(int n=0;n<16;n++)flags[n]=-(int)((unused>>n)&1);
        __m128i table=_mm_load_si128((__m128i*)flags);
#endif
        ignore=_mm_shuffle_epi8(table,index);
    }
#endif
    auto masks=shuffles[bx1-bx0][by1-by0][4*(bx0&3)+(by0&3)];
    best[0]=best[1]=UINT64_MAX;
    if constexpr(C==1){
        minPacked8(cards, masks, best[0], best[1]);
        return;
    }
    cards=_mm_or_si128(cards,_mm_slli_epi16(_mm_and_si128(raw,_mm_set1_epi8(16)),1));
    __m128i present=_mm_andnot_si128(_mm_cmpeq_epi8(raw,_mm_setzero_si128()),_mm_set1_epi8(32));
    __m128i opponent=_mm_cmpeq_epi8(owner,_mm_set1_epi8(64));
    for(int sm=smLo;sm<=smHi;sm++)for(int so=soLo;so<=soHi;so++){
    __m128i swaps=_mm_blendv_epi8(_mm_set1_epi8(sm?32:0),_mm_set1_epi8(so?32:0),opponent);
    __m128i flipped=_mm_xor_si128(cards,_mm_and_si128(present,swaps));
#ifdef PS_SMALL3_TWO
    flipped=_mm_blendv_epi8(flipped,_mm_or_si128(ranks,_mm_set1_epi8(16)),ignore);
    flipped=_mm_blendv_epi8(flipped,_mm_set1_epi8(31),outside);
#endif
    minPacked8(flipped, masks, best[0], best[1]);
    }
}
#endif
static inline uint64_t wymix(uint64_t a, uint64_t b){
    unsigned __int128 r = (unsigned __int128)a * b;
    return (uint64_t)r ^ (uint64_t)(r >> 64);
}
static inline uint64_t hashH2Cde(uint64_t c, uint64_t e, uint64_t d){
    return wymix(d ^ 0xA0761D6478BD642FULL, (e ^ 0xE7037ED1A0B428DBULL) + c * 0x9E3779B97F4A7C15ULL);
}
static inline void hashBoardKey(Key &k){
    k.h = mix(k.a ^ mix(k.b ^ mix(k.c ^ mix(k.e ^ mix(k.d)))));
    k.h2 = wymix(k.a ^ 0x8EBC6AF09C88C6E3ULL, k.b ^ hashH2Cde(k.c, k.e, k.d));
}
static void makeKey(int p, int passes, Key &k, BB deadM = 0, int spoiled = 0,unsigned unused=0,int marked=0,BB dump=0){
    k.neutral = spoiled;
    compressValues();
    int q = 1 - p;
    uint32_t m0 = deckVec(2 * p), m1 = C == 2 ? deckVec(2 * p + 1) : 0, o0 = deckVec(2 * q), o1 = C == 2 ? deckVec(2 * q + 1) : 0;
#ifdef PS_SMALL3_TWO
    uint64_t fillers=0;
    if(unused){
        auto pool=[&](int side,uint32_t &a,uint32_t &b){
            // The two dead suits only supply defending ranks. Each digit
            // counts their copies at that compressed rank.
            static const int ternary[16]={0,1,3,4,9,10,12,13,27,28,30,31,36,37,39,40};
            unsigned mask=(unused>>(8*side))&255;
            if(mask==255){a=(1<<13)+ternary[a]+ternary[b];b=0;return;}
            if(!mask || !poolFillers)return;
            int ranks=vmk[0]|vmk[1]|vmk[2]|vmk[3];
            int x=deckCodes[ranks][vmk[2*side]&(mask&15)];
            int y=deckCodes[ranks][vmk[2*side+1]&(mask>>4)];
            a^=x;b^=y;
            fillers|=(uint64_t)(ternary[x]+ternary[y])<<(8*(side^p));
        };
        pool(p,m0,m1);pool(q,o0,o1);
    }
#endif
    if (spoiled){
        // Deck fields have 15 bits. The tight two-colour model uses at most
        // 5 bits per single deck and 8 bits for a pooled rank multiset.
        auto label = [&](int side,uint32_t &a,uint32_t &b){
            int mask = (spoiled >> (2*side)) & 3;
            if (mask == 3){ a = ternaryHand[a] + ternaryHand[b]; b = 0; }
            if (mask & 1) a |= 1U << 12;
            if (mask & 2) b |= 1U << 12;
        };
        label(p,m0,m1); label(q,o0,o1);
    }
    int smLo = 0, smHi = 0, soLo = 0, soHi = 0;
    if (C == 2 && USE_CSYM){
        if (m0 > m1) smLo = smHi = 1; else if (m0 == m1) smHi = 1;
        if (o0 > o1) soLo = soHi = 1; else if (o0 == o1) soHi = 1;
    }
#ifdef PS_SMALL3_TWO
    if(marked)smLo=smHi=(marked-1)/4;
#endif
    uint32_t mf = smLo ? m1 : m0, ms = smLo ? m0 : m1, of = soLo ? o1 : o0, os = soLo ? o0 : o1;
    k.d = (uint64_t)mf | ((uint64_t)ms << 15) | ((uint64_t)of << 30) | ((uint64_t)os << 45) | ((uint64_t)passes << 60);
    uint64_t best[4] = {0, 0, 0, 0};
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO) && !defined(PS_VERIFY_PAIRS)
    /* PS_FULL_KEYS=1. A full 4x4 board on which the game continues has one of the 18 colour patterns without a line,
       and flipping any cell completes a line (all 288 flips). So a draw above some enemy top wins at once and any
       other move covers an own lower top: the value depends only on the two multisets of top ranks, the decks, the
       mover and the pass count. Key those positions by the multisets (count per rank class, four bits each). */
    if(fullKeys && nocc==16 && !deadM && !spoiled){
        for(int i=0;i<16;i++){
            int card=torus[i],code=rkv[card&15];
            if(code>15)std::abort();
            best[((card>>5)&1)^p]+=1ULL<<(4*code);
        }
        best[3]=1ULL<<62;
    } else
#endif
#ifdef PS_SMALL3_RANKS
    if(nocc && !deadM && !spoiled) packedBoard(p,best,smLo,smHi,soLo,soHi,unused,dump);
    else
#endif
    if (nocc){
        int w = bx1 - bx0, h = by1 - by0;
        uint64_t base[48], codes[48]; int rx[48], ry[48], own[48], n = 0;
        BB o = occ;
        int dv[48], nd = 0;
        while (o){
            int i = ctz128(o); o &= o - 1;
            int cv = top[i], col = cv >> 4;
            own[n] = (col >> 1) == p;
            if (deadM & BIT[i]){ base[n] = 31; own[n] = 2; dv[nd++] = rkv[cv & 15]; }   /* dead cell: occupied, no colour/value */
            else if ((spoiled >> col) & 1){ base[n] = 16 + rkv[cv & 15]; own[n] = 2; }
            else base[n] = ((uint64_t)((col >> 1) ^ p) << 6) | ((uint64_t)(col & 1) << 5) | rkv[cv & 15];
            rx[n] = XOF[i] - bx0; ry[n] = YOF[i] - by0; n++;
        }
        bool have = false;
        for (int sm = smLo; sm <= smHi; sm++) for (int so = soLo; so <= soHi; so++){
            for (int i = 0; i < n; i++) codes[i] = own[i] == 2 ? base[i] : base[i] ^ ((uint64_t)(own[i] ? sm : so) << 5);
            boardMin(codes, rx, ry, n, w, h, best, have);
        }
        if (nd){                                                  /* the multiset of dead values (dump thresholds) */
            std::sort(dv, dv + nd); uint64_t ms = 0x9E37; for (int i = 0; i < nd; i++) ms = mix(ms * 31 + (uint64_t)dv[i] + 1);
            k.d ^= ms << 1;                                       /* folded into the deck word (hash only) */
        }
    }
    k.a = best[0]; k.b = best[1]; k.c = best[2]; k.e = best[3];
#ifdef PS_SMALL3_TWO
    if(fillers)k.c|=(1ULL<<61)|fillers;
    if(marked)k.c=(1ULL<<62)|rkv[1+(marked-1)%4];
#endif
#ifdef PS_SMALL3_RANKS
    if(thresholdKey())k.e|=1ULL<<63;
#endif
    hashBoardKey(k);
}

/* ---------------- shared lockless transposition table (as psolve13) ---------------- */
static inline uint64_t chkOf(const Key &k){ return k.h2 | 1; }
static inline uint64_t ld(const uint64_t *p){ return __atomic_load_n(p, __ATOMIC_RELAXED); }
static inline void st(uint64_t *p, uint64_t v){ __atomic_store_n(p, v, __ATOMIC_RELAXED); }
static inline uint64_t *bucketOf(const Key &k){ return TBL + (k.h & (NBUCKET - 1)) * 16; }
static inline void ttPrefetch(const Key &k){ uint64_t *b = bucketOf(k); __builtin_prefetch(b); }
static inline bool entEmpty(const uint64_t *E){ if constexpr (wideEntry) return !(ld(E) | ld(E + 1) | ld(E + 2) | ld(E + 3)); else return !(ld(E) | ld(E + 1)); }
static inline bool entMatch(const uint64_t *E, uint64_t c){ if constexpr (wideEntry) return (ld(E) ^ ld(E + 1) ^ ld(E + 2) ^ ld(E + 3)) == c; else return (ld(E) ^ ld(E + 1)) == c; }
static inline int entFlag(const uint64_t *E){ if constexpr (wideEntry) return (int)(ld(E + 1) & 3); else return (int)((ld(E + 1) >> VBITS) & 3); }
static inline int entRem(const uint64_t *E){ if constexpr (wideEntry) return (int)((ld(E + 1) >> 2) & 127); else return (int)((ld(E + 1) >> (VBITS + 2)) & RMASK); }
static inline int entGen(const uint64_t *E){ if constexpr (wideEntry) return (int)((ld(E + 1) >> 9) & 7); else return (int)((ld(E + 1) >> 61) & 7); }
static inline void entWrite(uint64_t *E, uint64_t c, int flag, Val v, int rem){
    uint64_t g = (uint64_t)(TTGEN.load(std::memory_order_relaxed) & 7);
    if constexpr (wideEntry){
        unsigned __int128 u = (unsigned __int128)v;
        uint64_t w1 = (uint64_t)flag | ((uint64_t)(rem & 127) << 2) | (g << 9), w2 = (uint64_t)u, w3 = (uint64_t)(u >> 64);
        st(E, c ^ w1 ^ w2 ^ w3); st(E + 1, w1); st(E + 2, w2); st(E + 3, w3);
    } else {
        uint64_t pk = ((uint64_t)v & VMASK) | ((uint64_t)flag << VBITS) | ((uint64_t)(rem & RMASK) << (VBITS + 2)) | (g << 61);
        st(E, c ^ pk); st(E + 1, pk);
    }
}
#if !defined(PS_VERIFY_PAIRS)
#include "interval_table.hpp"
#endif
#ifdef PS_VERIFY_PAIRS
// Four full geometric keys per 128-byte bucket. Hash collisions only affect
// replacement. Workers sharing a bucket also share its lock.
struct alignas(64) CheckedLock { std::mutex lock; };
static CheckedLock verificationLocks[1<<16];
static std::unique_lock<std::mutex> checkedLock(const Key &k){
    if(THREADS<=1)return {};
    return std::unique_lock<std::mutex>(verificationLocks[k.h&(NBUCKET-1)&0xffff].lock);
}
// A one-colour hand leaves two 15-bit deck fields free for the high score bits.
static constexpr uint64_t scoreBits=(V>=8 ? (0x7fffULL<<15) : 0) | (V==9 ? (0x7fffULL<<45) : 0);
static uint64_t verificationTag(const Key &k){
    if(k.c>255 || k.e || (k.d>>63) || (k.b>>49))std::abort();
    if(k.d & scoreBits)std::abort();
    return k.d | (1ULL<<63);
}
static uint64_t checkedBoard(const Key &k){return k.b | (k.c<<56);}
static constexpr uint64_t checkedBoardMask=~(((1ULL<<7)-1)<<49);
static bool ttProbe(const Key &k, int &flag, Val &v){
    auto lock=checkedLock(k);
    const uint64_t *row=bucketOf(k);
    uint64_t tag=verificationTag(k);
    for(int i=0;i<4;i++,row+=4){
        if(!row[2])return false;
        if((row[2]&~scoreBits)==tag && row[0]==k.a && (row[1]&checkedBoardMask)==checkedBoard(k)){
            flag=(row[1]>>49)&3;
            if constexpr(V>=8){
                __int128 high=(row[2]>>15)&0x7fff;
                if constexpr(V==9)high|=((row[2]>>45)&0x7fff)<<15;
                v=(Val)((high<<64)+row[3]-ONE);
            }else v=(int64_t)row[3];
            return true;
        }
    }
    return false;
}
static void ttStore(const Key &k, int flag, Val v, int rem){
    auto lock=checkedLock(k);
    uint64_t *row=bucketOf(k),*victim=row,tag=verificationTag(k);
    int weakest=128,looseDepth=128;
    uint64_t *loose=nullptr;
    const int keep=4-std::min(ttAlways,2);                      /* PS_TT_ALWAYS: see the production ttStore below */
    for(int i=0;i<4;i++,row+=4){
        if(!row[2]){victim=row;weakest=-1;break;}
        if((row[2]&~scoreBits)==tag && row[0]==k.a && (row[1]&checkedBoardMask)==checkedBoard(k)){
            if(flag!=EXACT && ((row[1]>>49)&3)==EXACT)return;
            victim=row;weakest=-2;break;
        }
        int depth=(row[1]>>51)&31;
        if(i<keep){if(depth<weakest){victim=row;weakest=depth;}}
        else if(depth<looseDepth){loose=row;looseDepth=depth;}
    }
    if(weakest>rem && loose){victim=loose;weakest=std::min(looseDepth,rem);}
    if(weakest>rem)return;
    if(weakest==-1)stored++;else if(weakest>=0)replaced++;
    rem=std::min(rem,31);
    victim[0]=k.a;victim[1]=checkedBoard(k) | ((uint64_t)flag<<49) | ((uint64_t)rem<<51);
    if constexpr(V>=8){
        unsigned __int128 encoded=(__int128)v+ONE;
        uint64_t high=(uint64_t)(encoded>>64);
        if(high>>(V==9?30:15))std::abort();
        victim[2]=tag | ((high&0x7fff)<<15);
        if constexpr(V==9)victim[2]|=(high>>15)<<45;
        victim[3]=(uint64_t)encoded;
    }else{victim[2]=tag;victim[3]=(uint64_t)v;}
}
#else
static inline bool ttProbe(const Key &k, int &flag, Val &v){
    uint64_t *Bk = bucketOf(k), c = chkOf(k);
    if constexpr (!wideEntry){
#ifdef __AVX512F__
        const __m512i vc = _mm512_set1_epi64((long long)c);
        const __m512i vz = _mm512_setzero_si512();
        for (int half = 0; half < 2; half++){
            uint64_t *H = Bk + half * 8;
            __m512i v0 = _mm512_load_si512((const void*)H);
            __m512i v1 = _mm512_shuffle_epi32(v0, (_MM_PERM_ENUM)0x4E);
            __mmask8 hit = _mm512_cmpeq_epi64_mask(_mm512_xor_si512(v0, v1), vc) & 0x55;
            if (hit){
                int idx = __builtin_ctz((unsigned)hit) >> 1;
                uint64_t *E = H + 2 * idx;
                uint64_t w0 = ld(E), w1 = ld(E + 1);
                if (__builtin_expect((w0 ^ w1) == c, 1)){
                    flag = (int)((w1 >> VBITS) & 3);
                    v = (Val)((int64_t)(w1 << (64 - VBITS)) >> (64 - VBITS));
                    if constexpr (compactSeven) v *= sevenQuantum;
                    return true;
                }
            }
            __mmask8 emp = _mm512_cmpeq_epi64_mask(_mm512_or_si512(v0, v1), vz) & 0x55;
            if (emp) return false;
        }
        return false;
#endif
    }
    for (int i = 0; i < EPB; i++){
        uint64_t *E = Bk + i * WPE;
        if constexpr (wideEntry){
            uint64_t w0 = ld(E), w1 = ld(E + 1), w2 = ld(E + 2), w3 = ld(E + 3);
            if (!(w0 | w1 | w2 | w3)) return false;
            if ((w0 ^ w1 ^ w2 ^ w3) == c){ flag = (int)(w1 & 3); v = (Val)(((unsigned __int128)w3 << 64) | w2); return true; }
        } else {
            uint64_t w0 = ld(E), w1 = ld(E + 1);
            if (!w0 && !w1) return false;
            if ((w0 ^ w1) == c){ flag = (int)((w1 >> VBITS) & 3); v = (Val)((int64_t)(w1 << (64 - VBITS)) >> (64 - VBITS)); if constexpr(compactSeven)v*=sevenQuantum; return true; }
        }
    }
    return false;
}
static void ttStore(const Key &k, int flag, Val v, int rem){
    if (__builtin_expect(dualTable, 0)){intervalStore(k,flag,v,rem);return;}
    if constexpr(compactSeven){
        __int128 raw=(__int128)v, units, rest;
#if defined(__x86_64__)
        unsigned __int128 u = raw < 0 ? (unsigned __int128)(-raw) : (unsigned __int128)raw;
        uint64_t hi = (uint64_t)(u >> 64), lo = (uint64_t)u;
        if (__builtin_expect(hi < (uint64_t)sevenQuantum, 1)){
            uint64_t q, r;
            __asm__("divq %4" : "=a"(q), "=d"(r) : "a"(lo), "d"(hi), "rm"((uint64_t)sevenQuantum));
            units = raw < 0 ? -(__int128)q : (__int128)q;
            rest = raw < 0 ? -(__int128)r : (__int128)r;
        } else
#endif
        { units = raw / sevenQuantum; rest = raw % sevenQuantum; }
        if(rest){
            if(flag==EXACT)return;
            if(flag==LOWER && rest<0)--units;
            if(flag==UPPER && rest>0)++units;
        }
        v=units;
    }
    uint64_t *Bk = bucketOf(k), c = chkOf(k);
#ifdef __AVX512F__
    if constexpr (!wideEntry){
        if (__builtin_expect(!REMHIST, 1)){
            const __m512i vc = _mm512_set1_epi64((long long)c);
            const __m512i vz = _mm512_setzero_si512();
            for (int half = 0; half < 2; half++){
                uint64_t *H = Bk + half * 8;
                __m512i v0 = _mm512_load_si512((const void*)H);
                __m512i v1 = _mm512_shuffle_epi32(v0, (_MM_PERM_ENUM)0x4E);
                unsigned hit = _mm512_cmpeq_epi64_mask(_mm512_xor_si512(v0, v1), vc) & 0x55;
                unsigned emp = _mm512_cmpeq_epi64_mask(_mm512_or_si512(v0, v1), vz) & 0x55;
                if (hit && (!emp || (hit & -hit) < (emp & -emp))){
                    int idx = __builtin_ctz(hit) >> 1;
                    uint64_t *E = H + 2 * idx;
                    uint64_t w0 = ld(E), w1 = ld(E + 1);
                    if (__builtin_expect((w0 ^ w1) == c, 1)){
                        int of = (int)((w1 >> VBITS) & 3);
                        if (flag == EXACT || of != EXACT){
                            if (flag != of || flag == EXACT){
                                entWrite(E, c, flag, v, rem);
                            } else {
                                Val ov = (Val)((int64_t)(w1 << (64 - VBITS)) >> (64 - VBITS));
                                if ((flag == LOWER && v > ov) || (flag == UPPER && v < ov)) entWrite(E, c, flag, v, rem);
                            }
                        }
                        return;
                    }
                }
                if (emp){
                    int idx = __builtin_ctz(emp) >> 1;
                    bumpStored();
                    entWrite(H + 2 * idx, c, flag, v, rem);
                    return;
                }
            }
        }
    }
#endif
    const int recSlots = ttAlways > 0 ? std::min(ttAlways, std::max(1, EPB / 4)) : 0;
    const int depthLim = EPB - recSlots;
    int dVictim = -1, dRem = 999, dSc = 9999;
    int rVictim = -1, rRem = 999, rSc = 9999;
    uint64_t dv0 = 0, dv1 = 0, dv2 = 0, dv3 = 0;
    const int curGen = TTGEN.load(std::memory_order_relaxed) & 7;
    for (int i = 0; i < EPB; i++){
        uint64_t *E = Bk + i * WPE;
        if constexpr (wideEntry){
            uint64_t w0 = ld(E), w1 = ld(E + 1), w2 = ld(E + 2), w3 = ld(E + 3);
            if (!(w0 | w1 | w2 | w3)){
                if (REMHIST){ remNew[rem & 63].fetch_add(1, std::memory_order_relaxed); if (nocc == B * B) remFull[rem & 63].fetch_add(1, std::memory_order_relaxed); }
                bumpStored();
                entWrite(E, c, flag, v, rem);
                return;
            }
            if ((w0 ^ w1 ^ w2 ^ w3) == c){
                int of = (int)(w1 & 3);
                if (flag == EXACT || of != EXACT){
                    if (flag != of || flag == EXACT) entWrite(E, c, flag, v, rem);
                    else {
                        Val ov = (Val)((unsigned __int128)w2 | ((unsigned __int128)w3 << 64));
                        if ((flag == LOWER && v > ov) || (flag == UPPER && v < ov)) entWrite(E, c, flag, v, rem);
                    }
                }
                return;
            }
            int r = (int)((w1 >> 9) & 7) != curGen ? -1 : (int)((w1 >> 2) & 127);
            int sc = r * 2 + ((int)(w1 & 3) == EXACT);
            if (i < depthLim){
                if (sc < dSc){ dSc = sc; dRem = r; dVictim = i; dv0 = w0; dv1 = w1; dv2 = w2; dv3 = w3; }
            } else {
                if (sc < rSc){ rSc = sc; rRem = r; rVictim = i; }
            }
        } else {
            uint64_t w0 = ld(E), w1 = ld(E + 1);
            if (!(w0 | w1)){
                if (REMHIST){ remNew[rem & 63].fetch_add(1, std::memory_order_relaxed); if (nocc == B * B) remFull[rem & 63].fetch_add(1, std::memory_order_relaxed); }
                bumpStored();
                entWrite(E, c, flag, v, rem);
                return;
            }
            if ((w0 ^ w1) == c){
                int of = (int)((w1 >> VBITS) & 3);
                if (flag == EXACT || of != EXACT){
                    if (flag != of || flag == EXACT) entWrite(E, c, flag, v, rem);
                    else {
                        Val ov = (Val)((int64_t)(w1 << (64 - VBITS)) >> (64 - VBITS));
                        if ((flag == LOWER && v > ov) || (flag == UPPER && v < ov)) entWrite(E, c, flag, v, rem);
                    }
                }
                return;
            }
            int r = (int)((w1 >> 61) & 7) != curGen ? -1 : (int)((w1 >> (VBITS + 2)) & RMASK);
            int sc = r * 2 + ((int)((w1 >> VBITS) & 3) == EXACT);
            if (i < depthLim){
                if (sc < dSc){ dSc = sc; dRem = r; dVictim = i; dv0 = w0; dv1 = w1; }
            } else {
                if (sc < rSc){ rSc = sc; rRem = r; rVictim = i; }
            }
        }
    }
    int victim = -1;
    bool demote = false;
    if (dVictim >= 0 && rem >= dRem){
        victim = dVictim;
        if (rVictim >= 0 && dRem >= 0 && rRem < dRem) demote = true;
    } else if (rVictim >= 0 && (rRem <= rem || rRem < ttProtect)){
        victim = rVictim;
    }
    const bool drop = (victim < 0);
    if (REMHIST){ remNew[rem & 63].fetch_add(1, std::memory_order_relaxed); if (drop) remDrop[rem & 63].fetch_add(1, std::memory_order_relaxed);
        if (nocc == B * B) remFull[rem & 63].fetch_add(1, std::memory_order_relaxed); }
    if (drop) return;
    if (demote){
        uint64_t *R = Bk + rVictim * WPE;
        if constexpr (wideEntry){ st(R, dv0); st(R + 1, dv1); st(R + 2, dv2); st(R + 3, dv3); }
        else { st(R, dv0); st(R + 1, dv1); }
    }
    bumpReplaced();
    entWrite(Bk + victim * WPE, c, flag, v, rem);
}
#endif
static __attribute__((noinline, cold)) bool orcBounds(const Key &k, Val &lb, Val &ub){
    uint64_t *save = TBL; TBL = ORC; int f; Val v; bool ok = ttProbe(k, f, v); TBL = save;
    if (!ok) return false;
    if (f == EXACT){ lb = ub = v; } else if (f == LOWER){ if (v > lb) lb = v; } else { if (v < ub) ub = v; }
    return true;
}
static inline bool ttBounds(const Key &k, Val &lb, Val &ub){
#if !defined(PS_VERIFY_PAIRS)
    if(dualTable)return intervalRead(k,lb,ub);
#endif
    int f; Val v; if (!ttProbe(k, f, v)) return false;
    if (f == EXACT){ lb = ub = v; } else if (f == LOWER){ if (v > lb) lb = v; } else { if (v < ub) ub = v; }
    return true;
}

/* ---------------- dead lines (as psolve13) ---------------- */
static inline bool segAlive(int col, int sg, const int *cards, int nc, bool inBox = false){
    if (!inBox){
    if ((SX1[sg] > bx1 ? SX1[sg] : bx1) - (SX0[sg] < bx0 ? SX0[sg] : bx0) >= B) return false;
    if ((SY1[sg] > by1 ? SY1[sg] : by1) - (SY0[sg] < by0 ? SY0[sg] : by0) >= B) return false;
    }
    BB m = SEGM[sg];
    BB fo = m & occ & ~colBB[col];
    int empties = L - pop128(m & occ), nt = 0, thr[8];
    if (pop128(fo) + empties > nc) return false;
    while (fo){ int i = ctz128(fo); fo &= fo - 1; int w = top[i] & 15; if (w >= cards[0]) return false; thr[nt++] = w; }
    for (int i = 1; i < nt; i++){ int t = thr[i], j = i; while (j > 0 && thr[j - 1] < t){ thr[j] = thr[j - 1]; j--; } thr[j] = t; }
    for (int i = 0; i < nt; i++) if (cards[i] <= thr[i]) return false;
    return true;
}
/* S[d]: start cells of the direction-d segments that pass segAlive's cheap tests for col: all L cells in the allowed
   box (which is its box test) and empty, own, or topped by a value below col's best card, and at most nc cells not
   own. Bits where the row wraps have SEGAT = -1. Returns the union. */
static inline BB liveStarts(int col, int best, int nc, BB *S){
    static const int step[4] = {G, 1, G + 1, G - 1};              /* initTables' directions (1,0) (0,1) (1,1) (1,-1) */
    BB own = colBB[col], A = allowedBox() & (~occ | own | ltMask(best)), s = 0;
    int need = L - nc;                                            /* own stones a segment needs: the others each take a card */
    for (int d = 0; d < 4; d++){
        BB a = A;
        for (int k = 1; k < L; k++) a &= A >> (k * step[d]);
        if (need > 0 && a){
            BB p0 = own, p1 = 0, p2 = 0;                          /* own stones per segment, counted bit-sliced */
            for (int k = 1; k < L; k++){ BB o = own >> (k * step[d]), c0 = p0 & o; p0 ^= o; BB c1 = p1 & c0; p1 ^= c0; p2 |= c1; }
            a &= need == 1 ? (p0 | p1 | p2) : need == 2 ? (p1 | p2) : need == 3 ? ((p0 & p1) | p2) : need == 4 ? p2 : (p2 & (p0 | p1));
        }
        S[d] = a; s |= a;
    }
    return s;
}
/* occupied cells through which no segment can ever again become one colour (any of the 4) */
static BB deadCells(){
    if (!nocc) return 0;
    int cards[4][24], nc[4] = {0, 0, 0, 0};
    for (int col = 0; col < 4; col++) for (int v = V; v >= 1; v--) for (int j = 0; j < cnt[col][v]; j++) cards[col][nc[col]++] = v;
    BB live = 0;
    for (int sg = 0; sg < NSEG; sg++){
        if (!(SEGM[sg] & occ) || (SEGM[sg] & live) == SEGM[sg]) continue;
        for (int col = 0; col < 4; col++) if (nc[col] && segAlive(col, sg, cards[col], nc[col])){ live |= SEGM[sg]; break; }
    }
    return occ & ~live;
}
#ifdef PS_SMALL3_RANKS
template<int D> static inline BB viable(BB any,BB two,BB one){
    BB a=any, b=two>>D,c=two>>(2*D);
    return a & (a>>D) & (a>>(2*D)) & ((two&(b|c))|(b&c)) & (one|(one>>D)|(one>>(2*D)));
}
static inline bool has3InRow(BB r){
    return (r & (((r<<1)&(r>>1)) | ((r<<G)&(r>>G)) | ((r<<(G-1))&(r>>(G-1))) | ((r<<(G+1))&(r>>(G+1))))) != 0;
}
static bool aliveCol(int col){
    if (!vmk[col])return false;
    if (!nocc)return true;
    BB own=colBB[col];
    if constexpr(C==1){
        if (pop128(own) + ncard[col >> 1] < 3) return false;
    }
    BB area=allowedBox() & 0x007f7f7f7f7f7f7fULL;
    if constexpr(C==1){
        if (ncard[col >> 1] >= 3 && has3InRow((own | ~occ) & area)) return true;
    }
    int b0, b1, b2;
#ifdef PS_SMALL3_TWO
    const auto &best=best3[handCode[col]];
    b0 = best[0]; b1 = best[1]; b2 = best[2];
#else
    uint32_t m = vmk[col];
    b0 = 32 - __builtin_clz(m);
    if (cnt[col][b0] >= 2){
        b1 = b0; m ^= 1U << (b0 - 1);
        b2 = m ? 32 - __builtin_clz(m) : 0;
    } else {
        m ^= 1U << (b0 - 1);
        if (!m){ b1 = b2 = 0; }
        else {
            b1 = 32 - __builtin_clz(m);
            if (cnt[col][b1] >= 2){ b2 = b1; }
            else { m ^= 1U << (b1 - 1); b2 = m ? 32 - __builtin_clz(m) : 0; }
        }
    }
#endif
    BB lt2 = b2 ? ltMask(b2) : 0;
    BB r2 = b2 ? ((own | ~occ | lt2) & area) : own;
    if (has3InRow(r2))
        return true;
    if (b0 == b2) return false;
    BB lt1 = lt2;
    for (int w = b2 ? b2 : 1; w < b1; w++) lt1 |= valBB[w];
    BB r1 = b1 == b2 ? r2 : (b1 ? ((own | ~occ | lt1) & area) : own);
    BB lt0 = lt1;
    for (int w = b1 ? b1 : 1; w < b0; w++) lt0 |= valBB[w];
    BB r0 = b0 == b1 ? r1 : (b0 ? ((own | ~occ | lt0) & area) : own);
    return viable<1>(r0,r1,r2) || viable<G>(r0,r1,r2) ||
           viable<G-1>(r0,r1,r2) || viable<G+1>(r0,r1,r2);
}
#else
static bool aliveCol(int col){
    if (!vmk[col]) return false;
    if (!nocc) return true;
    int cards[24], nc = 0;
    for (int v = V; v >= 1; v--) for (int j = 0; j < cnt[col][v]; j++) cards[nc++] = v;
    if (USE_WITNESS && wit[col] >= 0 && segAlive(col, wit[col], cards, nc)) return true;
    if (USE_PAIR_MOVES && colBB[col]){
        BB own = colBB[col];
        if (nc + pop128(own) < L) return false;
        int anchor = ctz128(own);
        for (int j = 0; j < NSEGOF[anchor]; j++){
            int sg = SEGOF[anchor][j];
            if (!(own & ~SEGM[sg]) && segAlive(col, sg, cards, nc)){ wit[col] = sg; return true; }
        }
        return false;
    }
    BB S[4];
    for (BB st = liveStarts(col, cards[0], nc, S); st; st &= st - 1){  /* same order as scanning every start cell in the box */
        int c = ctz128(st);
        for (int d = 0; d < 4; d++){
            int sg = SEGAT[c][d];
            if (sg >= 0 && (S[d] & BIT[c]) && segAlive(col, sg, cards, nc, true)){ wit[col] = sg; return true; }
        }
    }
    return false;
}
#endif
/* ---------------- one-move kills (PS_KILL, C == 1) ----------------
 * A move of p can leave colour tcol statically dead only if it is on a cell of EVERY live tcol segment (covering or
 * occupying it) or on an empty cell outside the bounding box (moving the box): any other move changes neither the box,
 * nor the cells of some live segment, nor tcol's deck, which is all segAlive reads. Static deadness is permanent. */
static thread_local int liveSeg[MAXSEG], nLiveSeg, liveCards[24], liveNc;   /* liveInter's result, for killWith */
static __attribute__((noinline, cold)) int liveInter(int tcol, BB &I){                          /* number of live tcol segments, I = AND of their cells */
    int *cards = liveCards, ncd = 0;
    for (int v = V; v >= 1; v--) for (int j = 0; j < cnt[tcol][v]; j++) cards[ncd++] = v;
    I = ~(BB)0; int nl = 0; liveNc = ncd; nLiveSeg = 0;
    if (!ncd || !nocc) return ncd ? -1 : 0;                       /* -1: unknown (empty board) */
    BB S[4];
    for (BB st = liveStarts(tcol, cards[0], ncd, S); st; st &= st - 1){
        int c = ctz128(st);
        for (int d = 0; d < 4; d++){
            int sg = SEGAT[c][d];
            if (sg >= 0 && (S[d] & BIT[c]) && segAlive(tcol, sg, cards, ncd, true)){ I &= SEGM[sg]; liveSeg[nl++] = sg; }
        }
    }
    return nLiveSeg = nl;
}
/* p holds card v (already taken from the deck): some move wins at once or leaves colour tcol statically dead */
static bool killWith(int p, int v, int tcol, BB I){
    int col = 2 * p;
    BB el = emptyLegal(), all = el | (occ & ltMask(v));
    if (threatCells(col) & all) return true;
    BB mvs = all & (I | (el & ~(XR[bx0][bx1] & YR[by0][by1])));
    while (mvs){
        int i = ctz128(mvs); mvs &= mvs - 1;
#ifdef PS_SMALL3_RANKS
        Undo u; place(i, (uint8_t)(col * 16 + v), u);
        bool k = !aliveCol(tcol);
        unplace(i, u);
#else
        /* Deadness is permanent, so only the segments liveInter found alive can be alive after the move, and segAlive
           reads only top, occ, the box and colBB[tcol]. Same answer and same witness as place + aliveCol(tcol). */
        Undo u; placeLight(i, (uint8_t)(col * 16 + v), u);
        if (u.old) colBB[u.old >> 4] ^= BIT[i];
        bool k = true;
        if (USE_WITNESS && wit[tcol] >= 0 && segAlive(tcol, wit[tcol], liveCards, liveNc)) k = false;
        else for (int j = 0; j < nLiveSeg; j++)
            if (segAlive(tcol, liveSeg[j], liveCards, liveNc)){ wit[tcol] = liveSeg[j]; k = false; break; }
        if (u.old) colBB[u.old >> 4] ^= BIT[i];
        unplaceLight(i, u);
#endif
        if (k) return true;
    }
    return false;
}
/* every card p may draw has such a move: then q cannot win, value(p) >= 0 */
static __attribute__((noinline, cold)) bool killAll(int p, int tcol){
    BB I; int nl = liveInter(tcol, I);
    if (nl <= 0) return nl == 0;
    for (int v = 1; v <= V; v++){
        if (!cnt[2 * p][v]) continue;
        takeCard(2 * p, v); bool k = killWith(p, v, tcol, I); putCard(2 * p, v);
        if (!k) return false;
    }
    return true;
}
/* Two bounds on the same quantity crossed: print the position in `pos` input format (replayable) and stop. */
[[noreturn]] static void contradiction(const char *what, int p, int passes, long long lo = 0, long long hi = 0, int card = 0){
    static std::mutex once; std::lock_guard<std::mutex> lock(once);
    fprintf(stderr, "CONTRADICTION %s (lower %lld > upper %lld, card %d): pos %d %d %d", what, lo, hi, card, p, passes, nocc);
    for (BB o = occ; o; o &= o - 1){ int i = ctz128(o); fprintf(stderr, " %d %d %d %d", XOF[i] - CEN, YOF[i] - CEN, top[i] >> 4, top[i] & 15); }
    for (int c = 0; c < 4; c++) for (int v = 1; v <= V; v++) fprintf(stderr, " %d", (int)cnt[c][v]);
    fprintf(stderr, "\n"); fflush(stderr); std::abort();
}
static void dumpDraws(const char *what, const int *tc, const int *tv, const Val *tw, const Val *lbc, const Val *ubc, int nt){
    fprintf(stderr, "DRAWS at %s (colour:rank weight [lower,upper]):", what);
    for (int i = 0; i < nt; i++) fprintf(stderr, " %d:%d w%lld [%lld,%lld]", tc[i], tv[i], (long long)tw[i], (long long)lbc[i], (long long)ubc[i]);
    fprintf(stderr, "\n"); fflush(stderr);
}
/* ---------------- search ---------------- */
static Val search(int p, int passes, Val alpha, Val beta, int dead);
static int END3 = 0, END4 = 0;
static bool end3(int p, Val alpha, Val beta, int dead, Val &out);
static bool end4(int p, Val alpha, Val beta, int dead, Val &out);

/* ---------------- depth-limited (heuristic) mode: hdep >= 0 plies left, leaf = static evaluation ---------------- */
static thread_local int hdep = -1;
static const int NF = 16;
static double WEV[NF + 1]; static int HAVE_W = 0;
/* features of the position for p (to move, before drawing); see leafEval */
static void leafFeatures(int p, double *f){
    for (int i = 0; i < NF; i++) f[i] = 0;
    BB el = emptyLegal();
    for (int side = 0; side < 2; side++){
        int X = side == 0 ? p : 1 - p;
        for (int pc = 0; pc < C; pc++){
            int col = 2 * X + pc; if (!vmk[col]) continue;
            int mx = 31 - __builtin_clz(vmk[col]) + 1, ncol = 0;
            for (int w = 1; w <= V; w++) ncol += cnt[col][w];
            for (int sg = 0; sg < NSEG; sg++){
                if ((SX1[sg] > bx1 ? SX1[sg] : bx1) - (SX0[sg] < bx0 ? SX0[sg] : bx0) >= B) continue;
                if ((SY1[sg] > by1 ? SY1[sg] : by1) - (SY0[sg] < by0 ? SY0[sg] : by0) >= B) continue;
                int k = pop128(colBB[col]&SEGM[sg]); if (!k) continue;
                BB fo = SEGM[sg] & occ & ~colBB[col];
                if (pop128(SEGM[sg]) - k > ncol) continue;
                if (fo & ~ltMask(mx)) continue;                  /* a foreign top that no remaining card can cover */
                int kk = k > 4 ? 4 : k;
                f[side * 4 + kk - 1] += (k == L - 1) ? 2.0 : 1.0;
            }
            int rm = threatMin(col, el);
            int win = 0; for (int w = rm + 1; w <= V; w++) win += cnt[col][w];
            if (ncard[X]) f[8 + side] += (double)win / ncard[X];
        }
    }
    f[10] = ncard[p] - ncard[1 - p];
    f[11] = (double)(ncard[0] + ncard[1]) / (2.0 * C * V * K);
    f[12] = nocc ? (double)pop128(el) / 10.0 : 0;
}
static thread_local int LEAFC = 0, LEAFR = 0;                    /* certified bound search: leaves = LEAFC (+-1) for player LEAFR */
static int VALHIST = 0; static uint64_t valHist[40][6];         /* PS_VALHIST=1 (one thread): what the search proves, by cards left */
static int hfloorFrom = 0, hfloorDepth = 3;                    /* PS_HFLOOR: certified short-horizon floor at chance nodes */
static int hboundFrom = 0, hboundMax = 99, hboundDepth = 4;    /* PS_HBOUND: certified two-sided short-horizon floor+ceiling */
static thread_local bool inFloor = false;
static Val leafEval(int p){
    if (LEAFC) return (p == LEAFR ? LEAFC : -LEAFC) * ONE;
    if (!HAVE_W) return 0;
    double f[NF]; leafFeatures(p, f);
    double s = WEV[NF];
    for (int i = 0; i < NF; i++) s += WEV[i] * f[i];
    double t = tanh(s) * 0.98;
    return (Val)(t * (double)ONE);
}
static Val nodeX(int p, int passes, Val alpha, Val beta, const Key *pk, bool needSure, int dead);
/* PS_MEASURE=lg: count distinct stored positions with the exact key and with the dead-cell abstraction */
static int MEASURE = 0, HYPER = 0, MEASURE_GEN = 0; static uint64_t *SETA, *SETB; static uint64_t SETMASK;
static std::atomic<uint64_t> distA[80], distB[80], withDead[80];
static bool setInsert(uint64_t *S, uint64_t x){
    if (!x) x = 1;
    for (uint64_t i = x & SETMASK;; i = (i + 1) & SETMASK){
        uint64_t cur = __atomic_load_n(&S[i], __ATOMIC_RELAXED);
        if (cur == x) return false;
        if (!cur){ uint64_t z = 0; if (__atomic_compare_exchange_n(&S[i], &z, x, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return true; if (z == x) return false; }
    }
}
static uint64_t *SETC; static std::atomic<uint64_t> distC[80];
/* relevance-reduced canonical hash: per occupied cell only (alive colours R, top colour if in R, value);
   dead cells (R empty) become a sorted multiset of values. Min over 8 symmetries x colour swaps. Measurement only. */
static uint64_t relKey(int p, int passes){
    compressValues();
    int q = 1 - p;
    int cards[4][24], nc[4] = {0, 0, 0, 0};
    for (int col = 0; col < 4; col++) for (int v = V; v >= 1; v--) for (int j = 0; j < cnt[col][v]; j++) cards[col][nc[col]++] = v;
    int code[48], rx[48], ry[48], n = 0, dv[48], nd = 0;
    BB o = occ;
    while (o){
        int i = ctz128(o); o &= o - 1;
        int R = 0;
        for (int k = 0; k < NSEGOF[i]; k++){ int sg = SEGOF[i][k];
            for (int col = 0; col < 4; col++) if (!(R >> col & 1) && nc[col] && segAlive(col, sg, cards[col], nc[col])) R |= 1 << col; }
        int t = top[i], tc = t >> 4;
        if (!R){ dv[nd++] = rkv[t & 15]; code[n] = -1; }
        else {
            int Rrel = 0; for (int col = 0; col < 4; col++) if (R >> col & 1) Rrel |= 1 << (((col >> 1) ^ p) * 2 + (col & 1));
            int trel = ((tc >> 1) ^ p) * 2 + (tc & 1);
            code[n] = (Rrel << 8) | ((R >> tc & 1) ? (1 << 7) | (trel << 5) : 0) | rkv[t & 15];
        }
        rx[n] = XOF[i] - bx0; ry[n] = YOF[i] - by0; n++;
    }
    uint32_t m0 = deckVec(2 * p), m1 = C == 2 ? deckVec(2 * p + 1) : 0, o0 = deckVec(2 * q), o1 = C == 2 ? deckVec(2 * q + 1) : 0;
    int smLo = 0, smHi = 0, soLo = 0, soHi = 0;
    if (C == 2){ if (m0 > m1) smLo = smHi = 1; else if (m0 == m1) smHi = 1; if (o0 > o1) soLo = soHi = 1; else if (o0 == o1) soHi = 1; }
    uint64_t best = ~0ULL; int w = bx1 - bx0, h = by1 - by0;
    for (int sm = smLo; sm <= smHi; sm++) for (int so = soLo; so <= soHi; so++){
        uint32_t mf = sm ? m1 : m0, ms = sm ? m0 : m1, of = so ? o1 : o0, os = so ? o0 : o1;
        uint64_t d = (uint64_t)mf | ((uint64_t)ms << 15) | ((uint64_t)of << 30) | ((uint64_t)os << 45) | ((uint64_t)passes << 60);
        for (int s = 0; s < 8; s++){
            uint64_t hs = mix(d);
            for (int i = 0; i < n; i++){
                int c = code[i];
                if (c >= 0){                                     /* swap colour roles: rel 0<->1 (sm), 2<->3 (so) */
                    int Rr = c >> 8, top7 = (c >> 7) & 1, tr = (c >> 5) & 3, val = c & 31;
                    auto sw = [&](int r){ if (sm) r = (r & 12) | ((r & 1) << 1) | ((r >> 1) & 1); if (so) r = (r & 3) | ((r & 4) << 1) | ((r >> 1) & 4); return r; };
                    auto swi = [&](int x){ if (sm && x < 2) x ^= 1; if (so && x >= 2) x ^= 1; return x; };
                    c = (sw(Rr) << 8) | (top7 ? (1 << 7) | (swi(tr) << 5) : 0) | val;
                } else c = 0xFFFF;
                hs += mix(((uint64_t)c << 8) | SYMIDX[w][h][s][rx[i]][ry[i]]);
            }
            if (hs < best) best = hs;
        }
    }
    std::sort(dv, dv + nd); uint64_t msh = 0x9E37; for (int i = 0; i < nd; i++) msh = mix(msh * 31 + (uint64_t)dv[i] + 1);
    return mix(best ^ mix(msh + 0x51));
}
static uint64_t *SETD, *SETE; static std::atomic<uint64_t> distD[80], distE[80], fullBox[80];
/* hypergraph key: live (segment, colour) pairs as labelled hyperedges over their cells, cells labelled by
   (empty | value class + relative colour if the colour is alive there); refined by colour refinement (WL),
   so geometry beyond incidence is dropped. Dead occupied cells: multiset of value classes; free empty cells:
   count. Only meaningful (exact) when the box is full in both directions; returns 0 otherwise. Measurement only. */
static __attribute__((noinline, cold)) uint64_t hyperKey(int p, int passes){
    if (bx1 - bx0 != B - 1 || by1 - by0 != B - 1) return 0;
    compressValues();
    int q = 1 - p;
    int cards[4][24], nc[4] = {0, 0, 0, 0};
    for (int col = 0; col < 4; col++) for (int v = V; v >= 1; v--) for (int j = 0; j < cnt[col][v]; j++) cards[col][nc[col]++] = v;
    int E[512][2], ne = 0;                                        /* (segment, relative colour) */
    BB live = 0;
    for (int sg = 0; sg < NSEG; sg++){
        for (int col = 0; col < 4; col++) if (nc[col] && segAlive(col, sg, cards[col], nc[col])){
            E[ne][0] = sg; E[ne][1] = ((col >> 1) ^ p) * 2 + (col & 1); ne++; live |= SEGM[sg]; }
    }
    uint64_t lab[NCELL];
    int dv[64], nd = 0, nfree = 0;
    BB box = XR[bx0][bx1] & YR[by0][by1];
    for (int i = 0; i < NCELL; i++){
        if (!(BIT[i] & box)) continue;
        int t = top[i];
        if (!(BIT[i] & live)){ if (t) dv[nd++] = rkv[t & 15]; else nfree++; continue; }
        if (!t){ lab[i] = 1; continue; }
        int tc = t >> 4, rel = ((tc >> 1) ^ p) * 2 + (tc & 1);
        lab[i] = 2 + (uint64_t)rkv[t & 15] * 8 + rel;               /* colour kept; irrelevant colours merge below */
    }
    /* colours alive at a cell: a top colour with no live edge through the cell is replaced by "other" */
    for (int i = 0; i < NCELL; i++) if ((BIT[i] & live) && lab[i] > 1){
        int rel = (int)((lab[i] - 2) % 8); bool used = false;
        for (int e = 0; e < ne && !used; e++) if ((SEGM[E[e][0]] & BIT[i]) && E[e][1] == rel) used = true;
        if (!used) lab[i] = 2 + ((lab[i] - 2) / 8) * 8 + 7;
    }
    uint64_t best = ~0ULL;
    uint32_t m0 = deckVec(2 * p), m1 = C == 2 ? deckVec(2 * p + 1) : 0, o0 = deckVec(2 * q), o1 = C == 2 ? deckVec(2 * q + 1) : 0;
    for (int sm = 0; sm <= (C == 2 ? 1 : 0); sm++) for (int so = 0; so <= (C == 2 ? 1 : 0); so++){
        auto swc = [&](int r){ if (sm && r < 2) r ^= 1; if (so && r >= 2 && r < 4) r ^= 1; return r; };
        uint64_t L0[NCELL];
        for (int i = 0; i < NCELL; i++) if (BIT[i] & live){
            uint64_t l = lab[i]; if (l > 1){ int rel = (int)((l - 2) % 8); if (rel < 4) l = l - rel + swc(rel); } L0[i] = l; }
        for (int it = 0; it < 3; it++){                            /* colour refinement over the hyperedges */
            uint64_t L1[NCELL];
            for (int i = 0; i < NCELL; i++) if (BIT[i] & live){
                uint64_t acc = 0;
                for (int e = 0; e < ne; e++) if (SEGM[E[e][0]] & BIT[i]){
                    uint64_t es = 0; BB m = SEGM[E[e][0]] & ~BIT[i];
                    while (m){ int j = ctz128(m); m &= m - 1; es += mix(L0[j] + 0x77); }
                    acc += mix(es ^ ((uint64_t)swc(E[e][1]) << 56));
                }
                L1[i] = mix(L0[i] * 0x9E3779B97F4A7C15ULL ^ acc);
            }
            memcpy(L0, L1, sizeof L0);
        }
        uint64_t hs = 0; for (int i = 0; i < NCELL; i++) if (BIT[i] & live) hs += mix(L0[i] ^ 0x5151);
        uint32_t mf = sm ? m1 : m0, ms = sm ? m0 : m1, of = so ? o1 : o0, os = so ? o0 : o1;
        if (HYPER >= 2){                                           /* dead colours: cards count by value only, pooled per player */
            int liveRel = 0; for (int e = 0; e < ne; e++) liveRel |= 1 << swc(E[e][1]);
            uint32_t dv2[4] = {mf, ms, of, os}, poolM = 0, poolO = 0;
            for (int r = 0; r < 4; r++) if (!(liveRel >> r & 1)){ (r < 2 ? poolM : poolO) += dv2[r]; dv2[r] = 0; }
            hs ^= mix((uint64_t)dv2[0] | ((uint64_t)dv2[1] << 15) | ((uint64_t)dv2[2] << 30) | ((uint64_t)dv2[3] << 45) | ((uint64_t)passes << 60))
                ^ mix(0xD00D + poolM * 0x10001ULL + ((uint64_t)poolO << 32));
        } else
        hs ^= mix((uint64_t)mf | ((uint64_t)ms << 15) | ((uint64_t)of << 30) | ((uint64_t)os << 45) | ((uint64_t)passes << 60));
        if (hs < best) best = hs;
    }
    std::sort(dv, dv + nd); uint64_t msh = 0x9E37; for (int i = 0; i < nd; i++) msh = mix(msh * 31 + (uint64_t)dv[i] + 1);
    return mix(best ^ mix(msh + 0x51 + (uint64_t)nfree * 1000003));
}

/* general structural key (PS_HYPER=3): exact without a full box.
   Vertices: live occupied cells (value class + colour where alive), empty cells in the reachable region F,
   dead occupied cells adjacent to an empty cell ("occupied" only). Edges: live (segment, colour) hyperedges and
   8-adjacency pairs with an empty endpoint (future legality). Along an axis whose box is not yet full, every vertex
   carries its coordinate relative to the box (that is what the B x B rule acts on); taken under all 8 symmetries.
   Dead cells' values: a multiset. Colour refinement (WL, 4 rounds), min over symmetries x colour swaps. */
static inline uint64_t mixq(uint64_t x){ x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 32; return x; }
static __attribute__((noinline, cold)) uint64_t hyperKey2(int p, int passes){
    if ((HYPER >= 4 || MEASURE_GEN) && bx1 - bx0 != B - 1 && by1 - by0 != B - 1) return 0;   /* no full axis: the geometric key is as good */
    compressValues();
    int q = 1 - p;
    int cards[4][24], nc[4] = {0, 0, 0, 0};
    for (int col = 0; col < 4; col++) for (int v = V; v >= 1; v--) for (int j = 0; j < cnt[col][v]; j++) cards[col][nc[col]++] = v;
    if (!nocc) return mix(0x1234567 + passes);
    int xl = bx1 - B + 1, xh = bx0 + B - 1, yl = by1 - B + 1, yh = by0 + B - 1;
    if (xl < 0) xl = 0; if (yl < 0) yl = 0; if (xh > G - 1) xh = G - 1; if (yh > G - 1) yh = G - 1;
    BB F = XR[xl][xh] & YR[yl][yh], emp = F & ~occ;
    /* live (segment, colour) pairs = segAlive, with cheap exact filters first: a segment fits the box iff it lies
       inside F; a foreign top >= the colour's highest card kills it; too few cards kill it; with <= 1 foreign top the
       first filter is the whole cover-matching test */
    int E[512][2], ne = 0; BB live = 0;
    BB geX[4]; for (int col = 0; col < 4; col++) geX[col] = nc[col] ? (occ & ~ltMask(cards[col][0]) & ~colBB[col]) : 0;
    for (int sx = xl; sx <= xh; sx++) for (int sy = yl; sy <= yh; sy++)
        for (int sg = SEGSTART[sx * G + sy]; sg < SEGSTART[sx * G + sy + 1]; sg++){
            BB m = SEGM[sg]; if (m & ~F) continue;
            int empties = L - pop128(m & occ);
            for (int col = 0; col < 4; col++){
                if (!nc[col] || (m & geX[col])) continue;
                BB fo = m & occ & ~colBB[col]; int nf = pop128(fo);
                if (nf + empties > nc[col]) continue;
                if (nf >= 2 && !segAlive(col, sg, cards[col], nc[col])) continue;
                E[ne][0] = sg; E[ne][1] = ((col >> 1) ^ p) * 2 + (col & 1); ne++; live |= m;
            }
        }
    BB nearEmp = 0; { BB m = emp; while (m){ int i = ctz128(m); m &= m - 1; nearEmp |= NB8[i]; } }
    BB nearOcc = 0; { BB m = occ; while (m){ int i = ctz128(m); m &= m - 1; nearOcc |= NB8[i]; } }
    bool fullBox = bx1 - bx0 == B - 1 && by1 - by0 == B - 1;
    BB illegal = emp & ~nearOcc, nearIll = 0; { BB m = illegal; while (m){ int i = ctz128(m); m &= m - 1; nearIll |= NB8[i]; } }
    bool gen = HYPER >= 7 && fullBox;                           /* only empty-empty adjacency at an illegal empty matters */
    bool noAdj = gen || (HYPER >= 5 && fullBox && !illegal);   /* every in-box empty already legal */
    BB vert = gen ? (((occ | emp) & live) | (emp & (illegal | nearIll))) : noAdj ? ((occ | emp) & live) : ((occ & live) | emp | (occ & ~live & nearEmp));
    int dv[128], nd = 0;
    { BB m = occ & ~live; while (m){ int i = ctz128(m); m &= m - 1; dv[nd++] = rkv[top[i] & 15]; } }
    if (noAdj){ BB m = emp & ~vert; while (m){ m &= m - 1; dv[nd++] = 0; } }   /* dead empties: dump capacity, threshold 0 */
    int vc[128], nv = 0; static thread_local int vidx[NCELL];
    { BB m = vert; while (m){ int i = ctz128(m); m &= m - 1; vidx[i] = nv; vc[nv++] = i; } }
    uint64_t base[128];
    for (int k = 0; k < nv; k++){
        int i = vc[k], t = top[i];
        if (!t){ base[k] = (NB8[i] & occ) ? 3 : 1; continue; }   /* empty: legal now or not */
        if (!(BIT[i] & live)){ base[k] = 5; continue; }                                                 /* dead, next to an empty */
        int tc = t >> 4, rel = ((tc >> 1) ^ p) * 2 + (tc & 1); bool used = false;
        for (int e = 0; e < ne && !used; e++) if ((SEGM[E[e][0]] & BIT[i]) && E[e][1] == rel) used = true;
        base[k] = 16 + (uint64_t)rkv[t & 15] * 8 + (used ? rel : 7);
    }
    /* adjacency lists (edges with an empty endpoint) */
    static thread_local int adj[128][8]; int na[128];
    for (int k = 0; k < nv; k++){ na[k] = 0; int i = vc[k]; BB m = gen ? ((BIT[i] & emp) ? (NB8[i] & vert & emp & ((BIT[i] & illegal) ? ~(BB)0 : illegal)) : 0) : noAdj ? 0 : (NB8[i] & vert & ((BIT[i] & emp) ? ~(BB)0 : emp));
        while (m){ int j = ctz128(m); m &= m - 1; adj[k][na[k]++] = vidx[j]; } }
    int w = bx1 - bx0, h = by1 - by0;
    /* incidence: cells of every live edge (vertex index, -1 = not a vertex) and edges of every vertex */
    static thread_local int ecell[512][6], inc[128][48]; int ninc[128];
    for (int k = 0; k < nv; k++) ninc[k] = 0;
    for (int e = 0; e < ne; e++){ BB m = SEGM[E[e][0]]; int t = 0;
        while (m){ int j = ctz128(m); m &= m - 1; int vk = (BIT[j] & vert) ? vidx[j] : -1; ecell[e][t++] = vk; if (vk >= 0 && ninc[vk] < 48) inc[vk][ninc[vk]++] = e; } }
    uint32_t m0 = deckVec(2 * p), m1 = C == 2 ? deckVec(2 * p + 1) : 0, o0 = deckVec(2 * q), o1 = C == 2 ? deckVec(2 * q + 1) : 0;
    uint64_t best = ~0ULL;
    int smLo = 0, smHi = C == 2 ? 1 : 0, soLo = 0, soHi = C == 2 ? 1 : 0;
    if ((HYPER >= 4 || MEASURE_GEN) && C == 2){                    /* canonical colour order unless the decks tie */
        if (m0 > m1) smLo = smHi = 1; else if (m0 < m1) smLo = smHi = 0;
        if (o0 > o1) soLo = soHi = 1; else if (o0 < o1) soLo = soHi = 0; }
    for (int s = 0; s < 8; s++){
      if (HYPER >= 4 || MEASURE_GEN){                             /* only orientations that still change the labels */
        bool fx = w == B - 1, fy = h == B - 1;
        if (fx && fy){ if (s) continue; }
        else if ((s & 4) && w != h) continue;                       /* a transpose changes which axis is full */
        else if (fx && (s & 1)) continue;                          /* full x axis: x flips are invisible */
        else if (fy && (s & 2)) continue;
      }
      for (int sm = smLo; sm <= smHi; sm++) for (int so = soLo; so <= soHi; so++){
        auto swc = [&](int r){ if (sm && r < 2) r ^= 1; if (so && r >= 2 && r < 4) r ^= 1; return r; };
        int W = (s & 4) ? h : w, H = (s & 4) ? w : h; bool fullX = W == B - 1, fullY = H == B - 1;
        uint64_t L0[128], L1[128];
        for (int k = 0; k < nv; k++){
            int i = vc[k], rx = XOF[i] - bx0, ry = YOF[i] - by0;
            if (s & 1) rx = w - rx; if (s & 2) ry = h - ry; if (s & 4){ int t2 = rx; rx = ry; ry = t2; }
            uint64_t l = base[k];
            if (l >= 16){ int rel = (int)((l - 16) % 8); if (rel < 4) l = l - rel + swc(rel); }
            l = l * 1024 + (fullX ? 0 : (uint64_t)(rx + 16)) * 32 + (fullY ? 0 : (uint64_t)(ry + 16));
            L0[k] = mix(l + 0xABC);
        }
        for (int it = 0; it < ((HYPER >= 4 || MEASURE_GEN) ? 3 : 4); it++){
            uint64_t Lm[128]; for (int k = 0; k < nv; k++) Lm[k] = mixq(L0[k] + 0x77);
            uint64_t ES[512];                                        /* per edge: sum over its cells */
            for (int e = 0; e < ne; e++){ uint64_t es = 0; for (int t = 0; t < L; t++){ int vk = ecell[e][t]; es += vk >= 0 ? Lm[vk] : 0x99; } ES[e] = es; }
            for (int k = 0; k < nv; k++){
                uint64_t acc = 0;
                for (int t = 0; t < ninc[k]; t++){ int e = inc[k][t]; acc += mixq((ES[e] - Lm[k]) ^ ((uint64_t)swc(E[e][1]) << 56)); }
                uint64_t aa = 0; for (int a = 0; a < na[k]; a++) aa += mixq(L0[adj[k][a]] ^ 0xADADADADULL);
                L1[k] = mixq(L0[k] * 0x9E3779B97F4A7C15ULL ^ acc ^ mixq(aa + 0x31));
            }
            memcpy(L0, L1, sizeof(uint64_t) * nv);
        }
        uint64_t hs = mix((fullX ? 0 : 64 + W) * 131 + (fullY ? 0 : 64 + H));
        for (int k = 0; k < nv; k++) hs += mix(L0[k] ^ 0x5151);
        uint32_t mf = sm ? m1 : m0, ms = sm ? m0 : m1, of = so ? o1 : o0, os = so ? o0 : o1;
        hs ^= mix((uint64_t)mf | ((uint64_t)ms << 15) | ((uint64_t)of << 30) | ((uint64_t)os << 45) | ((uint64_t)passes << 60));
        if (hs < best) best = hs;
      }
    }
    std::sort(dv, dv + nd);
    if (HYPER >= 6 && noAdj){                                   /* only the n smallest non-inert dead thresholds matter */
        int less = __builtin_popcount(vmk[0] | vmk[1] | vmk[2] | vmk[3]);
        int k = 0; while (k < nd && dv[k] < 2 * less) k++;    /* rank >= 2*less: >= every remaining card: inert */
        nd = k; int nrem = ncard[0] + ncard[1]; if (nd > nrem) nd = nrem;
    }
    uint64_t msh = 0x9E37; for (int i = 0; i < nd; i++) msh = mix(msh * 31 + (uint64_t)dv[i] + 1);
    return mix(best ^ mix(msh + 0x51)) | 1;
}
static __attribute__((noinline, cold)) void measureInsert(int p, int passes, const Key &k, int rem){
    if (uint64_t hk = (MEASURE_GEN ? hyperKey2(p, passes) : hyperKey(p, passes))){ fullBox[rem]++; if (setInsert(SETD, hk)) distD[rem]++; if (setInsert(SETE, k.h ^ mix(k.h2))) distE[rem]++; }
    if (setInsert(SETC, relKey(p, passes))) distC[rem]++;
    BB dm = deadCells();
    Key ka; makeKey(p, passes, ka, dm);
    if (setInsert(SETA, k.h ^ mix(k.h2))) distA[rem]++;
    if (setInsert(SETB, ka.h ^ mix(ka.h2))) distB[rem]++;
    if (dm) withDead[rem]++;
}
#ifdef PS_SMALL3_TWO
#include "triple_bounds.hpp"
#endif
struct ScoreRange { Val lo, hi; };
// Alternate cheaper near-endpoint tests with a midpoint to retain convergence.
static Val probeThreshold(ScoreRange r,unsigned attempt,int divisor){
    if(divisor<=2 || attempt%3==2)return r.lo+(r.hi-r.lo+1)/2;
    Val step=std::max((Val)1,cdiv(r.hi-r.lo,divisor));
    return attempt%3==0?r.lo+step:r.hi-step+1;
}
struct RangeHash { size_t operator()(const Key &k) const { return k.h; } };
struct RangeEqual { bool operator()(const Key &x,const Key &y) const {
    return x.a==y.a && x.b==y.b && x.c==y.c && x.e==y.e && x.d==y.d;
} };
#include "proof_store.hpp"

static void toggleHorizonKey(Key &key,int depth,int p){
    uint64_t tag=(uint64_t)depth + 1000*(uint64_t)(LEAFC+1) + 7777*(uint64_t)(LEAFC && p==LEAFR);
#ifdef PS_VERIFY_PAIRS
    // The horizon and the side receiving the boundary score are part of the
    // actual key. The hash alone can never establish equality in this build.
    if(depth>31)std::abort();
    key.c ^= 1+depth+32*((p==LEAFR?LEAFC:-LEAFC)+1);
#endif
    key.h ^= mix(0x51ED27 + tag);
    key.h2 ^= mix(0xC0FFEE + tag);
}
#ifdef PS_SMALL3_TWO
static Val tripleLeaf(int p,int passes,int dead,int direction);
#endif
#if PS_SMALL3_RANKS >= 8 && !defined(PS_SMALL3_TWO)
static bool orderChance;
#endif
static bool useDeadlineLeaf;
static Val deadlineLeaf(int p,int passes);
static Val horizonNode(int p,int passes,Val alpha,Val beta,bool needSure,int dead,const Key *physical=nullptr){
    if (hdep == 0){
        if (USE_THREAT && needSure && sureWin(p)) return ONE;
        if (!ncard[0] && !ncard[1]) return 0;
#ifdef PS_SMALL3_TWO
        if(useTriples && LEAFC)return tripleLeaf(p,passes,dead,p==LEAFR?LEAFC:-LEAFC);
#endif
        Val e = useDeadlineLeaf && LEAFC ? deadlineLeaf(p,passes) : leafEval(p);
        if (USE_DEAD){
            int q = 1 - p;
            for (int col = 0; col < 4; col++) if (((pmask(0) | pmask(1)) >> col & 1) && !(dead >> col & 1) && !aliveCol(col)) dead |= 1 << col;
            bool dp = (dead & pmask(p)) == pmask(p), dq = (dead & pmask(q)) == pmask(q);
            if (dp && dq) return 0;
            if (dp && e > 0) e = 0;
            if (dq && e < 0) e = 0;
        }
        return e;
    }
    hdep--; Val v = nodeX(p, passes, alpha, beta, physical, needSure, dead); hdep++;
    return v;
}
static Val node(int p,int passes,Val alpha,Val beta,const Key *pk,bool needSure,int dead,const ScoreRange *fixed=nullptr){
    if(hdep<0)return nodeX(p,passes,alpha,beta,pk,needSure,dead);
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    if(frozenBackup && (frozenBackup==2 || !hdep) && ncard[0]+ncard[1]>=frozenMin){
        Key key;
        if(!pk){makeKey(p,passes,key);pk=&key;}
        auto r=fixed?*fixed:fixedProof(*pk);
        if(r.lo>-ONE || r.hi<ONE){
            if(r.lo==r.hi || r.lo>=beta)return r.lo;
            if(r.hi<=alpha)return r.hi;
            Val v=horizonNode(p,passes,std::max(alpha,r.lo),std::min(beta,r.hi),needSure,dead,pk);
            return std::clamp(v,r.lo,r.hi);
        }
        return horizonNode(p,passes,alpha,beta,needSure,dead,pk);
    }
#endif
    return horizonNode(p,passes,alpha,beta,needSure,dead);
}
#ifdef PS_LSTAT
static uint64_t lst[40][2], seg[40][4];                                     /* [cards left][count, inclusive cycles] */
struct LStat { int r; uint64_t t; LStat(int r):r(r),t(__builtin_ia32_rdtsc()){} ~LStat(){ lst[r][0]++; lst[r][1] += __builtin_ia32_rdtsc() - t; } };
struct LPrint { ~LPrint(){ if (!lst[2][0] && !lst[3][0]) return;
    { uint64_t prev = 0, top = 0; for (int r = 0; r < 40; r++) if (lst[r][1] > top) top = lst[r][1];
      for (int r = 0; r < 40; r++) if (lst[r][0]){
          fprintf(stderr, "lstat rem %2d  nodes %12llu  own time %5.1f%%  cycles/node %8.0f\n", r, (unsigned long long)lst[r][0],
                  100.0 * (double)(lst[r][1] - prev) / (double)top, (double)(lst[r][1] - prev) / (double)lst[r][0]);
          prev = lst[r][1]; }
      for (int r = 3; r < 9; r++) if (lst[r][0]) fprintf(stderr, "lseg rem %d per node: before key %6.0f  key+table %6.0f  search own %6.0f  (search incl %8.0f)\n", r,
          (double)seg[r][0] / lst[r][0], (double)seg[r][1] / lst[r][0], ((double)seg[r][2] - (double)lst[r-1][1]) / lst[r][0], (double)seg[r][2] / lst[r][0]); }
} };
static LPrint lprint;
#endif
#ifdef PS_SMALL3_RANKS
static thread_local bool preForkValid = false;
static thread_local int preForkSide = -1, preForkRem = -1;
static thread_local Val preForkFloor = 0;
static thread_local int preForkByRank[12];
#endif
static Val nodeX(int p, int passes, Val alpha, Val beta, const Key *pk, bool needSure, int dead){
    nodes++;
#ifdef PS_SMALL3_RANKS
    bool myPreFork = preForkValid && preForkSide == p && preForkRem == ncard[0] + ncard[1] && hdep < 0;
    preForkValid = false;
#endif
#ifdef PS_LSTAT
    LStat lstat(ncard[0] + ncard[1]); const int lrem = ncard[0] + ncard[1]; uint64_t lt0 = __builtin_ia32_rdtsc();
#endif
    if(openingSliceEnd && nodes>=openingSliceEnd)throw OpeningSliceExpired{};
    if ((tid || helpGen) && (aborted || ((nodes & 1023) == 0 && (stopAll.load(std::memory_order_relaxed) ||
            (helpGen && helpGen->load(std::memory_order_relaxed) != helpGenSeen))))){ aborted = true; return 0; }
    if (budgetEnd && (aborted || nodes >= budgetEnd)){ aborted = true; return 0; }
#ifdef PS_SMALL3_TWO
    if(smallEndCards && hdep<0 && ncard[1-p]==1 && ncard[p]>=1 && ncard[p]<=2 &&
       ncard[p]+1<=smallEndCards && nocc+ncard[p]+1<=16)return threeCardEnd(p);
#endif
    if (useTightEnd && hdep < 0 && ncard[1-p] == 1 && ncard[p] >= 1 && ncard[p] <= 2)
        return tightEnd(p);
    if (END3 == 2 && hdep < 0 && ncard[p] == 2 && ncard[1 - p] == 1){   /* PS_END3=2: straight to the direct value, before the general bounds */
        Val v;
        if (end3(p, alpha, beta, dead, v)){
#ifdef PS_END3_CHECK
            Val ref = search(p, passes, -ONE, ONE, dead);
            if ((v >= beta ? ref < v : v <= alpha ? ref > v : ref != v) && !aborted)
                contradiction("end3 (direct value as lower, search value as upper)", p, passes, (long long)v, (long long)ref);
#endif
            return v;
        }
    }
    if (USE_THREAT && needSure && sureWin(p)) return ONE;
    int q = 1 - p;
    bool capLe0 = false, capGe0 = false;
    if (USE_DEAD){
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
        if (!nocc){
            if (!vmk[0]) dead |= 1;
            if (!vmk[2]) dead |= 4;
        } else {
            bool bothNeed = !(dead & 1) && !(dead & 4);
            bool emp3 = false;
            if (bothNeed && ncard[0] >= 3 && ncard[1] >= 3){
                BB empArea = ~occ & allowedBox() & 0x007f7f7f7f7f7f7fULL;
                emp3 = has3InRow(empArea);
            }
            if (!emp3){
                if (!(dead & 1) && !aliveCol(0)) dead |= 1;
                if (!(dead & 4) && !aliveCol(2)) dead |= 4;
            }
        }
#else
        for (int col = 0; col < 4; col++) if (((pmask(0) | pmask(1)) >> col & 1) && !(dead >> col & 1) && !aliveCol(col)) dead |= 1 << col;
#endif
        bool dp = (dead & pmask(p)) == pmask(p), dq = (dead & pmask(q)) == pmask(q);
        if (dp && dq) return 0;
        if (USE_LAST_RACE && hdep < 0 && (dp || dq)){
            Val result;
            if (lastRaceBound(p,dead,alpha,beta,result)) return result;
        }
        if (USE_KILL && C == 1 && !dq && ncard[p] && ncard[q] && ncard[0] + ncard[1] >= KILL_MIN && killAll(p, 2 * q)){
            if (dp) return 0;                                     /* p cannot win and q can be killed whatever p draws */
            dq = true;                                            /* value >= 0 (q itself is not dead yet: no dead bit) */
        }
        if (dp){ capLe0 = true; if (alpha >= 0) return 0; if (beta > 0) beta = 0; }
        if (dq){ capGe0 = true; if (beta <= 0) return 0; if (alpha < 0) alpha = 0; }
    }
    if (__builtin_expect(USE_LINE_CAP && hdep < 0, 0)){
        int a = vmk[2 * p], d = vmk[2 * q];
        Val hi = capLe0 ? 0 : lineEntry(a, shownRanks(p), d).attack[0];
        Val lo = capGe0 ? 0 : -lineEntry(d, shownRanks(q), a).defend[0];
        if (hi == lo || hi <= alpha) return hi;
        if (lo >= beta) return lo;
    }
    if (__builtin_expect(USE_PAIR_CAP && hdep < 0, 0)){
        PairSide us = pairSide(p,dead), them = pairSide(q,dead);
        Val hi = pairEntry(us.a,us.b,them.bag).attack[us.x+3*us.y];
        Val lo = -pairEntry(them.a,them.b,us.bag).defend[them.x+3*them.y];
        if (hi == lo || hi <= alpha) return hi;
        if (lo >= beta) return lo;
    }
    int rem = ncard[0] + ncard[1];
    if (END3 && rem == 3 && hdep < 0){                           /* PS_END3: three cards left, direct exact value */
        Val v;
        if (end3(p, alpha, beta, dead, v)){
#ifdef PS_END3_CHECK
            Val ref = search(p, passes, -ONE, ONE, dead);
            if ((v >= beta ? ref < v : v <= alpha ? ref > v : ref != v) && !aborted)
                contradiction("end3 (direct value as lower, search value as upper)", p, passes, (long long)v, (long long)ref);
#endif
            if (capLe0 && v >= 0) v = 0; if (capGe0 && v <= 0) v = 0;
            return v;
        }
    }
    if (END4 && rem == 4 && hdep < 0){                           /* PS_END4: four cards left, direct exact value (even when NOSTORE >= 4) */
        Val v;
        if (end4(p, alpha, beta, dead, v)){
#ifdef PS_END3_CHECK
            Val ref = search(p, passes, -ONE, ONE, dead);
            if ((v >= beta ? ref < v : v <= alpha ? ref > v : ref != v) && !aborted)
                contradiction("end4 (direct value as lower, search value as upper)", p, passes, (long long)v, (long long)ref);
#endif
            if (capLe0 && v >= 0) v = 0; if (capGe0 && v <= 0) v = 0;
            return v;
        }
    }
    if (rem <= NOSTORE){
        Val v = search(p, passes, alpha, beta, dead);
        if (capLe0 && v >= 0) v = 0; if (capGe0 && v <= 0) v = 0;
        return v;
    }
    if (rem == STORE_REM){                                       /* split mode: exact value of a frontier position from the store */
        Key kg; makeKey(p, passes, kg);
        auto it = STOREMAP.find(kg.h);
        if (it != STOREMAP.end() && it->second.first == kg.h2) return it->second.second;
    }
#ifdef PS_LSTAT
    { uint64_t t = __builtin_ia32_rdtsc(); seg[lrem][0] += t - lt0; lt0 = t; }
#endif
    Key k;
    uint64_t hk = HYPER ? (HYPER >= 3 ? hyperKey2(p, passes) : hyperKey(p, passes)) : 0;
    if (hk){ k.h = hk; k.h2 = mix(hk ^ 0xC3A5C85C97CB3127ULL) ^ 0x5bd1e995; }    /* structural key: no geometric key needed */
    else {
        int neutral = USE_NEUTRAL && hdep < 0 ? dead : 0;
        if (pk && pk->neutral == neutral) k = *pk; else makeKey(p, passes, k, 0, neutral);
    }
    if (hdep >= 0) toggleHorizonKey(k,hdep,p);
    const bool checkpoint = proofFile && hdep < 0 && rem >= proofRem;
    if (checkpoint){
        std::shared_lock<std::shared_mutex> lock(proofMutex);
        {
            auto r = knownProof(k);
            if (r.lo == r.hi || r.lo >= beta) return r.lo;
            if (r.hi <= alpha) return r.hi;
            alpha = std::max(alpha,r.lo); beta = std::min(beta,r.hi);
        }
    } else if (hasAnyIndex() && hdep < 0 && rem >= indexRem && !k.e){
        auto r = readAnyIndex(k);
        if (r.lo == r.hi || r.lo >= beta) return r.lo;
        if (r.hi <= alpha) return r.hi;
        alpha = std::max(alpha,r.lo); beta = std::min(beta,r.hi);
    }
    Val cachedLo=-ONE,cachedHi=ONE;
    if(ttBounds(k,cachedLo,cachedHi)){
        if(cachedLo==cachedHi || cachedLo>=beta)return cachedLo;
        if(cachedHi<=alpha)return cachedHi;
        alpha=std::max(alpha,cachedLo);beta=std::min(beta,cachedHi);
    }
    Val a0 = alpha, b0 = beta;
    Val v;
#ifdef PS_LSTAT
    { uint64_t t = __builtin_ia32_rdtsc(); seg[lrem][1] += t - lt0; lt0 = t; }
#endif
    bool hbDone = false;
    if (__builtin_expect(hboundFrom && hdep < 0 && !inFloor && rem >= hboundFrom && rem <= hboundMax && ncard[p] >= 2 && ncard[1 - p] && nocc && alpha < beta, 0)){
        int r0 = LEAFR, c0 = LEAFC; inFloor = true; LEAFR = p;
        LEAFC = -1; hdep = hboundDepth;
        Val fl = node(p, passes, alpha, beta, nullptr, needSure, dead);
        hdep = -1;
        if (aborted){ LEAFR = r0; LEAFC = c0; inFloor = false; return 0; }
        if (fl > alpha){
            if (fl >= beta){ v = fl; hbDone = true; }
            else alpha = fl;
        }
        if (!hbDone){
            LEAFC = +1; hdep = hboundDepth;
            Val cl = node(p, passes, alpha, beta, nullptr, needSure, dead);
            hdep = -1;
            if (aborted){ LEAFR = r0; LEAFC = c0; inFloor = false; return 0; }
            if (cl < beta){
                if (cl <= alpha){ v = cl; hbDone = true; }
                else beta = cl;
            }
        }
        LEAFR = r0; LEAFC = c0; inFloor = false;
    }
    if (!hbDone)
#if defined(PS_COMPACT_INNER) && !defined(PS_VERIFY_PAIRS)
    if(compactSeven && mixedRem && hdep<0 && (!budgetEnd || nodes<budgetEnd) && rem<=mixedRem && ncard[0]<=12 && ncard[1]<=12)
        v=searchSevenInner(p,passes,alpha,beta,dead);
    else
#endif
    {
        /* PS_HFLOOR=R (experiment, off by default): with at least R cards left, first search hfloorDepth turns with
           every unresolved line counted as a loss for the player to move. That value is a floor on the real one
           (for three turns: "I win on my next turn whatever you do", Codex's bound for three in a row, here by
           plain search). 2026-11-23: 2.6x fewer nodes on (4,3,4,2,1), nothing at four or five in a row. */
        Val fl = -ONE;
        if (hfloorFrom && hdep < 0 && !inFloor && rem >= hfloorFrom && ncard[p] >= 2 && ncard[1 - p] && nocc && alpha < beta){
            int r0 = LEAFR, c0 = LEAFC; inFloor = true; LEAFR = p; LEAFC = -1; hdep = hfloorDepth;
            fl = node(p, passes, alpha, beta, nullptr, needSure, dead);
            hdep = -1; LEAFR = r0; LEAFC = c0; inFloor = false;
            if (aborted) return 0;
            if (VALHIST && rem < 40){ valHist[rem][0] += 1ULL << 40; if (fl > -ONE) valHist[rem][1] += 1ULL << 40; if (fl > alpha) valHist[rem][2] += 1ULL << 40; if (fl >= beta) valHist[rem][3] += 1ULL << 40; }
        }
        if (fl == -ONE && END4 && rem == 4 && hdep < 0 && end4(p, alpha, beta, dead, v)){   /* PS_END4: four cards left, direct */
#ifdef PS_END3_CHECK
            Val ref = search(p, passes, -ONE, ONE, dead);
            if ((v >= beta ? ref < v : v <= alpha ? ref > v : ref != v) && !aborted)
                contradiction("end4 (direct value as lower, search value as upper)", p, passes, (long long)v, (long long)ref);
#endif
        } else
        if (fl == -ONE){
#ifdef PS_SMALL3_RANKS
            preForkValid = myPreFork;
#endif
            v = search(p, passes, alpha, beta, dead);
#ifdef PS_SMALL3_RANKS
            preForkValid = false;
#endif
        }
        else if (fl >= beta) v = fl;
        else { v = search(p, passes, std::max(alpha, fl), beta, dead); if (v < fl) v = fl; }
    }
#ifdef PS_LSTAT
    { uint64_t t = __builtin_ia32_rdtsc(); seg[lrem][2] += t - lt0; lt0 = t; }
#endif
    int flag = v <= a0 ? UPPER : v >= b0 ? LOWER : EXACT;
    if (capLe0 && v >= 0){ v = 0; flag = EXACT; }
    if (capGe0 && v <= 0){ v = 0; flag = EXACT; }
    if (VALHIST && hdep < 0 && !aborted && rem < 40)             /* exact 0 | exact other | >= 0 | >= positive | <= 0 | <= negative */
        valHist[rem][flag == EXACT ? (v == 0 ? 0 : 1) : flag == LOWER ? (v > 0 ? 3 : v == 0 ? 2 : 5) : (v < 0 ? 5 : v == 0 ? 4 : 3)]++;
    if (!aborted) ttStore(k, flag, v, (hdep >= 0 && inFloor) ? 1 : rem);
    if (proofFile && hdep>=0 && !inFloor && LEAFC && !aborted && rem>=proofRem){
        bool lower=(p==LEAFR?LEAFC:-LEAFC)<0;
        if ((lower && flag!=UPPER && v>-ONE) || (!lower && flag!=LOWER && v<ONE)){
            Key full=k;
#ifdef PS_SMALL3_TWO
            if(rawPolicyKey){
                rawPolicyKey=false;makeKey(p,passes,full);rawPolicyKey=true;
            } else
#endif
            toggleHorizonKey(full,hdep,p);
            saveProof(full,lower?LOWER:UPPER,v);
        }
    }
    if (checkpoint && !aborted) saveProof(k,flag,v);
    if (MEASURE && !aborted) measureInsert(p, passes, k, rem);
    return v;
}

/* per-chance-node context (card independent) */
#ifdef PS_SMALL3_RANKS
static int decisionFrom,progressiveFrom;
#ifdef PS_SMALL3_TWO
static int scoutFrom,scoutCount;
#endif
static __attribute__((noinline, cold)) void readDecision(const Key &k,int rem,Val &lo,Val &hi){
    ttBounds(k,lo,hi);
    if(proofFile && rem>=proofRem+1){
        std::shared_lock<std::shared_mutex> lock(proofMutex);
        auto r=knownProof(k);lo=std::max(lo,r.lo);hi=std::min(hi,r.hi);
    } else if(hasAnyIndex() && rem>=indexDecisionFrom && !k.e){
        auto r=readAnyIndex(k);lo=std::max(lo,r.lo);hi=std::min(hi,r.hi);
    }
    if(lo>hi)std::abort();
}
static __attribute__((noinline, cold)) void saveDecision(const Key &k,int rem,int flag,Val value){
    if(aborted)return;
    ttStore(k,flag,value,rem);
    if(proofFile && rem>=std::max(proofRem+1,11))saveProof(k,flag,value);
}
#endif
struct ThrInfo { BB E, O, all, m1; int r1, r2; };              /* usable empty / occupied threat cells; O's lowest tops */
struct LineOptions { BB available, multiple, required; int count; };
static LineOptions tightOptions(int col){
    BB own = colBB[col];
    // With no stone to fix a line, retain all future possibilities.
    if (!own) return {FULLM, FULLM, 0, 2};
    LineOptions opts = {};
    opts.required = FULLM;
    int anchor = ctz128(own);
    for (int j = 0; j < NSEGOF[anchor]; j++){
        int sg = SEGOF[anchor][j]; BB line = SEGM[sg];
        if (own & ~line) continue;
        if (std::max((int)SX1[sg],bx1)-std::min((int)SX0[sg],bx0) >= B ||
            std::max((int)SY1[sg],by1)-std::min((int)SY0[sg],by0) >= B) continue;
        opts.multiple |= opts.available & line;
        opts.available |= line; opts.required &= line; opts.count++;
    }
    return opts;
}
// Off every viable window, the card only changes placement access and
// the rank available for future covers. Existing neutral tops of equal rank
// are interchangeable. Two neutral empties are interchangeable if playing
// either gives the same box and neither opens any currently inaccessible cell.
static bool mergeNeutral;
static int mergeQuiet = 0;
static BB neutralRepresentatives(BB moves, BB live, BB empty){
    BB outside = moves & ~live;
    if (!(outside & (outside-1))) return moves;
    BB kept = moves & live;
    for (int v = 1; v <= V; v++){
        BB group = outside & valBB[v];
        kept |= group & -group;
    }
    BB unseen = allowedBox() & ~(empty | occ);
    /* PS_MERGE_QUIET: with the bounding box at full size no placement can change it any more, and if every live
       cell is already playable or occupied, the cells a neutral placement makes legal are neutral for good. If
       there are also more playable neutral empty cells than cards left to place (none of them can become illegal
       again), nobody can ever run out of harmless placements, so how many more of them a placement makes legal
       cannot matter either. Then one neutral empty cell stands for all of them. */
    const bool quiet = mergeQuiet && bx1 - bx0 + 1 == B && by1 - by0 + 1 == B && !(live & unseen)
                       && pop128(outside & empty) > ncard[0] + ncard[1];
    int seen = 0;
    for (BB m = outside & empty; m; m &= m-1){
        int i = ctz128(m);
        if (quiet || !(NB8[i] & unseen & compatible[i])){
            int x = (XOF[i]>bx1) - (XOF[i]<bx0), y = (YOF[i]>by1) - (YOF[i]<by0);
            int group = 1 << (4+3*x+y);
            if (seen & group) continue;
            seen |= group;
        }
        kept |= BIT[i];
    }
    return kept;
}
struct Ctx {
#ifdef PS_CORRIDOR_FFI
    /* corridor interval per (card, cell) of this chance node: the probe and the full pass ask the same questions */
    BB corrHave[2][6]; Val corrLo[2][6][NCELL], corrHi[2][6][NCELL];
#endif
#ifdef PS_SMALL3_TWO
    TripleOptions triples;bool triplesReady;
    bool ranged[8];BB survivors[8];uint16_t rangeUnused[8][NCELL];int64_t rangeLo[8][NCELL],rangeHi[8][NCELL],rangeBestHi;
    BB rangeDump[8][NCELL];
#endif
#ifdef PS_SMALL3_RANKS
    const Key *progressParent=nullptr,*progressDraw=nullptr;
    Val otherLo,otherHi,drawWeight,drawCount;
    // Each success count is at most (2*V-1)*(2*V) for the one-colour game.
    std::conditional_t<(V>=9),uint16_t,uint8_t> forkWins[NCELL][V+1];
    BB forkMask;
    BB colTgt[4];
    int forkDeals;
    BB oppForkHave[V+1];
    Val (*oppForkUb)[NCELL];
    BB fiveForkHave[V+1];
    Val (*fiveForkLb)[NCELL];
    int8_t killerCell;
#endif
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    BB el, lt[V+2], bbIn, ownNb, ownNear2, oppNb, qRmHave, qRetakeMask; int p, thr; uint8_t above[1][V+2]; int minq[1]; ThrInfo ti[1]; uint8_t qRm[NCELL];
    int keyMask, keyHiOwn, keyMyOpp, keyMyOwn;
    bool keyThr;
    uint32_t keyQDeck;
    unsigned keyBaseDumps;
    const uint8_t *keyRk;
    const uint8_t (*keyBaseMasks)[16];
    uint64_t keyBaseB2, keyBaseB3;
    __m128i keyBaseCards;
#else
    LineOptions lines[4]; bool linesReady; BB el, lt[17], bbIn, have; int p, thr; uint8_t above[2][17]; int minq[2]; ThrInfo ti[2]; int sOwn[2][NCELL];
#endif
};
/* longest run of each colour through cell i with the cell counted as that colour (capped at L), as psolve13 runsAll */
#ifdef PS_SMALL3_RANKS
static inline void runsAll(int i,int *len){
    len[1]=len[3]=1;
    for(int c=0;c<4;c+=(C==1?2:1)){
        BB b=colBB[c];len[c]=1+bool(b&NB8[i])+bool(allTargets(b)&BIT[i]);
    }
}
#else
static inline void runsAll(int i, int *len){
    len[0] = len[1] = len[2] = len[3] = 1;
    if (!(NB8[i] & occ)) return;                                  /* no card next to the cell */
    for (int d = 0; d < 4; d++){
        int n[4] = {1, 1, 1, 1};
        for (int s = 0; s < 2; s++){
            int j = NBI[i][2 * d + s];
            if (j < 0 || !top[j]) continue;
            int col = top[j] >> 4, m = 1;                         /* run of that colour away from the cell, at most L */
            while (m < L && (j = NBI[j][2 * d + s]) >= 0 && top[j] && (top[j] >> 4) == col) m++;
            n[col] += m;
        }
        for (int c = 0; c < 4; c++) if (n[c] > len[c]) len[c] = n[c];
    }
    for (int c = 0; c < 4; c++) if (len[c] > L) len[c] = L;
}
#endif
static inline void minTwo(BB o, BB &m1, int &r1, int &r2){
    r1 = r2 = 99; m1 = 0;
    if (!o) return;
#if defined(PS_SMALL3_RANKS) && defined(__AVX512F__) && !defined(PS_NO_AVX512_MINVAL)
    static_assert(V <= 9);
    __mmask8 mk = _mm512_test_epi64_mask(_mm512_set1_epi64((long long)o), _mm512_load_si512((const void*)(valBB + 1)));
    if constexpr (V < 8) mk &= (__mmask8)((1U << V) - 1);
    if (mk){
        r1 = __builtin_ctz((unsigned)mk) + 1;
        m1 = o & valBB[r1];
        mk &= (__mmask8)(mk - 1);
        if (mk){ r2 = __builtin_ctz((unsigned)mk) + 1; return; }
        if constexpr (V == 9){ if (o & valBB[9]) r2 = 9; }
        return;
    }
    if constexpr (V == 9){ if (o & valBB[9]){ r1 = 9; m1 = o & valBB[9]; } }
#else
    for (int w = 1; w <= V && o; w++){
        BB m = o & valBB[w]; if (!m) continue;
        if (r1 == 99){ r1 = w; m1 = m; } else { r2 = w; break; }
        o &= ~m;
    }
#endif
}
static inline void thrInfoFrom(BB a, BB el, ThrInfo &t){
    t.E = a & el; t.O = a & occ; t.all = t.E | t.O;
    minTwo(t.O, t.m1, t.r1, t.r2);
}
static inline void thrInfo(int col, BB el, ThrInfo &t){
    thrInfoFrom(threatCells(col), el, t);
}
/* lowest top value among occupied cells o */
static inline int minVal(BB o){
    if (!o) return 99;
#if defined(PS_SMALL3_RANKS) && defined(__AVX512F__) && !defined(PS_NO_AVX512_MINVAL)
    __mmask8 mk = _mm512_test_epi64_mask(_mm512_set1_epi64((long long)o), _mm512_load_si512((const void*)(valBB + 1)));
    if constexpr (V < 8) mk &= (__mmask8)((1U << V) - 1);
    if (mk) return __builtin_ctz((unsigned)mk) + 1;
    if constexpr (V == 9){ if (o & valBB[9]) return 9; }
    return 99;
#else
    for (int w = 1; w <= V; w++) if (o & valBB[w]) return w;
    return 99;
#endif
}
/* threat cells of colour col, ignoring segments through cell i */
#ifdef PS_SMALL3_RANKS
static inline BB threatCellsWithout(int col,int i){return allTargets(colBB[col]&~BIT[i]) & ~(BIT[i]|colBB[col]);}
#else
static inline BB threatCellsWithout(int col, int i){
    BB t = 0, cb = colBB[col];
    for (int w = 0; w < (NSEG + 63) / 64; w++){ uint64_t m = nf[col][w]; while (m){ int sg = w * 64 + __builtin_ctzll(m); m &= m - 1; if (!(SEGM[sg] & BIT[i])) t |= SEGM[sg] & ~cb; } }
    return t;
}
#endif
static inline BB nb8Mask(BB x){
    BB lr = ((x & NOTY10) << 1) | ((x & NOTY0) >> 1);
    BB h = x | lr;
    return (lr | (h << G) | (h >> G)) & FULLM;
}
static inline void prepareCtx(int p, Ctx &cx){
    int q = 1 - p;
#ifdef PS_CORRIDOR_FFI
    memset(cx.corrHave, 0, sizeof cx.corrHave);
#endif
    cx.el = emptyLegal();
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    cx.lt[0] = cx.lt[1] = 0;
    for (int v = 2; v <= V + 1; v++) cx.lt[v] = cx.lt[v - 1] | valBB[v - 1];
    cx.bbIn = nocc ? XR[bx0][bx1] & YR[by0][by1] : 0;
    cx.thr = USE_THREAT && ncard[q] > 0 && nocc > 0;
    cx.minq[0] = lowestV(vmk[2 * q]);
    { int a = 0; cx.above[0][V + 1] = 0; for (int r = V; r >= 0; r--){ cx.above[0][r] = (uint8_t)a; if (r >= 1) a += cnt[2 * q][r]; } }
    cx.forkDeals = 0; cx.forkMask = 0;
    memset(cx.oppForkHave, 0, sizeof cx.oppForkHave);
    memset(cx.fiveForkHave, 0, sizeof cx.fiveForkHave);
    cx.oppForkUb = nullptr; cx.fiveForkLb = nullptr; cx.killerCell = -1;
    cx.colTgt[0] = allTargets(colBB[0]);
    cx.colTgt[2] = allTargets(colBB[2]);
    const BB ownS = colBB[2 * p];
    cx.ownNb = nb8Mask(ownS);
    {
        BB r2 = (ownS & YR[0][G - 3]) << 2, l2 = (ownS & YR[2][G - 1]) >> 2, h2 = ownS | r2 | l2;
        cx.ownNear2 = (r2 | l2 | (h2 << (2 * G)) | (h2 >> (2 * G))) & FULLM;
    }
    cx.oppNb = nb8Mask(colBB[2 * q]);
    if (cx.thr) thrInfoFrom(cx.colTgt[2 * q] & ~colBB[2 * q], cx.el, cx.ti[0]);
    cx.qRmHave = 0; cx.qRetakeMask = 0; cx.keyMask = -1; cx.p = p;
#else
    cx.lt[0] = cx.lt[1] = 0; for (int v = 2; v <= 16; v++) cx.lt[v] = v - 1 <= V ? (cx.lt[v - 1] | valBB[v - 1]) : cx.lt[v - 1];
    cx.bbIn = nocc ? XR[bx0][bx1] & YR[by0][by1] : 0;
    cx.thr = USE_THREAT && ncard[q] > 0 && nocc > 0;
    for (int qc = 0; qc < 2; qc++) cx.minq[qc] = qc < C ? lowestV(vmk[2 * q + qc]) : 99;
    for (int qc = 0; qc < 2; qc++){ int a = 0; for (int r = 16; r >= 0; r--){ cx.above[qc][r] = (uint8_t)a; if (qc < C && r >= 1 && r <= V) a += cnt[2 * q + qc][r]; } }
#ifdef PS_SMALL3_RANKS
    cx.forkDeals=0; cx.forkMask=0;
    for(int c=0;c<4;c+=(C==1?2:1)) cx.colTgt[c]=allTargets(colBB[c]);
    if (cx.thr) for (int qc = 0; qc < C; qc++) thrInfoFrom(cx.colTgt[2 * q + qc] & ~colBB[2 * q + qc], cx.el, cx.ti[qc]);
#ifdef PS_SMALL3_TWO
    cx.triplesReady=false;memset(cx.ranged,0,sizeof(cx.ranged));
#endif
#else
    if (cx.thr) for (int qc = 0; qc < C; qc++) thrInfo(2 * q + qc, cx.el, cx.ti[qc]);
#endif
    cx.have = 0; cx.p = p; cx.linesReady = false;
#endif
}
/* Move order at a max node (general build), found 2026-11-25 on (7,4,5,1,1): cells by the mover's own run through
   them (PS_ORD_OWN), the opponent's run (PS_ORD_OPP), a bonus for covering an opponent stone (PS_ORD_COVER), then
   the history counters. PS_HIST_AGE=1 halves a row of counters when one nears the cap, so they keep ranking cells;
   PS_HIST_RANK=1 keeps them per drawn rank; PS_HIST_MALUS=n takes n * cards left from cells that were searched
   before the cutoff move. PS_DRAW_ORDER=1 searches the drawn cards widest interval first after the probes. */
static int ordOwn = 4, ordOpp = 3, ordScale = 4096, ordCover = 0;
static int histAge = 0, histRank = 0, histMalus = 0, drawOrder = 0;
static int probeMin = 0;                                         /* PS_PROBE_MIN: no Star2 probe phase with fewer cards left */
static thread_local uint32_t histR[2][16][NCELL];
/* ordering score of cell i (lazy, cached per chance node) */
static __attribute__((always_inline)) inline int cellScore(Ctx &cx, int pc, int i){
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    (void)pc;
    const int p = cx.p, q = 1 - p;
    const BB bi = BIT[i];
    const bool isOwn = (colBB[2 * p] & bi) != 0;
    const bool isOpp = (colBB[2 * q] & bi) != 0;
    int myL = isOwn ? 0 : (1 + ((cx.ownNb & bi) != 0) + ((cx.colTgt[2 * p] & bi) != 0));
    int oppL = 1 + ((cx.oppNb & bi) != 0) + ((cx.colTgt[2 * q] & bi) != 0);
    int sc = (ordOwn * myL + ordOpp * oppL) * ordScale;
    if (!isOwn && !(cx.ownNb & bi) && (cx.ownNear2 & bi)) sc += 8192;
    if (isOpp) sc += 8192 + (top[i] & 15) * 512;
    if (cx.thr && (cx.ti[0].all & bi)) sc += 12288;
    if (cx.oppNb & bi) sc += 2048;
    return sc;
#else
    if (!(cx.have & BIT[i])){
        int p = cx.p, q = 1 - p;
        int len[4];
#ifdef PS_SMALL3_RANKS
        len[1]=len[3]=1;
        BB bi=BIT[i], nb=NB8[i];
        for(int c=0;c<4;c+=(C==1?2:1))
            len[c]=1+bool(colBB[c]&nb)+bool(cx.colTgt[c]&bi);
#else
        runsAll(i, len);
#endif
        int opp = len[2 * q]; if (C == 2 && len[2 * q + 1] > opp) opp = len[2 * q + 1];
        for (int c = 0; c < C; c++) cx.sOwn[c][i] = (ordOwn * len[2 * p + c] + ordOpp * opp) * ordScale;
#ifndef PS_SMALL3_RANKS
        if (ordCover && top[i] && (top[i] >> 5) != p) for (int c = 0; c < C; c++) cx.sOwn[c][i] += ordCover;   /* PS_ORD_COVER: covering an opponent stone */
#endif
        cx.have |= BIT[i];
    }
    return cx.sOwn[pc][i];
#endif
}
// Two-ply finite-horizon value with unresolved plays awarded to one seat.
// When the mover loses unresolved plays, only its immediate winning ranks
// matter. Otherwise maximize the opponent's required finishing rank per move.
// A defensive move that raises the cheapest finish must affect every
// supporting line through one cheapest square, block it, or exclude it.
static inline BB witnessBlockersAt(BB stones, int target, BB empty){
    BB near = stones & NEAR2[target];
    BB n1 = near & (near - 1);
    BB common = near;
    if (n1 & (n1 - 1)){
        const BB *pairs = PAIR3[target];
        int np = NPAIR3[target];
        for (int j = 0; j < np; j++){
            BB pair = pairs[j];
            if ((near & pair) == pair){
                common &= pair;
                if (!common) break;
            }
        }
    }
    return BIT[target] | common | (empty & ~compatible[target]);
}
static inline BB witnessBlockersKnown(BB stones, const ThrInfo &ti, BB empty, int &base){
    if(!ti.E && !ti.O){base=99;return 0;}
    base=ti.E?0:ti.r1;
    int target=ctz128(ti.E?ti.E:ti.m1);
    return witnessBlockersAt(stones, target, empty);
}
static BB witnessBlockers(BB stones, BB threats, BB empty, BB occupied, int &base){
    BB easy=threats&empty,filled=threats&occupied;
    if(!easy && !filled){base=99;return 0;}
    int target;
    if(easy){base=0;target=ctz128(easy);}
    else{base=minVal(filled);target=ctz128(filled&valBB[base]);}
    return witnessBlockersAt(stones, target, empty);
}
#ifdef PS_SMALL3_TWO
#include "two_colour_forks.hpp"
#endif
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
static inline int getQRm(Ctx &cx, int i, BB qstones, bool qGt2){
    BB bi = BIT[i];
    if (cx.qRmHave & bi) return cx.qRm[i];
    int rm;
    if (!qGt2){
        rm = 99;
    } else {
        BB opp = qstones & ~bi;
        BB tt = allTargets(opp) & ~opp;
        if (tt & bi) cx.qRetakeMask |= bi;
        BB other = tt & ~bi;
        rm = (other & cx.el) ? 0 : minVal(other & occ);
    }
    cx.qRm[i] = (uint8_t)rm;
    cx.qRmHave |= bi;
    return rm;
}
#endif
static bool replyCapsFrom(int q,BB threats,BB el,BB stops,int base,int *fixed,int *raised,Ctx *cx=nullptr){
    if(base==99)return false;
    BB qstones=colBB[2*q];
    bool qGt2=pop128(qstones)>2;
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    int lim = V;
    if (cx){
        uint32_t pm = vmk[2 * cx->p];
        lim = pm ? 32 - __builtin_clz(pm) : 0;
    }
    BB relevant = stops & (el | (cx ? cx->lt[lim] : (occ & ~valBB[V])));
    fixed[0] = base;
    if (cx && cx->thr){
        const ThrInfo &ti = cx->ti[0];
        BB mvEl = relevant & el;
        if (mvEl){
            int f1 = 0, r1 = 0;
            for (; mvEl; mvEl &= mvEl - 1){
                int i = ctz128(mvEl);
                BB b = BIT[i];
                int threshold;
                if (b & cx->bbIn){
                    if (ti.E & ~b) continue;
                    threshold = ti.r1;
                } else {
                    BB c = compatible[i];
                    if (ti.E & ~b & c) continue;
                    threshold = ti.O ? minVal(ti.O & c) : 99;
                }
                if (ti.E & b){ if (threshold > r1) r1 = threshold; }
                else { if (threshold > f1) f1 = threshold; }
            }
            fixed[1] = f1; raised[1] = r1;
        }
        BB mvQ = relevant & qstones;
        if (mvQ){
            if (!qGt2){
                int r = minVal(mvQ) + 1;
                fixed[r] = 99;
            } else {
                for (; mvQ; mvQ &= mvQ - 1){
                    int i = ctz128(mvQ), r = (top[i] & 15) + 1;
                    int threshold = getQRm(*cx, i, qstones, true);
                    if (threshold > fixed[r]) fixed[r] = threshold;
                }
            }
        }
        BB mvOcc = relevant & ~(el | qstones);
        if (mvOcc && !ti.E){
            for (; mvOcc; mvOcc &= mvOcc - 1){
                int i = ctz128(mvOcc), r = (top[i] & 15) + 1;
                BB b = BIT[i];
                int threshold = (ti.m1 & ~b) ? ti.r1 : ti.r2;
                int &choice = (ti.O & b) ? raised[r] : fixed[r];
                if (threshold > choice) choice = threshold;
            }
        }
    } else {
        for(BB moves=relevant;moves;moves&=moves-1){
            int i=ctz128(moves),r=(top[i]&15)+1;
            BB b=BIT[i];
            int threshold;
            if(b&qstones){
                if(cx) threshold = getQRm(*cx, i, qstones, qGt2);
                else if(!qGt2) threshold=99;
                else {
                    BB rest=threatCellsWithout(2*q,i);
                    threshold=(rest&el)?0:minVal(rest&occ);
                }
            } else {
                BB rest=threats&~b;
                if(b&el)rest&=compatible[i];
                threshold=(rest&el)?0:minVal(rest&occ);
            }
            int &choice=(threats&b)?raised[r]:fixed[r];
            if(threshold>choice)choice=threshold;
        }
    }
#else
    int lim = V;
    BB relevant = stops & (el | (occ & ~valBB[V]));
    fixed[0]=base;
    for(BB moves=relevant;moves;moves&=moves-1){
        int i=ctz128(moves),r=(top[i]&15)+1;
        BB b=BIT[i];
        int threshold;
        if(b&qstones){
            if(!qGt2) threshold=99;
            else {
                BB rest=threatCellsWithout(2*q,i);
                threshold=(rest&el)?0:minVal(rest&occ);
            }
        } else {
            BB rest=threats&~b;
            if(b&el)rest&=compatible[i];
            threshold=(rest&el)?0:minVal(rest&occ);
        }
        int &choice=(threats&b)?raised[r]:fixed[r];
        if(threshold>choice)choice=threshold;
    }
#endif
    for(int i=1;i<=lim;i++){
        if(fixed[i-1]>fixed[i])fixed[i]=fixed[i-1];
        if(raised[i-1]>raised[i])raised[i]=raised[i-1];
    }
    return true;
}
static bool replyCaps(int q,BB threats,BB el,int *fixed,int *raised){
    int base;
    BB stops=witnessBlockers(colBB[2*q],threats,el,occ,base);
    return replyCapsFrom(q,threats,el,stops,base,fixed,raised);
}
#ifdef PS_SMALL3_RANKS
static thread_local Ctx preForkCtx;
static bool useThirdLeaf;
static int forkMin;
static bool forkWindow;
static bool useForkMoves;
static Val thirdTurnLower(int p, BB empty, int immediate, int *byRank=nullptr, Ctx *record=nullptr,
                          bool haveQStops=false, int cachedQBase=99, BB cachedQStops=0,
                          bool hasBeta=false, Val betaCut=0, bool oppDead=false,
                          bool haveExtOurs=false, BB extOursTgt=0, bool haveExtTheirs=false, BB extTheirsTgt=0){
    const int q=1-p,n=ncard[p],m=ncard[q],qmin=lowestV(vmk[2*q]);
    const int unit=m*(n-1), den=n*unit;
    if(record){
        record->forkDeals=unit;
        record->forkMask=0;
    }
    BB ours=colBB[2*p];
    const int maxR=std::min(V,immediate);
    int maxPlayableR=0;
    if(ours && maxR>0){
        uint32_t pm=vmk[2*p] & ((1U<<maxR)-1);
        if(pm) maxPlayableR=32-__builtin_clz(pm);
    }
    if(!ours || !maxPlayableR){
        int wins=0;
        for(int r=1;r<=V;r++){
            int w=(r>immediate)?unit:0;
            wins+=cnt[2*p][r]*w;
            if(byRank)byRank[r]=w;
        }
        return scaledFloor(oppDead ? wins : (2*wins-den),den);
    }
    int totalWins=0;
    for(int r=immediate+1;r<=V;r++)totalWins+=cnt[2*p][r]*unit;
    int winGoal = 1000000000;
    if(hasBeta && betaCut<=ONE){
        if(oppDead){
            __int128 num = (__int128)betaCut * den;
            __int128 qv = num / ONE;
            if (num > 0 && num % ONE != 0) qv++;
            winGoal = qv > 1000000000 ? 1000000000 : (qv < 0 ? 0 : (int)qv);
        } else {
            __int128 num = (__int128)(betaCut + ONE) * den;
            __int128 qv = num / ONE;
            if (num > 0 && num % ONE != 0) qv++;
            __int128 tw = (qv + 1) >> 1;
            winGoal = tw > 1000000000 ? 1000000000 : (tw < 0 ? 0 : (int)tw);
        }
        if(totalWins>=winGoal) return scaledFloor(oppDead ? totalWins : (2*totalWins-den),den);
    }
    const int pmax=32-__builtin_clz(vmk[2*p]);
    const int qmax=32-__builtin_clz(vmk[2*q]);
    BB theirs=colBB[2*q],area=allowedBox();
    int above[V+2]={},prefix[V+2]={},best[V+2]={};
    for(int r=V;r>0;r--)above[r-1]=above[r]+cnt[2*p][r];
    for(int t=1;t<=qmax;t++)prefix[t]=prefix[t-1]+cnt[2*q][t];
    const BB theirsTgt = record ? (record->colTgt[2*q] & ~theirs) : ((haveExtTheirs ? extTheirsTgt : allTargets(theirs)) & ~theirs);
    const BB oursTgtAll = record ? record->colTgt[2*p] : (haveExtOurs ? extOursTgt : allTargets(ours));
    const BB oursTgt = oursTgtAll & ~ours;
    BB candidates = empty | (record ? (occ & record->lt[maxPlayableR]) : (occ & ltMask(maxPlayableR)));
    if(haveQStops){
        if(cachedQBase<qmin)candidates&=cachedQStops;
    } else if(record && record->thr){
        const ThrInfo &ti=record->ti[0];
        if(ti.E){
            for(BB em=ti.E; em && candidates; em&=em-1)
                candidates&=witnessBlockersAt(theirs, ctz128(em), empty);
        } else if(ti.O && ti.r1<qmin){
            candidates&=witnessBlockersAt(theirs, ctz128(ti.m1), empty);
        }
    } else {
        BB easy=theirsTgt&empty, filled=theirsTgt&occ;
        if(easy){
            for(BB em=easy; em && candidates; em&=em-1)
                candidates&=witnessBlockersAt(theirs, ctz128(em), empty);
        } else if(filled){
            int qbase=minVal(filled);
            if(qbase<qmin)candidates&=witnessBlockersAt(theirs, ctz128(filled&valBB[qbase]), empty);
        }
    }
    BB ownNear=0;
    if(candidates){
        for(int d:{1,G,G-1,G+1})
            ownNear|=(ours<<d)|(ours>>d)|(ours<<(2*d))|(ours>>(2*d));
        if(!(oursTgt&area)) candidates&=ownNear & ~ours;
    }
    if(!candidates){
        if(byRank) for(int r=1;r<=V;r++)byRank[r]=r>immediate?unit:0;
        return scaledFloor(oppDead ? totalWins : (2*totalWins-den),den);
    }
    const bool oursGt2 = pop128(ours) > 2;
    const bool theirsGt2 = pop128(theirs) > 2;
    const bool haveTi = (record != nullptr && record->thr);
    // For a fixed first square, every opponent reply except retaking that
    // square has the same board effect for every legal first rank.
    BB candPass[3]; int nPass = 1;
    if (hasBeta && betaCut <= ONE){
        BB good = candidates & ownNear & ~ours;
        candPass[0] = good & theirs;
        candPass[1] = good & ~theirs;
        candPass[2] = candidates & ~good;
        nPass = 3;
    } else {
        candPass[0] = candidates;
    }
    for(int passIdx=0; passIdx<nPass; passIdx++)
    for(BB legal=candPass[passIdx];legal;legal&=legal-1){
        int i=ctz128(legal),covered=top[i]&15;
        BB cell=BIT[i],us=ours|cell,opp=theirs&~cell,after=occ|cell;
        BB el=(cell&occ)?empty:((empty|NB8[i]) & ~after & area & compatible[i]);
        bool canRetake;
        int ceiling;
        if(theirs&cell){
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
            if(record){
                int rm=getQRm(*record, i, theirs, theirsGt2);
                if(rm==0)continue;
                ceiling=qmax<rm?qmax:rm;
                canRetake=!(record->qRetakeMask & cell);
            } else
#endif
            {
                BB opponent=theirsGt2?(allTargets(opp)&~opp):(BB)0;
                BB other=opponent&~cell;
                if(other&el)continue;
                ceiling=std::min(qmax,minVal(other&occ));
                canRetake=!(opponent&cell);
            }
        } else {
            BB other=theirsTgt&~cell;
            if(other&el)continue;
            int mv=haveTi?((record->ti[0].m1&~cell)?record->ti[0].r1:record->ti[0].r2):minVal(other&occ);
            ceiling=qmax<mv?qmax:mv;
            canRetake=!(theirsTgt&cell);
        }
        if(ceiling<qmin)continue;
        BB claims=((cell&ownNear&~ours)?allTargets(us):oursTgtAll)&~us;
        BB easy=claims&el, filled=claims&after;
        int base, target;
        if(easy){ base=0; target=ctz128(easy); }
        else if(filled){
            base=minVal(filled);
            if(base>=pmax)continue;
            target=ctz128(filled&valBB[base]);
        } else continue;
        BB moves=witnessBlockersAt(us,target,el)&(el|after)&~cell;
        moves &= el | (record ? record->lt[ceiling] : ltMask(ceiling));
        uint8_t fixed[16]={}, raised[16]={};
        if(moves){
            BB mvEl = moves & el;
            if(mvEl){
                int fQ=0, rQ=0;
                bool deadMove=false;
                for(;mvEl;mvEl&=mvEl-1){
                    int j=ctz128(mvEl);
                    BB b=BIT[j], c=compatible[j];
                    if(easy&~b&c) continue;
                    int threshold=filled?minVal(filled&c):99;
                    if(easy&b){
                        if(threshold>=pmax && qmin>=pmax){ deadMove=true; break; }
                        if(threshold>rQ) rQ=threshold;
                    } else {
                        if(threshold>=pmax){ deadMove=true; break; }
                        if(threshold>fQ) fQ=threshold;
                    }
                }
                if(deadMove)continue;
                fixed[qmin]=(uint8_t)fQ;
                raised[qmin]=(uint8_t)rQ;
            }
            BB mvUs = moves & us;
            if(mvUs){
                if(pop128(us) <= 2){
                    int r=minVal(mvUs)+1;
                    if(r<=qmin)continue;
                    fixed[r]=99;
                } else {
                    bool deadMove=false;
                    for(;mvUs;mvUs&=mvUs-1){
                        int j=ctz128(mvUs), r=(top[j]&15)+1;
                        if(r<qmin)r=qmin;
                        BB rest=allTargets(us&~BIT[j])&~us;
                        int threshold=(rest&el)?0:minVal(rest&after);
                        if(threshold>=pmax && r==qmin){ deadMove=true; break; }
                        if(threshold>fixed[r]) fixed[r]=(uint8_t)threshold;
                    }
                    if(deadMove)continue;
                }
            }
            BB mvOcc = moves & ~(el | us);
            if(mvOcc){
                bool deadMove=false;
                for(;mvOcc;mvOcc&=mvOcc-1){
                    int j=ctz128(mvOcc), r=(top[j]&15)+1;
                    if(r<qmin)r=qmin;
                    BB b=BIT[j], f=filled&~b;
                    int threshold=f?((f&valBB[base])?base:minVal(f)):99;
                    if(filled&b){
                        if(threshold>=pmax && r==qmin && qmin>=pmax){ deadMove=true; break; }
                        if(threshold>raised[r]) raised[r]=(uint8_t)threshold;
                    } else {
                        if(threshold>=pmax && r==qmin){ deadMove=true; break; }
                        if(threshold>fixed[r]) fixed[r]=(uint8_t)threshold;
                    }
                }
                if(deadMove)continue;
            }
        }
        int removed=0;
        if(canRetake){
            if(!(ours&cell)){
                BB retake=oursTgt&~cell;
                removed=(retake&el)?0:minVal(retake&after);
            } else if(!oursGt2){
                removed=99;
            } else {
                BB retake=allTargets(ours&~cell)&~us;
                removed=(retake&el)?0:minVal(retake&after);
            }
        }
        const bool trackRetake = canRetake && removed < pmax;
        uint8_t th[16];
        int normal[V+2], takenBuf[V+2];
        normal[qmin-1]=0;
        int cf=base, cr=0;
        for(int t=qmin;t<=ceiling;t++){
            if(fixed[t]>cf)cf=fixed[t];
            if(raised[t]>cr)cr=raised[t];
            int rv=cr<t?cr:t;
            int tv=cf>rv?cf:rv;
            if(tv>V)tv=V;
            th[t]=(uint8_t)tv;
            normal[t]=normal[t-1]+cnt[2*q][t]*above[tv];
        }
        const int *takenPtr = normal;
        if(trackRetake && removed > base){
            takenBuf[qmin-1]=0;
            for(int t=qmin;t<=ceiling;t++){
                int rtv=removed>th[t]?removed:th[t];
                takenBuf[t]=takenBuf[t-1]+cnt[2*q][t]*above[rtv];
            }
            takenPtr = takenBuf;
        }
        int anyWin=0, cut=qmin-1;
        uint32_t rm = (vmk[2*p] & ((1U<<maxPlayableR)-1)) >> covered;
        for(;rm;rm&=rm-1){
            int r = covered + 1 + __builtin_ctz(rm);
            while(cut<ceiling && th[cut+1]<r)++cut;
            int x = r < qmin ? qmin - 1 : (r < ceiling ? r : ceiling);
            int wins = normal[x] - prefix[x < cut ? x : cut];
            if(trackRetake){
                wins += takenPtr[ceiling] - takenPtr[x];
                if(removed < r) wins -= prefix[cut] - prefix[x < cut ? x : cut];
            }
            if(wins>best[r]){
                totalWins+=cnt[2*p][r]*(wins-best[r]);
                best[r]=wins;
            }
            if(record) record->forkWins[i][r]=wins;
            anyWin |= wins;
        }
        if(anyWin && record)record->forkMask|=cell;
        if(totalWins>=winGoal) return scaledFloor(oppDead ? totalWins : (2*totalWins-den),den);
    }
    if(byRank){
        for(int r=1;r<=V;r++)byRank[r]=r>immediate?unit:best[r];
    }
    return scaledFloor(oppDead ? totalWins : (2*totalWins-den),den);
}
#endif
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
static bool useFourthLeaf;
struct ExtRmCache {
    BB have = 0, retake = 0;
    uint8_t rm[NCELL];
};
// Exact 4-ply draw upper bound via opponent's 3-ply lower bound.
static Val fourTurnDrawCeiling(int p,BB legal,int rank,Val old,Ctx *cx=nullptr,BB qStops=FULLM,bool hasFloor=false,Val floorHint=0,int *killerCell=nullptr,const ThrInfo *extTi=nullptr,const int *extAbove=nullptr,BB extBbIn=0,bool pDead=false,ExtRmCache *extRm=nullptr,BB extEl=0){
    int q=1-p;
    BB qstones=colBB[2*q];
    if(!qstones)return pDead?std::min((Val)0,old):old;
    legal&=qStops;
    if(!legal)return -ONE;
    const bool haveThrInfo = cx ? cx->thr : (extTi != nullptr);
    const bool hasThr = haveThrInfo && ((cx ? cx->ti[0].all : extTi->all) != 0);
    const ThrInfo *ti = cx ? &cx->ti[0] : extTi;
    const BB bbIn = cx ? cx->bbIn : extBbIn;
    const BB elNow = cx ? cx->el : (extEl ? extEl : emptyLegal());
    const bool qGt2 = hasThr ? (pop128(qstones) > 2) : false;
    const int nq = ncard[q];
    const Val qUnit = (unsigned)nq < std::size(pointUnit) ? pointUnit[nq] : 0;
    takeCard(2*p,rank);
    Val best=hasFloor?std::max(-ONE,floorHint):-ONE;
    if (pDead && old > 0) old = 0;
    int bestCell=-1;
    BB pk=(killerCell && *killerCell>=0)?(legal&BIT[*killerCell]):0;
    BB remL=legal&~pk;
    BB p0=cx?(remL&cx->forkMask):0;
    BB p1=(remL&~p0)&(qstones|(hasThr?ti->all:(BB)0));
    BB p1b=cx?((remL&~(p0|p1))&(cx->ownNb & ~colBB[2*p])):0;
    BB p2=remL&~(p0|p1|p1b);
    int qmin=lowestV(vmk[2*q]);
    const BB pstones = colBB[2*p];
    while((pk || p0 || p1 || p1b || p2) && best<old){
        BB &group=pk?pk:(p0?p0:(p1?p1:(p1b?p1b:p2)));
        int cell=ctz128(group);
        group&=group-1;
        BB bi = BIT[cell];
        int rm = 99;
        if (hasThr){
            if (bi & qstones){
                if (cx){
                    rm = getQRm(*cx, cell, qstones, qGt2);
                    if ((cx->qRetakeMask & bi) && rank < rm) rm = rank;
                } else if (!qGt2){
                    rm = 99;
                } else if (extRm){
                    if (extRm->have & bi){
                        rm = extRm->rm[cell];
                    } else {
                        BB opp = qstones & ~bi;
                        BB tt = allTargets(opp) & ~opp;
                        if (tt & bi) extRm->retake |= bi;
                        BB other = tt & ~bi;
                        rm = (other & elNow) ? 0 : minVal(other & occ);
                        extRm->rm[cell] = (uint8_t)rm;
                        extRm->have |= bi;
                    }
                    if ((extRm->retake & bi) && rank < rm) rm = rank;
                } else {
                    BB opp = qstones & ~bi;
                    BB tt = allTargets(opp) & ~opp;
                    BB other = tt & ~bi;
                    rm = (other & elNow) ? 0 : minVal(other & occ);
                    if ((tt & bi) && rank < rm) rm = rank;
                }
            } else {
                BB effE = (ti->E && !(bi & occ) && !(bi & bbIn)) ? (ti->E & compatible[cell]) : ti->E;
                if (effE & ~bi) rm = 0;
                else rm = (ti->m1 & ~bi) ? ti->r1 : ti->r2;
                if ((ti->all & bi) && rank < rm) rm = rank;
            }
            if (rm < qmin){
                if (cx && cx->oppForkUb){ cx->oppForkHave[rank] |= bi; cx->oppForkUb[rank][cell] = -ONE; }
                continue;
            }
            if (rm < 99){
                int nw = cx ? (int)cx->above[0][rm > V ? V + 1 : rm] : extAbove[rm > V ? V + 1 : rm];
                if (nw){
                    Val ub2 = pDead ? (qUnit ? -(Val)nw * qUnit : -scaledFloor(nw, nq))
                                    : (qUnit ? (Val)(nq - 2 * nw) * qUnit : -scaledFloor(2 * nw - nq, nq));
                    if (ub2 <= best) continue;
                }
            }
        }
        const bool wasOcc = (bi & occ) != 0;
        const bool wasQ = (bi & qstones) != 0;
        const bool wasP = (bi & pstones) != 0;
        Undo undo;place(cell,32*p+rank,undo);
        BB after = wasOcc ? elNow : emptyLegal();
        int finish = haveThrInfo ? rm : threatMin(2*q,after);
#ifdef PS_CHECK_RM
        {
            BB chkEl = emptyLegal();
            int chkFin = threatMin(2*q, chkEl);
            if (chkEl != after || chkFin != finish){
                fprintf(stderr, "CHECK_RM MISMATCH: cell=%d wasOcc=%d haveThr=%d hasThr=%d rm=%d chkFin=%d elEq=%d\n",
                        cell, (int)wasOcc, (int)haveThrInfo, (int)hasThr, finish, chkFin, (int)(chkEl == after));
                std::abort();
            }
        }
#endif
        Val ub=-ONE;
        if(finish>=qmin)
            ub=-thirdTurnLower(q,after,finish,nullptr,nullptr,false,99,0,true,-best,pDead,
                               cx && !wasQ, cx ? cx->colTgt[2*q] : 0,
                               cx && wasP, cx ? cx->colTgt[2*p] : 0);
        unplace(cell,undo);
        if(cx && cx->oppForkUb){cx->oppForkHave[rank]|=bi;cx->oppForkUb[rank][cell]=ub;}
        if(ub>best){best=ub;bestCell=cell;}
    }
    if(killerCell && bestCell>=0)*killerCell=bestCell;
    putCard(2*p,rank);
    return std::min(best,old);
}
// Exact 4-ply chance upper bound on V*(q), aborting early when >= failCeil or <= targetCeil.
static Val fourTurnChanceCeiling(int q, Val targetCeil, Val failCeil, bool qDead = false){
    int p = 1 - q;
    int m = ncard[q], n = ncard[p];
    const Val maxCeil = qDead ? (Val)0 : ONE;
    if (m < 2 || n < 2 || nocc + 2 >= B * B) return maxCeil;
    BB el = emptyLegal();
    if (!el) return maxCeil;
    BB qWin = qDead ? 0 : (threatCells(2 * q) & (el | occ));
    int qmin = lowestV(vmk[2 * q]);
    if (qWin && threatMin(2 * q, el) < qmin) return ONE;
    BB pWin = threatCells(2 * p) & (el | occ);
    int fixed[12] = {}, raised[12] = {};
    int pbase = 99;
    BB pStops = FULLM;
    ThrInfo pti{};
    bool guarded = false;
    if (pWin){
        thrInfoFrom(pWin, el, pti);
        BB wb = witnessBlockersKnown(colBB[2 * p], pti, el, pbase);
        if (pbase < lowestV(vmk[2 * p])) pStops = wb;
        guarded = replyCapsFrom(p, pWin, el, wb, pbase, fixed, raised, nullptr);
    }
    int pabove[17] = {};
    { int a = 0; for (int r = V; r >= 0; r--){ pabove[r] = a; if (r >= 1) a += cnt[2 * p][r]; } }
    int qv[12], qw[12], nq = 0;
    bool qFixed[12];
    Val qub[12], sumHi = 0, finalizedSum = 0;
    int remW = 0;
    const Val pUnit = (unsigned)n < std::size(pointUnit) ? pointUnit[n] : 0;
    for (int v = V; v >= 1; v--) if (cnt[2 * q][v]){
        qv[nq] = v; qw[nq] = cnt[2 * q][v];
        if (qWin & (el | ltMask(v))){
            qub[nq] = ONE; qFixed[nq] = true; finalizedSum += qw[nq] * ONE;
        } else {
            if (guarded){
                int th = std::max(fixed[v], std::min(v, raised[v]));
                int wins = th > V ? 0 : pabove[th];
                qub[nq] = qDead ? (pUnit ? -(Val)wins * pUnit : -scaledFloor(wins, n))
                                : (pUnit ? (Val)(n - 2 * wins) * pUnit : (ONE - (2 * (Val)wins * ONE) / n));
            } else qub[nq] = maxCeil;
            if (qub[nq] <= -ONE){ qFixed[nq] = true; finalizedSum += qw[nq] * qub[nq]; }
            else { qFixed[nq] = false; remW += qw[nq]; }
        }
        sumHi += qw[nq] * qub[nq];
        nq++;
    }
    if (sumHi <= (Val)m * targetCeil) return fastCdivPos(sumHi, m);
    Val failSum = (Val)m * failCeil - (m - 1);
    if (finalizedSum - (Val)remW * ONE >= failSum) return maxCeil;
    if (!colBB[2 * p]) return fastCdivPos(sumHi, m);
    BB bbIn = nocc ? (XR[bx0][bx1] & YR[by0][by1]) : 0;
    ExtRmCache extRm;
    int ord[12];
    for (int j = 0; j < nq; j++) ord[j] = j;
    for (int j = 1; j < nq; j++){
        int t = ord[j], k = j;
        while (k > 0 && qw[ord[k-1]] * (qub[ord[k-1]] + ONE) < qw[t] * (qub[t] + ONE)){ ord[k] = ord[k-1]; k--; }
        ord[k] = t;
    }
    int killer = -1;
    for (int oi = 0; oi < nq && sumHi > (Val)m * targetCeil; oi++){
        int j = ord[oi];
        if (qFixed[j]) continue;
        int w = qw[j];
        int remAfter = remW - w;
        Val abortCap = cdiv(failSum - finalizedSum + (Val)remAfter * ONE, w);
        Val cap = std::min(qub[j], abortCap);
        BB legal = el | (occ & ltMask(qv[j]));
        Val better = fourTurnDrawCeiling(q, legal, qv[j], cap, nullptr, pStops, false, 0, &killer, &pti, pabove, bbIn, qDead, &extRm, el);
        if (better >= abortCap) return maxCeil;
        if (better < qub[j]){
            sumHi -= w * (qub[j] - better);
            qub[j] = better;
        }
        finalizedSum += w * qub[j];
        remW = remAfter;
        if (finalizedSum - (Val)remW * ONE >= failSum) return maxCeil;
    }
    return fastCdivPos(sumHi, m);
}
// Exact 5-ply chance lower bound on V*(q) for 6-ply upper bounding.
static Val fiveTurnChanceLower(int q, Val betaGoal, int maxMoves, bool pDead = false){
    int p = 1 - q;
    int m = ncard[q], n = ncard[p];
    if (m < 3 || n < 2 || nocc + 2 >= B * B) return -ONE;
    BB el = emptyLegal();
    if (!el) return -ONE;
    int fin = threatMin(2 * q, el);
    int byRank[12], unit = n * (m - 1);
    Ctx qcx; prepareCtx(q, qcx);
    BB pWin = (!pDead && qcx.thr) ? qcx.ti[0].all : 0;
    int pbase = 99;
    BB pStops = FULLM;
    bool havePStops = false;
    int fixed[12] = {}, raised[12] = {};
    bool guarded = false;
    if (pWin){
        int pb = qcx.ti[0].E ? 0 : (qcx.ti[0].O ? qcx.ti[0].r1 : 99);
        if (pb <= V && qcx.above[0][pb] > 0){
            BB wb = witnessBlockersKnown(colBB[2 * p], qcx.ti[0], el, pbase);
            havePStops = true;
            if (pbase < qcx.minq[0]) pStops = wb;
            guarded = replyCapsFrom(p, pWin, el, wb, pbase, fixed, raised, &qcx);
        }
    }
    Val fl = thirdTurnLower(q, el, fin, byRank, &qcx, havePStops, pbase, pStops, true, betaGoal, pDead);
    if (fl >= betaGoal) return fl;
    int qv[12], qw[12], nq = 0;
    Val qlb[12], qub[12], probeLo = 0, maxAchievable = 0;
    BB qWin = (qcx.colTgt[2 * q] & ~colBB[2 * q]) & (el | occ);
    const Val uUnit = (unsigned)unit < std::size(pointUnit) ? pointUnit[unit] : 0;
    const Val pUnit = (unsigned)n < std::size(pointUnit) ? pointUnit[n] : 0;
    for (int v = V; v >= 1; v--) if (cnt[2 * q][v]){
        qv[nq] = v; qw[nq] = cnt[2 * q][v];
        if (qWin & (el | qcx.lt[v])){ qlb[nq] = qub[nq] = ONE; }
        else {
            qlb[nq] = pDead ? (uUnit ? (Val)byRank[v] * uUnit : scaledFloor(byRank[v], unit))
                            : (uUnit ? (Val)(2 * byRank[v] - unit) * uUnit : scaledFloor(2 * byRank[v] - unit, unit));
            if (guarded){
                int th = std::max(fixed[v], std::min(v, raised[v]));
                int wins = th > V ? 0 : qcx.above[0][th];
                qub[nq] = pUnit ? (Val)(n - 2 * wins) * pUnit : -scaledFloor(2 * wins - n, n);
            } else qub[nq] = ONE;
            if (qlb[nq] > qub[nq]) qlb[nq] = qub[nq];
        }
        probeLo += qw[nq] * qlb[nq];
        maxAchievable += qw[nq] * qub[nq];
        nq++;
    }
    if (probeLo >= (Val)m * betaGoal) return fastFdivPos(probeLo, m);
    if (maxAchievable < (Val)m * betaGoal) return fastFdivPos(probeLo, m);
    int ord[12];
    for (int j = 0; j < nq; j++) ord[j] = j;
    for (int j = 1; j < nq; j++){
        int t = ord[j], k = j;
        while (k > 0 && qw[ord[k-1]] * (qub[ord[k-1]] - qlb[ord[k-1]]) < qw[t] * (qub[t] - qlb[t])){ ord[k] = ord[k-1]; k--; }
        ord[k] = t;
    }
    const BB pstones = colBB[2 * p];
    const bool pGt2 = pWin ? (pop128(pstones) > 2) : false;
    for (int oi = 0; oi < nq && maxAchievable >= (Val)m * betaGoal; oi++){
        int j = ord[oi];
        if (qlb[j] >= qub[j]) continue;
        int r = qv[j];
        BB legal = (el | (occ & qcx.lt[r])) & pStops;
        if (!legal){ maxAchievable -= qw[j] * (qub[j] - qlb[j]); continue; }
        Val rCut = cdiv((Val)m * betaGoal - (probeLo - qw[j] * qlb[j]), qw[j]);
        if (rCut > qub[j]) rCut = qub[j];
        if (qlb[j] >= rCut){ maxAchievable -= qw[j] * (qub[j] - qlb[j]); continue; }
        int cands[4], bestSc[4], nc = 0;
        for (BB bm = legal; bm; bm &= bm - 1){
            int ci = ctz128(bm);
            BB bi = BIT[ci];
            int nw = 0;
            if (pWin){
                int rm;
                if (bi & pstones){
                    rm = getQRm(qcx, ci, pstones, pGt2);
                    if ((qcx.qRetakeMask & bi) && r < rm) rm = r;
                } else {
                    const ThrInfo &t = qcx.ti[0];
                    BB effE = (t.E && !(bi & occ) && !(bi & qcx.bbIn)) ? (t.E & compatible[ci]) : t.E;
                    if (effE & ~bi) rm = 0;
                    else rm = (t.m1 & ~bi) ? t.r1 : t.r2;
                    if ((t.all & bi) && r < rm) rm = r;
                }
                if (rm < qcx.minq[0]) continue;
                if (rm < 99) nw = qcx.above[0][rm > V ? V + 1 : rm];
                if (nw && (pUnit ? (Val)(n - 2 * nw) * pUnit : -scaledFloor(2 * nw - n, n)) <= qlb[j]) continue;
            }
            int fw = (qcx.forkMask & bi) ? qcx.forkWins[ci][r] : 0;
            int sc = fw * 100000 - nw * 30000 + cellScore(qcx, 0, ci);
            int pos = nc < maxMoves ? nc++ : -1;
            if (pos < 0){
                int minIdx = 0;
                for (int k = 1; k < nc; k++) if (bestSc[k] < bestSc[minIdx]) minIdx = k;
                if (sc > bestSc[minIdx]) pos = minIdx;
            }
            if (pos >= 0){ cands[pos] = ci; bestSc[pos] = sc; }
        }
        for (int a = 0; a < nc; a++) for (int b = a + 1; b < nc; b++)
            if (bestSc[b] > bestSc[a]){ std::swap(bestSc[a], bestSc[b]); std::swap(cands[a], cands[b]); }
        takeCard(2 * q, r);
        for (int ciIdx = 0; ciIdx < nc && qlb[j] < rCut; ciIdx++){
            Undo u; place(cands[ciIdx], (uint8_t)(32 * q + r), u);
            Val pCeil = fourTurnChanceCeiling(p, -rCut, -qlb[j], pDead);
            unplace(cands[ciIdx], u);
            Val lb = -pCeil;
            if (lb > qlb[j]){
                probeLo += qw[j] * (lb - qlb[j]);
                qlb[j] = lb;
                if (probeLo >= (Val)m * betaGoal){ putCard(2 * q, r); return fastFdivPos(probeLo, m); }
            }
        }
        putCard(2 * q, r);
        maxAchievable -= qw[j] * (qub[j] - qlb[j]);
    }
    return fastFdivPos(probeLo, m);
}
#endif
static Val deadlineBound(int p,int passes,int z){
    int q=1-p, n=ncard[p],m=ncard[q];
    if(!n)return z<0?-ONE:ONE;
    BB el=emptyLegal();int mine=threatMin(2*p,el);
    if(z<0){
#ifdef PS_SMALL3_RANKS
        if(useThirdLeaf && n>=2 && m>=1 && nocc+1<B*B)return thirdTurnLower(p,el,mine);
#endif
        int wins=0;for(int r=1;r<=V;r++)if(r>mine)wins+=cnt[2*p][r];
        return scaledFloor(2*wins-n,n);
    }
    if(!m)return ONE;
    BB threats=threatCells(2*q);
    int fixed[12]={},raised[12]={};
    if(!threats || !replyCaps(q,threats,el,fixed,raised)){
#if PS_SMALL3_RANKS >= 8 && !defined(PS_SMALL3_TWO)
        if(!(useFourthLeaf && n>=2 && m>=2 && nocc+2<B*B))return ONE;
        std::fill_n(fixed,12,V);
#else
        return ONE;
#endif
    }
    int higher[13]={};for(int r=V;r>0;r--)higher[r-1]=higher[r]+cnt[2*q][r];
    int losses=0,draws=0;
    for(int r=1;r<=V;r++){

        int w=cnt[2*p][r];if(!w || r>mine)continue;
        int threshold=std::max(fixed[r],std::min(r,raised[r]));
        if(!el && !ltMask(r)){
            if(passes){draws+=w*m;continue;}threshold=threatMin(2*q,el);
        }
        if(threshold<V)losses+=w*higher[threshold];
    }
#if PS_SMALL3_RANKS >= 8 && !defined(PS_SMALL3_TWO)
    // After our placement a three-turn win floor for the enemy is an upper
    // bound for us. A first-draw immediate win keeps its full score.
    if(useFourthLeaf && n>=2 && m>=2 && nocc+2<B*B){
        Val sum=(Val)(n*m-2*losses-draws)*ONE;
        for(int r=1;r<=V && r<=mine;r++)if(int w=cnt[2*p][r]){
            int threshold=std::min(V,std::max(fixed[r],std::min(r,raised[r])));
            int loss=higher[threshold];
            if(loss==m)continue;
            BB moves=el|ltMask(r);
            Val old=-scaledFloor(2*loss-m,m);
            Val better=fourTurnDrawCeiling(p,moves,r,old);
            if(better<old)sum+=(Val)w*(m*better-(Val)(m-2*loss)*ONE);
        }
        return std::min(cdiv(sum,n*m),-scaledFloor(2*losses+draws-n*m,n*m));
    }
#endif
    return -scaledFloor(2*losses+draws-n*m,n*m);
}
static Val deadlineLeaf(int p,int passes){
    if(!ncard[p])return leafEval(p);
    return deadlineBound(p,passes,p==LEAFR?LEAFC:-LEAFC);
}
struct MoveInfo {
    unsigned unused;int ci, dead; Val lb, ub; bool known, haveKey; Key key; int sc; BB dump;
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    ScoreRange fixed;
#endif
};

#ifdef PS_SMALL3_TWO
#include "window_dominance.hpp"
static int lookFrom,lookMoves,earlyKeys,policyWidth,policyFrom,tacticalFrom;
static bool useDominance;
static FILE *dominanceAudit;
static int audited;
static thread_local bool inLook;
static ScoreRange localRange(int p,int dead);
#endif
#ifdef PS_LSTAT
static uint64_t cqs[40][5];
struct CqPrint { ~CqPrint(){ for (int r = 0; r < 12; r++) if (cqs[r][0]) fprintf(stderr, "cstat rem %2d: calls with corridor %llu  open moves %.1f  queries %.2f  distinct answers %.2f  from cache %.2f\n", r,
    (unsigned long long)cqs[r][0], (double)cqs[r][4] / cqs[r][0], (double)cqs[r][1] / cqs[r][0], (double)cqs[r][2] / cqs[r][0], (double)cqs[r][3] / cqs[r][0]); } };
static CqPrint cqPrint;
#endif
#ifdef PS_LSTAT
static uint64_t mst[40][8];
struct MPrint { ~MPrint(){ for (int r = 0; r < 12; r++) if (mst[r][0]) fprintf(stderr, "mstat rem %2d: calls %llu (probe %llu)  legal %.1f  analysed %.1f  known %.1f  cut by bound %.1f  searched %.2f  early return %.2f\n", r,
    (unsigned long long)mst[r][0], (unsigned long long)mst[r][6], (double)mst[r][1] / mst[r][0], (double)mst[r][2] / mst[r][0], (double)mst[r][3] / mst[r][0], (double)mst[r][4] / mst[r][0], (double)mst[r][5] / mst[r][0], (double)mst[r][7] / mst[r][0]); } };
static MPrint mprint;
#define MST(r, i, n) mst[r][i] += (n)
#else
#define MST(r, i, n)
#endif
#ifdef PS_LSTAT
static uint64_t msec[40][6];
struct MsPrint { ~MsPrint(){ for (int r = 0; r < 12; r++) if (msec[r][5]) fprintf(stderr, "msec rem %2d per call: lines+sides %5.0f  per-move analysis %6.0f  between %5.0f  corridor %6.0f  sort+search incl children %7.0f\n", r,
    (double)msec[r][0] / msec[r][5], (double)msec[r][1] / msec[r][5], (double)msec[r][2] / msec[r][5], (double)msec[r][3] / msec[r][5], (double)msec[r][4] / msec[r][5]); } };
static MsPrint msPrint;
#define MSEC(i) { uint64_t t_ = __builtin_ia32_rdtsc(); msec[rem][i] += t_ - mt0; mt0 = t_; }
#else
#define MSEC(i)
#endif
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
struct SmallMove { Val lb, ub; int sc; uint8_t ci; int8_t keyIdx; bool known; uint8_t qFin; };
static __attribute__((noinline, cold)) void ageHistRow(uint32_t *row){
    for (int x = 0; x < NCELL; x++) row[x] >>= 1;
}
static __attribute__((noinline, cold)) bool applyFrozenOrder(
    int p, int q, int passes, uint8_t code, Val lo, Val hi, Ctx &cx,
    SmallMove *mi, Key *etcKeys, ScoreRange *fixedArr, int nm, int &nkeys, Val &earlyRet){
    bool restrict = frozenPolicyWidth && LEAFC && (p == LEAFR ? LEAFC : -LEAFC) < 0;
    bool cap = frozenCeilingWidth && LEAFC && (p == LEAFR ? LEAFC : -LEAFC) > 0;
    Val bestLo = lo;
    for (int k = 0; k < nm; k++) bestLo = std::max(bestLo, mi[k].lb);
    for (int k = 0; k < nm; k++){
        auto &m = mi[k];
        if (m.known || (!restrict && !cap && m.ub <= bestLo)) continue;
        int ki = nkeys++;
        Undo u; placeLight(m.ci, code, u); makeKey(q, 0, etcKeys[ki]); unplaceLight(m.ci, u);
        auto r = fixedProof(etcKeys[ki]);
        m.keyIdx = (int8_t)ki; fixedArr[ki] = r;
        m.lb = std::max(m.lb, -r.hi); m.ub = std::min(m.ub, -r.lo);
        if (m.lb > m.ub && !aborted) contradiction("move bounds (position before the move)", p, passes, (long long)m.lb, (long long)m.ub, m.ci);
        if (m.lb >= hi){ earlyRet = m.lb; return true; }
        bestLo = std::max(bestLo, m.lb); m.known = m.lb == m.ub;
    }
    if (cap){
        Val bounds[64]; int n = 0;
        for (int k = 0; k < nm; k++) if (!mi[k].known) bounds[n++] = mi[k].ub;
        if (n > frozenCeilingWidth){
            auto cutoff = bounds + frozenCeilingWidth - 1;
            std::nth_element(bounds, cutoff, bounds + n, std::greater<Val>());
            for (int k = 0; k < nm; k++) if (mi[k].ub < *cutoff){ mi[k].lb = mi[k].ub; mi[k].known = true; }
        }
    } else if (restrict){
        int choices[64], n = 0;
        for (int k = 0; k < nm; k++) if (!mi[k].known) choices[n++] = k;
        if (n > frozenPolicyWidth){
            auto better = [&](int a, int b){
                auto &x = mi[a], &y = mi[b];
                Val sx = 2 * x.lb + x.ub, sy = 2 * y.lb + y.ub;
                if (sx != sy) return sx > sy;
                int gx = cellScore(cx, 0, x.ci), gy = cellScore(cx, 0, y.ci);
                if (gx != gy) return gx > gy;
                const Key &kx = etcKeys[x.keyIdx], &ky = etcKeys[y.keyIdx];
                return std::tie(kx.a, kx.b, kx.c, kx.e, kx.d) < std::tie(ky.a, ky.b, ky.c, ky.e, ky.d);
            };
            std::nth_element(choices, choices + frozenPolicyWidth, choices + n, better);
            for (int i = frozenPolicyWidth; i < n; i++){ auto &m = mi[choices[i]]; m.ub = m.lb; m.known = true; }
        }
    }
    return false;
}
static __attribute__((noinline, cold)) void publishMaxProgress(Ctx &cx, const SmallMove *mi, int nm){
    Val floor = -ONE, ceiling = -ONE;
    for (int j = 0; j < nm; j++){ floor = std::max(floor, mi[j].lb); ceiling = std::max(ceiling, mi[j].ub); }
    if (cx.progressDraw){
        saveProof(*cx.progressDraw, LOWER, floor); saveProof(*cx.progressDraw, UPPER, ceiling);
    }
    saveProof(*cx.progressParent, LOWER, cdiv(cx.otherLo + cx.drawWeight * floor, cx.drawCount));
    saveProof(*cx.progressParent, UPPER, fdiv(cx.otherHi + cx.drawWeight * ceiling, cx.drawCount));
}
static __attribute__((noinline, cold)) void applyMaxExternalBounds(
    int p, int passes, int rem, const Key *etcKeys, const uint8_t *keyOwner, SmallMove *mi, int nkeys)
{
    if (proofFile && hdep < 0 && rem >= proofRem){
        std::shared_lock<std::shared_mutex> guard(proofMutex);
        for (int j = 0; j < nkeys; j++){
            SmallMove &m = mi[keyOwner[j]];
            if (m.known || m.keyIdx < 0) continue;
            auto r = knownProof(etcKeys[j]);
            m.lb = std::max(m.lb, -r.hi); m.ub = std::min(m.ub, -r.lo);
            if (m.lb > m.ub && !aborted) contradiction("move bounds (position before the move)", p, passes, (long long)m.lb, (long long)m.ub, m.ci);
            m.known = m.lb == m.ub;
        }
    } else if (hasAnyIndex() && hdep < 0 && rem >= indexRem){
        for (int j = 0; j < nkeys; j++){
            SmallMove &m = mi[keyOwner[j]];
            if (m.known || m.keyIdx < 0 || etcKeys[j].e) continue;
            auto r = readAnyIndex(etcKeys[j]);
            m.lb = std::max(m.lb, -r.hi); m.ub = std::min(m.ub, -r.lo);
            if (m.lb > m.ub && !aborted) contradiction("move bounds (position before the move)", p, passes, (long long)m.lb, (long long)m.ub, m.ci);
            m.known = m.lb == m.ub;
        }
    }
    if (ORC != nullptr) for (int j = 0; j < nkeys; j++){
        SmallMove &m = mi[keyOwner[j]]; if (m.known || m.keyIdx < 0) continue;
        Val clb = -ONE, cub = ONE;
        if (orcBounds(etcKeys[j], clb, cub)) m.sc = (int)((double)(-(clb + cub) / 2) / (double)ONE * 1e6) + 2000000;
        else m.sc = 0;
    }
}
static thread_local ScoreRange frozenFixedStack[64][64];
static thread_local int frozenFixedDepth = 0;
static thread_local Val oppForkPool[64][V + 1][NCELL];
static thread_local Val fiveForkPool[64][V + 1][NCELL];
static thread_local int searchDepth = 0;
struct SearchDepthGuard {
    int d;
    SearchDepthGuard(Ctx &cx) : d(searchDepth++) {
        if (d < 64){ cx.oppForkUb = oppForkPool[d]; cx.fiveForkLb = fiveForkPool[d]; }
    }
    ~SearchDepthGuard(){ --searchDepth; }
};
static __attribute__((noinline)) int etcFillKeys(
    int p, int q, int v, uint8_t code, Val guaranteed, Ctx &cx,
    SmallMove *mi, int nm, Key *etcKeys, uint64_t *keyH, uint8_t *keyOwner)
{
    int nkeys = 0;
    bool keyPrep = false;
    const uint8_t *rk = nullptr;
    uint64_t childD = 0, h_d = 0, h_cde0 = 0, h2_cde0 = 0, thrBit = 0;
    uint64_t baseB2 = 0, baseB3 = 0, newAdd3 = 0;
    uint64_t baseFull0 = 0, baseFull1 = 0;
    unsigned baseDumps = 0;
    __m128i baseCards = _mm_setzero_si128(), newCardVec = _mm_setzero_si128();
    const uint8_t (*baseMasks)[16] = nullptr;
    bool doInert = false, doCap = false, haveP = false, haveQ = false;
    int hi0 = 0, hi2 = 0, pB0 = 0, pB1 = 0, pB2 = 0, qB0 = 0, qB1 = 0, qB2 = 0;
    BB parentArea = 0, baseP0 = 0, baseP1 = 0, baseP2 = 0, baseQ0 = 0, baseQ1 = 0, baseQ2 = 0;
    int capAbove[2][16] = {};
    auto top3Of = [](int ccol, int &b0, int &b1, int &b2){
        uint32_t m = vmk[ccol];
        if (!m){ b0 = b1 = b2 = 0; return; }
        b0 = 32 - __builtin_clz(m);
        if (cnt[ccol][b0] >= 2){
            b1 = b0; m ^= 1U << (b0 - 1);
            b2 = m ? 32 - __builtin_clz(m) : 0;
        } else {
            m ^= 1U << (b0 - 1);
            if (!m){ b1 = b2 = 0; }
            else {
                b1 = 32 - __builtin_clz(m);
                if (cnt[ccol][b1] >= 2) b2 = b1;
                else { m ^= 1U << (b1 - 1); b2 = m ? 32 - __builtin_clz(m) : 0; }
            }
        }
    };
    auto liveFrom = [](BB r0, BB r1, BB r2){
        BB s1 = viableEarly<1>(r0, r1, r2), sg = viableEarly<G>(r0, r1, r2),
           sm = viableEarly<G - 1>(r0, r1, r2), sp = viableEarly<G + 1>(r0, r1, r2);
        return (s1 | (s1 << 1) | (s1 << 2))
             | (sg | (sg << G) | (sg << (2 * G)))
             | (sm | (sm << (G - 1)) | (sm << (2 * (G - 1))))
             | (sp | (sp << (G + 1)) | (sp << (2 * (G + 1))));
    };
    for (int k = 0; k < nm; k++){
        auto &m = mi[k]; if (m.known || m.ub <= guaranteed) continue;
        int i = m.ci;
        if (!keyPrep){
            keyPrep = true;
            int mask = vmk[0] | vmk[2];
            bool thr = thresholdKey();
            int hiOwn = vmk[2 * p] ? 32 - __builtin_clz(vmk[2 * p]) : 0;
            hi0 = vmk[0] ? 32 - __builtin_clz(vmk[0]) : 0;
            hi2 = vmk[2] ? 32 - __builtin_clz(vmk[2]) : 0;
            if (cx.keyMask != mask || (poolPermanent && thr && cx.keyHiOwn != hiOwn)){
                cx.keyMask = mask;
                cx.keyThr = thr;
                cx.keyHiOwn = hiOwn;
                cx.keyRk = thr ? thresholds[mask] : rankCodes[mask];
                cx.keyQDeck = fastDeckVec(mask, 2 * q);
                __m128i raw = _mm_load_si128((const __m128i*)torus);
                __m128i rkVec = _mm_load_si128((const __m128i*)cx.keyRk);
                __m128i ranks = _mm_shuffle_epi8(rkVec, _mm_and_si128(raw, _mm_set1_epi8(15)));
                __m128i owner = _mm_slli_epi16(_mm_and_si128(raw, _mm_set1_epi8(32)), 1);
                if (q) owner = _mm_xor_si128(owner, _mm_andnot_si128(_mm_cmpeq_epi8(raw, _mm_setzero_si128()), _mm_set1_epi8(64)));
                cx.keyBaseB2 = 0; cx.keyBaseB3 = 0; cx.keyBaseDumps = 0;
                if (poolPermanent && thr){
                    __m128i heights = _mm_and_si128(raw, _mm_set1_epi8(15));
                    __m128i side = _mm_cmpeq_epi8(_mm_and_si128(raw, _mm_set1_epi8(32)), _mm_set1_epi8(32));
                    __m128i va = _mm_set1_epi8((char)hi0), vb = _mm_set1_epi8((char)hi2);
                    __m128i opp = _mm_blendv_epi8(vb, va, side), own = _mm_blendv_epi8(va, vb, side);
                    __m128i perm = _mm_andnot_si128(_mm_cmpgt_epi8(opp, heights), _mm_cmpgt_epi8(heights, _mm_setzero_si128()));
                    ranks = _mm_blendv_epi8(ranks, _mm_set1_epi8(15), perm);
                    cx.keyBaseDumps = (unsigned)_mm_movemask_epi8(_mm_and_si128(perm, _mm_cmpgt_epi8(own, heights)));
                    unsigned d = cx.keyBaseDumps;
                    while (d){
                        int ti = __builtin_ctz(d); d &= d - 1;
                        int card = torus[ti], rel = (card >> 5) ^ q;
                        if (rel) cx.keyBaseB3 += 1ULL << (5 * cx.keyRk[card & 15]);
                        else cx.keyBaseB2 += 1ULL << (5 * cx.keyRk[card & 15]);
                    }
                    cx.keyMyOpp = p ? hi0 : hi2;
                    cx.keyMyOwn = p ? hi2 : hi0;
                }
                cx.keyBaseCards = _mm_or_si128(ranks, owner);
                cx.keyBaseMasks = nocc ? shuffles[bx1 - bx0][by1 - by0][4 * (bx0 & 3) + (by0 & 3)] : nullptr;
            }
            rk = cx.keyRk;
            childD = (uint64_t)cx.keyQDeck | ((uint64_t)fastDeckVec(mask, 2 * p) << 30);
            h_d = mix(childD);
            thrBit = thr ? (1ULL << 63) : 0;
            h_cde0 = mix(mix(thrBit ^ h_d));
            h2_cde0 = hashH2Cde(0, thrBit, childD);
            if (__builtin_expect(fullKeys && nocc >= 15, 0)){
                for (int t = 0; t < 16; t++){
                    int card = torus[t];
                    if (!card) continue;
                    int rc = rk[card & 15];
                    if (rc > 15) std::abort();
                    if (((card >> 5) & 1) ^ q) baseFull1 += 1ULL << (4 * rc);
                    else baseFull0 += 1ULL << (4 * rc);
                }
            }
            uint8_t newCardByte = (uint8_t)(64 | rk[v]);
            if (poolPermanent && thr && v >= cx.keyMyOpp){
                newCardByte = (uint8_t)(64 | 15);
                if (cx.keyMyOwn > v) newAdd3 = 1ULL << (5 * rk[v]);
            }
            baseCards = cx.keyBaseCards;
            baseB2 = cx.keyBaseB2; baseB3 = cx.keyBaseB3; baseDumps = cx.keyBaseDumps;
            baseMasks = cx.keyBaseMasks;
            newCardVec = _mm_set1_epi8((char)newCardByte);
            doInert = poolPermanent && thr && inertKey;
            doCap = poolPermanent && thr && capPerm;
            if (doInert){
                parentArea = nocc ? (allowedBox() & 0x007f7f7f7f7f7f7fULL) : 0;
                haveP = vmk[2 * p] != 0;
                haveQ = vmk[2 * q] != 0;
                if (haveP){
                    top3Of(2 * p, pB0, pB1, pB2);
                    BB ownP = colBB[2 * p];
                    baseP2 = pB2 ? (ownP | ~occ | cx.lt[pB2]) : ownP;
                    baseP1 = (pB1 == pB2) ? baseP2 : (pB1 ? (ownP | ~occ | cx.lt[pB1]) : ownP);
                    baseP0 = (pB0 == pB1) ? baseP1 : (pB0 ? (ownP | ~occ | cx.lt[pB0]) : ownP);
                }
                if (haveQ){
                    top3Of(2 * q, qB0, qB1, qB2);
                    BB ownQ = colBB[2 * q];
                    baseQ2 = qB2 ? (ownQ | ~occ | cx.lt[qB2]) : ownQ;
                    baseQ1 = (qB1 == qB2) ? baseQ2 : (qB1 ? (ownQ | ~occ | cx.lt[qB1]) : ownQ);
                    baseQ0 = (qB0 == qB1) ? baseQ1 : (qB0 ? (ownQ | ~occ | cx.lt[qB0]) : ownQ);
                }
            }
            if (doCap){
                for (int rel = 0; rel < 2; rel++){
                    int side = rel ^ q, ccol = 2 * side, a = 0;
                    for (int r = V; r >= 1; r--){ capAbove[rel][rk[r]] = a; a += cnt[ccol][r]; }
                }
            }
        }
        Key &ck = etcKeys[nkeys];
        ck.neutral = 0;
        ck.d = childD;
        uint8_t oldCard = top[i];
#if !defined(PS_VERIFY_PAIRS)
        if (fullKeys && nocc + (!oldCard) == 16){
            uint64_t a = baseFull0, b = baseFull1;
            if (oldCard){
                int oc = rk[oldCard & 15];
                if (((oldCard >> 5) & 1) ^ q) b -= 1ULL << (4 * oc);
                else a -= 1ULL << (4 * oc);
            }
            int nc = rk[v];
            if (nc > 15) std::abort();
            b += 1ULL << (4 * nc);
            ck.a = a; ck.b = b; ck.c = 0; ck.e = (1ULL << 62) | thrBit;
            ck.h = mix(a ^ mix(b ^ mix(mix(ck.e ^ h_d))));
            if (__builtin_expect(hdep < 0, 1)) ttPrefetch(ck);
            ck.h2 = wymix(a ^ 0x8EBC6AF09C88C6E3ULL, b ^ hashH2Cde(0, ck.e, childD));
        } else
#endif
        {
            int tidx = TORUS_IDX[i];
#if defined(__AVX512BW__) && defined(__AVX512VL__)
            __m128i cards = _mm_mask_blend_epi8((__mmask16)(1U << tidx), baseCards, newCardVec);
#else
            alignas(16) uint8_t tmp[16];
            _mm_store_si128((__m128i*)tmp, baseCards);
            tmp[tidx] = (uint8_t)_mm_cvtsi128_si32(newCardVec);
            __m128i cards = _mm_load_si128((const __m128i*)tmp);
#endif
            BB bi = BIT[i];
            const uint8_t (*masks)[16];
            BB childArea = parentArea;
            if (bi & cx.bbIn){
                masks = baseMasks;
            } else {
                int x = XOF[i], y = YOF[i];
                int nx0 = nocc ? (x < bx0 ? x : bx0) : x;
                int nx1 = nocc ? (x > bx1 ? x : bx1) : x;
                int ny0 = nocc ? (y < by0 ? y : by0) : y;
                int ny1 = nocc ? (y > by1 ? y : by1) : y;
                masks = shuffles[nx1 - nx0][ny1 - ny0][4 * (nx0 & 3) + (ny0 & 3)];
                if (doInert){
                    int xl = nx1 - B + 1, xh = nx0 + B - 1, yl = ny1 - B + 1, yh = ny0 + B - 1;
                    if (xl < 0) xl = 0; if (yl < 0) yl = 0; if (xh > G - 1) xh = G - 1; if (yh > G - 1) yh = G - 1;
                    childArea = XR[xl][xh] & YR[yl][yh] & 0x007f7f7f7f7f7f7fULL;
                }
            }
            uint64_t b2 = baseB2, b3 = baseB3 + newAdd3;
            if (baseDumps & (1U << tidx)){
                if ((oldCard >> 5) ^ q) b3 -= 1ULL << (5 * rk[oldCard & 15]);
                else b2 -= 1ULL << (5 * rk[oldCard & 15]);
            }
            if (doInert){
                BB live = 0;
                if (haveP){
                    BB r2 = (baseP2 | bi) & childArea;
                    BB r1 = (pB1 == pB2) ? r2 : ((baseP1 | bi) & childArea);
                    BB r0 = (pB0 == pB1) ? r1 : ((baseP0 | bi) & childArea);
                    live |= liveFrom(r0, r1, r2);
                }
                if (haveQ){
                    BB r2 = ((baseQ2 & ~bi) | (qB2 > v ? bi : (BB)0)) & childArea;
                    BB r1 = (qB1 == qB2) ? r2 : (((baseQ1 & ~bi) | (qB1 > v ? bi : (BB)0)) & childArea);
                    BB r0 = (qB0 == qB1) ? r1 : (((baseQ0 & ~bi) | (qB0 > v ? bi : (BB)0)) & childArea);
                    live |= liveFrom(r0, r1, r2);
                }
                BB inert = (occ | bi) & ~live;
                if (inert){
                    alignas(16) uint8_t ca[16];
                    _mm_store_si128((__m128i*)ca, cards);
                    for (BB im = inert; im; im &= im - 1){
                        int ci = ctz128(im), idx = TORUS_IDX[ci];
                        int card = (ci == i) ? (int)code : (int)top[ci];
                        int h = card & 15, origSide = card >> 5;
                        if (h >= hi0 && h >= hi2){
                            ca[idx] = 32 | 15;
                        } else if (h >= hi2){
                            if (origSide == 1){
                                if (0 ^ q) b3 += 1ULL << (5 * rk[h]);
                                else b2 += 1ULL << (5 * rk[h]);
                            }
                            ca[idx] = 32 | 15;
                        } else if (h >= hi0){
                            if (origSide == 0){
                                if (1 ^ q) b3 += 1ULL << (5 * rk[h]);
                                else b2 += 1ULL << (5 * rk[h]);
                            }
                            ca[idx] = 32 | 15;
                        } else {
                            ca[idx] = (uint8_t)(32 | rk[h]);
                        }
                    }
                    cards = _mm_load_si128((const __m128i*)ca);
                }
            }
            if (doCap && (b2 || b3)){
                for (int rel = 0; rel < 2; rel++){
                    uint64_t &bw = rel ? b3 : b2;
                    uint64_t w = bw;
                    if (!w) continue;
                    const int *ab = capAbove[rel];
                    uint64_t nw = 0;
                    int have = 0, maxTot = -1;
                    for (int t = 1; t <= V + 1; t++){
                        uint64_t c = (w >> (5 * t)) & 31ULL;
                        if (c){
                            if (maxTot < 0) maxTot = ab[t];
                            int lim = std::min(ab[t], maxTot - have);
                            if (lim <= 0) break;
                            if ((int)c > lim) c = (uint64_t)lim;
                            nw |= c << (5 * t);
                            have += (int)c;
                        }
                    }
                    bw = nw;
                }
            }
            uint64_t best0 = UINT64_MAX, best1 = UINT64_MAX;
            minPacked8(cards, masks, best0, best1);
            ck.a = best0; ck.b = best1; ck.c = b2; ck.e = b3 | thrBit;
            uint64_t h_cde = (!b2 && !b3) ? h_cde0 : mix(b2 ^ mix(ck.e ^ h_d));
            ck.h = mix(best0 ^ mix(best1 ^ h_cde));
            if (__builtin_expect(hdep < 0, 1)) ttPrefetch(ck);
            uint64_t h2_cde = (!b2 && !b3) ? h2_cde0 : hashH2Cde(b2, ck.e, childD);
            ck.h2 = wymix(best0 ^ 0x8EBC6AF09C88C6E3ULL, best1 ^ h2_cde);
        }
        if (__builtin_expect(hdep > 0, 0)){ toggleHorizonKey(ck, hdep - 1, q); ttPrefetch(ck); }
        m.keyIdx = (int8_t)nkeys;
        keyH[nkeys] = ck.h;
        keyOwner[nkeys++] = (uint8_t)k;
    }
    return nkeys;
}
static Val maxNode(int p, int pc, int v, int passes, Val lo, Val hi, bool firstOnly, Ctx &cx, int dead, int boundSide = 0, Val *ubOut = nullptr){
    (void)pc;
    const int q = 1 - p, col = 2 * p;
#ifdef PS_LSTAT
    uint64_t mt0 = __builtin_ia32_rdtsc();
#endif
    BB mvs = cx.el | (occ & cx.lt[v]);
    if (!mvs) return passes + 1 >= 2 ? 0 : -node(q, passes + 1, -hi, -lo, nullptr, true, dead);
    if ((cx.colTgt[col] & ~colBB[col]) & mvs) return ONE;                      /* immediate win */
    const uint8_t code = (uint8_t)(col * 16 + v);
    const int rem = ncard[0] + ncard[1];
    const bool dp = (hdep < 0) && ((dead & pmask(p)) == pmask(p));
    const bool dq = (hdep < 0) && ((dead & pmask(q)) == pmask(q));
    const Val initLb = dq ? (Val)0 : -ONE;
    const Val initUb = dp ? (Val)0 : ONE;
    const bool etc = !boundSide && ((USE_ETC && rem >= ETC_MIN && rem > NOSTORE) || (ORC && rem >= 2)) && !HYPER;
    static constexpr int MAX_NM = (B == 4 ? 32 : 64);
    SmallMove mi[MAX_NM];
    Key etcKeys[MAX_NM];
    uint64_t keyH[MAX_NM];
    uint8_t keyOwner[MAX_NM];
    int nm = 0, nkeys = 0;
    MSEC(0)
    BB mm = mvs;
    bool hadLoss = false;
    const bool hasThr = !dq && cx.thr && (cx.ti[0].all != 0);
    const Val fUnit = (cx.forkDeals && (unsigned)cx.forkDeals < std::size(pointUnit)) ? pointUnit[cx.forkDeals] : 0;
    if (!hasThr){
        const uint8_t defFin = cx.thr ? (uint8_t)99 : (uint8_t)255;
        while (mm){
            int i = ctz128(mm); mm &= mm - 1;
            BB bi = BIT[i];
            SmallMove &m = mi[nm++];
            m.ci = (uint8_t)i; m.keyIdx = -1; m.known = false; m.qFin = defFin; m.lb = initLb; m.ub = initUb; m.sc = 0;
            if (cx.forkMask & bi){
                int wins = cx.forkWins[i][v];
                if (wins){
                    Val flb = dq ? (fUnit ? (Val)wins * fUnit : scaledFloor(wins, cx.forkDeals))
                                 : (fUnit ? (Val)(2 * wins - cx.forkDeals) * fUnit : scaledFloor(2 * wins - cx.forkDeals, cx.forkDeals));
                    if (flb > m.lb) m.lb = flb;
                }
                if (m.lb >= m.ub){ m.lb = m.ub; m.known = true; continue; }
            }
            if (cx.oppForkUb && (cx.oppForkHave[v] & bi)){
                Val oub = cx.oppForkUb[v][i];
                if (oub < m.ub){
                    m.ub = oub;
                    if (m.lb >= m.ub){ m.lb = m.ub; m.known = true; continue; }
                }
            }
            if (cx.fiveForkLb && (cx.fiveForkHave[v] & bi)){
                Val flb = cx.fiveForkLb[v][i];
                if (flb > m.lb){
                    m.lb = flb;
                    if (m.lb >= m.ub){ m.lb = m.ub; m.known = true; continue; }
                }
            }
        }
    } else {
        const BB qstones = colBB[2 * q];
        const bool qGt2 = pop128(qstones) > 2;
        const bool omitLoss = (rem > NOORD) && !boundSide && !(frozenOrderFrom && hdep >= 0);
        const ThrInfo &t = cx.ti[0];
        const int qmin = cx.minq[0];
        if (omitLoss){
            BB notQ = ~qstones;
            BB autoLoss = 0;
            if (t.E) autoLoss |= cx.bbIn & notQ & ((t.E & (t.E - 1)) ? ~(BB)0 : ~t.E);
            if (t.r1 < qmin) autoLoss |= notQ & (((t.m1 & (t.m1 - 1)) || t.r2 < qmin) ? ~(BB)0 : ~t.m1);
            if (mm & autoLoss){ hadLoss = true; mm &= ~autoLoss; }
            if (!mm){ if (ubOut) *ubOut = -ONE; return -ONE; }
        }
        const Val qUnit = (unsigned)ncard[q] < std::size(pointUnit) ? pointUnit[ncard[q]] : 0;
        while (mm){
            int i = ctz128(mm); mm &= mm - 1;
            BB bi = BIT[i];
            int rm;
            if (bi & qstones){
                rm = getQRm(cx, i, qstones, qGt2);
                if ((cx.qRetakeMask & bi) && v < rm) rm = v;
            } else {
                BB effE = (t.E && !(bi & occ) && !(bi & cx.bbIn)) ? (t.E & compatible[i]) : t.E;
                if (effE & ~bi) rm = 0;
                else rm = (t.m1 & ~bi) ? t.r1 : t.r2;
                if ((t.all & bi) && v < rm) rm = v;
            }
            if (rm < qmin){
                if (omitLoss){ hadLoss = true; continue; }
                SmallMove &m = mi[nm++];
                m.lb = m.ub = -ONE; m.sc = 0; m.ci = (uint8_t)i; m.keyIdx = -1; m.known = true;
                continue;
            }
            int nw = rm < 99 ? cx.above[0][rm > V ? V + 1 : rm] : 0;
            SmallMove &m = mi[nm++];
            m.ci = (uint8_t)i; m.keyIdx = -1; m.known = false; m.qFin = (uint8_t)rm; m.lb = initLb; m.ub = initUb; m.sc = 0;
            if (USE_PTHR && nw){
                Val pub = dp ? (qUnit ? -(Val)nw * qUnit : -scaledFloor(nw, ncard[q]))
                             : (qUnit ? (Val)(ncard[q] - 2 * nw) * qUnit : -scaledFloor(2 * nw - ncard[q], ncard[q]));
                if (pub < m.ub) m.ub = pub;
                if (m.lb >= m.ub){ m.lb = m.ub; m.known = true; continue; }
            }
            if (cx.forkMask & bi){
                int wins = cx.forkWins[i][v];
                if (wins){
                    Val flb = dq ? (fUnit ? (Val)wins * fUnit : scaledFloor(wins, cx.forkDeals))
                                 : (fUnit ? (Val)(2 * wins - cx.forkDeals) * fUnit : scaledFloor(2 * wins - cx.forkDeals, cx.forkDeals));
                    if (flb > m.lb) m.lb = flb;
                }
                if (m.lb >= m.ub){ m.lb = m.ub; m.known = true; continue; }
            }
            if (cx.oppForkUb && (cx.oppForkHave[v] & bi)){
                Val oub = cx.oppForkUb[v][i];
                if (oub < m.ub){
                    m.ub = oub;
                    if (m.lb >= m.ub){ m.lb = m.ub; m.known = true; continue; }
                }
            }
            if (cx.fiveForkLb && (cx.fiveForkHave[v] & bi)){
                Val flb = cx.fiveForkLb[v][i];
                if (flb > m.lb){
                    m.lb = flb;
                    if (m.lb >= m.ub){ m.lb = m.ub; m.known = true; continue; }
                }
            }
        }
    }
    MSEC(1)
    if (nm == 0){ if (ubOut) *ubOut = -ONE; return -ONE; }
    ScoreRange *fixedArr = nullptr;
    if (__builtin_expect(frozenOrderFrom && !boundSide && hdep >= 0 && rem >= frozenOrderFrom, 0)){
        fixedArr = frozenFixedStack[frozenFixedDepth++];
        Val earlyRet = 0;
        if (applyFrozenOrder(p, q, passes, code, lo, hi, cx, mi, etcKeys, fixedArr, nm, nkeys, earlyRet)){
            --frozenFixedDepth;
            return earlyRet;
        }
    }
    if (__builtin_expect(boundSide != 0, 0)){
        Val lower = -ONE, upper = -ONE;
        for (int k = 0; k < nm; k++){ lower = std::max(lower, mi[k].lb); upper = std::max(upper, mi[k].ub); }
        return boundSide < 0 ? lower : upper;
    }
    Val guaranteed = lo, ceiling = -ONE;
    for (int k = 0; k < nm; k++){
        if (mi[k].lb > guaranteed) guaranteed = mi[k].lb;
        if (mi[k].ub > ceiling) ceiling = mi[k].ub;
    }
    if (ubOut && ceiling < *ubOut) *ubOut = ceiling;
    if (ceiling <= lo){ if (__builtin_expect(fixedArr != nullptr, 0)) --frozenFixedDepth; return ceiling; }
    if (guaranteed >= hi || guaranteed == ceiling){ if (__builtin_expect(fixedArr != nullptr, 0)) --frozenFixedDepth; return guaranteed; }
    if (etc && hdep != 0){
        nkeys = etcFillKeys(p, q, v, code, guaranteed, cx, mi, nm, etcKeys, keyH, keyOwner);
    }
    // Compute move ordering scores & deduplicate keys while prefetched TT buckets arrive from DRAM!
    if (nm > 1){
        const uint32_t *hrow = histRank ? histR[p][v] : hist[p];
        const bool doOrd = rem > NOORD;
        const int killer = cx.killerCell;
        for (int k = 0; k < nm; k++){
            SmallMove &m = mi[k];
            if (m.known && m.lb == -ONE) continue;
            uint32_t hv = hrow[m.ci];
            m.sc = (doOrd ? cellScore(cx, 0, m.ci) : 0) + (USE_HIST ? (int)(hv < 4095 ? hv : 4095) : 0) + (m.ci == killer ? 12000 : 0);
        }
    }
    if (nkeys > 1 && etc && hdep != 0){
        for (int j = 1; j < nkeys; j++){
            const uint64_t ch = keyH[j];
            for (int j0 = 0; j0 < j; j0++){
                if (keyH[j0] != ch) continue;
                SmallMove &o = mi[keyOwner[j0]];
                if (o.keyIdx < 0) continue;
                const Key &ck = etcKeys[j], &ok = etcKeys[j0];
                if (ok.h2 == ck.h2 && ok.a == ck.a && ok.b == ck.b && ok.c == ck.c && ok.d == ck.d && ok.e == ck.e){
                    SmallMove &m = mi[keyOwner[j]];
                    if (m.lb > o.lb) o.lb = m.lb;
                    if (m.ub < o.ub) o.ub = m.ub;
                    if (m.sc > o.sc) o.sc = m.sc;
                    if (o.lb >= o.ub){ o.lb = o.ub; o.known = true; }
                    m.keyIdx = -1; m.known = true; m.lb = m.ub = -ONE; m.sc = 0;
                    break;
                }
            }
        }
    }
    if (__builtin_expect((proofFile && hdep < 0 && rem >= proofRem) || (hasAnyIndex() && hdep < 0 && rem >= indexRem) || ORC != nullptr, 0)){
        applyMaxExternalBounds(p, passes, rem, etcKeys, keyOwner, mi, nkeys);
    }
    if (etc) for (int j = 0; j < nkeys; j++){
        SmallMove &m = mi[keyOwner[j]]; if (m.known || m.keyIdx < 0) continue;
        Val clb = -ONE, cub = ONE;
        if (ttBounds(etcKeys[j], clb, cub)){
            if (-cub > m.lb) m.lb = -cub;
            if (-clb < m.ub) m.ub = -clb;
            if (m.lb >= m.ub){ m.lb = m.ub; m.known = true; }
            if (m.lb == ONE && m.lb >= hi){ if (__builtin_expect(fixedArr != nullptr, 0)) --frozenFixedDepth; return ONE; }
        }
    }
    MSEC(2)
    MSEC(3)
    Val bestLb = -2 * ONE, bestUb = -2 * ONE;
    for (int k = 0; k < nm; k++){
        if (mi[k].lb > bestLb) bestLb = mi[k].lb;
        if (mi[k].ub > bestUb) bestUb = mi[k].ub;
    }
    if (ubOut && bestUb < *ubOut) *ubOut = bestUb;
    if (bestLb >= hi){ MST(rem, 7, 1); if (__builtin_expect(fixedArr != nullptr, 0)) --frozenFixedDepth; return bestLb; }
    if (bestUb <= lo){ if (__builtin_expect(fixedArr != nullptr, 0)) --frozenFixedDepth; return bestUb; }
    if (bestLb == bestUb){ if (__builtin_expect(fixedArr != nullptr, 0)) --frozenFixedDepth; return bestLb; }
    uint8_t ord[MAX_NM];
    ord[0] = 0;
    if (nm > 1){
        for (int i = 1; i < nm; i++){
            uint8_t t = (uint8_t)i; int j = i;
            const SmallMove &mt = mi[t];
            const __int128 tk = (__int128)mt.lb * 2 + mt.ub;
            while (j > 0){
                const SmallMove &mp = mi[ord[j - 1]];
                const __int128 pk = (__int128)mp.lb * 2 + mp.ub;
                bool before = (tk != pk) ? (tk > pk) : (mt.lb != mp.lb ? mt.lb > mp.lb : mt.sc > mp.sc);
                if (!before) break;
                ord[j] = ord[j - 1]; j--;
            }
            ord[j] = t;
        }
    }
    MST(rem, 0, 1); MST(rem, 1, pop128(mvs)); MST(rem, 2, nm); MST(rem, 6, firstOnly ? 1 : 0);
#ifdef PS_LSTAT
    { int kn = 0; for (int i = 0; i < nm; i++) kn += mi[i].known; MST(rem, 3, kn); }
#endif
    Val best = bestLb, a = std::max(lo, bestLb), skipUb = -2 * ONE;
    bool stoppedEarly = false;
    for (int k = 0; k < nm; k++){
        SmallMove &m = mi[ord[k]];
        Val r;
        if (m.known) continue;
        else if (m.ub <= a){ if (m.ub > skipUb) skipUb = m.ub; MST(rem, 4, 1); continue; }
        else {
            MST(rem, 5, 1);
            const BB mbi = BIT[m.ci];
            const bool wasOcc = (mbi & occ) != 0;
            const bool wasOwn = (mbi & colBB[2 * p]) != 0;
            const bool wasOpp = (mbi & colBB[2 * q]) != 0;
            Undo u; place(m.ci, code, u);
            int childDead = dead;
            bool childDp = dp, childDq = dq;
            if (USE_DEAD && hdep < 0 && rem <= 8){
                if (!childDp && !aliveCol(2 * p)){ childDead |= pmask(p); childDp = true; }
                if (!childDq && !aliveCol(2 * q)){ childDead |= pmask(q); childDq = true; }
                if (childDp && childDq){
                    unplace(m.ci, u);
                    r = m.lb = m.ub = 0; m.known = true;
                    if (r > best){ best = r; if (best > a) a = best; }
                    if (best >= hi){ cx.killerCell = (int8_t)m.ci; stoppedEarly = true; break; }
                    if (firstOnly){
                        if (ubOut){
                            Val remUb = std::max(best, skipUb);
                            for (int j = k + 1; j < nm; j++) if (mi[ord[j]].ub > remUb) remUb = mi[ord[j]].ub;
                            if (hadLoss && remUb < -ONE) remUb = -ONE;
                            if (remUb < *ubOut) *ubOut = remUb;
                        }
                        stoppedEarly = true; break;
                    }
                    continue;
                }
                if (childDp && 0 < m.ub) m.ub = 0;
                if (childDq && 0 > m.lb) m.lb = 0;
                if (m.ub <= a){
                    unplace(m.ci, u);
                    if (m.ub > skipUb) skipUb = m.ub;
                    MST(rem, 4, 1);
                    continue;
                }
                if (m.lb >= m.ub || m.lb >= hi){
                    unplace(m.ci, u);
                    r = m.lb; if (m.lb >= m.ub){ r = m.lb = m.ub; m.known = true; }
                    if (r > best){ best = r; if (best > a) a = best; }
                    if (best >= hi){ cx.killerCell = (int8_t)m.ci; stoppedEarly = true; break; }
                    if (firstOnly){
                        if (ubOut){
                            Val remUb = std::max(best, skipUb);
                            for (int j = k + 1; j < nm; j++) if (mi[ord[j]].ub > remUb) remUb = mi[ord[j]].ub;
                            if (hadLoss && remUb < -ONE) remUb = -ONE;
                            if (remUb < *ubOut) *ubOut = remUb;
                        }
                        stoppedEarly = true; break;
                    }
                    continue;
                }
            }
            Val childHi = hi, childLo = a;
            if (!childDq && lazyFork && rem >= lazyFork && hdep < 0 && ncard[q] >= 2 && ncard[p] >= 1 && nocc + 1 < B * B && !(cx.oppForkHave[v] & mbi)){
                BB after = wasOcc ? cx.el : emptyLegal();
                int fin = (m.qFin < 255) ? (int)m.qFin : threatMin(2 * q, after);
#ifdef PS_CHECK_RM
                {
                    BB chkEl = emptyLegal();
                    int chkFin = threatMin(2 * q, chkEl);
                    if (chkEl != after || chkFin != fin){
                        fprintf(stderr, "CHECK_RM MAX MISMATCH: ci=%d wasOcc=%d fin=%d chkFin=%d elEq=%d\n",
                                (int)m.ci, (int)wasOcc, fin, chkFin, (int)(chkEl == after));
                        std::abort();
                    }
                }
#endif
                if (useForkMoves){
                    preForkCtx.el = after;
                    preForkCtx.thr = 0;
                    preForkCtx.qRmHave = 0;
                    preForkCtx.qRetakeMask = 0;
                    preForkCtx.lt[0] = preForkCtx.lt[1] = 0;
                    for (int lk = 2; lk <= V + 1; lk++) preForkCtx.lt[lk] = preForkCtx.lt[lk - 1] | valBB[lk - 1];
                    preForkCtx.colTgt[2 * p] = wasOwn ? cx.colTgt[2 * p] : allTargets(colBB[2 * p]);
                    preForkCtx.colTgt[2 * q] = wasOpp ? allTargets(colBB[2 * q]) : cx.colTgt[2 * q];
                }
                Val qFloor = thirdTurnLower(q, after, fin, preForkByRank, useForkMoves ? &preForkCtx : nullptr, false, 99, 0, true, -a, childDp);
                if (cx.oppForkUb){
                    if (!(cx.oppForkHave[v] & mbi) || -qFloor < cx.oppForkUb[v][m.ci]){
                        cx.oppForkHave[v] |= mbi;
                        cx.oppForkUb[v][m.ci] = -qFloor;
                    }
                }
                if (-qFloor <= a){
                    unplace(m.ci, u);
                    if (-qFloor > skipUb) skipUb = -qFloor;
                    MST(rem, 4, 1);
                    continue;
                }
                if (-qFloor < m.ub) m.ub = -qFloor;
                if (m.lb >= m.ub){
                    unplace(m.ci, u);
                    r = m.lb = m.ub; m.known = true;
                    if (r > best){ best = r; if (best > a) a = best; }
                    if (best >= hi){ cx.killerCell = (int8_t)m.ci; stoppedEarly = true; break; }
                    if (firstOnly){
                        if (ubOut){
                            Val remUb = std::max(best, skipUb);
                            for (int j = k + 1; j < nm; j++) if (mi[ord[j]].ub > remUb) remUb = mi[ord[j]].ub;
                            if (hadLoss && remUb < -ONE) remUb = -ONE;
                            if (remUb < *ubOut) *ubOut = remUb;
                        }
                        stoppedEarly = true; break;
                    }
                    continue;
                }
                preForkValid = true; preForkSide = q; preForkRem = rem; preForkFloor = qFloor;
            }
            if (forkWindow){ childHi = std::min(hi, m.ub); childLo = std::max(a, m.lb); }
            const ScoreRange *fixed = nullptr;
            if (__builtin_expect(fixedArr != nullptr && m.keyIdx >= 0, 0)) fixed = &fixedArr[m.keyIdx];
            r = -node(q, 0, -childHi, -childLo, m.keyIdx >= 0 ? &etcKeys[m.keyIdx] : nullptr, !cx.thr, childDead, fixed);
            preForkValid = false;
            if (forkWindow) r = std::clamp(r, m.lb, m.ub);
            unplace(m.ci, u);
            if (__builtin_expect(aborted, 0)){ if (__builtin_expect(fixedArr != nullptr, 0)) --frozenFixedDepth; return 0; }
            if (__builtin_expect(cx.progressParent != nullptr, 0)){
                if (r >= childHi) m.lb = std::max(m.lb, r);
                else if (r <= a) m.ub = std::min(m.ub, r);
                else m.lb = m.ub = r;
                publishMaxProgress(cx, mi, nm);
            }
        }
        if (r > best){ best = r; if (best > a) a = best; }
        if (best >= hi){
            cx.killerCell = (int8_t)m.ci;
            if (USE_HIST && !m.known){
                uint32_t *row = histRank ? histR[p][v] : hist[p];
                uint32_t &h = row[m.ci]; h += (uint32_t)(rem * rem);
                if (__builtin_expect(histAge && h > 3800, 0)) ageHistRow(row);
                if (__builtin_expect(histMalus != 0, 0)) for (int j = 0; j < k; j++){
                    const SmallMove &e = mi[ord[j]]; if (!e.known){ uint32_t &g = row[e.ci]; g -= std::min(g, (uint32_t)(rem * histMalus)); } }
            }
            stoppedEarly = true;
            break;
        }
        if (firstOnly){
            if (ubOut){
                Val remUb = std::max(best, skipUb);
                if (r > remUb) remUb = r;
                for (int j = k + 1; j < nm; j++) if (mi[ord[j]].ub > remUb) remUb = mi[ord[j]].ub;
                if (hadLoss && remUb < -ONE) remUb = -ONE;
                if (remUb < *ubOut) *ubOut = remUb;
            }
            stoppedEarly = true;
            break;
        }
    }
    if (__builtin_expect(fixedArr != nullptr, 0)) --frozenFixedDepth;
    if (best <= lo && skipUb > best) best = skipUb;
    if (hadLoss && best < -ONE) best = -ONE;
    if (ubOut && !stoppedEarly){
        Val u = std::max(best, skipUb);
        if (hadLoss && u < -ONE) u = -ONE;
        if (u < *ubOut) *ubOut = u;
    }
    MSEC(4)
#ifdef PS_LSTAT
    msec[rem][5]++;
#endif
    return best;
}
#else
static Val maxNode(int p, int pc, int v, int passes, Val lo, Val hi, bool firstOnly, Ctx &cx, int dead,int boundSide=0){
    int q = 1 - p, col = 2 * p + pc;
#ifdef PS_LSTAT
    uint64_t mt0 = __builtin_ia32_rdtsc();
#endif
    BB mvs = cx.el | (occ & cx.lt[v]);
    if (!mvs) return passes + 1 >= 2 ? 0 : -node(q, passes + 1, -hi, -lo, nullptr, true, dead);
#ifdef PS_SMALL3_RANKS
    if ((cx.colTgt[col] & ~colBB[col]) & mvs) return ONE;                      /* immediate win */
#else
    if (threatCells(col) & mvs) return ONE;                                    /* immediate win */
#endif
    uint8_t code = (uint8_t)(col * 16 + v);
    int rem = ncard[0] + ncard[1];
    bool etc = !boundSide && ((USE_ETC && rem >= ETC_MIN && rem > NOSTORE) || (ORC && rem >= 2)) && !HYPER;
    MoveInfo mi[128]; int nm = 0;
#if !(defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO))
    bool useMoves = USE_PAIR_MOVES && hdep < 0;
    PairSide us{}, them{};
    if (useMoves){
        if (!cx.linesReady){
            for (int c = 0; c < 4; c++) cx.lines[c] = tightOptions(c);
            cx.linesReady = true;
        }
        us = pairSide(p,dead); them = pairSide(q,dead);
    }
#endif
    MSEC(0)
    BB mm = mvs;
#ifdef PS_SMALL3_TWO
    const int card=pc*4+v-1;
    if(cx.ranged[card])mm&=cx.survivors[card];
    if(cx.triplesReady && useColourGroups)mm=neutralRepresentatives(mm,cx.triples.live,cx.el);
#endif
#if !(defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO))
    if (useMoves && mergeNeutral){
        BB live = 0;
        for (int c = 0; c < 4; c++) if (!(dead & (1<<c))) live |= cx.lines[c].available;
#ifdef PS_CORRIDOR_CHECK
        if (mergeQuiet >= 2 && !inCorridorCheck && hdep < 0 && rem <= corridorCheckMax && bx1 - bx0 + 1 == B && by1 - by0 + 1 == B
            && !(live & allowedBox() & ~(cx.el | occ)) && pop128(mm & ~live & cx.el) > rem){               /* every neutral empty cell must have the same exact value */
            inCorridorCheck = true;
            Val first = 0; bool have = false;
            for (BB m = mm & ~live & cx.el; m; m &= m - 1){
                int i = ctz128(m); Undo cu; place(i,code,cu);
                Val ex = -node(q, 0, -ONE, ONE, nullptr, !cx.thr, dead);
                unplace(i,cu);
                if (!have){ first = ex; have = true; }
                else if (ex != first && !aborted) contradiction("quiet merge: two neutral empty cells with different exact values (first as lower, this as upper; card = cell)", p, passes, (long long)first, (long long)ex, i);
                corridorChecks++;
            }
            inCorridorCheck = false;
        }
#endif
        mm = neutralRepresentatives(mm,live,cx.el);
    }
#endif
    while (mm){
        int i = ctz128(mm); mm &= mm - 1;
        MoveInfo &m = mi[nm++];
        m.ci = i; m.dead = dead; m.unused=0; m.dump=0; m.known = false; m.haveKey = false; m.lb = -ONE; m.ub = ONE; m.sc = 0;
#ifdef PS_SMALL3_TWO
        if(cx.ranged[card]){
            m.unused=cx.rangeUnused[card][i];m.dump=cx.rangeDump[card][i];m.lb=cx.rangeLo[card][i];m.ub=cx.rangeHi[card][i];m.known=m.lb==m.ub;
            if(!m.known)m.sc=cellScore(cx,pc,i)+(USE_HIST?std::min(4095U,hist[p][i]):0);
            continue;
        }
#endif
        int nw = 0;
#ifdef PS_SMALL3_TWO
        int responseMin[2]={99,99};
#endif
        if (cx.thr){                                                           /* q's (partial) sure win after the move */
            bool qs = true;
            BB bi = BIT[i];
            int tcol = (bi & occ) ? top[i] >> 4 : -1;                          /* covered card's colour */
            BB allowNew = ~(BB)0;
            if (!(bi & occ) && !(bi & cx.bbIn)){                               /* new box: allowed region shrinks */
                int x = XOF[i], y = YOF[i];
                int nx0 = x < bx0 ? x : bx0, nx1 = x > bx1 ? x : bx1, ny0 = y < by0 ? y : by0, ny1 = y > by1 ? y : by1;
                int xl = nx1 - B + 1, xh = nx0 + B - 1, yl = ny1 - B + 1, yh = ny0 + B - 1;
                if (xl < 0) xl = 0; if (yl < 0) yl = 0; if (xh > G - 1) xh = G - 1; if (yh > G - 1) yh = G - 1;
                allowNew = XR[xl][xh] & YR[yl][yh];
            }
            for (int qc = 0; qc < C; qc++){
                if (cx.minq[qc] == 99) continue;
                const ThrInfo &t = cx.ti[qc];
                int rm;
                if (tcol == 2 * q + qc){                                       /* covering q's card of this colour: lines may break */
                    BB tt = threatCellsWithout(tcol, i);
                    rm = (tt & cx.el) ? 0 : minVal(tt & occ & ~bi);
                } else {
                    if (t.E & allowNew & ~bi) rm = 0;
                    else rm = (t.m1 & ~bi) ? t.r1 : t.r2;
                    if ((t.all & bi) && v < rm) rm = v;
                }
#ifdef PS_SMALL3_TWO
                responseMin[qc]=rm;
#endif
                if (rm >= cx.minq[qc]) qs = false;
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
                if (rm < 99) nw += cx.above[qc][rm > V ? V + 1 : rm];
#else
                if (rm < 99) nw += cx.above[qc][rm > 16 ? 16 : rm];
#endif
            }
            if (qs){ m.known = true; m.lb = m.ub = -ONE; continue; }
        }
        { uint32_t hv = histRank ? histR[p][v][i] : hist[p][i];
          m.sc = (rem > NOORD ? cellScore(cx, pc, i) : 0) + (USE_HIST ? (int)(hv < 4095 ? hv : 4095) : 0); }
        if (USE_PTHR && nw){ m.ub = scaledFloor(ncard[q]-2*nw,ncard[q]); }
#ifdef PS_SMALL3_RANKS
        if(cx.forkMask & BIT[i]){
            int wins=cx.forkWins[i][v];
            if(wins)m.lb=scaledFloor(2*wins-cx.forkDeals,cx.forkDeals);
            if(m.lb==m.ub){m.known=true;continue;}
        }
#endif
#ifdef PS_SMALL3_TWO
        if(cx.triplesReady){
            auto us=cx.triples.side[p],them=cx.triples.side[q];
            us.hand[pc]^=1<<(v-1);
            us.bag-=bagCode[1<<(v-1)];
            us.family[pc]=placedFamily(cx.triples,col,v-1,i);
            if(top[i]){
                int old=top[i]>>4, bit=1<<((top[i]&15)-1);
                ((old>>1)==p?us:them).family[old&1]&=bit;
            }
            if(ignoreSpent || useDominance){
                for(int z=0;z<2;z++){
                    int a=us.family[z],b=them.family[z];
                    m.unused|=(a==0?15:(a&(a-1))?0:a)<<(4*(2*p+z));
                    m.unused|=(b==0?15:(b&(b-1))?0:b)<<(4*(2*q+z));
                }
            }
            if(poolOutside && hdep<0){
                int spent=1<<(v-1),family=us.family[pc];
                BB live=cx.triples.area[col][family&spent] | (through3[i]&cx.triples.area[col][family&~spent]);
                live|=cx.triples.area[col^1][us.family[pc^1]];
                live|=cx.triples.area[2*q][them.family[0]]|cx.triples.area[2*q+1][them.family[1]];
                m.dump=(occ|BIT[i])&~live;
            }
            auto a=choiceBound(us.hand[0],us.hand[1],them.bag,us.family[0],us.family[1],us.choices,1);
            auto b=choiceBound(them.hand[0],them.hand[1],us.bag,them.family[0],them.family[1],them.choices,0);
            m.lb=std::max(m.lb,-(Val)b);
            m.ub=std::min(m.ub,(Val)a);
            // Immediate losses are disjoint from every later friendly win.
            if(nw)m.ub=std::min(m.ub,(Val)a-(Val)nw*ONE/ncard[q]);
            if(useColourForks && cx.thr && ncard[p] && rem>=tacticalFrom && m.lb<m.ub){
                // An immediate finish takes precedence over a later cover.
                // On every other chance branch follow the abstract defence,
                // taking a winning friendly finish whenever one is available.
                Undo u;place(i,code,u);
                BB empty=emptyLegal();
                FinishGeometry geometry;
                for(int z=0;z<2;z++){
                    us.family[z]=updateFinishes(cx.triples,2*p+z,us.family[z],col,v,i,empty,geometry);
                    them.family[z]=updateFinishes(cx.triples,2*q+z,them.family[z],col,v,i,empty,geometry);
                }
                if(useColourRace && nocc+ncard[0]+ncard[1]<=16){
                    Val low=raceFloor(p,q,us,them,geometry),upper=-raceFloor(q,q,them,us,geometry);
                    m.lb=std::max(m.lb,low);m.ub=std::min(m.ub,upper);
                }
                Val replyCap[5];replyAttackCaps(p,us,them,empty,geometry,replyCap);
                if(ncard[p]+ncard[q]>=raceFrom && m.lb<m.ub && nocc+ncard[p]+ncard[q]<=16){
                    m.ub=committedCap(p,q,us,them,geometry,empty,m.ub,cx.triples);
                    m.lb=-committedCap(q,q,them,us,geometry,empty,-m.lb,cx.triples);
                }
                int wins[5];ReplyUtility scores;replyWins(p,empty,wins,cx.triples,us,them,scores);
                unplace(i,u);
                Val sumLo=0,sumHi=0;
                int n=ncard[p],opp=ncard[q];
                for(int d=0;d<2;d++)for(int hand=them.hand[d];hand;hand&=hand-1){
                    int bit=hand&-hand,t=lowestV(bit);
                    if(t>responseMin[d]){sumLo-=ONE;sumHi-=ONE;continue;}
                    Val immediate=ONE/n*wins[t];
                    Val lose=scores.fallback[d][t];
                    sumLo+=useReplyUtility?scores.floor[d][t]:immediate-std::min(lose,ONE-immediate);
                    sumHi+=replyCap[t];
                }
                m.lb=std::max(m.lb,fdiv(sumLo,opp));m.ub=std::min(m.ub,cdiv(sumHi,opp));
            }
            if(m.lb==m.ub){m.known=true;continue;}
        }
#endif
#if !(defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO))
        if (useMoves){
            int status[4];
            BB bit = BIT[i];
            for (int c = 0; c < 4; c++){
                const LineOptions &o = cx.lines[c];
                if ((dead >> c & 1) || !vmk[c] || !o.count || (colBB[c] & bit))
                    status[c] = SPOILED;
                else if (c == col)
                    status[c] = !(o.available & bit) ? SPOILED : (o.multiple & bit) ? LIVE : GUARDED;
                else if ((o.required & bit) && !(vmk[c] >> v))
                    status[c] = SPOILED; // compulsory cell permanently blocked
                else
                    status[c] = o.count == 1 ? GUARDED : LIVE;
            }
            if (USE_NEUTRAL) for (int c = 0; c < 4; c++)
                if (status[c] == SPOILED) m.dead |= 1<<c;
            int ownStatus = status[2*p] + 3*status[2*p+1], oppStatus = status[2*q] + 3*status[2*q+1];
            m.lb = -pairEntry(them.a,them.b,us.bag).attack[oppStatus];
            m.ub = std::min(m.ub, pairEntry(us.a,us.b,them.bag).defend[ownStatus]);
            if (m.lb == m.ub){ m.known = true; continue; }
        }
#endif
    }
    MSEC(1)
#ifdef PS_SMALL3_TWO
    if(useDominance && hdep<0 && cx.triplesReady && !cx.ranged[card] && nocc+rem+1<=16){
        int mine=(vmk[2*p]|vmk[2*p+1])&((1<<v)-1);
        int theirs=(vmk[2*q]|vmk[2*q+1])&((1<<v)-1);
        BB area=allowedBox(),access=cx.el|occ,discard=0;
        auto useful=[](const MoveInfo &m,int c,int r){return !(m.unused&(1U<<(4*c+r-1)));};
        LiveWindows windows[25];BB computed=0;
        auto readWindows=[&](int idx)->const LiveWindows &{
            int i=mi[idx].ci;
            if(!(computed&BIT[i])){
                Undo u;place(i,code,u);liveWindows(windows[idx]);unplace(i,u);computed|=BIT[i];
            }
            return windows[idx];
        };
        for(int k=0;k<nm;k++){
            auto &b=mi[k];int j=b.ci,old=top[j];
            if(b.known)continue;
            bool discardable=!(theirs>>(old&15)) && ((old && old>>4==col) || !useful(b,col,v));
            if(!discardable && !swapDominance)continue;
            BB box=area&compatible[j],reachable=(access|NB8[j])&box;
            for(int t=0;t<nm;t++){
                auto &a=mi[t];int i=a.ci,previous=top[i];
                if(k==t || (discard&BIT[i]) || a.ub<b.lb)continue;
                if((area&compatible[i])!=box || ((access|NB8[i])&box)!=reachable)continue;
                bool copy=discardable && !(mine>>(previous&15)) &&
                    !(previous && previous>>5==p && previous>>4!=col && useful(b,previous>>4,previous&15)) &&
                    !(old && old>>5==q && useful(a,old>>4,old&15));
                if(!copy){
                    if(!swapDominance)continue;
                    int va=old&15,vb=previous&15;
                    int between=((1<<va)-1)^((1<<vb)-1);
                    int hand=va>vb?(vmk[2*p]|vmk[2*p+1]):(vmk[2*q]|vmk[2*q+1]);
                    if(between&hand)continue;
                    bool sameColour=old && previous && (old>>4)==(previous>>4);
                    if(!sameColour && previous && previous>>5==p && useful(b,previous>>4,vb))continue;
                    if(!sameColour && old && old>>5==q && useful(a,old>>4,va))continue;
                    const auto &wb=readWindows(k),&wa=readWindows(t);
                    BB broken=0;
                    for(int d=0;d<4;d++)broken|=brokenLines[i][j][d]&(wb.side[p][d]|wa.side[q][d]);
                    if(broken)continue;
                }
                // Friendly placements legal after B stay legal after A.
                // Enemy placements legal after A stay legal after B. Any
                // colour lost in that coupling cannot occur in a winning line.
                discard|=BIT[j];
                if(dominanceAudit && audited<1000 && rem<=5){
                    ++audited;
                    for(int cell:{i,j}){
                        Undo u;placeLight(cell,code,u);
                        fprintf(dominanceAudit,"%d 0 %d",q,nocc);
                        for(BB o=occ;o;o&=o-1){
                            int l=ctz128(o);
                            fprintf(dominanceAudit," %d %d %d %d",XOF[l]-CEN,YOF[l]-CEN,top[l]>>4,top[l]&15);
                        }
                        for(int c=0;c<4;c++)for(int r=1;r<=4;r++)fprintf(dominanceAudit," %d",cnt[c][r]);
                        fputc('\n',dominanceAudit);unplaceLight(cell,u);
                    }
                }
                break;
            }
        }
        if(discard){
            int kept=0;
            for(int k=0;k<nm;k++)if(!(discard&BIT[mi[k].ci])){
                if(kept!=k)mi[kept]=mi[k];
                ++kept;
            }
            nm=kept;
        }
    }
#endif
#ifdef PS_SMALL3_TWO
    if(!frozenBounds.empty() && hdep>=0 && rem>=frozenMin && cx.triplesReady && !cx.ranged[card]){
        // A fixed snapshot supplies a guaranteed fallback for each move.
        // Its contents and the resulting restricted policy stay fixed for
        // the lifetime of this finite-horizon transposition table.
        bool raw=rawPolicyKey;rawPolicyKey=false;
        for(int k=0;k<nm;k++){
            auto &m=mi[k];if(m.known)continue;
            Undo u;placeLight(m.ci,code,u);
            auto use=[&](unsigned ignore){
                Key key;makeKey(q,0,key,0,0,ignore);
                auto found=frozenBounds.find(key);
                if(found==frozenBounds.end())return;
                m.lb=std::max(m.lb,-found->second.hi);m.ub=std::min(m.ub,-found->second.lo);
            };
            use(0);if(m.unused)use(m.unused);
            unplaceLight(m.ci,u);
            if(m.lb>m.ub && !aborted)contradiction("move bounds (position before the move)",p,passes,(long long)m.lb,(long long)m.ub,m.ci);
            m.known=m.lb==m.ub;
        }
        rawPolicyKey=raw;
    }
    if(policyWidth && hdep>=0 && LEAFC && (p==LEAFR?LEAFC:-LEAFC)<0 &&
       rem>=policyFrom && cx.triplesReady && !cx.ranged[card] && !boundSide /* fresh noncached move list */){
        int choices[128],count=0;
        for(int k=0;k<nm;k++)if(!mi[k].known)choices[count++]=k;
        if(count>policyWidth){
            for(int t=0;t<count;t++){
                auto &m=mi[choices[t]];
                Undo u;placeLight(m.ci,code,u);makeKey(q,0,m.key);unplaceLight(m.ci,u);
            }
            std::sort(choices,choices+count,[&](int a,int b){
                auto &x=mi[a],&y=mi[b];
                Val sx=2*x.lb+x.ub,sy=2*y.lb+y.ub;
                if(sx!=sy)return sx>sy;
                if(x.sc!=y.sc)return x.sc>y.sc;
                return x.key.h<y.key.h;
            });
            for(int t=policyWidth;t<count;t++){
                auto &m=mi[choices[t]];m.ub=m.lb;m.known=true;
            }
        }
    }
#endif
#ifdef PS_SMALL3_TWO
    if(boundSide==2 && cx.triplesReady && !inLook && hdep<0 && rem>=earlyKeys){
        Val leader=-ONE;
        for(int k=0;k<nm;k++)leader=std::max(leader,mi[k].lb);
        for(int k=0;k<nm;k++){
            auto &m=mi[k];if(m.known || m.ub<=leader)continue;
            Undo u;placeLight(m.ci,code,u);
            makeKey(q,0,m.key,0,0,ignoreSpent?m.unused:0,0,m.dump);unplaceLight(m.ci,u);
            m.haveKey=true;ttPrefetch(m.key);
        }
        for(int k=0;k<nm;k++){
            auto &m=mi[k];if(!m.haveKey)continue;
            Val lower=-ONE,upper=ONE;
            if(ttBounds(m.key,lower,upper)){
                m.lb=std::max(m.lb,-upper);m.ub=std::min(m.ub,-lower);
            }
        }
        if(proofFile && rem>=proofRem){
            std::shared_lock<std::shared_mutex> lock(proofMutex);
            for(int k=0;k<nm;k++){
                auto &m=mi[k];if(!m.haveKey)continue;
                auto r=knownProof(m.key);
                m.lb=std::max(m.lb,-r.hi);m.ub=std::min(m.ub,-r.lo);
            }
        }
        if(rem>=lookFrom && lookMoves){
            BB tried=0;
            for(int trial=0;trial<lookMoves;trial++){
                int best=-1;Val score=-5*ONE;
                for(int k=0;k<nm;k++){
                    auto &m=mi[k];leader=std::max(leader,m.lb);
                    if((tried&BIT[m.ci]) || !m.haveKey || m.lb==m.ub || m.ub<=leader)continue;
                    Val potential=m.ub+m.lb;
                    if(potential>score){score=potential;best=k;}
                }
                if(best<0)break;
                auto &m=mi[best];tried|=BIT[m.ci];
                Undo u;place(m.ci,code,u);inLook=true;
                auto r=localRange(q,m.dead);inLook=false;unplace(m.ci,u);
                m.lb=std::max(m.lb,-r.hi);m.ub=std::min(m.ub,-r.lo);
                if(m.lb>m.ub && !aborted)contradiction("move bounds (position before the move)",p,passes,(long long)m.lb,(long long)m.ub,m.ci);
                ttStore(m.key,LOWER,-m.ub,rem);ttStore(m.key,UPPER,-m.lb,rem);
            }
        }
    }
#endif
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    if(frozenOrderFrom && !boundSide && hdep>=0 && rem>=frozenOrderFrom){
        // node() intersects each continuation with this same fixed interval.
        // Look at the eligible replies before searching the first one.
        bool restrict=frozenPolicyWidth && LEAFC && (p==LEAFR?LEAFC:-LEAFC)<0;
        bool cap=frozenCeilingWidth && LEAFC && (p==LEAFR?LEAFC:-LEAFC)>0;
        Val bestLo=lo;
        for(int k=0;k<nm;k++)bestLo=std::max(bestLo,mi[k].lb);
        for(int k=0;k<nm;k++){
            auto &m=mi[k];
            if(m.known || (!restrict && !cap && m.ub<=bestLo))continue;
            Undo u;placeLight(m.ci,code,u);makeKey(q,0,m.key);unplaceLight(m.ci,u);
            auto r=fixedProof(m.key);
            m.haveKey=true;m.fixed=r;
            m.lb=std::max(m.lb,-r.hi);m.ub=std::min(m.ub,-r.lo);
            if(m.lb>m.ub && !aborted)contradiction("move bounds (position before the move)",p,passes,(long long)m.lb,(long long)m.ub,m.ci);
            if(m.lb>=hi)return m.lb;
            bestLo=std::max(bestLo,m.lb);m.known=m.lb==m.ub;
        }
        if(cap){
            Val bounds[128];int n=0;
            for(int k=0;k<nm;k++)if(!mi[k].known)bounds[n++]=mi[k].ub;
            if(n>frozenCeilingWidth){
                auto cutoff=bounds+frozenCeilingWidth-1;
                std::nth_element(bounds,cutoff,bounds+n,std::greater<Val>());
                // Award the optimistic seat its certified ceiling on every
                // omitted move. Keep every move tied at the cutoff.
                for(int k=0;k<nm;k++)if(mi[k].ub<*cutoff){
                    mi[k].lb=mi[k].ub;mi[k].known=true;
                }
            }
        }else if(restrict){
            int choices[128],n=0;
            for(int k=0;k<nm;k++)if(!mi[k].known)choices[n++]=k;
            if(n>frozenPolicyWidth){
                // Only this seat loses the unresolved continuations. A move
                // left at its guaranteed floor still gives a valid fallback.
                // Rank moves independently of the window and search history.
                auto better=[&](int a,int b){
                    auto &x=mi[a],&y=mi[b];
                    Val sx=2*x.lb+x.ub,sy=2*y.lb+y.ub;
                    if(sx!=sy)return sx>sy;
                    int gx=cellScore(cx,pc,x.ci),gy=cellScore(cx,pc,y.ci);
                    if(gx!=gy)return gx>gy;
                    return std::tie(x.key.a,x.key.b,x.key.c,x.key.e,x.key.d)<
                           std::tie(y.key.a,y.key.b,y.key.c,y.key.e,y.key.d);
                };
                std::nth_element(choices,choices+frozenPolicyWidth,choices+n,better);
                for(int i=frozenPolicyWidth;i<n;i++){
                    auto &m=mi[choices[i]];m.ub=m.lb;m.known=true;
                }
            }
        }
    }
#endif
    if(boundSide){
        Val lower=-ONE,upper=-ONE;
#ifdef PS_SMALL3_TWO
        if(boundSide==2)cx.survivors[card]=0;
#endif
        for(int k=0;k<nm;k++){
            const auto &m=mi[k];lower=std::max(lower,m.lb);upper=std::max(upper,m.ub);
#ifdef PS_SMALL3_TWO
            if(boundSide==2){
                cx.survivors[card]|=BIT[m.ci];cx.rangeUnused[card][m.ci]=m.unused;cx.rangeDump[card][m.ci]=m.dump;cx.rangeLo[card][m.ci]=(int64_t)m.lb;cx.rangeHi[card][m.ci]=(int64_t)m.ub;
            }
#endif
        }
#ifdef PS_SMALL3_TWO
        if(boundSide==2){cx.rangeBestHi=(int64_t)upper;cx.ranged[card]=true;return lower;}
#endif
        return boundSide<0?lower:upper;
    }
    Val guaranteed=lo,ceiling=-ONE;
    for(int k=0;k<nm;k++){guaranteed=std::max(guaranteed,mi[k].lb);ceiling=std::max(ceiling,mi[k].ub);}
    if(ceiling<=lo)return ceiling;
    if(guaranteed>=hi || guaranteed==ceiling)return guaranteed;
    if(etc && hdep!=0){
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
        bool keyPrep = false;
        const uint8_t *rk = nullptr;
        uint64_t childD = 0, h_d = 0, h_cde0 = 0, thrBit = 0;
        uint64_t baseB2 = 0, baseB3 = 0, newAdd3 = 0;
        uint64_t baseFull0 = 0, baseFull1 = 0;
        unsigned baseDumps = 0;
        __m128i baseCards = _mm_setzero_si128(), newCardVec = _mm_setzero_si128();
        const uint8_t (*baseMasks)[16] = nullptr;
        for(int k=0;k<nm;k++){
            auto &m=mi[k];if(m.known || m.ub<=guaranteed)continue;
            int i=m.ci;
            if (!keyPrep){
                keyPrep = true;
                int mask = vmk[0] | vmk[2];
                bool thr = thresholdKey();
                rk = thr ? thresholds[mask] : rankCodes[mask];
                childD = (uint64_t)deckCodes[mask][handCode[2*q]] | ((uint64_t)deckCodes[mask][handCode[2*p]] << 30);
                h_d = mix(childD);
                thrBit = thr ? (1ULL << 63) : 0;
                h_cde0 = mix(mix(thrBit ^ h_d));
                if (fullKeys && nocc >= 15){
                    for (int t = 0; t < 16; t++){
                        int card = torus[t];
                        if (!card) continue;
                        int rc = rk[card & 15];
                        if (rc > 15) std::abort();
                        if (((card >> 5) & 1) ^ q) baseFull1 += 1ULL << (4 * rc);
                        else baseFull0 += 1ULL << (4 * rc);
                    }
                }
                __m128i raw = _mm_load_si128((const __m128i*)torus);
                __m128i rkVec = _mm_load_si128((const __m128i*)rk);
                __m128i ranks = _mm_shuffle_epi8(rkVec, _mm_and_si128(raw, _mm_set1_epi8(15)));
                __m128i owner = _mm_slli_epi16(_mm_and_si128(raw, _mm_set1_epi8(32)), 1);
                if (q) owner = _mm_xor_si128(owner, _mm_andnot_si128(_mm_cmpeq_epi8(raw, _mm_setzero_si128()), _mm_set1_epi8(64)));
                uint8_t newCardByte = (uint8_t)(64 | rk[v]);
                if (poolPermanent && thr){
                    int hi0 = vmk[0] ? 32 - __builtin_clz(vmk[0]) : 0;
                    int hi2 = vmk[2] ? 32 - __builtin_clz(vmk[2]) : 0;
                    __m128i heights = _mm_and_si128(raw, _mm_set1_epi8(15));
                    __m128i side = _mm_cmpeq_epi8(_mm_and_si128(raw, _mm_set1_epi8(32)), _mm_set1_epi8(32));
                    __m128i va = _mm_set1_epi8((char)hi0), vb = _mm_set1_epi8((char)hi2);
                    __m128i opp = _mm_blendv_epi8(vb, va, side), own = _mm_blendv_epi8(va, vb, side);
                    __m128i perm = _mm_andnot_si128(_mm_cmpgt_epi8(opp, heights), _mm_cmpgt_epi8(heights, _mm_setzero_si128()));
                    ranks = _mm_blendv_epi8(ranks, _mm_set1_epi8(15), perm);
                    baseDumps = (unsigned)_mm_movemask_epi8(_mm_and_si128(perm, _mm_cmpgt_epi8(own, heights)));
                    unsigned d = baseDumps;
                    while (d){
                        int ti = __builtin_ctz(d); d &= d - 1;
                        int card = torus[ti], rel = (card >> 5) ^ q;
                        if (rel) baseB3 += 1ULL << (5 * rk[card & 15]);
                        else baseB2 += 1ULL << (5 * rk[card & 15]);
                    }
                    int myOpp = p ? hi0 : hi2, myOwn = p ? hi2 : hi0;
                    if (v >= myOpp){
                        newCardByte = (uint8_t)(64 | 15);
                        if (myOwn > v) newAdd3 = 1ULL << (5 * rk[v]);
                    }
                }
                baseCards = _mm_or_si128(ranks, owner);
                newCardVec = _mm_set1_epi8((char)newCardByte);
                if (nocc) baseMasks = shuffles[bx1-bx0][by1-by0][4*(bx0&3)+(by0&3)];
            }
            m.key.neutral = 0;
            m.key.d = childD;
            uint8_t oldCard = top[i];
#if !defined(PS_VERIFY_PAIRS)
            if (fullKeys && nocc + (!oldCard) == 16){
                uint64_t a = baseFull0, b = baseFull1;
                if (oldCard){
                    int oc = rk[oldCard & 15];
                    if (((oldCard >> 5) & 1) ^ q) b -= 1ULL << (4 * oc);
                    else a -= 1ULL << (4 * oc);
                }
                int nc = rk[v];
                if (nc > 15) std::abort();
                b += 1ULL << (4 * nc);
                m.key.a = a; m.key.b = b; m.key.c = 0; m.key.e = (1ULL << 62) | thrBit;
                m.key.h = mix(a ^ mix(b ^ mix(mix(m.key.e ^ h_d))));
                m.key.h2 = wymix(a ^ 0x8EBC6AF09C88C6E3ULL, b ^ hashH2Cde(0, m.key.e, childD));
            } else
#endif
            {
                int tidx = TORUS_IDX[i];
#if defined(__AVX512BW__) && defined(__AVX512VL__)
                __m128i cards = _mm_mask_blend_epi8((__mmask16)(1U << tidx), baseCards, newCardVec);
#else
                alignas(16) uint8_t tmp[16];
                _mm_store_si128((__m128i*)tmp, baseCards);
                tmp[tidx] = (uint8_t)_mm_cvtsi128_si32(newCardVec);
                __m128i cards = _mm_load_si128((const __m128i*)tmp);
#endif
                const uint8_t (*masks)[16];
                if (BIT[i] & cx.bbIn){
                    masks = baseMasks;
                } else {
                    int x = XOF[i], y = YOF[i];
                    int nx0 = nocc ? (x < bx0 ? x : bx0) : x;
                    int nx1 = nocc ? (x > bx1 ? x : bx1) : x;
                    int ny0 = nocc ? (y < by0 ? y : by0) : y;
                    int ny1 = nocc ? (y > by1 ? y : by1) : y;
                    masks = shuffles[nx1-nx0][ny1-ny0][4*(nx0&3)+(ny0&3)];
                }
                uint64_t best0 = UINT64_MAX, best1 = UINT64_MAX;
                minPacked8(cards, masks, best0, best1);
                uint64_t b2 = baseB2, b3 = baseB3 + newAdd3;
                if (baseDumps & (1U << tidx)){
                    if ((oldCard >> 5) ^ q) b3 -= 1ULL << (5 * rk[oldCard & 15]);
                    else b2 -= 1ULL << (5 * rk[oldCard & 15]);
                }
                m.key.a = best0; m.key.b = best1; m.key.c = b2; m.key.e = b3 | thrBit;
                uint64_t h_cde = (!b2 && !b3) ? h_cde0 : mix(b2 ^ mix(m.key.e ^ h_d));
                m.key.h = mix(best0 ^ mix(best1 ^ h_cde));
                m.key.h2 = wymix(best0 ^ 0x8EBC6AF09C88C6E3ULL, best1 ^ hashH2Cde(b2, m.key.e, childD));
            }
            m.haveKey=true;
            if(hdep>0)toggleHorizonKey(m.key,hdep-1,q);
            // Exact duplicate-key deduplication: identical canonical child states have identical values.
            bool dup=false;
            for(int j=0;j<k;j++){
                auto &o=mi[j];
                if(o.haveKey && o.key.h==m.key.h && o.key.h2==m.key.h2 &&
                   o.key.a==m.key.a && o.key.b==m.key.b && o.key.c==m.key.c && o.key.d==m.key.d && o.key.e==m.key.e){
                    if(m.lb>o.lb)o.lb=m.lb; if(m.ub<o.ub)o.ub=m.ub; if(m.sc>o.sc)o.sc=m.sc;
                    if(o.lb>=o.ub){o.lb=o.ub;o.known=true;}
                    dup=true;break;
                }
            }
            if(dup){ m.haveKey=false; m.known=true; m.lb=m.ub=-ONE; continue; }
            ttPrefetch(m.key);
        }
#else
        for(int k=0;k<nm;k++){
            auto &m=mi[k];if(m.known || m.ub<=guaranteed)continue;
            int i=m.ci;
            unsigned ignore=m.unused;
#ifdef PS_SMALL3_TWO
            if(!ignoreSpent)ignore=0;
#endif
            Undo u;placeLight(i,code,u);makeKey(q,0,m.key,0,useMoves && USE_NEUTRAL?m.dead:0,ignore,0,m.dump);
            m.haveKey=true;unplaceLight(i,u);
            if(hdep>0)toggleHorizonKey(m.key,hdep-1,q);
            // Exact duplicate-key deduplication: identical canonical child states have identical values.
            bool dup=false;
            for(int j=0;j<k;j++){
                auto &o=mi[j];
                if(o.haveKey && o.key.h==m.key.h && o.key.h2==m.key.h2 &&
                   o.key.a==m.key.a && o.key.b==m.key.b && o.key.c==m.key.c && o.key.d==m.key.d && o.key.e==m.key.e){
                    if(m.lb>o.lb)o.lb=m.lb; if(m.ub<o.ub)o.ub=m.ub; if(m.sc>o.sc)o.sc=m.sc;
                    if(o.lb>=o.ub){o.lb=o.ub;o.known=true;}
                    dup=true;break;
                }
            }
            if(dup){ m.haveKey=false; m.known=true; m.lb=m.ub=-ONE; continue; }
            ttPrefetch(m.key);
        }
#endif
    }
    if (proofFile && hdep<0 && rem>=proofRem && (C==1 || !USE_PAIR_CAP)){
        std::shared_lock<std::shared_mutex> guard(proofMutex);
        for(int k=0;k<nm;k++){
            MoveInfo &m=mi[k];
            if(!m.haveKey || m.known)continue;
            auto r=knownProof(m.key);
            m.lb=std::max(m.lb,-r.hi);m.ub=std::min(m.ub,-r.lo);
            if(m.lb>m.ub && !aborted)contradiction("move bounds (position before the move)",p,passes,(long long)m.lb,(long long)m.ub,m.ci);
            m.known=m.lb==m.ub;
        }
    } else if (hasAnyIndex() && hdep<0 && rem>=indexRem && (C==1 || !USE_PAIR_CAP)){
        for(int k=0;k<nm;k++){
            MoveInfo &m=mi[k];
            if(!m.haveKey || m.known || m.key.e)continue;
            auto r=readAnyIndex(m.key);
            m.lb=std::max(m.lb,-r.hi);m.ub=std::min(m.ub,-r.lo);
            if(m.lb>m.ub && !aborted)contradiction("move bounds (position before the move)",p,passes,(long long)m.lb,(long long)m.ub,m.ci);
            m.known=m.lb==m.ub;
        }
    }
    if (ORC) for (int k = 0; k < nm; k++){                    /* oracle ordering: exact child values of a previous solve */
        MoveInfo &m = mi[k]; if (m.known || !m.haveKey) continue;
        Val clb = -ONE, cub = ONE;
        if (orcBounds(m.key, clb, cub)) m.sc = (int)((double)(-(clb + cub) / 2) / (double)ONE * 1e6) + 2000000;
        else m.sc = 0;
    }
    if (etc) for (int k = 0; k < nm; k++){
        MoveInfo &m = mi[k]; if (m.known || !m.haveKey) continue;
        Val clb = -ONE, cub = ONE;
        if (ttBounds(m.key, clb, cub)){ if (-cub > m.lb) m.lb = -cub; if (-clb < m.ub) m.ub = -clb; if (m.lb >= m.ub){ m.lb = m.ub; m.known = true; } }
    }
    MSEC(2)
#ifdef PS_CORRIDOR_FFI
    if (corridorLimit && hdep < 0 && rem >= corridorMoveMin){
        Val guaranteed = lo;
        for (int k = 0; k < nm; k++) guaranteed = std::max(guaranteed,mi[k].lb);
#ifdef PS_LSTAT
        Val seenLo[128], seenHi[128]; int nseen = 0, nq = 0, ncached = 0, nopen = 0;
        for (int k = 0; k < nm; k++) nopen += !mi[k].known;
#endif
        for (int k = 0; k < nm && guaranteed < hi; k++){
            MoveInfo &m = mi[k];
            if (m.known || m.ub <= guaranteed) continue;
            Val rl = -ONE, rh = ONE;
            if (v <= 5 && (cx.corrHave[pc][v] & BIT[m.ci])){ rl = cx.corrLo[pc][v][m.ci]; rh = cx.corrHi[pc][v][m.ci];
#ifdef PS_LSTAT
                ncached++;
#endif
            } else {
                Undo undo; placeMid(m.ci,code,undo);
                corridorBounds(q,rl,rh);
                unplaceMid(m.ci,undo);
                if (v <= 5){ cx.corrHave[pc][v] |= BIT[m.ci]; cx.corrLo[pc][v][m.ci] = rl; cx.corrHi[pc][v][m.ci] = rh; }
#ifdef PS_LSTAT
                nq++; { int j = 0; while (j < nseen && (seenLo[j] != rl || seenHi[j] != rh)) j++; if (j == nseen){ seenLo[nseen] = rl; seenHi[nseen++] = rh; } }
#endif
            }
            Val lower = std::max(-m.ub,rl), upper = std::min(-m.lb,rh);
            m.lb = -upper; m.ub = -lower; m.known = m.lb == m.ub;
#ifdef PS_LSTAT
            if (k == nm - 1 || !(guaranteed < hi)) {}
#endif
#ifdef PS_CORRIDOR_CHECK
            if (!inCorridorCheck && rem <= corridorCheckMax){             /* the corridor interval against the exact value of the move */
                inCorridorCheck = true;
                Undo cu; place(m.ci,code,cu);
                Val ex = -node(q, 0, -ONE, ONE, nullptr, !cx.thr, m.dead);
                unplace(m.ci,cu);
                inCorridorCheck = false;
                if ((ex < -rh || ex > -rl) && !aborted) contradiction("corridor bound on a move (exact value as lower, corridor ceiling as upper; card = cell)", p, passes, (long long)ex, (long long)-rl, m.ci);
                corridorChecks++;
            }
#endif
            guaranteed = std::max(guaranteed,m.lb);
        }
#ifdef PS_LSTAT
        cqs[rem][0]++; cqs[rem][1] += nq; cqs[rem][2] += nseen; cqs[rem][3] += ncached; cqs[rem][4] += nopen;
#endif
    }
#endif
    MSEC(3)
    int ord[128]; for (int i = 0; i < nm; i++) ord[i] = i;
    for (int i = 1; i < nm; i++){ int t = ord[i], j = i;
        while (j > 0 && (mi[ord[j-1]].lb < mi[t].lb || (mi[ord[j-1]].lb == mi[t].lb && mi[ord[j-1]].sc < mi[t].sc))){ ord[j] = ord[j-1]; j--; }
        ord[j] = t; }
    MST(rem, 0, 1); MST(rem, 1, pop128(mvs)); MST(rem, 2, nm); MST(rem, 6, firstOnly ? 1 : 0);
#ifdef PS_LSTAT
    { int kn = 0; for (int i = 0; i < nm; i++) kn += mi[i].known; MST(rem, 3, kn); }
#endif
    if (mi[ord[0]].lb >= hi){ MST(rem, 7, 1); return mi[ord[0]].lb; }
    Val best = -2 * ONE, a = lo, skipUb = -2 * ONE;
#ifdef PS_SMALL3_RANKS
    if(cx.forkDeals
#ifdef PS_SMALL3_TWO
       || cx.triplesReady
#endif
    ){best=mi[ord[0]].lb;a=std::max(lo,best);}
#endif
    for (int k = 0; k < nm; k++){
        MoveInfo &m = mi[ord[k]];
        Val r;
        if (m.known) r = m.lb;
        else if (m.ub <= a){ if (m.ub > skipUb) skipUb = m.ub; MST(rem, 4, 1); continue; }
        else {
            MST(rem, 5, 1);
            Undo u; place(m.ci, code, u);
            Val childHi=hi,childLo=a;
#ifdef PS_SMALL3_RANKS
            if(forkWindow){childHi=std::min(hi,m.ub);childLo=std::max(a,m.lb);}
#endif
#ifdef PS_SMALL3_TWO
            if(cx.triplesReady)childHi=std::min(childHi,m.ub);
#endif
            const ScoreRange *fixed=nullptr;
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
            if(frozenOrderFrom && hdep>=0 && m.haveKey)fixed=&m.fixed;
#endif
            r = -node(q, 0, -childHi, -childLo, m.haveKey ? &m.key : nullptr, !cx.thr, m.dead,fixed);
#ifdef PS_SMALL3_TWO
            if(cx.triplesReady)r=std::clamp(r,m.lb,m.ub);
#endif
#ifdef PS_SMALL3_RANKS
            if(forkWindow)r=std::clamp(r,m.lb,m.ub);
#endif
            unplace(m.ci, u);
            if(aborted)return 0;
#ifdef PS_SMALL3_RANKS
            if(cx.progressParent){
                if(r>=childHi)m.lb=std::max(m.lb,r);
                else if(r<=a)m.ub=std::min(m.ub,r);
                else m.lb=m.ub=r;
                Val floor=-ONE,ceiling=-ONE;
                for(int j=0;j<nm;j++){floor=std::max(floor,mi[j].lb);ceiling=std::max(ceiling,mi[j].ub);}
                if(cx.progressDraw){
                    saveProof(*cx.progressDraw,LOWER,floor);saveProof(*cx.progressDraw,UPPER,ceiling);
                }
                saveProof(*cx.progressParent,LOWER,cdiv(cx.otherLo+cx.drawWeight*floor,cx.drawCount));
                saveProof(*cx.progressParent,UPPER,fdiv(cx.otherHi+cx.drawWeight*ceiling,cx.drawCount));
            }
#endif
        }
        if (r > best){ best = r; if (best > a) a = best; }
        if (best >= hi){
            if (USE_HIST && !m.known){
                uint32_t *row = histRank ? histR[p][v] : hist[p];
                uint32_t &h = row[m.ci]; h += (uint32_t)(rem * rem);
                if (histAge && h > 3800) for (int x = 0; x < NCELL; x++) row[x] >>= 1;   /* PS_HIST_AGE: keep the counters below their cap so they keep ranking cells */
                if (histMalus) for (int j = 0; j < k; j++){                           /* PS_HIST_MALUS: searched earlier, did not cut */
                    const MoveInfo &e = mi[ord[j]]; if (!e.known){ uint32_t &g = row[e.ci]; g -= std::min(g, (uint32_t)(rem * histMalus)); } }
            }
            break;
        }
        if (firstOnly) break;
    }
    if (best <= lo && skipUb > best) best = skipUb;
    MSEC(4)
#ifdef PS_LSTAT
    msec[rem][5]++;
#endif
    return best;
}
#endif

#ifdef PS_SMALL3_TWO
static ScoreRange localRange(int p,int dead){
    Ctx cx;prepareCtx(p,cx);tripleOptions(cx.triples,dead);cx.triplesReady=true;
    Val lo=0,hi=0;
    for(int c=2*p;c<=2*p+1;c++)for(int m=vmk[c];m;m&=m-1){
        int r=lowestV(m);takeCard(c,r);cx.rangeBestHi=(int64_t)ONE;
        lo+=maxNode(p,c%2,r,0,-ONE,ONE,false,cx,dead,2);
        hi+=cx.rangeBestHi;putCard(c,r);
    }
    return {fdiv(lo,ncard[p]),cdiv(hi,ncard[p])};
}
static Val tripleLeaf(int p,int passes,int dead,int direction){
    if(!ncard[p] || !ncard[1-p])return leafEval(p);
    Ctx cx;prepareCtx(p,cx);
    tripleOptions(cx.triples,dead);cx.triplesReady=true;
    Val sum=0;
    for(int c=2*p;c<=2*p+1;c++)for(int m=vmk[c];m;m&=m-1){
        int r=lowestV(m);
        takeCard(c,r);
        sum+=maxNode(p,c%2,r,passes,-ONE,ONE,false,cx,dead,direction);
        putCard(c,r);
    }
    return direction<0?fdiv(sum,ncard[p]):cdiv(sum,ncard[p]);
}
#endif

/* can the owner of colour col, holding the single card (col, v), complete a line now? */
static inline bool canWinWith(int col, int v){
    if (!nocc) return false;
    return (threatCells(col) & (emptyLegal() | (occ & ltMask(v)))) != 0;
}
static inline void onlyCard(int p, int &col, int &v){
    for (int pc = 0; pc < C; pc++) if (vmk[2 * p + pc]){ col = 2 * p + pc; v = lowestV(vmk[col]); return; }
    col = -1; v = 0;
}
/* exact value for p holding exactly one card and the opponent at most one (the game ends after them) */
static __attribute__((noinline)) bool endgameValue(int p, int passes, Val &out){
    int q = 1 - p;
    if (ncard[p] != 1 || ncard[q] > 1) return false;
    int pcol, pv; onlyCard(p, pcol, pv);
    takeCard(pcol, pv);
    if (canWinWith(pcol, pv)){ putCard(pcol, pv); out = ONE; return true; }
    if (!ncard[q]){ putCard(pcol, pv); out = 0; return true; }
    int qcol, qv; onlyCard(q, qcol, qv);
    takeCard(qcol, qv);
    BB el = emptyLegal(), mvs = el | (occ & ltMask(pv));
    bool safe = false, any = mvs != 0;
    uint8_t code = (uint8_t)(pcol * 16 + pv);
    if (EGFAST){                                               /* analytic: q's threat cells after each move of p */
        BB T = threatCells(qcol), E = T & el, O = T & occ, ltq = ltMask(qv), bbIn = XR[bx0][bx1] & YR[by0][by1];
        while (mvs && !safe){
            int i = ctz128(mvs); mvs &= mvs - 1; BB bi = BIT[i];
            bool qw;
            if ((bi & occ) && (top[i] >> 4) == qcol){          /* covering a q card of the threatening colour */
                BB t2 = threatCellsWithout(qcol, i);
                qw = (t2 & el) || (t2 & occ & ~bi & ltq);
            } else {
                BB allowNew = ~(BB)0;
                if (!(bi & occ) && !(bi & bbIn)){
                    int x = XOF[i], y = YOF[i];
                    int nx0 = x < bx0 ? x : bx0, nx1 = x > bx1 ? x : bx1, ny0 = y < by0 ? y : by0, ny1 = y > by1 ? y : by1;
                    int xl = nx1 - B + 1, xh = nx0 + B - 1, yl = ny1 - B + 1, yh = ny0 + B - 1;
                    if (xl < 0) xl = 0; if (yl < 0) yl = 0; if (xh > G - 1) xh = G - 1; if (yh > G - 1) yh = G - 1;
                    allowNew = XR[xl][xh] & YR[yl][yh];
                }
                qw = (E & allowNew & ~bi) || (O & ~bi & ltq) || ((T & bi) && pv < qv);
            }
            if (!qw) safe = true;
        }
    } else while (mvs && !safe){
        int i = ctz128(mvs); mvs &= mvs - 1;
        Undo u; place(i, code, u);
        if (!canWinWith(qcol, qv)) safe = true;
        unplace(i, u);
    }
    if (!any) out = passes + 1 >= 2 ? 0 : (canWinWith(qcol, qv) ? -ONE : 0);
    else out = safe ? 0 : -ONE;
    putCard(qcol, qv); putCard(pcol, pv);
    return true;
}
/* ---------------- three cards left: direct value (PS_END3) ----------------
 * p is to draw and holds two cards, q holds one: p places, q places, p places. No table, no move ordering, no
 * context: only the questions the outcome depends on, with the placement rules of maxNode and the finish test of
 * endgameValue. Returns the exact value, or a bound on it as soon as that bound lies outside (alpha, beta).
 * Returns false for what is left to the search: p cannot place a card, or the deal is not two cards against one
 * (that only happens after a pass). Facts used, all exercised by the PS_END3_CHECK build against the search:
 *  - a placement by the other side never gives a player a finish he did not have before (a finish cell touches a
 *    card of its line, the allowed box only shrinks, a covered top only rises);
 *  - a finish one own placement later needs a line that holds L-1 of the colour now, or L-2 before that placement;
 *  - a reply that takes away every finish covers a card of that colour, changes the bounding box, or, if there is
 *    exactly one finish cell, lands on it. */
/* the segments that hold exactly L-2 cards of the colour (at most cap of them; returns the count) */
static inline int nearSegments(int col, uint16_t *list, int cap){
    int n = 0;
#ifdef __AVX512BW__
    const __m512i want = _mm512_set1_epi8((char)(L - 2));
    for (int o = 0; o < NSEG; o += 64){
        uint64_t m = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(sc[col] + o)), want);
        if (NSEG - o < 64) m &= (1ULL << (NSEG - o)) - 1;
        for (; m && n < cap; m &= m - 1) list[n++] = (uint16_t)(o + __builtin_ctzll(m));
    }
#else
    for (int sg = 0; sg < NSEG && n < cap; sg++) if (sc[col][sg] == L - 2) list[n++] = (uint16_t)sg;
#endif
    return n;
}
/* The mover places a card of rank v on one of `moves`. Returns the placements after which the owner of colour tcol,
   holding one card of rank tv, has no finish. T: finish cells of tcol now, el: empty legal cells now. */
static inline BB stopFinishes(BB moves, int v, int tcol, int tv, BB T, BB el){
    const BB lt = ltMask(tv), E = T & el, O = T & occ & lt, W = E | O, bbIn = XR[bx0][bx1] & YR[by0][by1];
    if (!W) return moves;
    BB tryM = moves & (colBB[tcol] | ~bbIn | ((W & (W - 1)) ? (BB)0 : W)), stop = 0;
    for (BB m = tryM; m; m &= m - 1){
        int i = ctz128(m); BB bi = BIT[i]; bool fin;
        if ((bi & occ) && (top[i] >> 4) == tcol){                  /* covers a card of the colour: its lines may break */
            BB t2 = threatCellsWithout(tcol, i);
            fin = (t2 & el) || (t2 & occ & ~bi & lt);
        } else {
            BB allowNew = ~(BB)0;
            if (!(bi & occ) && !(bi & bbIn)){                      /* new row or column: the allowed box shrinks */
                int x = XOF[i], y = YOF[i];
                int nx0 = x < bx0 ? x : bx0, nx1 = x > bx1 ? x : bx1, ny0 = y < by0 ? y : by0, ny1 = y > by1 ? y : by1;
                int xl = nx1 - B + 1, xh = nx0 + B - 1, yl = ny1 - B + 1, yh = ny0 + B - 1;
                if (xl < 0) xl = 0; if (yl < 0) yl = 0; if (xh > G - 1) xh = G - 1; if (yh > G - 1) yh = G - 1;
                allowNew = XR[xl][xh] & YR[yl][yh];
            }
            fin = (E & allowNew & ~bi) || (O & ~bi) || ((T & bi) && v < tv);
        }
        if (!fin) stop |= bi;
    }
    return stop;
}
#ifdef PS_LSTAT
static uint64_t e3s[16];
struct E3T { uint64_t t; E3T():t(__builtin_ia32_rdtsc()){} ~E3T(){ e3s[0]++; e3s[1] += __builtin_ia32_rdtsc() - t; } };
struct E3P { ~E3P(){ if (!e3s[0]) return;
    fprintf(stderr, "end3: %llu calls, %.0f cycles each; decided by the window before the forcing test %llu; draws tested for a forced win %llu, placements tried %llu, forced wins %llu\n",
            (unsigned long long)e3s[0], (double)e3s[1] / e3s[0], (unsigned long long)e3s[4], (unsigned long long)e3s[5], (unsigned long long)e3s[6], (unsigned long long)e3s[7]); } };
static E3P e3p;
#define E3C(i) e3s[i]++
#else
#define E3C(i)
#endif
static bool end3(int p, Val alpha, Val beta, int dead, Val &out){
    const int q = 1 - p;
    if (ncard[p] != 2 || ncard[q] != 1) return false;
#ifdef PS_SMALL3_RANKS
    const BB el = emptyLegal();
    int qcol, qv; onlyCard(q, qcol, qv);
    int pcs[2], pvs[2], n = 0, w[2];
    for (int c = 2 * p; c < 2 * p + C; c++) for (uint32_t h = vmk[c]; h; h &= h - 1){ pcs[n] = c; pvs[n] = lowestV(h); w[n] = cnt[c][pvs[n]]; n++; }
    if (n == 1){
        int r = threeCardDrawFast(pcs[0], pvs[0], qcol, qv, pcs[0], pvs[0], el);
        if (r == -2) return false;
        out = r * ONE;
        return true;
    }
    const Val half = ONE / 2;
    int r0 = threeCardDrawFast(pcs[0], pvs[0], qcol, qv, pcs[1], pvs[1], el);
    if (r0 == -2) return false;
    if ((r0 - 1) * half >= beta){ out = (r0 - 1) * half; return true; }
    if ((r0 + 1) * half <= alpha){ out = (r0 + 1) * half; return true; }
    int r1 = threeCardDrawFast(pcs[1], pvs[1], qcol, qv, pcs[0], pvs[0], el);
    if (r1 == -2) return false;
    out = (r0 + r1) * half;
    return true;
#else
#ifdef PS_LSTAT
    E3T e3t;
#endif
    const BB el = emptyLegal();
    int qcol, qv; onlyCard(q, qcol, qv);
    int pcs[2], pvs[2], n = 0, w[2];
    for (int c = 2 * p; c < 2 * p + C; c++) for (uint32_t h = vmk[c]; h; h &= h - 1){ pcs[n] = c; pvs[n] = lowestV(h); w[n] = cnt[c][pvs[n]]; n++; }
    const BB Tq = (dead >> qcol & 1) ? (BB)0 : threatCells(qcol);
    const Val half = ONE / 2;
    int lo = 0, hi = 0; BB cand[2] = {0, 0}, twice[2] = {0, 0};
    uint16_t near[192]; int nNear = -1, nearCol = -1;
    for (int k = 0; k < n; k++){
        const int col = pcs[k], v = pvs[k], col2 = pcs[n - 1 - k], v2 = pvs[n - 1 - k];
        const BB mv = el | (occ & ltMask(v));
        if (!mv) return false;
        if (!(dead >> col & 1) && (threatCells(col) & mv)){ lo += w[k]; hi += w[k]; continue; }
        const BB safe = Tq ? stopFinishes(mv, v, qcol, qv, Tq, el) : mv;       /* placements after which q cannot finish */
        if (!safe){ lo -= w[k]; hi -= w[k]; continue; }
        /* p finishes with its last card whatever q does: only after a placement that leaves it a line with L-1 */
        if (!(dead >> col2 & 1)){
            const BB fin2 = ~occ | (occ & ltMask(v2));             /* where the last card could ever go */
            if (threatCells(col2) & (el | (occ & fin2))) cand[k] = safe;
            else if (col2 == col){
                if (nearCol != col){ nNear = nearSegments(col, near, 192); nearCol = col; }
                if (nNear == 192) return false;                    /* list full: leave it to the search */
                BB once = 0, two = 0;                              /* a placement on one open cell of such a line, the other left to finish on */
                for (int t = 0; t < nNear; t++){
                    const BB h = SEGM[near[t]] & ~colBB[col], g = h & fin2;
                    if (!g) continue;
                    const BB c = (g & (g - 1)) ? h : h & ~g;
                    two |= once & c; once |= c;
                }
                cand[k] = once & safe; twice[k] = two & safe;
            }
        }
        if (cand[k]) hi += w[k];
    }
    if (lo * half >= beta){ out = lo * half; if (lo != hi) E3C(4); return true; }
    if (hi * half <= alpha){ out = hi * half; if (lo != hi) E3C(4); return true; }
    for (int k = 0; k < n && lo < hi; k++){
        if (!cand[k]) continue;
        const int col = pcs[k], v = pvs[k], col2 = pcs[n - 1 - k], v2 = pvs[n - 1 - k];
        const uint8_t code = (uint8_t)(col * 16 + v); bool win = false; E3C(5);
        for (int pass = 0; pass < 2 && !win; pass++)               /* first the placements that open two lines at once */
        for (BB m = pass ? cand[k] & ~twice[k] : twice[k]; m && !win; m &= m - 1){
            int i = ctz128(m); Undo u; place(i, code, u); E3C(6);
            const BB T2 = threatCells(col2);
            if (T2){
                const BB e2 = emptyLegal();
                if (T2 & (e2 | (occ & ltMask(v2)))){               /* p has a finish: can q take every one away? */
                    const BB mq = e2 | (occ & ltMask(qv));
                    win = !mq || !stopFinishes(mq, qv, col2, v2, T2, e2);
                }
            }
            unplace(i, u);
        }
        if (win){ lo += w[k]; E3C(7); if (lo * half >= beta) break; } else { hi -= w[k]; if (hi * half <= alpha) break; }
    }
    out = (lo * half >= beta ? lo : hi) * half;
    return true;
#endif
}
/* ---------------- four cards left: direct value (PS_END4, general build, one colour) ----------------
 * p is to draw and holds two cards, q holds two: p places, then q is in the three-card position above. Per drawn
 * card the value is the best over p's placements of minus q's three-card value, searched like a small max node
 * inside the window that the other drawn card leaves. One fact keeps it short (exercised by the PS_END3_CHECK build
 * against the search): p cannot finish with its last card unless this placement leaves a line with L-1 of its
 * colour, so every other placement is worth at most 0. Order: placements that open two lines at once, the other
 * placements that keep or open an own finish, then, only while the best is below 0, one quiet placement, the
 * placements on q's lines or outside the bounding box, and the rest. */
#ifdef PS_LSTAT
static uint64_t e4s[16];
struct E4T { uint64_t t; E4T():t(__builtin_ia32_rdtsc()){} ~E4T(){ e4s[0]++; e4s[1] += __builtin_ia32_rdtsc() - t; } };
struct E4P { ~E4P(){ if (!e4s[0]) return;
    fprintf(stderr, "end4: %llu calls, %.0f cycles each; draws %llu: won at once %llu, closed without a placement %llu, after own-finish placements %llu, after quiet or blocking placements %llu, after trying the rest %llu; child values %llu; left to the search %llu\n",
            (unsigned long long)e4s[0], (double)e4s[1] / e4s[0], (unsigned long long)e4s[2], (unsigned long long)e4s[3], (unsigned long long)e4s[4], (unsigned long long)e4s[5],
            (unsigned long long)e4s[6], (unsigned long long)e4s[7], (unsigned long long)e4s[8], (unsigned long long)e4s[9]); } };
static E4P e4p;
#define E4C(i) e4s[i]++
#else
#define E4C(i)
#endif
static __attribute__((noinline)) bool end4(int p, Val alpha, Val beta, int dead, Val &out){
    const int q = 1 - p;
    if (C != 1 || ncard[p] != 2 || ncard[q] != 2) return false;
#ifdef PS_SMALL3_RANKS
    const int col = 2 * p, qcol = 2 * q;
    const BB el = emptyLegal(), own = colBB[col], opp = colBB[qcol];
    const BB bbIn = XR[bx0][bx1] & YR[by0][by1], box = allowedBox();
    int pvs[2], pw[2], np = 0;
    for (uint32_t h = vmk[col]; h; h &= h - 1){ pvs[np] = lowestV(h); pw[np] = cnt[col][pvs[np]]; np++; }
    int qvs[2], qw[2], nq = 0;
    for (uint32_t h = vmk[qcol]; h; h &= h - 1){ qvs[nq] = lowestV(h); qw[nq] = cnt[qcol][qvs[nq]]; nq++; }
    // Near mask for own stones (cells that can form a 2-in-a-row with an existing own stone)
    BB ownNear = 0;
    if (own){
        for (int d : {1, G, G - 1, G + 1})
            ownNear |= (own << d) | (own >> d) | (own << (2 * d)) | (own >> (2 * d));
    }
    const BB ownTh = threatCells(col);
    const Val quarter = ONE / 4;
    // Scale everything in integer quarter-units: each draw k has value in {-2, -1, 0, +1, +2} (in half-units),
    // weighted by pw[k], so total is in [-4, +4] quarters (exact value = total * ONE / 4).
    // Convert alpha/beta to integer quarter thresholds:
    // total * quarter >= beta  <=> total >= bq
    // total * quarter <= alpha <=> total <= aq
    const int aq = (int)fdiv(alpha, quarter);
    const int bq = (int)cdiv(beta, quarter);
    const bool dp = (dead & pmask(p)) == pmask(p), dq = (dead & pmask(q)) == pmask(q);
    BB qStops = FULLM;
    if (!dq && opp){
        BB qWin0 = threatCells(qcol) & (el | occ);
        if (qWin0){
            ThrInfo qti{}; thrInfoFrom(qWin0, el, qti);
            int qbase = 99;
            BB wb = witnessBlockersKnown(opp, qti, el, qbase);
            if (qbase < qvs[0]) qStops = wb;
        }
    }
    BB mvs[2], cand[2] = {0, 0};
    int lk[2], hk[2], lo = 0, hi = 0;
    for (int k = 0; k < np; k++){
        const int v = pvs[k], v2 = pvs[np - 1 - k];
        const BB mv = mvs[k] = el | (occ & ltMask(v));
        if (!mv) return false;
        if (!dp && (ownTh & mv)){ lk[k] = hk[k] = 2; lo += pw[k] * 2; hi += pw[k] * 2; continue; }
        const BB liveMv = mv & qStops;
        if (!liveMv){ lk[k] = hk[k] = -2; lo += pw[k] * -2; hi += pw[k] * -2; continue; }
        mvs[k] = liveMv;
        lk[k] = dq ? 0 : -2;
        if (dp){ cand[k] = 0; hk[k] = 0; }
        else {
            if (ownTh & (el | (occ & ltMask(v2)))) cand[k] = liveMv;
            else cand[k] = liveMv & ownNear;
            hk[k] = cand[k] ? 2 : 0;
        }
        lo += pw[k] * lk[k]; hi += pw[k] * hk[k];
    }
    BB qNear = 0; bool haveQNear = false;
    BB still = 0; bool haveStill = false;
    for (int k = np - 1; k >= 0; k--){
        if (lo >= bq){ out = lo * quarter; return true; }
        if (hi <= aq){ out = hi * quarter; return true; }
        if (lk[k] == hk[k]) continue;
        const int v = pvs[k], v2 = pvs[np - 1 - k];
        // Window for draw k's value s in [-2, 2]:
        // we need s > ak to raise total above aq, and s >= bk to cut off at bq.
        const int remHi = hi - pw[k] * hk[k], remLo = lo - pw[k] * lk[k];
        // need pw[k]*s + remHi > aq  => s > floor((aq - remHi) / pw[k])
        const int ak = pw[k] == 2 ? ((aq - remHi) >> 1) : (aq - remHi);
        // need pw[k]*s + remLo >= bq => s >= ceil((bq - remLo) / pw[k])
        const int bk = pw[k] == 2 ? -((-(bq - remLo)) >> 1) : (bq - remLo);
        int a = std::max(ak, lk[k]), best = lk[k];
        const int a0 = a;
        const uint8_t code = (uint8_t)(col * 16 + v);
        bool fail = false;
        BB tried = 0;
        auto evalMove = [&](int i){
            const bool wasOcc = (BIT[i] & occ) != 0;
            Undo u; place(i, code, u);
            const BB e2 = wasOcc ? el : emptyLegal();
            const BB qTh = threatCells(qcol), pTh = threatCells(col);
            int sc = 0;
            if (nq == 1){
                int r = threeCardDrawFastWith(qcol, qvs[0], col, v2, qcol, qvs[0], e2, qTh, pTh);
                if (r == -2) fail = true;
                else sc = -2 * r;
            } else {
                int r1 = threeCardDrawFastWith(qcol, qvs[1], col, v2, qcol, qvs[0], e2, qTh, pTh);
                if (r1 == -2) fail = true;
                else {
                    // -r1 - r0 <= -r1 + 1: if -r1 + 1 <= a, cannot beat a!
                    if (-r1 + 1 <= a) sc = -r1 + 1;
                    else {
                        int r0 = threeCardDrawFastWith(qcol, qvs[0], col, v2, qcol, qvs[1], e2, qTh, pTh);
                        if (r0 == -2) fail = true;
                        else sc = -(r0 + r1);
                    }
                }
            }
            unplace(i, u);
            tried |= BIT[i];
            if (!fail){
                if (sc > best) best = sc;
                if (best > a) a = best;
            }
        };
        // 1) Try placements that can give p a win (cand[k]), prioritizing covering enemy stones / threats first
        BB c1 = cand[k] & opp, c2 = cand[k] & ~opp;
        for (BB m = c1; m && !fail && best < bk; m &= m - 1) evalMove(ctz128(m));
        for (BB m = c2; m && !fail && best < bk; m &= m - 1) evalMove(ctz128(m));
        // 2) Non-candidate placements can achieve at most 0; only try while a < 0 and best < bk
        int skipUb = -99;
        if (!fail && best < bk && (mvs[k] & ~cand[k])){
            if (a >= 0) skipUb = 0;
            else {
                if (!haveQNear){
                    haveQNear = true;
                    qNear = opp;
                    if (opp){
                        for (int d : {1, G, G - 1, G + 1})
                            qNear |= (opp << d) | (opp >> d) | (opp << (2 * d)) | (opp >> (2 * d));
                    }
                }
                if (!haveStill){
                    haveStill = true;
                    for (BB m = el & bbIn; m; m &= m - 1){ int i = ctz128(m); if (!(NB8[i] & ~occ & box & ~el)) still |= BIT[i]; }
                }
                { BB m = mvs[k] & ~tried & ~qNear & still; if (m) evalMove(ctz128(m)); }
                for (BB m = mvs[k] & ~tried & (qNear | ~bbIn); m && !fail && a < 0 && best < bk; m &= m - 1) evalMove(ctz128(m));
                for (BB m = mvs[k] & ~tried; m && !fail && a < 0 && best < bk; m &= m - 1) evalMove(ctz128(m));
                if (!fail && (mvs[k] & ~tried)) skipUb = 0;
            }
        }
        if (fail) return false;
        int nl = lk[k], nh = hk[k];
        if (best >= bk) nl = best;
        else if (best > a0) nl = nh = best;
        else { int u = std::max(best, skipUb); if (u < nh) nh = u; }
        lo += pw[k] * (nl - lk[k]); hi += pw[k] * (nh - hk[k]);
        lk[k] = nl; hk[k] = nh;
    }
    if (lo >= bq){ out = lo * quarter; return true; }
    if (hi <= aq){ out = hi * quarter; return true; }
    if (lo != hi) return false;
    out = lo * quarter;
    return true;
#else
#ifdef PS_LSTAT
    E4T e4t;
#endif
    const int col = 2 * p, qcol = 2 * q;
    const BB el = emptyLegal(), bbIn = XR[bx0][bx1] & YR[by0][by1], box = allowedBox();
    int pvs[2], n = 0, w[2];
    for (uint32_t h = vmk[col]; h; h &= h - 1){ pvs[n] = lowestV(h); w[n] = cnt[col][pvs[n]]; n++; }
    BB still = 0;                                                  /* empty cells inside the box whose placement makes no new cell legal */
    for (BB m = el & bbIn; m; m &= m - 1){ int i = ctz128(m); if (!(NB8[i] & ~occ & box & ~el)) still |= BIT[i]; }
    uint16_t near[192]; int nNear = -1;
    BB mvs[2], cand[2] = {0, 0}, twice[2] = {0, 0};
    Val lk[2], hk[2], lo = 0, hi = 0;
    bool open[2] = {false, false};
    /* first the bounds that need no placement: the floor from the untouched board, the ceiling 0 without an own finish */
    for (int k = 0; k < n; k++){
        const int v = pvs[k], v2 = pvs[n - 1 - k];
        const BB mv = mvs[k] = el | (occ & ltMask(v));
        if (!mv){ E4C(9); return false; }
        E4C(2);
        if (!(dead >> col & 1) && (threatCells(col) & mv)){ lk[k] = hk[k] = ONE; lo += w[k] * ONE; hi += w[k] * ONE; E4C(3); continue; }
        lk[k] = -ONE;
        if (!(dead >> col & 1)){                                   /* placements that leave p a finish for its last card */
            const BB fin2 = ~occ | (occ & ltMask(v2));
            if (threatCells(col) & (el | (occ & fin2))) cand[k] = mv;
            else {
                if (nNear < 0) nNear = nearSegments(col, near, 192);
                if (nNear == 192){ E4C(9); return false; }
                BB once = 0, two = 0;
                for (int t = 0; t < nNear; t++){
                    const BB h = SEGM[near[t]] & ~colBB[col], g = h & fin2;
                    if (!g) continue;
                    const BB c = (g & (g - 1)) ? h : h & ~g;
                    two |= once & c; once |= c;
                }
                cand[k] = once & mv; twice[k] = two & mv;
            }
        }
        hk[k] = lk[k] >= ONE ? ONE : cand[k] ? ONE : (Val)0;
        if (lk[k] > hk[k]) hk[k] = lk[k];                          /* cannot happen if the two facts hold; the check build compares the result */
        open[k] = lk[k] < hk[k];
        if (!open[k]) E4C(4);
        lo += w[k] * lk[k]; hi += w[k] * hk[k];
    }
    BB qLines = 0; bool haveLines = false;
    for (int k = 0; k < n; k++){
        if (lo >= 2 * beta){ out = fdiv(lo, 2); return true; }
        if (hi <= 2 * alpha){ out = cdiv(hi, 2); return true; }
        if (!open[k]) continue;
        const int v = pvs[k];
        const Val ax = fdiv(2 * alpha - (hi - w[k] * hk[k]), w[k]), bx = cdiv(2 * beta - (lo - w[k] * lk[k]), w[k]);
        Val a = ax > lk[k] ? ax : lk[k], best = lk[k], skipUb = -2 * ONE;
        const Val a0 = a;
        bool fail = false; int how = 5;
        takeCard(col, v);
        const uint8_t code = (uint8_t)(col * 16 + v);
        BB tried = 0;
        auto child = [&](int i){                                   /* value for p of placing on cell i, inside (a, bx) */
            Undo u; place(i, code, u); Val c3 = 0; E4C(8);
            if (!end3(q, -bx, -a, dead, c3)) fail = true;
            unplace(i, u); tried |= BIT[i];
            if (-c3 > best) best = -c3;
            if (best > a) a = best;
        };
        for (int pass = 0; pass < 2 && !fail && best < bx; pass++)
            for (BB m = (pass ? cand[k] & ~twice[k] : twice[k]) & ~tried; m && !fail && best < bx; m &= m - 1) child(ctz128(m));
        if (!fail && best < bx && (mvs[k] & ~cand[k])){            /* the other placements are worth at most 0 */
            if (a >= 0) skipUb = 0;
            else {
                if (!haveLines){ haveLines = true; for (int sg = 0; sg < NSEG; sg++) if (sc[qcol][sg] >= L - 2) qLines |= SEGM[sg]; }
                how = 6;
                { BB m = mvs[k] & ~tried & ~qLines & still; if (m) child(ctz128(m)); }   /* one quiet placement: it usually lifts the bar to 0 */
                for (BB m = mvs[k] & ~tried & (qLines | ~bbIn); m && !fail && a < 0 && best < bx; m &= m - 1) child(ctz128(m));
                if (a < 0 && best < bx) how = 7;
                for (BB m = mvs[k] & ~tried; m && !fail && a < 0 && best < bx; m &= m - 1) child(ctz128(m));
                if (!fail && (mvs[k] & ~tried)) skipUb = 0;
            }
        }
        putCard(col, v);
        if (fail){ E4C(9); return false; }
        E4C(how);
        Val nl = lk[k], nh = hk[k];
        if (best >= bx) nl = best;                                 /* fails high: a lower bound */
        else if (best > a0) nl = nh = best;                        /* exact */
        else nh = skipUb > best ? skipUb : best;                   /* fails low: an upper bound, the floor stays */
        if (nh < nl) nh = nl;
        lo += w[k] * (nl - lk[k]); hi += w[k] * (nh - hk[k]);
        lk[k] = nl; hk[k] = nh;
    }
    if (lo >= 2 * beta){ out = fdiv(lo, 2); return true; }
    if (hi <= 2 * alpha){ out = cdiv(hi, 2); return true; }
    if (lo != hi){ E4C(9); return false; }
    out = lo / 2;
    return true;
#endif
}
static int PAR_MIN = 8, PROBE = 0;
static inline bool rem0Rot(int nt){ return nt >= 2 && ncard[0] + ncard[1] >= PAR_MIN; }
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
static __attribute__((noinline, cold)) Val searchTracked(
    int p, int passes, Val alpha, Val beta, int dead,
    Val n, int nt, int *tv, Val *tw, Val *lbc, Val *ubc, Ctx &cx,
    bool remember, bool frozenDraws, bool idxDraws, bool progressive)
{
    int q = 1 - p;
    int decisionRem = ncard[p] + ncard[q];
    Key decision[V];
    if (USE_LINE_CAP && hdep < 0){
        int a = vmk[2 * p], d = vmk[2 * q];
        int sp = shownRanks(p), sq = shownRanks(q);
        for (int i = 0; i < nt; i++){
            int bit = 1 << (tv[i] - 1), rest = a ^ bit;
            ubc[i] = lineEntry(rest, sp | bit, d).defend[0];
            lbc[i] = -afterDefence(d, sq, rest, tv[i], 0);
        }
    }
    if (USE_PAIR_CAP && hdep < 0){
        PairSide us = pairSide(p, dead), them = pairSide(q, dead);
        for (int i = 0; i < nt; i++){
            int bit = 1 << (tv[i] - 1);
            ubc[i] = pairDraw(us.a, us.b, them.bag, us.x, us.y, 0, bit);
            lbc[i] = -pairReply(them.a, them.b, us.bag - ternaryHand[bit], them.x, them.y, tv[i]);
        }
    }
    if (USE_KILL && nocc && ncard[q] && ncard[0] + ncard[1] >= KILL_MIN && !((dead >> (2 * q)) & 1)){
        BB I; int nl = liveInter(2 * q, I);
        if (nl > 0){
            bool pd = (dead >> (2 * p)) & 1;
            for (int i = 0; i < nt; i++){
                takeCard(2 * p, tv[i]); bool k = killWith(p, tv[i], 2 * q, I); putCard(2 * p, tv[i]);
                if (k){ lbc[i] = 0; if (pd) ubc[i] = 0; }
            }
        }
    }
    if (remember || frozenDraws || idxDraws){
        Key board; makeKey(p, passes, board);
        for (int i = 0; i < nt; i++){
            decision[i] = board;
            decision[i].c |= (1ULL << 62) | ((uint64_t)rkv[tv[i]] << 56);
            hashBoardKey(decision[i]);
            if (frozenDraws){
                auto r = fixedProof(decision[i]);
                lbc[i] = std::max(lbc[i], r.lo); ubc[i] = std::min(ubc[i], r.hi);
                if (lbc[i] > ubc[i] && !aborted) contradiction("draw bounds", p, passes, (long long)lbc[i], (long long)ubc[i], tv[i]);
            } else if (idxDraws){
                auto r = readAnyIndex(decision[i]);
                lbc[i] = std::max(lbc[i], r.lo); ubc[i] = std::min(ubc[i], r.hi);
                if (lbc[i] > ubc[i] && !aborted) contradiction("index draw bounds", p, passes, (long long)lbc[i], (long long)ubc[i], tv[i]);
            } else readDecision(decision[i], decisionRem, lbc[i], ubc[i]);
        }
    }
    Key parent{}; Val runningLo = 0, runningHi = 0;
    int tcZero[V] = {};
    auto publish = [&](){
        if (runningLo > runningHi && !aborted){ dumpDraws("running sum", tcZero, tv, tw, lbc, ubc, nt); contradiction("running sum", p, passes, (long long)runningLo, (long long)runningHi); }
        if (!aborted){
            saveProof(parent, LOWER, cdiv(runningLo, n));
            saveProof(parent, UPPER, fdiv(runningHi, n));
        }
    };
    auto watchDraw = [&](int i, Val otherLo, Val otherHi){
        if (!progressive) return;
        cx.progressParent = &parent; cx.progressDraw = remember ? &decision[i] : nullptr;
        cx.otherLo = otherLo; cx.otherHi = otherHi; cx.drawWeight = tw[i]; cx.drawCount = n;
    };
    if (progressive){
        makeKey(p, passes, parent);
        for (int i = 0; i < nt; i++){ runningLo += tw[i] * lbc[i]; runningHi += tw[i] * ubc[i]; }
        publish();
    }
    if (USE_STAR2 && beta < ONE && nt >= 2 && n + ncard[q] >= probeMin){
        Val probeLo = 0;
        for (int i = 0; i < nt; i++) probeLo += tw[i] * lbc[i];
        if (probeLo >= n * beta) return fastFdivPos(probeLo, (int)n);
        Val phBase = ONE;
        if (PROBE == 1) phBase = beta; else if (PROBE >= 2){ phBase = beta + (ONE - beta) / PROBE; }
        if (phBase < -ONE + 1) phBase = -ONE + 1;
        for (int i = 0; i < nt; i++){
            if (lbc[i] == ubc[i] && (hdep < 0 || frozenDraws)) continue;
            Val rnum = n * beta - (probeLo - tw[i] * lbc[i]);
            Val rCut = tw[i] <= 2 ? -((-rnum) >> (tw[i] == 2)) : cdiv(rnum, tw[i]);
            Val ph = std::min(phBase, rCut);
            if (ph < -ONE + 1) ph = -ONE + 1;
            if (lbc[i] >= ph) continue;
            int col = 2 * p;
            takeCard(col, tv[i]);
            watchDraw(i, runningLo - tw[i] * lbc[i], runningHi - tw[i] * ubc[i]);
            Val r = maxNode(p, 0, tv[i], passes, lbc[i], ph, true, cx, dead);
            putCard(col, tv[i]);
            if (aborted) return 0;
            if (frozenDraws) r = std::min(r, ubc[i]);
            if (remember && r > lbc[i]) saveDecision(decision[i], decisionRem, LOWER, r);
            if (progressive && r > lbc[i]){
                runningLo += tw[i] * (r - lbc[i]); publish();
                if (runningLo >= n * beta) return fastFdivPos(runningLo, (int)n);
            }
            if (r > lbc[i]){
                probeLo += tw[i] * (r - lbc[i]);
                lbc[i] = r;
                if (probeLo >= n * beta) return fastFdivPos(probeLo, (int)n);
            }
        }
    }
    Val S = 0, restLb = 0, restUb = 0;
    for (int i = 0; i < nt; i++){ restLb += tw[i] * lbc[i]; restUb += tw[i] * ubc[i]; }
    int order[V]; for (int i = 0; i < nt; i++) order[i] = i;
#if PS_SMALL3_RANKS >= 8
    bool byWidth = orderChance && hdep >= 0 && LEAFC;
    if (byWidth){
        Val width[V];
        for (int i = 0; i < nt; i++){
            width[i] = tw[i] * (ubc[i] - lbc[i]);
            int j = i;
            while (j && width[order[j - 1]] < width[i]){ order[j] = order[j - 1]; --j; }
            order[j] = i;
        }
    } else
#endif
    if (drawOrder && hdep < 0){
        Val key[V];
        for (int i = 0; i < nt; i++){
            key[i] = drawOrder == 1 ? tw[i] * (ubc[i] - lbc[i]) : drawOrder == 2 ? -(tw[i] * (ubc[i] - lbc[i])) : drawOrder == 3 ? lbc[i] : -ubc[i];
            int j = i;
            while (j && key[order[j - 1]] < key[i]){ order[j] = order[j - 1]; --j; }
            order[j] = i;
        }
    }
    for (int step = 0; step < nt; step++){
        int i = order[step];
        Val w = tw[i];
        restLb -= w * lbc[i]; restUb -= w * ubc[i];
        int shift = w == 2;
        Val a = n * alpha - S - restUb, b = n * beta - S - restLb;
        Val ai = w <= 2 ? a >> shift : fdiv(a, w), bi = w <= 2 ? -((-b) >> shift) : cdiv(b, w);
        if (ubc[i] <= ai) return fastCdivPos(S + w * ubc[i] + restUb, (int)n);
        if (lbc[i] >= bi) return fastFdivPos(S + w * lbc[i] + restLb, (int)n);
        Val best;
        if (lbc[i] == ubc[i]) best = lbc[i];
        else {
            watchDraw(i, S + restLb, S + restUb);
            Val lo = ai > lbc[i] - 1 ? ai : lbc[i] - 1; if (lo < -ONE) lo = -ONE;
            Val hi = bi < ubc[i] + 1 ? bi : ubc[i] + 1; if (hi > ONE) hi = ONE;
            if (forkWindow){ lo = std::max(lo, lbc[i]); hi = std::min(hi, ubc[i]); }
            int col = 2 * p;
            takeCard(col, tv[i]);
            best = maxNode(p, 0, tv[i], passes, lo, hi, false, cx, dead);
            putCard(col, tv[i]);
            if (remember) saveDecision(decision[i], decisionRem, best <= lo ? UPPER : best >= hi ? LOWER : EXACT, best);
            if (frozenDraws && !aborted && decisionRem >= proofRem){
                bool lower = (p == LEAFR ? LEAFC : -LEAFC) < 0;
                if (lower && best > lo) saveProof(decision[i], LOWER, best);
                if (!lower && best < hi) saveProof(decision[i], UPPER, best);
            }
            if (forkWindow) best = std::clamp(best, lbc[i], ubc[i]);
        }
        if (best <= ai) return fastCdivPos(S + w * best + restUb, (int)n);
        if (best >= bi) return fastFdivPos(S + w * best + restLb, (int)n);
        S += w * best;
        if (progressive && lbc[i] != ubc[i]){
            runningLo = S + restLb; runningHi = S + restUb; publish();
            Val l = -ONE, h = ONE; readDecision(parent, decisionRem, l, h);
            if (l >= beta || l == h) return l;
            if (h <= alpha) return h;
        }
    }
    return fastDivPos(S, (int)n);
}
static __attribute__((noinline)) bool runOppFork(
    int p, int passes, Val alpha, Val n, int nt, const int *tv, const Val *tw,
    Val *lbc, Val *ubc, Ctx &cx, BB qStopsCached, bool dp, Val &cutVal)
{
    Val sumHi = 0, sumLo = 0;
    for (int i = 0; i < nt; i++){ sumLo += tw[i] * lbc[i]; sumHi += tw[i] * ubc[i]; }
    if (sumHi <= n * alpha){ cutVal = fastCdivPos(sumHi, (int)n); return true; }
    if (sumLo > n * alpha) return false;
    int ford[V]; Val fkey[V];
    for (int i = 0; i < nt; i++){
        ford[i] = i; fkey[i] = tw[i] * (ubc[i] - lbc[i]);
        int j = i;
        while (j && fkey[ford[j - 1]] < fkey[i]){ ford[j] = ford[j - 1]; --j; }
        ford[j] = i;
    }
    int killerCell = -1;
    for (int fi = 0; fi < nt && sumHi > n * alpha; fi++){
        int i = ford[fi];
        if (lbc[i] >= ubc[i]) continue;
        BB legal = cx.el | (occ & cx.lt[tv[i]]);
        Val better = fourTurnDrawCeiling(p, legal, tv[i], ubc[i], &cx, qStopsCached, true, lbc[i], &killerCell, nullptr, nullptr, 0, dp);
        if (better < ubc[i]){
            sumHi -= tw[i] * (ubc[i] - better);
            ubc[i] = better;
            if (lbc[i] > ubc[i] && !aborted) contradiction("fourTurnDrawCeiling crossed lbc", p, passes, (long long)lbc[i], (long long)ubc[i], tv[i]);
        }
    }
    if (sumLo == sumHi || sumHi <= n * alpha){ cutVal = fastCdivPos(sumHi, (int)n); return true; }
    return false;
}
static __attribute__((noinline)) bool runSixCeil(
    int p, int passes, Val alpha, Val n, int nt, const int *tv, const Val *tw,
    Val *lbc, Val *ubc, Ctx &cx, BB qStopsCached, bool dp, int decisionRem, Val &cutVal)
{
    int q = 1 - p;
    Val sumHi = 0, sumLo = 0;
    for (int i = 0; i < nt; i++){ sumLo += tw[i] * lbc[i]; sumHi += tw[i] * ubc[i]; }
    if (sumLo > n * alpha || sumHi <= n * alpha) return false;
    int ford[V]; Val fkey[V];
    for (int i = 0; i < nt; i++){
        ford[i] = i; fkey[i] = tw[i] * (ubc[i] - lbc[i]);
        int j = i;
        while (j && fkey[ford[j - 1]] < fkey[i]){ ford[j] = ford[j - 1]; --j; }
        ford[j] = i;
    }
    int sixKiller = -1;
    for (int fi = 0; fi < nt && sumHi > n * alpha; fi++){
        int i = ford[fi];
        if (lbc[i] >= ubc[i]) continue;
        int r = tv[i];
        BB legal = (cx.el | (occ & cx.lt[r])) & qStopsCached;
        if (!legal){ sumHi -= tw[i] * (ubc[i] - (-ONE)); ubc[i] = -ONE; continue; }
        takeCard(2 * p, r);
        Val best = lbc[i];
        int bestCell = -1;
        BB pk = sixKiller >= 0 ? (legal & BIT[sixKiller]) : 0;
        BB remL = legal & ~pk;
        BB p0 = remL & cx.forkMask;
        BB p1 = (remL & ~p0) & colBB[2 * q];
        BB p1b = (remL & ~(p0 | p1)) & (cx.ownNb & ~colBB[2 * p]);
        BB p2 = remL & ~(p0 | p1 | p1b);
        while ((pk || p0 || p1 || p1b || p2) && best < ubc[i]){
            BB &grp = pk ? pk : (p0 ? p0 : (p1 ? p1 : (p1b ? p1b : p2)));
            int cell = ctz128(grp); grp &= grp - 1;
            if (cx.oppForkUb && (cx.oppForkHave[r] & BIT[cell]) && cx.oppForkUb[r][cell] <= best) continue;
            Undo u; place(cell, (uint8_t)(32 * p + r), u);
            Val ub = ubc[i];
            bool needFive = true;
            if (!HYPER && decisionRem - 1 > NOSTORE){
                Key ck; makeKey(q, 0, ck);
                Val clb = -ONE, cub = ONE;
                if (ttBounds(ck, clb, cub)){
                    if (-cub > best){ best = -cub; bestCell = cell; }
                    if (-clb < ub) ub = -clb;
                    if (ub <= best || best >= ubc[i]) needFive = false;
                }
            }
            if (needFive){
                Val qLo = fiveTurnChanceLower(q, -best, 2, dp);
                if (-qLo < ub) ub = -qLo;
            }
            unplace(cell, u);
            if (cx.oppForkUb && (!(cx.oppForkHave[r] & BIT[cell]) || ub < cx.oppForkUb[r][cell])){
                cx.oppForkHave[r] |= BIT[cell]; cx.oppForkUb[r][cell] = ub;
            }
            if (ub > best){ best = ub; bestCell = cell; }
        }
        if (bestCell >= 0) sixKiller = bestCell;
        putCard(2 * p, r);
        if (best < ubc[i]){
            sumHi -= tw[i] * (ubc[i] - best);
            ubc[i] = best;
            if (lbc[i] > ubc[i] && !aborted) contradiction("sixCeil crossed lbc", p, passes, (long long)lbc[i], (long long)ubc[i], r);
        }
    }
    if (sumLo == sumHi || sumHi <= n * alpha){ cutVal = fastCdivPos(sumHi, (int)n); return true; }
    return false;
}
static __attribute__((noinline)) bool runFiveProbe(
    int p, Val beta, Val n, int nt, const int *tv, const Val *tw,
    Val *lbc, const Val *ubc, Ctx &cx, BB qStopsCached, BB enemyWin, bool dq, int decisionRem, Val &cutVal)
{
    int q = 1 - p;
    Val probeLo = 0, maxAchievable = 0;
    for (int i = 0; i < nt; i++){ probeLo += tw[i] * lbc[i]; maxAchievable += tw[i] * ubc[i]; }
    if (probeLo >= n * beta){ cutVal = fastFdivPos(probeLo, (int)n); return true; }
    if (maxAchievable < n * beta) return false;
    int pord[V]; Val pkey[V];
    for (int i = 0; i < nt; i++){
        pord[i] = i; pkey[i] = tw[i] * (ubc[i] - lbc[i]);
        int j = i;
        while (j && pkey[pord[j - 1]] < pkey[i]){ pord[j] = pord[j - 1]; --j; }
        pord[j] = i;
    }
    const BB qstones = colBB[2 * q];
    const bool qGt2 = pop128(qstones) > 2;
    const Val qUnit = (unsigned)ncard[q] < std::size(pointUnit) ? pointUnit[ncard[q]] : 0;
    for (int pi = 0; pi < nt && maxAchievable >= n * beta; pi++){
        int i = pord[pi];
        if (lbc[i] >= ubc[i]) continue;
        int r = tv[i];
        BB legal = (cx.el | (occ & cx.lt[r])) & qStopsCached;
        if (!legal){ maxAchievable -= tw[i] * (ubc[i] - lbc[i]); continue; }
        Val rCut = cdiv(n * beta - (probeLo - tw[i] * lbc[i]), tw[i]);
        if (rCut > ubc[i]) rCut = ubc[i];
        if (lbc[i] >= rCut){ maxAchievable -= tw[i] * (ubc[i] - lbc[i]); continue; }
        int cands[6], bestSc[6], nc = 0;
        for (BB m = legal; m; m &= m - 1){
            int ci = ctz128(m);
            BB bi = BIT[ci];
            if (cx.oppForkUb && (cx.oppForkHave[r] & bi) && cx.oppForkUb[r][ci] <= lbc[i]) continue;
            int nw = 0;
            if (!dq && cx.thr && enemyWin){
                int rm;
                if (bi & qstones){
                    rm = getQRm(cx, ci, qstones, qGt2);
                    if ((cx.qRetakeMask & bi) && r < rm) rm = r;
                } else {
                    const ThrInfo &t = cx.ti[0];
                    BB effE = (t.E && !(bi & occ) && !(bi & cx.bbIn)) ? (t.E & compatible[ci]) : t.E;
                    if (effE & ~bi) rm = 0;
                    else rm = (t.m1 & ~bi) ? t.r1 : t.r2;
                    if ((t.all & bi) && r < rm) rm = r;
                }
                if (rm < cx.minq[0]) continue;
                if (rm < 99) nw = cx.above[0][rm > V ? V + 1 : rm];
                if (nw && (qUnit ? (Val)(ncard[q] - 2 * nw) * qUnit : -scaledFloor(2 * nw - ncard[q], ncard[q])) <= lbc[i]) continue;
            }
            int fw = (cx.forkMask & bi) ? cx.forkWins[ci][r] : 0;
            int sc = fw * 100000 - nw * 30000 + cellScore(cx, 0, ci) + (USE_HIST ? (int)std::min(4095U, hist[p][ci]) : 0) + (ci == cx.killerCell ? 12000 : 0);
            int pos = nc < fiveMoves ? nc++ : -1;
            if (pos < 0){
                int minIdx = 0;
                for (int k = 1; k < nc; k++) if (bestSc[k] < bestSc[minIdx]) minIdx = k;
                if (sc > bestSc[minIdx]) pos = minIdx;
            }
            if (pos >= 0){ cands[pos] = ci; bestSc[pos] = sc; }
        }
        for (int a = 0; a < nc; a++) for (int b = a + 1; b < nc; b++)
            if (bestSc[b] > bestSc[a]){ std::swap(bestSc[a], bestSc[b]); std::swap(cands[a], cands[b]); }
        takeCard(2 * p, r);
        for (int ciIdx = 0; ciIdx < nc && lbc[i] < rCut; ciIdx++){
            int cell = cands[ciIdx];
            if (cx.oppForkUb && (cx.oppForkHave[r] & BIT[cell]) && cx.oppForkUb[r][cell] <= lbc[i]) continue;
            Undo u; place(cell, (uint8_t)(32 * p + r), u);
            Val lb = -ONE;
            bool needFour = true;
            if (!HYPER && decisionRem - 1 > NOSTORE){
                Key ck; makeKey(q, 0, ck);
                Val clb = -ONE, cub = ONE;
                if (ttBounds(ck, clb, cub)){
                    if (-cub > lb) lb = -cub;
                    if (-clb < ONE && cx.oppForkUb && (!(cx.oppForkHave[r] & BIT[cell]) || -clb < cx.oppForkUb[r][cell])){
                        cx.oppForkHave[r] |= BIT[cell]; cx.oppForkUb[r][cell] = -clb;
                    }
                    if (lb >= rCut || -clb <= std::max(lbc[i], lb)) needFour = false;
                }
            }
            if (needFour){
                Val qCeil = fourTurnChanceCeiling(q, -rCut, -std::max(lbc[i], lb), dq);
                if (-qCeil > lb) lb = -qCeil;
            }
            unplace(cell, u);
            if (lb > -ONE && cx.fiveForkLb){
                if (!(cx.fiveForkHave[r] & BIT[cell]) || lb > cx.fiveForkLb[r][cell]){
                    cx.fiveForkHave[r] |= BIT[cell];
                    cx.fiveForkLb[r][cell] = lb;
                }
            }
            if (lb > lbc[i]){
                probeLo += tw[i] * (lb - lbc[i]);
                lbc[i] = lb;
                if (probeLo >= n * beta){ putCard(2 * p, r); cutVal = fastFdivPos(probeLo, (int)n); return true; }
            }
        }
        putCard(2 * p, r);
        maxAchievable -= tw[i] * (ubc[i] - lbc[i]);
    }
    return false;
}
static Val search(int p, int passes, Val alpha, Val beta, int dead){
    bool usePreFork = preForkValid && preForkSide == p && preForkRem == ncard[0] + ncard[1] && hdep < 0;
    preForkValid = false;
    if (ENDFAST && ncard[p]){ Val ev; if (endgameValue(p, passes, ev)) return ev; }
    int q = 1 - p;
    if (!ncard[p]) return passes + 1 >= 2 ? 0 : -node(q, passes + 1, -beta, -alpha, nullptr, true, dead);
    Val n = ncard[p];
    int tv[V], nt = 0; Val tw[V];
    {
        uint32_t pm = vmk[2 * p];
        if (CARD_DESC){
            while (pm){ int v = 32 - __builtin_clz(pm); pm ^= 1U << (v - 1); tv[nt] = v; tw[nt] = cnt[2 * p][v]; nt++; }
        } else {
            while (pm){ int v = __builtin_ctz(pm) + 1; pm &= pm - 1; tv[nt] = v; tw[nt] = cnt[2 * p][v]; nt++; }
        }
    }
    if (__builtin_expect(tid && rem0Rot(nt), 0)){
        int r = (int)((tid + nodes) % nt);
        int b[V]; Val c[V];
        for (int i = 0; i < nt; i++){ b[i] = tv[(i + r) % nt]; c[i] = tw[(i + r) % nt]; }
        for (int i = 0; i < nt; i++){ tv[i] = b[i]; tw[i] = c[i]; }
    }
    Ctx cx; prepareCtx(p, cx);
    SearchDepthGuard sdGuard(cx);
    const bool dp = (hdep < 0) && ((dead & pmask(p)) == pmask(p));
    const bool dq = (hdep < 0) && ((dead & pmask(q)) == pmask(q));
    Val lbc[V], ubc[V];
    for (int i = 0; i < nt; i++){ lbc[i] = dq ? (Val)0 : -ONE; ubc[i] = dp ? (Val)0 : ONE; }
    BB ownWin = dp ? 0 : ((cx.colTgt[2 * p] & ~colBB[2 * p]) & (cx.el | occ));
    BB enemyWin = (!dq && cx.thr) ? cx.ti[0].all : 0;
    bool haveQStops = false; int cachedQBase = 99; BB cachedQStops = 0;
    if (hdep < 0 && ncard[q] && cx.el && (ownWin || (!dq && cx.thr && enemyWin))){
        int fixed[12] = {}, raised[12] = {};
        bool guarded = false;
        if (!dq && cx.thr && enemyWin){
            int qb = cx.ti[0].E ? 0 : (cx.ti[0].O ? cx.ti[0].r1 : 99);
            if (qb <= V && cx.above[0][qb] > 0){
                cachedQStops = witnessBlockersKnown(colBB[2 * q], cx.ti[0], cx.el, cachedQBase);
                haveQStops = true;
                guarded = replyCapsFrom(q, enemyWin, cx.el, cachedQStops, cachedQBase, fixed, raised, &cx);
            }
        }
        Val lo = 0, hi = 0;
        const Val qUnit = (unsigned)ncard[q] < std::size(pointUnit) ? pointUnit[ncard[q]] : 0;
        for (int i = 0; i < nt; i++){
            int r = tv[i];
            if (ownWin & (cx.el | cx.lt[r])) lbc[i] = ubc[i] = ONE;
            else if (guarded){
                int th = std::max(fixed[r], std::min(r, raised[r]));
                int wins = th > V ? 0 : cx.above[0][th];
                Val pub = dp ? (qUnit ? -(Val)wins * qUnit : -scaledFloor(wins, ncard[q]))
                             : (qUnit ? (Val)(ncard[q] - 2 * wins) * qUnit : -scaledFloor(2 * wins - ncard[q], ncard[q]));
                if (pub < ubc[i]) ubc[i] = pub;
            }
            lo += tw[i] * lbc[i]; hi += tw[i] * ubc[i];
        }
        if (lo == hi || hi <= n * alpha) return fastDivPos(hi, (int)n);
        if (lo >= n * beta) return fastDivPos(lo, (int)n);
    }
    if (!dp && (hdep < 0 || (useForkMoves && LEAFC && hdep >= 2)) && n + ncard[q] >= forkMin && n >= 2 && ncard[q] && nocc + 1 < B * B){
        int byRank[12], unit = ncard[q] * ((int)n - 1);
        Val floor;
        if (usePreFork){
            floor = preForkFloor;
            memcpy(byRank, preForkByRank, sizeof byRank);
            if (useForkMoves){
                cx.forkDeals = preForkCtx.forkDeals; cx.forkMask = preForkCtx.forkMask;
                for (BB fm = cx.forkMask; fm; fm &= fm - 1){
                    int ci = ctz128(fm);
                    memcpy(cx.forkWins[ci], preForkCtx.forkWins[ci], sizeof(cx.forkWins[ci]));
                }
            }
        } else {
            int ownImm = (ownWin & cx.el) ? 0 : minVal(ownWin & occ);
            floor = thirdTurnLower(p, cx.el, ownImm, byRank, useForkMoves ? &cx : nullptr, haveQStops, cachedQBase, cachedQStops, false, 0, dq);
        }
        if (floor >= beta) return floor;
        const Val uUnit = (unsigned)unit < std::size(pointUnit) ? pointUnit[unit] : 0;
        Val sumLo = 0;
        for (int i = 0; i < nt; i++){
            int w = byRank[tv[i]];
            if (w){
                Val lb = dq ? (uUnit ? (Val)w * uUnit : scaledFloor(w, unit))
                            : (uUnit ? (Val)(2 * w - unit) * uUnit : scaledFloor(2 * w - unit, unit));
                if (lb > lbc[i]) lbc[i] = lb;
            }
            sumLo += tw[i] * lbc[i];
        }
        if (sumLo >= n * beta) return fastFdivPos(sumLo, (int)n);
    }
    const int decisionRem = ncard[p] + ncard[q];
    const BB qStopsCached = (haveQStops && cachedQBase < cx.minq[0]) ? cachedQStops : FULLM;
    if (!dq && oppForkSearch && hdep < 0 && alpha > -ONE && decisionRem >= oppForkSearch && decisionRem <= oppForkMax && n >= 2 && ncard[q] >= 2 && nocc + 2 < B * B && cx.el){
        Val cutVal;
        if (runOppFork(p, passes, alpha, n, nt, tv, tw, lbc, ubc, cx, qStopsCached, dp, cutVal)) return cutVal;
    }
    if (!dq && sixCeil && hdep < 0 && alpha > -ONE && decisionRem >= sixCeil && decisionRem <= sixMax && n >= 2 && ncard[q] >= 3 && nocc + 3 < B * B && cx.el){
        Val cutVal;
        if (runSixCeil(p, passes, alpha, n, nt, tv, tw, lbc, ubc, cx, qStopsCached, dp, decisionRem, cutVal)) return cutVal;
    }
    if (!dp && fiveProbe && hdep < 0 && beta < ONE && decisionRem >= fiveProbe && decisionRem <= fiveMax && n >= 3 && ncard[q] >= 2 && nocc + 2 < B * B && cx.el){
        Val cutVal;
        if (runFiveProbe(p, beta, n, nt, tv, tw, lbc, ubc, cx, qStopsCached, enemyWin, dq, decisionRem, cutVal)) return cutVal;
    }
    const bool remember = hdep < 0 && decisionRem >= decisionFrom;
    const bool frozenDraws = frozenDrawFrom && forkWindow && hdep >= 0 && LEAFC && decisionRem >= frozenDrawFrom;
    const bool idxDraws = !remember && !frozenDraws && hasAnyIndex() && hdep < 0 && decisionRem >= indexDecisionFrom && !thresholdKey();
    const bool progressive = proofFile && hdep < 0 && decisionRem >= progressiveFrom;
    if (__builtin_expect(remember || frozenDraws || idxDraws || progressive ||
                         ((USE_LINE_CAP || USE_PAIR_CAP || USE_KILL) && hdep < 0)
#if PS_SMALL3_RANKS >= 8
                         || (orderChance && hdep >= 0 && LEAFC)
#endif
                         , 0)){
        return searchTracked(p, passes, alpha, beta, dead, n, nt, tv, tw, lbc, ubc, cx,
                             remember, frozenDraws, idxDraws, progressive);
    }
    if (USE_STAR2 && beta < ONE && nt >= 2 && n + ncard[q] >= probeMin){
        Val probeLo = 0, probeHi = 0;
        for (int i = 0; i < nt; i++){ probeLo += tw[i] * lbc[i]; probeHi += tw[i] * ubc[i]; }
        if (probeLo >= n * beta) return fastFdivPos(probeLo, (int)n);
        if (probeHi <= n * alpha) return fastCdivPos(probeHi, (int)n);
        Val probeMaxHi = probeHi;
        if (probeMaxHi >= n * beta){
            Val phBase = ONE;
            if (PROBE == 1) phBase = beta; else if (PROBE >= 2){ phBase = beta + (ONE - beta) / PROBE; }
            if (phBase < -ONE + 1) phBase = -ONE + 1;
            for (int i = 0; i < nt && probeMaxHi >= n * beta; i++){
                if (lbc[i] == ubc[i] && hdep < 0) continue;
                Val rnum = n * beta - (probeLo - tw[i] * lbc[i]);
                Val rCut = tw[i] <= 2 ? -((-rnum) >> (tw[i] == 2)) : cdiv(rnum, tw[i]);
                Val ph = std::min(phBase, rCut);
                if (ph < -ONE + 1) ph = -ONE + 1;
                if (lbc[i] >= ph){ probeMaxHi -= tw[i] * (ubc[i] - lbc[i]); continue; }
                int col = 2 * p;
                Val ubOut = ubc[i];
                takeCard(col, tv[i]);
                Val r = maxNode(p, 0, tv[i], passes, lbc[i], ph, true, cx, dead, 0, &ubOut);
                putCard(col, tv[i]);
                if (__builtin_expect(aborted, 0)) return 0;
                if (ubOut < ubc[i]){
                    probeHi -= tw[i] * (ubc[i] - ubOut);
                    probeMaxHi -= tw[i] * (ubc[i] - ubOut);
                    ubc[i] = ubOut;
                    if (probeHi <= n * alpha) return fastCdivPos(probeHi, (int)n);
                }
                if (r > lbc[i]){
                    probeLo += tw[i] * (r - lbc[i]);
                    lbc[i] = r;
                    if (probeLo >= n * beta) return fastFdivPos(probeLo, (int)n);
                }
                probeMaxHi -= tw[i] * (ubc[i] - lbc[i]);
            }
        }
    }
    Val S = 0, restLb = 0, restUb = 0;
    for (int i = 0; i < nt; i++){ restLb += tw[i] * lbc[i]; restUb += tw[i] * ubc[i]; }
    int order[V]; for (int i = 0; i < nt; i++) order[i] = i;
    if (drawOrder && hdep < 0){
        Val key[V];
        for (int i = 0; i < nt; i++){
            key[i] = drawOrder == 1 ? tw[i] * (ubc[i] - lbc[i]) : drawOrder == 2 ? -(tw[i] * (ubc[i] - lbc[i])) : drawOrder == 3 ? lbc[i] : -ubc[i];
            int j = i;
            while (j && key[order[j - 1]] < key[i]){ order[j] = order[j - 1]; --j; }
            order[j] = i;
        }
    }
    for (int step = 0; step < nt; step++){
        int i = order[step];
        Val w = tw[i];
        restLb -= w * lbc[i]; restUb -= w * ubc[i];
        int shift = w == 2;
        Val a = n * alpha - S - restUb, b = n * beta - S - restLb;
        Val ai = w <= 2 ? a >> shift : fdiv(a, w), bi = w <= 2 ? -((-b) >> shift) : cdiv(b, w);
        if (ubc[i] <= ai) return fastCdivPos(S + w * ubc[i] + restUb, (int)n);
        if (lbc[i] >= bi) return fastFdivPos(S + w * lbc[i] + restLb, (int)n);
        Val best;
        if (lbc[i] == ubc[i]) best = lbc[i];
        else {
            Val lo = ai > lbc[i] - 1 ? ai : lbc[i] - 1; if (lo < -ONE) lo = -ONE;
            Val hi = bi < ubc[i] + 1 ? bi : ubc[i] + 1; if (hi > ONE) hi = ONE;
            if (forkWindow){ lo = std::max(lo, lbc[i]); hi = std::min(hi, ubc[i]); }
            int col = 2 * p;
            takeCard(col, tv[i]);
            best = maxNode(p, 0, tv[i], passes, lo, hi, false, cx, dead);
            putCard(col, tv[i]);
            if (forkWindow) best = std::clamp(best, lbc[i], ubc[i]);
        }
        if (best <= ai) return fastCdivPos(S + w * best + restUb, (int)n);
        if (best >= bi) return fastFdivPos(S + w * best + restLb, (int)n);
        S += w * best;
    }
    return fastDivPos(S, (int)n);
}
#else
static Val search(int p, int passes, Val alpha, Val beta, int dead){
#ifdef PS_SMALL3_TWO
    if(smallEndCards>=4 && hdep<0 && ncard[p]==2 && ncard[1-p]==2 && nocc+4<=16)return fourCardEnd(p,alpha,beta);
#endif
    if (ENDFAST && ncard[p]){ Val ev; if (endgameValue(p, passes, ev)) return ev; }
    int q = 1 - p;
    if (!ncard[p]) return passes + 1 >= 2 ? 0 : -node(q, passes + 1, -beta, -alpha, nullptr, true, dead);
    Val n = ncard[p];
    int tc[20], tv[20], nt = 0; Val tw[20];
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    {
        uint32_t pm = vmk[2 * p];
        if (CARD_DESC){
            while (pm){ int v = 32 - __builtin_clz(pm); pm ^= 1U << (v - 1); tc[nt] = 0; tv[nt] = v; tw[nt] = cnt[2 * p][v]; nt++; }
        } else {
            while (pm){ int v = __builtin_ctz(pm) + 1; pm &= pm - 1; tc[nt] = 0; tv[nt] = v; tw[nt] = cnt[2 * p][v]; nt++; }
        }
    }
#else
    for (int vi = 0; vi < V; vi++){
        int v = CARD_DESC ? V - vi : vi + 1;
        for (int pc = 0; pc < C; pc++) if (cnt[2 * p + pc][v]){ tc[nt] = pc; tv[nt] = v; tw[nt] = cnt[2 * p + pc][v]; nt++; }
    }
#endif
    if (tid && rem0Rot(nt)){                                     /* Lazy SMP: helpers start with a different card */
        int r = (int)((tid + nodes) % nt);
        int a[20], b[20]; Val c[20];
        for (int i = 0; i < nt; i++){ a[i] = tc[(i + r) % nt]; b[i] = tv[(i + r) % nt]; c[i] = tw[(i + r) % nt]; }
        for (int i = 0; i < nt; i++){ tc[i] = a[i]; tv[i] = b[i]; tw[i] = c[i]; }
    }
    Ctx cx; prepareCtx(p, cx);
    Val lbc[20], ubc[20];
#ifdef PS_SMALL3_TWO
    int decisionRem=ncard[p]+ncard[q];
    bool remember=hdep<0 && decisionRem>=decisionFrom && useTriples;
    Key decision[8];
#elif defined(PS_SMALL3_RANKS)
    int decisionRem=ncard[p]+ncard[q];
    bool remember=hdep<0 && decisionRem>=decisionFrom;
    Key decision[V];
#endif
    for (int i = 0; i < nt; i++){ lbc[i] = -ONE; ubc[i] = ONE; }
#ifdef PS_SMALL3_RANKS
    BB ownWin=(cx.colTgt[2*p]&~colBB[2*p])&(cx.el|occ);
    BB enemyWin=cx.thr?cx.ti[0].all:0;
    bool haveQStops=false; int cachedQBase=99; BB cachedQStops=0;
    if (C==1 && hdep<0 && ncard[q] && cx.el && (ownWin || (cx.thr && enemyWin))){
        int fixed[12]={},raised[12]={};
        bool guarded=false;
        if(cx.thr && enemyWin){
            cachedQStops=witnessBlockersKnown(colBB[2*q], cx.ti[0], cx.el, cachedQBase);
            haveQStops=true;
            guarded=replyCapsFrom(q, enemyWin, cx.el, cachedQStops, cachedQBase, fixed, raised, &cx);
        }
        Val lo=0,hi=0;
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
        const Val qUnit = (unsigned)ncard[q] < std::size(pointUnit) ? pointUnit[ncard[q]] : 0;
#endif
        for(int i=0;i<nt;i++){
            int r=tv[i];
            if(ownWin&(cx.el|cx.lt[r])) lbc[i]=ubc[i]=ONE;
            else if(guarded){
                int th=std::max(fixed[r],std::min(r,raised[r]));
                int wins=th>V?0:cx.above[0][th];
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
                ubc[i]=qUnit ? (Val)(ncard[q]-2*wins)*qUnit : (ONE-(2*(Val)wins*ONE)/ncard[q]);
#else
                ubc[i]=ONE-(2*(Val)wins*ONE)/ncard[q];
#endif
            }
            lo+=tw[i]*lbc[i];hi+=tw[i]*ubc[i];
        }
        if(lo==hi || hi<=n*alpha)return fastDivPos(hi,(int)n);
        if(lo>=n*beta)return fastDivPos(lo,(int)n);
    }
    if(C==1 && (hdep<0 || (useForkMoves && LEAFC && hdep>=2)) && n+ncard[q]>=forkMin && n>=2 && ncard[q] && nocc+1<B*B){
        int byRank[12],unit=ncard[q]*((int)n-1);
        int ownImm=(ownWin&cx.el)?0:minVal(ownWin&occ);
        Val floor=thirdTurnLower(p,cx.el,ownImm,byRank,useForkMoves?&cx:nullptr,haveQStops,cachedQBase,cachedQStops);
        if(floor>=beta)return floor;
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
        const Val uUnit = (unsigned)unit < std::size(pointUnit) ? pointUnit[unit] : 0;
        for(int i=0;i<nt;i++){
            int w=byRank[tv[i]];
            if(w){
                Val lb=uUnit ? (Val)(2*w-unit)*uUnit : scaledFloor(2*w-unit,unit);
                if(lb>lbc[i])lbc[i]=lb;
            }
        }
#else
        for(int i=0;i<nt;i++){
            Val lb=scaledFloor(2*byRank[tv[i]]-unit,unit);
            lbc[i]=std::max(lb,lbc[i]);
        }
#endif
    }
#endif
#ifdef PS_SMALL3_TWO
    if(useTriples && (hdep<0 || (policyWidth && LEAFC))){
        tripleOptions(cx.triples,dead);cx.triplesReady=true;
        const auto &us=cx.triples.side[p],&them=cx.triples.side[q];
        Val sumLo=0,sumHi=0;
        for(int i=0;i<nt;i++){
            int bit=1<<(tv[i]-1),j=tc[i];
            if(threatCells(2*p+j)&(cx.el|cx.lt[tv[i]])){lbc[i]=ubc[i]=ONE;}
            else{
                int h=us.hand[0]^(j?0:bit),g=us.hand[1]^(j?bit:0);
                ubc[i]=choiceBound(h,g,them.bag,ongoing(h,us.family[0]),ongoing(g,us.family[1]),us.choices,1);
                lbc[i]=-choiceBound(them.hand[0],them.hand[1],us.bag-bagCode[bit],them.family[0],them.family[1],them.choices,1+tv[i]);
            }
            if(remember){
                makeKey(p,passes,decision[i],0,0,0,4*tc[i]+tv[i]);
                readDecision(decision[i],decisionRem,lbc[i],ubc[i]);
            }
            sumLo+=lbc[i];sumHi+=ubc[i];
        }
        if(sumLo==sumHi || sumHi<=n*alpha)return sumHi/n;
        if(sumLo>=n*beta)return sumLo/n;
    }
#endif
#ifdef PS_SMALL3_TWO
    if(cx.triplesReady && hdep<0 && n+ncard[q]>=eagerFrom){
        Val lo=0,hi=0;
        for(int i=0;i<nt;i++){
            if(lbc[i]<ubc[i]){
                int c=2*p+tc[i],r=tv[i];takeCard(c,r);
                cx.rangeBestHi=(int64_t)ONE;
                Val lower=maxNode(p,tc[i],r,passes,-ONE,ONE,false,cx,dead,2);
                putCard(c,r);
                lbc[i]=std::max(lbc[i],lower);ubc[i]=std::min(ubc[i],(Val)cx.rangeBestHi);
            }
            lo+=lbc[i];hi+=ubc[i];
        }
        if(lo==hi || hi<=n*alpha)return hi/n;
        if(lo>=n*beta)return lo/n;
    }
#endif
    if (__builtin_expect(USE_LINE_CAP && hdep < 0, 0)){
        int a = vmk[2 * p], d = vmk[2 * q];
        int sp = shownRanks(p), sq = shownRanks(q);
        for (int i = 0; i < nt; i++){
            int bit = 1 << (tv[i] - 1), rest = a ^ bit;
            ubc[i] = lineEntry(rest, sp | bit, d).defend[0];
            lbc[i] = -afterDefence(d, sq, rest, tv[i], 0);
        }
    }
    if (__builtin_expect(USE_PAIR_CAP && hdep < 0, 0)){
        PairSide us = pairSide(p,dead), them = pairSide(q,dead);
        for (int i = 0; i < nt; i++){
            int bit = 1 << (tv[i]-1);
            ubc[i] = pairDraw(us.a,us.b,them.bag,us.x,us.y,tc[i],bit);
            lbc[i] = -pairReply(them.a,them.b,us.bag-ternaryHand[bit],them.x,them.y,tv[i]);
        }
    }
#ifdef PS_CORRIDOR_FFI
    if (corridorLimit && hdep < 0 && ncard[0]+ncard[1] >= corridorMin){
        uint64_t r[1+4*5];
        corridorQuery(p,true,r);
        Val unit = ONE/(Val)r[0], sumLo = 0, sumHi = 0;
        for (int i = 0; i < nt; i++){
            int j = tc[i]*V+tv[i]-1;
            lbc[i] = std::max(lbc[i],-unit*(Val)r[1+j]);
            ubc[i] = std::min(ubc[i], unit*(Val)r[1+2*V+j]);
            sumLo += tw[i]*lbc[i]; sumHi += tw[i]*ubc[i];
        }
        if (sumLo == sumHi || sumHi <= n*alpha) return sumHi/n;
        if (sumLo >= n*beta) return sumLo/n;
    }
#endif
    if (__builtin_expect(USE_KILL && C == 1 && nocc && ncard[q] && ncard[0] + ncard[1] >= KILL_MIN && !((dead >> (2 * q)) & 1), 0)){
        BB I; int nl = liveInter(2 * q, I);                       /* per card: a killing move gives value >= 0, = 0 if p is dead */
        if (nl > 0){
            bool pd = (dead >> (2 * p)) & 1;
            for (int i = 0; i < nt; i++){
                takeCard(2 * p, tv[i]); bool k = killWith(p, tv[i], 2 * q, I); putCard(2 * p, tv[i]);
                if (k){ lbc[i] = 0; if (pd) ubc[i] = 0; }
            }
        }
    }
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    bool frozenDraws=frozenDrawFrom && forkWindow && hdep>=0 && LEAFC && decisionRem>=frozenDrawFrom;
    bool idxDraws=!remember && !frozenDraws && hasAnyIndex() && hdep<0 && decisionRem>=indexDecisionFrom && !thresholdKey();
    if(__builtin_expect(remember || frozenDraws || idxDraws, 0)){
        Key board;makeKey(p,passes,board);
        for(int i=0;i<nt;i++){
            decision[i]=board;
            // The low bits keep any permanent-stone cover thresholds.
            decision[i].c|=(1ULL<<62) | ((uint64_t)rkv[tv[i]]<<56);
            hashBoardKey(decision[i]);
            if(frozenDraws){
                auto r=fixedProof(decision[i]);
                lbc[i]=std::max(lbc[i],r.lo);ubc[i]=std::min(ubc[i],r.hi);
                if(lbc[i]>ubc[i] && !aborted)contradiction("draw bounds",p,passes,(long long)lbc[i],(long long)ubc[i],10*tc[i]+tv[i]);
            }else if(idxDraws){
                auto r=readAnyIndex(decision[i]);
                lbc[i]=std::max(lbc[i],r.lo);ubc[i]=std::min(ubc[i],r.hi);
                if(lbc[i]>ubc[i] && !aborted)contradiction("index draw bounds",p,passes,(long long)lbc[i],(long long)ubc[i],10*tc[i]+tv[i]);
            }else readDecision(decision[i],decisionRem,lbc[i],ubc[i]);
        }
    }
#endif
    bool simpleProbe=true;
#ifdef PS_SMALL3_TWO
    if(cx.triplesReady && groupDraws && hdep<0){
        const auto &s=cx.triples.side[p];
        int kept=0;
        for(int j=0;j<nt;j++){
            int bit=1<<(tv[j]-1),other=-1;
            if(!((s.family[0]|s.family[1])&~bit))
                for(int k=0;k<kept;k++)if(tv[k]==tv[j]){other=k;break;}
            if(other>=0){
                tw[other]+=tw[j];lbc[other]=std::max(lbc[other],lbc[j]);ubc[other]=std::min(ubc[other],ubc[j]);
                if(lbc[other]>ubc[other] && !aborted){dumpDraws("grouped draws",tc,tv,tw,lbc,ubc,nt);contradiction("grouped draws",p,passes,(long long)lbc[other],(long long)ubc[other],10*tc[j]+tv[j]);}
            } else {
                if(kept!=j){
                    tc[kept]=tc[j];tv[kept]=tv[j];tw[kept]=tw[j];lbc[kept]=lbc[j];ubc[kept]=ubc[j];
                    if(remember)decision[kept]=decision[j];
                }
                ++kept;
            }
        }
        nt=kept;
    }
    if(remember && decisionRem>=scoutFrom && nt>=2 && (scoutCount<0 || beta-alpha<=ONE/32)){
        simpleProbe=false;
        bool publish=scoutCount<0 && proofFile && decisionRem>=std::max(11,proofRem);
        Key current;
        if(publish)makeKey(p,passes,current);
        Val unit=ONE;
        for(int k=2;k<ncard[p];k++)unit/=k;
        for(int k=2;k<=ncard[q];k++)unit/=k;
        for(int round=0;scoutCount<0 || round<scoutCount;round++){
            Val low=0,high=0,mid=0;
            int open=0,i=-1;
            for(int j=0;j<nt;j++){
                lbc[j]=cdiv(lbc[j],unit)*unit;ubc[j]=fdiv(ubc[j],unit)*unit;
                if(lbc[j]>ubc[j] && !aborted)contradiction("draw bounds 2",p,passes,(long long)lbc[j],(long long)ubc[j],10*tc[j]+tv[j]);
                low+=tw[j]*lbc[j];high+=tw[j]*ubc[j];mid+=tw[j]*(lbc[j]+(ubc[j]-lbc[j])/2);
                if(ubc[j]>lbc[j]){
                    open+=(int)tw[j];
                    if(i<0 || tw[j]*(ubc[j]-lbc[j])>tw[i]*(ubc[i]-lbc[i]))i=j;
                }
            }
            if(low>=n*beta || low==high)return low/n;
            if(high<=n*alpha)return high/n;
            Val target=lbc[i]+(ubc[i]-lbc[i])/2+(n*beta-mid)/open;
            if(scoutCount<0){
                if(publish){
                    saveProof(current,LOWER,low/n);saveProof(current,UPPER,high/n);
                    Val knownLo=-ONE,knownHi=ONE;readDecision(current,decisionRem,knownLo,knownHi);
                    if(knownLo>=beta || knownLo==knownHi)return knownLo;
                    if(knownHi<=alpha)return knownHi;
                }
                Val goal=std::clamp(mid,n*alpha+1,n*beta);
                goal=std::clamp(goal,low+(high-low)/8,high-(high-low)/8);
                target=lbc[i]+(Val)((__int128)(goal-low)*(ubc[i]-lbc[i])/(high-low));
            }
            target=std::clamp(cdiv(target,unit)*unit,lbc[i]+unit,ubc[i]);
            int c=2*p+tc[i],r=tv[i];
            takeCard(c,r);
            Val answer=maxNode(p,tc[i],r,passes,target-1,target,false,cx,dead);
            putCard(c,r);
            if(aborted)return 0;
            if(answer>=target){
                lbc[i]=std::max(lbc[i],answer);saveDecision(decision[i],decisionRem,LOWER,answer);
            } else {
                ubc[i]=std::min(ubc[i],answer);saveDecision(decision[i],decisionRem,UPPER,answer);
            }
        }
    }
#endif
#ifdef PS_SMALL3_RANKS
    bool progressive=proofFile && hdep<0 && decisionRem>=progressiveFrom;
#ifdef PS_SMALL3_TWO
    progressive=progressive && useTriples;
#endif
    Key parent{};Val runningLo=0,runningHi=0;
    auto publish=[&](){
        if(runningLo>runningHi && !aborted){dumpDraws("running sum",tc,tv,tw,lbc,ubc,nt);contradiction("running sum",p,passes,(long long)runningLo,(long long)runningHi);}
        if(!aborted){
            saveProof(parent,LOWER,cdiv(runningLo,n));
            saveProof(parent,UPPER,fdiv(runningHi,n));
        }
    };
    auto watchDraw=[&](int i,Val otherLo,Val otherHi){
        if(!progressive)return;
        cx.progressParent=&parent;cx.progressDraw=remember?&decision[i]:nullptr;
        cx.otherLo=otherLo;cx.otherHi=otherHi;cx.drawWeight=tw[i];cx.drawCount=n;
    };
    if(__builtin_expect(progressive, 0)){
        makeKey(p,passes,parent);
        for(int i=0;i<nt;i++){
            runningLo+=tw[i]*lbc[i];runningHi+=tw[i]*ubc[i];
        }
        publish();
    }
#endif
    if (simpleProbe && USE_STAR2 && beta < ONE && nt >= 2 && n + ncard[q] >= probeMin){
        Val probeLo = 0;
        for (int i = 0; i < nt; i++) probeLo += tw[i] * lbc[i];
        if (probeLo >= n * beta) return fastFdivPos(probeLo, (int)n);
        Val phBase = ONE;                                         /* PS_PROBE: cap of the probe window (a probe only needs a lower bound) */
        if (PROBE == 1) phBase = beta; else if (PROBE >= 2){ phBase = beta + (ONE - beta) / PROBE; }
        if (phBase < -ONE + 1) phBase = -ONE + 1;
        for (int i = 0; i < nt; i++){
            if (lbc[i] == ubc[i] && (hdep < 0
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
                || frozenDraws
#endif
            )) continue;
            Val rnum = n * beta - (probeLo - tw[i] * lbc[i]);
            Val rCut = tw[i] <= 2 ? -((-rnum) >> (tw[i] == 2)) : cdiv(rnum, tw[i]);
            Val ph = std::min(phBase, rCut);
            if (ph < -ONE + 1) ph = -ONE + 1;
            if (lbc[i] >= ph) continue;
            int col = 2 * p + tc[i];
            takeCard(col, tv[i]);
#ifdef PS_SMALL3_RANKS
            watchDraw(i,runningLo-tw[i]*lbc[i],runningHi-tw[i]*ubc[i]);
#endif
            Val r = maxNode(p, tc[i], tv[i], passes, lbc[i], ph, true, cx, dead);
            putCard(col, tv[i]);
            if (aborted) return 0;                                /* stopped helper: r is a dummy, not a bound (it used to trip the running-sum check below) */
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
            // A probe explores one move. An optimistic horizon can put it
            // above the proven ceiling for the whole observed draw.
            if(frozenDraws)r=std::min(r,ubc[i]);
#endif
#ifdef PS_SMALL3_RANKS
            if(remember && r>lbc[i])saveDecision(decision[i],decisionRem,LOWER,r);
            if(progressive && r>lbc[i]){
                runningLo+=tw[i]*(r-lbc[i]);publish();
                if(runningLo>=n*beta)return fastFdivPos(runningLo,(int)n);
            }
#endif
            if (r > lbc[i]){
                probeLo += tw[i] * (r - lbc[i]);
                lbc[i] = r;
                if (probeLo >= n * beta) return fastFdivPos(probeLo, (int)n);
            }
        }
    }
    Val S = 0, restLb = 0, restUb = 0;
    for (int i = 0; i < nt; i++){ restLb += tw[i] * lbc[i]; restUb += tw[i] * ubc[i]; }
#if PS_SMALL3_RANKS >= 8 && !defined(PS_SMALL3_TWO)
    int order[V]; for (int i = 0; i < nt; i++) order[i] = i;
    bool byWidth=orderChance && hdep>=0 && LEAFC;
    if(byWidth){
        Val width[V];
        for(int i=0;i<nt;i++){
            width[i]=tw[i]*(ubc[i]-lbc[i]);
            int j=i;
            while(j && width[order[j-1]]<width[i]){order[j]=order[j-1];--j;}
            order[j]=i;
        }
    } else if (drawOrder && hdep < 0){
        Val key[V];
        for (int i = 0; i < nt; i++){
            key[i] = drawOrder == 1 ? tw[i] * (ubc[i] - lbc[i]) : drawOrder == 2 ? -(tw[i] * (ubc[i] - lbc[i])) : drawOrder == 3 ? lbc[i] : -ubc[i];
            int j = i;
            while (j && key[order[j - 1]] < key[i]){ order[j] = order[j - 1]; --j; }
            order[j] = i;
        }
    }
    for(int step=0;step<nt;step++){
        int i=order[step];
#else
    /* PS_DRAW_ORDER (experiment): order in which the drawn cards get their full search, by the bounds known after
       the probes: 1 widest interval first, 2 narrowest first, 3 highest lower bound first, 4 lowest upper bound first. */
    int order[20]; for (int i = 0; i < nt; i++) order[i] = i;
    if (drawOrder && hdep < 0){
        Val key[20];
        for (int i = 0; i < nt; i++){
            key[i] = drawOrder == 1 ? tw[i] * (ubc[i] - lbc[i]) : drawOrder == 2 ? -(tw[i] * (ubc[i] - lbc[i])) : drawOrder == 3 ? lbc[i] : -ubc[i];
            int j = i;
            while (j && key[order[j - 1]] < key[i]){ order[j] = order[j - 1]; --j; }
            order[j] = i;
        }
    }
    for(int step=0;step<nt;step++){
        int i=order[step];
#endif
        Val w = tw[i];
        restLb -= w * lbc[i]; restUb -= w * ubc[i];
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
        // Each drawn rank has one or two copies. Arithmetic right shift is
        // floor division, including for negative score windows.
        int shift=w==2;static_assert((-3>>1)==-2);
        Val a=n*alpha-S-restUb,b=n*beta-S-restLb;
        Val ai=w<=2?a>>shift:fdiv(a,w),bi=w<=2?-((-b)>>shift):cdiv(b,w);
#else
        Val ai = fdiv(n * alpha - S - restUb, w), bi = cdiv(n * beta - S - restLb, w);
#endif
        if (ubc[i] <= ai) return fastCdivPos(S + w * ubc[i] + restUb, (int)n);
        if (lbc[i] >= bi) return fastFdivPos(S + w * lbc[i] + restLb, (int)n);
        Val best;
        if (lbc[i] == ubc[i]) best = lbc[i];
        else {
#ifdef PS_SMALL3_RANKS
            watchDraw(i,S+restLb,S+restUb);
#endif
            Val lo = ai > lbc[i] - 1 ? ai : lbc[i] - 1; if (lo < -ONE) lo = -ONE;
            Val hi = bi < ubc[i] + 1 ? bi : ubc[i] + 1; if (hi > ONE) hi = ONE;
#ifdef PS_SMALL3_TWO
            if(cx.triplesReady){lo=std::max(lo,lbc[i]);hi=std::min(hi,ubc[i]);}
#endif
#ifdef PS_SMALL3_RANKS
            if(forkWindow){lo=std::max(lo,lbc[i]);hi=std::min(hi,ubc[i]);}
#endif
            int col = 2 * p + tc[i];
            takeCard(col, tv[i]);
            best = maxNode(p, tc[i], tv[i], passes, lo, hi, false, cx, dead);
            putCard(col, tv[i]);
#ifdef PS_SMALL3_RANKS
            if(remember)saveDecision(decision[i],decisionRem,best<=lo?UPPER:best>=hi?LOWER:EXACT,best);
#ifndef PS_SMALL3_TWO
            if(frozenDraws && !aborted && decisionRem>=proofRem){
                // A pessimistic deadline certifies a lower bound; an optimistic
                // one certifies an upper bound. Discard the opposite cutoff.
                bool lower=(p==LEAFR?LEAFC:-LEAFC)<0;
                if(lower && best>lo)saveProof(decision[i],LOWER,best);
                if(!lower && best<hi)saveProof(decision[i],UPPER,best);
            }
#endif
#endif
#ifdef PS_SMALL3_TWO
            if(cx.triplesReady)best=std::clamp(best,lbc[i],ubc[i]);
#endif
#ifdef PS_SMALL3_RANKS
            if(forkWindow)best=std::clamp(best,lbc[i],ubc[i]);
#endif
        }
        if (best <= ai) return fastCdivPos(S + w * best + restUb, (int)n);
        if (best >= bi) return fastFdivPos(S + w * best + restLb, (int)n);
        S += w * best;
#ifdef PS_SMALL3_RANKS
        if(progressive && lbc[i]!=ubc[i]){
            runningLo=S+restLb;runningHi=S+restUb;publish();
            Val l=-ONE,h=ONE;readDecision(parent,decisionRem,l,h);
            if(l>=beta || l==h)return l;
            if(h<=alpha)return h;
        }
#endif
    }
    return fastDivPos(S, (int)n);
}
#endif


/* ---------------- certificate size (PS_CERT=1, measurement only) ----------------
 * After a full solve: number of distinct positions in the proof "player `side` can guarantee the game value":
 * at side's decisions ONE optimal move is followed, at the opponent's decisions ALL moves, at chance nodes all cards.
 * The two proofs (side 0 and side 1) together are a complete certificate of the exact value. */
static std::unordered_map<uint64_t, uint8_t> CERTSEEN;
static uint64_t certN[80], certLeaf; static int CERTCAP = 0;
static void certDFS(int p, int passes, int side, int dead){
    int q = 1 - p;
    if (USE_THREAT && sureWin(p)){ certLeaf++; return; }
    for (int col = 0; col < 4; col++) if (((pmask(0) | pmask(1)) >> col & 1) && !(dead >> col & 1) && !aliveCol(col)) dead |= 1 << col;
    bool dp = (dead & pmask(p)) == pmask(p), dq = (dead & pmask(q)) == pmask(q);
    if (dp && dq){ certLeaf++; return; }
    int rem = ncard[0] + ncard[1];
    if (!rem){ certLeaf++; return; }
    if (CERTCAP){                                               /* PS_CERT=2: static ">= 0 for side" is a leaf when the exact value is 0 */
        bool oppDead = side == p ? dq : dp;
        bool kill = !oppDead && side == p && USE_KILL && C == 1 && ncard[p] && ncard[q] && rem >= KILL_MIN && killAll(p, 2 * q);
        if ((oppDead || kill) && node(p, passes, -ONE, ONE, nullptr, true, dead) == 0){ certLeaf++; return; }
    }
    Key k; makeKey(p, passes, k);
    uint64_t id = k.h ^ mix(k.h2 + 0x9E3779B97F4A7C15ULL * (uint64_t)(side + 1));
    if (!CERTSEEN.emplace(id, 1).second) return;
    certN[rem]++;
    if (ENDFAST && ncard[p]){ Val ev; if (endgameValue(p, passes, ev)) return; }
    if (!ncard[p]){ if (passes + 1 < 2) certDFS(q, passes + 1, side, dead); return; }
    Ctx cx; prepareCtx(p, cx);
    for (int v = 1; v <= V; v++) for (int pc = 0; pc < C; pc++){
        int col = 2 * p + pc; if (!cnt[col][v]) continue;
        takeCard(col, v);
        BB mvs = cx.el | (occ & cx.lt[v]);
        uint8_t code = (uint8_t)(col * 16 + v);
        if (!mvs){ if (passes + 1 < 2) certDFS(q, passes + 1, side, dead); }
        else if (threatCells(col) & mvs){ certLeaf++; }
        else if (p == side){
            Val best = -2 * ONE; int bi = -1; bool bseen = false;
            BB m = mvs;
            while (m){
                int i = ctz128(m); m &= m - 1;
                Undo u; place(i, code, u);
                Val r = -node(q, 0, -ONE, ONE, nullptr, true, dead);
                Key kc; makeKey(q, 0, kc);
                bool seen = CERTSEEN.count(kc.h ^ mix(kc.h2 + 0x9E3779B97F4A7C15ULL * (uint64_t)(side + 1))) > 0;
                unplace(i, u);
                if (r > best || (r == best && seen && !bseen)){ best = r; bi = i; bseen = seen; }
            }
            Undo u; place(bi, code, u); certDFS(q, 0, side, dead); unplace(bi, u);
        } else {
            BB m = mvs;
            while (m){ int i = ctz128(m); m &= m - 1; Undo u; place(i, code, u); certDFS(q, 0, side, dead); unplace(i, u); }
        }
        putCard(col, v);
    }
}

/* ---------------- state handling, parallel split ---------------- */
struct State { uint8_t top[NCELL]; uint8_t cnt[4][16]; int p, passes; };
static void saveState(State &s, int p, int passes){ memcpy(s.top, top, sizeof top); memcpy(s.cnt, cnt, sizeof cnt); s.p = p; s.passes = passes; }
static void clearBoard(){
#ifdef PS_SMALL3_RANKS
    memset(torus,0,sizeof(torus));memset(handCode,0,sizeof(handCode));memset(handLo,0,sizeof(handLo));memset(handHi,0,sizeof(handHi));
#endif
    memset(top, 0, sizeof top); occ = 0; for (int c = 0; c < 4; c++) colBB[c] = 0; for (int v = 0; v < 16; v++) valBB[v] = 0;
    nocc = 0; bx0 = bx1 = by0 = by1 = 0; memset(sc, 0, sizeof sc); memset(nf, 0, sizeof nf);
    memset(cnt, 0, sizeof cnt); memset(vmk, 0, sizeof vmk); ncard[0] = ncard[1] = 0;
    for (int c = 0; c < 4; c++) wit[c] = -1;
}
static void loadState(const State &s){
    clearBoard();
    for (int i = 0; i < NCELL; i++) if (s.top[i]){ Undo u; place(i, s.top[i], u); }
    for (int c = 0; c < 4; c++) for (int v = 1; v <= V; v++) for (int j = 0; j < s.cnt[c][v]; j++) putCard(c, v);
}
static void initialState(){
    clearBoard();
    for (int p = 0; p < 2; p++) for (int pc = 0; pc < C; pc++) for (int v = 1; v <= V; v++) for (int j = 0; j < K; j++) putCard(2 * p + pc, v);
}
static std::vector<State> tasks; static std::set<std::pair<uint64_t, uint64_t>> seenTask;
static void collect(int p, int passes, int depth){
    if (depth == SPLIT){
        Key k; makeKey(p, passes, k);
        if (!seenTask.insert({k.h, k.h2}).second) return;
        State s; saveState(s, p, passes); tasks.push_back(s);
        return;
    }
    if (!ncard[p]) return;
    BB el = emptyLegal();
    for (int pc = 0; pc < C; pc++) for (int v = 1; v <= V; v++){
        int col = 2 * p + pc; if (!cnt[col][v]) continue;
        takeCard(col, v); uint8_t code = (uint8_t)(col * 16 + v);
        BB mvs = el | (occ & ltMask(v));
        while (mvs){
            int i = ctz128(mvs); mvs &= mvs - 1;
            if (winsAt(i, col)) continue;
            Undo u; place(i, code, u);
            collect(1 - p, 0, depth + 1);
            unplace(i, u);
        }
        putCard(col, v);
    }
}
static std::string frac(Val r){
    __int128 R = r, O = ONE, gg = gcd128(R, O); if (!gg) gg = O;
    if (R == 0) return "0/1";
    return i2s(R / gg) + "/" + i2s(O / gg);
}
static bool readPos(int &p, int &passes){
    int n; clearBoard();
    if (scanf("%d %d %d", &p, &passes, &n) != 3) return false;
    for (int i = 0; i < n; i++){
        int x, y, c, v; if (scanf("%d %d %d %d", &x, &y, &c, &v) != 4) return false;
        int X = CEN + x, Y = CEN + y;
        if (X < 0 || Y < 0 || X >= G || Y >= G || c < 0 || c > 3 || (c & 1) >= C || v < 1 || v > V){ fprintf(stderr, "bad cell in position\n"); exit(1); }
        Undo u; place(X * G + Y, (uint8_t)(c * 16 + v), u);
    }
    for (int c = 0; c < 4; c++) for (int v = 1; v <= V; v++){
        int k; if (scanf("%d", &k) != 1) return false;
        if (k && (c & 1) >= C){ fprintf(stderr, "bad deck in position\n"); exit(1); }
        for (int j = 0; j < k; j++) putCard(c, v);
    }
    return true;
}

/* ---------------- play mode: games between policies, exact regret of every decision ----------------
 * Every decision (state s, drawn card c) of every player gets exact Q*(s,c,a) for all legal moves a (child values
 * from the solver, shared table across games). regret = max_a Q* - Q*(chosen). By the performance-difference
 * identity, E[sum of seat-k regrets] = V*(s0, seat k) - E[result of seat k] when the other seat plays optimally,
 * so the mean regret sum is an unbiased, low-variance estimate of the policy's loss against perfect play. */
static thread_local uint64_t rngS;
static inline uint64_t rnd(){ uint64_t z = (rngS += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
/* exact value of a move (card already taken) */
static Val exactQ(int p, int col, int v, int cell){
    if (winsAt(cell, col)) return ONE;
    Undo u; place(cell, (uint8_t)(col * 16 + v), u);
    for (int c = 0; c < 4; c++) wit[c] = -1;
    Val r = -node(1 - p, 0, -ONE - 1, ONE + 1, nullptr, true, 0);
    unplace(cell, u);
    return r;
}
/* depth-limited value of a move (card already taken), heuristic table */
static Val heurQ(int p, int col, int v, int cell, int d){
    if (winsAt(cell, col)) return ONE;
    uint64_t *T0 = TBL; uint64_t NB0 = NBUCKET; TBL = TBLH; NBUCKET = NBUCKETH;
    Undo u; place(cell, (uint8_t)(col * 16 + v), u);
    for (int c = 0; c < 4; c++) wit[c] = -1;
    hdep = d - 1; Val r = -node(1 - p, 0, -ONE - 1, ONE + 1, nullptr, true, 0); hdep = -1;
    unplace(cell, u);
    TBL = T0; NBUCKET = NB0;
    return r;
}
/* policies; Vbest = exact V*(s,c) (for "opt") */
static int policyMove(const std::string &pol, int p, int pc, int v, const int *cells, int nm, Val Vbest){
    int col = 2 * p + pc;
    Ctx cx; prepareCtx(p, cx);
    int ord[128]; for (int k = 0; k < nm; k++) ord[k] = k;
    std::sort(ord, ord + nm, [&](int a, int b){ return cellScore(cx, pc, cells[a]) > cellScore(cx, pc, cells[b]); });
    if (pol == "opt"){ for (int k = 0; k < nm; k++) if (exactQ(p, col, v, cells[ord[k]]) == Vbest) return ord[k];
        if (aborted) return 0; fprintf(stderr, "opt: no move reaches V*\n"); exit(1); }
    if (pol == "rand") return (int)(rnd() % (uint64_t)nm);
    if (pol == "greedy"){
        for (int k = 0; k < nm; k++) if (winsAt(cells[k], col)) return k;
        return ord[0];
    }
    if (pol.compare(0, 2, "ex") == 0){                         /* depth-limited expectimax, leaf = static eval */
        int d = atoi(pol.c_str() + 2);
        uint64_t *T0 = TBL; uint64_t NB0 = NBUCKET; TBL = TBLH; NBUCKET = NBUCKETH;
        int q = 1 - p, b = 0; Val bv = -3 * ONE;
        uint8_t code = (uint8_t)(col * 16 + v);
        for (int kk = 0; kk < nm; kk++){
            int k = ord[kk]; Val r;
            if (winsAt(cells[k], col)) r = ONE;
            else {
                Undo u; place(cells[k], code, u);
                for (int c = 0; c < 4; c++) wit[c] = -1;
                hdep = d - 1; r = -node(q, 0, -ONE - 1, ONE + 1, nullptr, true, 0); hdep = -1;
                unplace(cells[k], u);
            }
            if (r > bv){ bv = r; b = k; }
        }
        TBL = T0; NBUCKET = NB0;
        return b;
    }
    fprintf(stderr, "unknown policy %s\n", pol.c_str()); exit(1);
}
static void playMode(){
    { int lgh = envi("PS_LGH", 24); NBUCKETH = (1ULL << lgh) / EPB;
      TBLH = (uint64_t *)mmap(nullptr, NBUCKETH * 128, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); }
    if (const char *wf = getenv("PS_WFILE")){
        FILE *fw = fopen(wf, "r"); if (!fw){ fprintf(stderr, "cannot open %s\n", wf); exit(1); }
        for (int i = 0; i <= NF; i++) if (fscanf(fw, "%lf", &WEV[i]) != 1){ fprintf(stderr, "bad weights file\n"); exit(1); }
        fclose(fw); HAVE_W = 1;
    }
    FILE *dump = nullptr; if (const char *df = getenv("PS_DUMP")) dump = fopen(df, "w");
    auto t0 = std::chrono::steady_clock::now();
    /* PS_EXACTREM=r: exact values only for decisions with <= r cards left (real game); default: whole game */
    const int EXR = envi("PS_EXACTREM", 999), PROXY = envi("PS_PROXY", 0);
    double v0 = NAN;
    if (EXR >= 2 * C * V * K){                                 /* root value, Lazy SMP */
        std::vector<std::thread> helpers;
        for (int t = 1; t < THREADS; t++) helpers.emplace_back([t](){ tid = t; TBL = TBLG; NBUCKET = NBG; initialState(); node(0, 0, -ONE, ONE, nullptr, true, 0); });
        initialState();
        Val root = node(0, 0, -ONE, ONE, nullptr, true, 0);
        stopAll = true; for (auto &t : helpers) t.join(); stopAll = false;
        v0 = (double)root / (double)ONE;
    }
    printf("# play V=%d L=%d B=%d K=%d C=%d  V*(start) = %+.6f  policies %s vs %s  games %d seed %llu  threads %d  (root %.0fs)\n", V, L, B, K, C, v0,
           POLS[0].c_str(), POLS[1].c_str(), NGAMES, (unsigned long long)SEED, THREADS,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    fflush(stdout);
    std::mutex mu; std::atomic<int> nextGame{0}; int doneGames = 0;
    double sumRes = 0, sumReg[2] = {0, 0}, sq[2] = {0, 0}, sqRes = 0; long nDec[2] = {0, 0}, nErr[2] = {0, 0};
    double sumPx[2] = {0, 0}, sqPx[2] = {0, 0}, sumExOnPx[2] = {0, 0}; long nEx[2] = {0, 0};
    std::vector<double> regByRem[2]; regByRem[0].assign(80, 0); regByRem[1].assign(80, 0);
    auto worker = [&](){
        TBL = TBLG; NBUCKET = NBG;
        for (;;){
            int gm = nextGame++; if (gm >= NGAMES) break;
            rngS = SEED * 0x2545F4914F6CDD1DULL + (uint64_t)gm;
            initialState();
            std::string lines;
            int p = 0, passes = 0; double res = 0, reg[2] = {0, 0}; long nd[2] = {0, 0}, ne[2] = {0, 0};
            double rr[2][80] = {}, pxs[2] = {0, 0}, exOnPx[2] = {0, 0};
            for (;;){
                int q = 1 - p;
                if (!ncard[p]){ if (passes + 1 >= 2){ res = 0; break; } passes++; p = q; continue; }
                if (dump && nocc){
                    double f[NF]; leafFeatures(p, f);
                    for (int c = 0; c < 4; c++) wit[c] = -1;
                    Val ex = node(p, passes, -ONE - 1, ONE + 1, nullptr, true, 0);
                    char buf[512]; int o = snprintf(buf, sizeof buf, "%d", ncard[0] + ncard[1]);
                    for (int i = 0; i < NF; i++) o += snprintf(buf + o, sizeof buf - o, " %.4f", f[i]);
                    snprintf(buf + o, sizeof buf - o, " %.6f\n", (double)ex / (double)ONE);
                    lines += buf;
                }
                uint64_t r = rnd() % (uint64_t)ncard[p]; int col = -1, v = 0;
                for (int pc = 0; pc < C && col < 0; pc++) for (int w = 1; w <= V; w++){ int c = cnt[2 * p + pc][w]; if ((uint64_t)c > r){ col = 2 * p + pc; v = w; break; } r -= c; }
                takeCard(col, v);
                BB mvs = emptyLegal() | (occ & ltMask(v));
                if (!mvs){ if (passes + 1 >= 2){ res = 0; break; } passes++; p = q; continue; }
                int cells[128], nm = 0;
                while (mvs){ int i = ctz128(mvs); mvs &= mvs - 1; cells[nm++] = i; }
                int rem = ncard[0] + ncard[1];
                bool exact = rem <= EXR;
                for (int c = 0; c < 4; c++) wit[c] = -1;
                Val best = 0;
                if (exact){ Ctx cx; prepareCtx(p, cx); best = maxNode(p, col & 1, v, passes, -ONE - 1, ONE + 1, false, cx, 0); }
                else if (POLS[p] == "opt"){ fprintf(stderr, "opt needs exact values (PS_EXACTREM)\n"); exit(1); }
                int a = policyMove(POLS[p], p, col & 1, v, cells, nm, best);
                double rg = 0;
                if (exact){
                    Val qa = POLS[p] == "opt" ? best : exactQ(p, col, v, cells[a]);
                    rg = (double)(best - qa) / (double)ONE;
                    if (rg < -1e-12){ fprintf(stderr, "negative regret?\n"); exit(1); }
                    reg[p] += rg; nd[p]++; if (rg > 0) ne[p]++; rr[p][rem] += rg;
                }
                if (PROXY && POLS[p] != "opt"){                /* proxy regret: depth-PROXY search values instead of exact */
                    Val hb = -3 * ONE, ha = 0;
                    for (int k = 0; k < nm; k++){ Val h = heurQ(p, col, v, cells[k], PROXY); if (h > hb) hb = h; if (k == a) ha = h; }
                    double px = (double)(hb - ha) / (double)ONE;
                    pxs[p] += px; if (exact){ exOnPx[p] += rg; }
                }
                bool win = winsAt(cells[a], col);
                Undo u; place(cells[a], (uint8_t)(col * 16 + v), u); passes = 0;
                if (win){ res = p == 0 ? 1 : -1; break; }
                p = q;
            }
            std::lock_guard<std::mutex> lk(mu);
            if (dump) fputs(lines.c_str(), dump);
            sumRes += res; sqRes += res * res;
            for (int s = 0; s < 2; s++){ sumReg[s] += reg[s]; sq[s] += reg[s] * reg[s]; nDec[s] += nd[s]; nErr[s] += ne[s]; for (int k = 0; k < 80; k++) regByRem[s][k] += rr[s][k];
                sumPx[s] += pxs[s]; sqPx[s] += pxs[s] * pxs[s]; sumExOnPx[s] += exOnPx[s]; }
            doneGames++;
            if (PROGSEC && doneGames % (NGAMES >= 20 ? NGAMES / 20 : 1) == 0){
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                fprintf(stderr, "  %d/%d games  %.0fs  mean result %+.4f  regret/game %.4f %.4f\n", doneGames, NGAMES, el, sumRes / doneGames, sumReg[0] / doneGames, sumReg[1] / doneGames);
            }
        }
    };
    std::vector<std::thread> th; for (int t = 0; t < THREADS; t++) th.emplace_back(worker);
    for (auto &t : th) t.join();
    double n = NGAMES;
    auto se = [&](double s, double s2){ double m = s / n; return sqrt(std::max(0.0, s2 / n - m * m) / n); };
    printf("result (seat 0): %+.5f +- %.5f   [V*(start) %+.5f]\n", sumRes / n, se(sumRes, sqRes), v0);
    for (int s = 0; s < 2; s++){
        printf("seat %d (%s): regret per game %.5f +- %.5f   decisions %ld   suboptimal %.2f%%   regret per decision %.5f\n", s, POLS[s].c_str(),
               sumReg[s] / n, se(sumReg[s], sq[s]), nDec[s], 100.0 * nErr[s] / std::max(1L, nDec[s]), sumReg[s] / std::max(1L, nDec[s]));
        if (sumReg[s] > 0){ printf("  seat %d regret per game by cards left:", s); for (int k = 79; k >= 0; k--) if (regByRem[s][k] > 0) printf(" %d:%.4f", k, regByRem[s][k] / n); printf("\n"); }
    }
    if (PROXY) for (int s = 0; s < 2; s++) if (POLS[s] != "opt")
        printf("seat %d (%s): PROXY regret (ex%d values) per game %.5f +- %.5f   [exact regret on the same games %.5f]\n", s, POLS[s].c_str(), PROXY,
               sumPx[s] / n, se(sumPx[s], sqPx[s]), sumExOnPx[s] / n);
    if (dump) fclose(dump);
    printf("check: V* - regret(seat0) + regret(seat1) = %+.5f  (expected result when the other seat is optimal)   %.0fs\n", v0 - sumReg[0] / n + sumReg[1] / n,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}


/* exact best move with the root moves solved in parallel (shared table, shared alpha); card already taken.
   Returns the index of an optimal move in cells[] and its value; aborted (budget) -> -1. */
static int parallelBest(int p, int col, int v, const int *cells, int nm, Val &bestOut){
    for (int k = 0; k < nm; k++) if (winsAt(cells[k], col)){ bestOut = ONE; return k; }
    State s0; saveState(s0, p, 0);
    std::mutex mu; std::atomic<int> next{0}; Val best = -2 * ONE; int bi = -1; std::atomic<bool> abortedAny{false};
    uint64_t budget = budgetEnd ? budgetEnd - nodes : 0;
    Ctx cx; prepareCtx(p, cx);
    int ord[128]; for (int k = 0; k < nm; k++) ord[k] = k;
    std::sort(ord, ord + nm, [&](int a, int b){ return cellScore(cx, col & 1, cells[a]) > cellScore(cx, col & 1, cells[b]); });
    int T = THREADS < nm ? THREADS : nm; if (T < 1) T = 1;
    auto worker = [&](){
        TBL = TBLG; NBUCKET = NBG; loadState(s0);
        if (budget){ budgetEnd = nodes + budget; aborted = false; }
        for (;;){
            int kk = next++; if (kk >= nm) break;
            int k = ord[kk];
            Val a; { std::lock_guard<std::mutex> lk(mu); a = best; }
            Undo u; place(cells[k], (uint8_t)(col * 16 + v), u);
            for (int c = 0; c < 4; c++) wit[c] = -1;
            Val r = -node(1 - p, 0, -ONE - 1, a < -ONE ? ONE + 1 : -a, nullptr, true, 0);
            unplace(cells[k], u);
            if (aborted){ abortedAny = true; break; }
            std::lock_guard<std::mutex> lk(mu);
            if (r > best){ best = r; bi = k; }
        }
        budgetEnd = 0; aborted = false;
    };
    std::vector<std::thread> th; for (int t = 0; t < T; t++) th.emplace_back(worker);
    for (auto &t : th) t.join();
    if (abortedAny) return -1;
    bestOut = best; return bi;
}

/* structured endgame features for the mover p holding (col, v) (card already out of the deck); NHF numbers.
   Relative colours: 0,1 = p's colours (0 = the drawn card's colour), 2,3 = opponent's. */
static const int NHF = 52;
static void hyperFeatures(int p, int col, int v, double *f){
    for (int i = 0; i < NHF; i++) f[i] = 0;
    int q = 1 - p;
    int rc[4] = {col, 2 * p + 1 - (col & 1), 2 * q, 2 * q + 1};
    if (C == 1){ rc[1] = -1; rc[3] = -1; }
    int cards[4][24], nc[4] = {0, 0, 0, 0};
    for (int c = 0; c < 4; c++) for (int w = V; w >= 1; w--) for (int j = 0; j < cnt[c][w]; j++) cards[c][nc[c]++] = w;
    BB el = emptyLegal(), mv = el | (occ & ltMask(v)), live = 0;
    for (int r = 0; r < 4; r++){
        int c = rc[r]; if (c < 0) continue;
        double *g = f + r * 10;
        BB thr = 0; int twoCell = 0;
        uint8_t hits[NCELL]; memset(hits, 0, sizeof hits);
        for (int sg = 0; sg < NSEG; sg++){
            if (!nc[c] || !segAlive(c, sg, cards[c], nc[c])) continue;
            live |= SEGM[sg];
            int k = pop128(colBB[c]&SEGM[sg]); g[k > 4 ? 4 : k] += 1;              /* live segments by cards present (0..4) */
            if (k == L - 1){ BB m = SEGM[sg] & ~colBB[c]; thr |= m; int i = ctz128(m); if (++hits[i] == 2) twoCell++; }
        }
        BB usable = thr & (el | occ);
        g[5] = pop128(usable);                                     /* threat cells */
        g[6] = twoCell;                                            /* cells completing two lines */
        int rm = (usable & el) ? 0 : 99;
        for (int w = 1; w <= V && rm == 99; w++) if (usable & occ & valBB[w]) rm = w;
        int win = 0; for (int w = rm + 1; w <= V; w++) win += cnt[c][w];
        g[7] = nc[c] ? (double)win / nc[c] : 0;                   /* fraction of this colour's cards that win now */
        g[8] = nc[c];                                              /* cards left of the colour */
        int hi = 0; for (int w = 7; w <= V; w++) hi += cnt[c][w]; g[9] = hi;
    }
    /* drawn card */
    f[40] = v; f[41] = (threatCells(col) & mv) ? 1 : 0; f[42] = pop128(mv);
    int kill = 0, block = 0;
    for (int r = 2; r < 4; r++){ int c = rc[r]; if (c < 0) continue;
        BB t = threatCells(c) & (el | occ);
        int mx = nc[c] ? cards[c][0] : 0;
        BB tm = t & mv; block += pop128(tm);
        while (tm){ int i = ctz128(tm); tm &= tm - 1; if (v >= mx) kill++; } }
    f[43] = block; f[44] = kill;                                    /* opponent threat cells the card can cover / kill */
    BB dead = occ & ~live;
    f[45] = pop128(dead); f[46] = pop128(dead & ltMask(v)); f[47] = pop128(el & ~live);
    f[48] = ncard[p]; f[49] = ncard[q]; f[50] = ncard[0] + ncard[1]; f[51] = pop128(el);
}
/* serve mode (az/referee.py, server.py protocol; 13x13 cells, centre 84, colours 1..4): one move per line.
   PS_EXACTREM=r: exact optimal move when <= r cards are left in both decks (after the draw), else POLICY. */
static void serveMode(){
    { int lgh = envi("PS_LGH", 24); NBUCKETH = (1ULL << lgh) / EPB;
      TBLH = (uint64_t *)mmap(nullptr, NBUCKETH * 128, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); }
    if (const char *wf = getenv("PS_WFILE")){
        FILE *fw = fopen(wf, "r"); if (!fw){ fprintf(stderr, "cannot open %s\n", wf); exit(1); }
        for (int i = 0; i <= NF; i++) if (fscanf(fw, "%lf", &WEV[i]) != 1){ fprintf(stderr, "bad weights file\n"); exit(1); }
        fclose(fw); HAVE_W = 1;
    }
    const int EXR = envi("PS_EXACTREM", 0), FALLBACK_UNKNOWN = envi("PS_UNKNOWN", 0);
    int p, cc, cv, nb;
    while (scanf("%d %d %d %d", &p, &cc, &cv, &nb) == 4){
        clearBoard();
        for (int i = 0; i < nb; i++){
            int cell, c, v; if (scanf("%d %d %d", &cell, &c, &v) != 3) return;
            Undo u; place((cell / 13 - 6 + CEN) * G + cell % 13 - 6 + CEN, (uint8_t)((c - 1) * 16 + v), u);
        }
        for (int c = 0; c < 4; c++) for (int v = 1; v <= 9; v++){ int k; if (scanf("%d", &k) != 1) return; if (v <= V) for (int j = 0; j < k; j++) putCard(c, v); }
        int col = cc - 1;
        BB mvs = emptyLegal() | (occ & ltMask(cv));
        int cells[128], nm = 0; while (mvs){ int i = ctz128(mvs); mvs &= mvs - 1; cells[nm++] = i; }
        if (!nm){ printf("-1\n"); fflush(stdout); continue; }
        int a;
        a = -1;
        if (ncard[0] + ncard[1] <= EXR){                       /* exact, within PS_BUDGET nodes per thread (default 3e7) */
            budgetEnd = nodes + (uint64_t)envi("PS_BUDGET", 30000000); aborted = false;
            Val best; a = parallelBest(p, col, cv, cells, nm, best);
            budgetEnd = 0; aborted = false;
            if (a < 0 && FALLBACK_UNKNOWN){ printf("-2\n"); fflush(stdout); continue; }   /* caller decides */
        }
        if (a < 0) a = policyMove(POLS[p], p, col & 1, cv, cells, nm, 0);
        int c = cells[a];
        printf("%d\n", (XOF[c] - CEN + 6) * 13 + YOF[c] - CEN + 6); fflush(stdout);
    }
}
static void printMeasure(){
    uint64_t a = 0, b = 0, c3 = 0, d4 = 0, e5 = 0;
    fprintf(stderr, "MEASURE distinct stored positions by cards left: exact key -> dead-cell -> relevance; full-box subset: exact -> hypergraph\n");
    for (int r = 79; r >= 0; r--){ if (!distA[r]) continue; a += distA[r]; b += distB[r]; c3 += distC[r]; d4 += distD[r]; e5 += distE[r];
        fprintf(stderr, "  rem %2d: %12llu -> %12llu -> %12llu (x%.2f)   full box: %12llu -> %12llu (x%.2f)\n", r, (unsigned long long)distA[r].load(),
                (unsigned long long)distB[r].load(), (unsigned long long)distC[r].load(), (double)distA[r] / std::max<uint64_t>(1, distC[r]),
                (unsigned long long)distE[r].load(), (unsigned long long)distD[r].load(), (double)distE[r] / std::max<uint64_t>(1, distD[r])); }
    fprintf(stderr, "  total : %12llu -> %12llu -> %12llu (x%.2f)   full box: %12llu -> %12llu (x%.2f)\n", (unsigned long long)a, (unsigned long long)b,
            (unsigned long long)c3, (double)a / std::max<uint64_t>(1, c3), (unsigned long long)e5, (unsigned long long)d4, (double)e5 / std::max<uint64_t>(1, d4));
}
/* Finite opening proof. At the boundary either side can switch to its
   certified defence. Use both endpoints and compare full packed keys. */
static std::vector<std::unordered_map<Key, ScoreRange, RangeHash, RangeEqual>> rangeCache;
static size_t rangeEntries, rangeLimit;
static ScoreRange prefixRange(int p, int passes, int depth){
    nodes++;
    Key key;
    if (depth){
        makeKey(p,passes,key);
        auto it = rangeCache[depth].find(key);
        if (it != rangeCache[depth].end()) return it->second;
    }
    if (sureWin(p)) return {ONE,ONE};
    int q = 1-p, status[4];
    for (int c = 0; c < 4; c++)
        status[c] = !aliveCol(c) ? SPOILED : tightOptions(c).count == 1 ? GUARDED : LIVE;
    PairSide us = pairSide(p,0), them = pairSide(q,0);
    us.x = status[2*p]; us.y = status[2*p+1];
    them.x = status[2*q]; them.y = status[2*q+1];
    ScoreRange r = {-pairEntry(them.a,them.b,us.bag).defend[them.x+3*them.y],
                     pairEntry(us.a,us.b,them.bag).attack[us.x+3*us.y]};
#ifdef PS_CORRIDOR_FFI
    if (corridorLimit && r.lo != r.hi) corridorBounds(p,r.lo,r.hi);
#endif
    if (!depth || r.lo == r.hi) return r;
    auto nextTurn = [&](int nextPasses){
        if (nextPasses == 2) return ScoreRange{0,0};
        auto t = prefixRange(q,nextPasses,depth-1);
        return ScoreRange{-t.hi,-t.lo};
    };
    if (!ncard[p]) return nextTurn(passes+1);
    BB empties = emptyLegal();
    Val sumLo=0, sumHi=0;
    for (int pc=0; pc<2; pc++){
        int col=2*p+pc;
        for (int m=vmk[col]; m; m &= m-1){
            int bit=m & -m, v=lowestV(bit);
            BB moves=empties | (occ & ltMask(v));
            if (moves & threatCells(col)){ sumLo+=ONE; sumHi+=ONE; continue; }
            Val upper=pairDraw(us.a,us.b,them.bag,us.x,us.y,pc,bit);
            Val lower=-pairReply(them.a,them.b,us.bag-ternaryHand[bit],them.x,them.y,v);
            Val bestHi=-ONE;
            takeCard(col,v);
            if (!moves){
                auto t=nextTurn(passes+1);
                lower=std::max(lower,t.lo); bestHi=t.hi;
            }
            while (moves && lower < upper){
                int i=ctz128(moves); moves &= moves-1;
                Undo u; place(i,(uint8_t)(col*16+v),u);
                auto t=nextTurn(0);
                unplace(i,u);
                lower=std::max(lower,t.lo); bestHi=std::max(bestHi,t.hi);
            }
            putCard(col,v);
            if (lower > upper) std::abort();
            sumLo+=lower; sumHi+=std::clamp(bestHi,lower,upper);
        }
    }
    r.lo=std::max(r.lo,sumLo/ncard[p]); r.hi=std::min(r.hi,sumHi/ncard[p]);
    if (r.lo > r.hi) std::abort();
    if (rangeEntries < rangeLimit){ rangeCache[depth].emplace(key,r); rangeEntries++; }
    return r;
}
static void openingCards(int a,int b,Ctx &cx){
    initialState();
    takeCard(0,a);
    Undo u; place(CEN*G+CEN,(uint8_t)a,u);
    prepareCtx(1,cx); takeCard(2,b);
}
// Bounds on each physical second placement from the first player's perspective.
static Val scaledFraction(const std::string &text){
    auto slash=text.find('/');
    auto parse=[](std::string_view digits){
        bool neg=!digits.empty() && digits.front()=='-';
        if(neg || (!digits.empty() && digits.front()=='+'))digits.remove_prefix(1);
        if(digits.empty())std::abort();
        __int128 value=0;
        for(char c:digits){
            if(c<'0' || c>'9' || value>(((__int128)1<<120)-9)/10)std::abort();
            value=value*10+(c-'0');
        }
        return neg?-value:value;
    };
    std::string_view all(text);
    __int128 n=parse(all.substr(0,slash)), d=slash==std::string::npos?1:parse(all.substr(slash+1));
    if(d<=0 || n < -d || n>d)std::abort();
    auto g=gcd128(n,d);n/=g;d/=g;
    if(ONE%d)std::abort();
    return (Val)(n*(ONE/d));
}
static void seedOpeningReplies(const char *path){
    std::ifstream file(path);
    std::string line;
    std::getline(file,line);
    std::string header="# Punto opening bounds 1 "+std::to_string(V)+" "+std::to_string(L)+" "+
        std::to_string(B)+" "+std::to_string(K)+" "+std::to_string(C);
    if (line!=header || !proofFile){fprintf(stderr,"incompatible opening bounds %s\n",path);std::abort();}
    std::set<int> seen;
    while(std::getline(file,line)){
        std::istringstream row(line);int a,b,x,y;std::string lower,upper,extra;
        if (!(row>>a>>b>>x>>y>>lower>>upper) || row>>extra || a<1 || a>V || b<1 || b>V ||
            !((x==1 && (y==0 || y==1)) || (x==0 && y==0 && b>a))) std::abort();
        if (!seen.insert((a*V+b)*3+x+y).second) std::abort();
        Ctx cx;openingCards(a,b,cx);
        Undo u;place((CEN+x)*G+CEN+y,(uint8_t)(32+b),u);
        Key k;makeKey(0,0,k);Val l=scaledFraction(lower),h=scaledFraction(upper);
        saveProof(k,LOWER,l);saveProof(k,UPPER,h);
    }
    if(seen.size()!=2*V*V+(V*(V-1))/2) std::abort();
}
static void seedThirdBounds(const char *path){
    std::ifstream file(path);
    std::string line;
    std::getline(file,line);
    std::string header="# Punto third placement bounds 1 "+std::to_string(V)+" "+std::to_string(L)+" "+
        std::to_string(B)+" "+std::to_string(K)+" "+std::to_string(C);
    if (line!=header || !proofFile){fprintf(stderr,"incompatible third bounds %s\n",path);std::abort();}
    size_t count=0;
    while(std::getline(file,line)){
        std::istringstream row(line);int a,b,x2,y2,c,x3,y3;std::string lower,upper,extra;
        if (!(row>>a>>b>>x2>>y2>>c>>x3>>y3>>lower>>upper) || row>>extra ||
            a<1 || a>V || b<1 || b>V || c<1 || c>V) std::abort();
        Ctx cx;openingCards(a,b,cx);
        Undo u2;place((CEN+x2)*G+CEN+y2,(uint8_t)(32+b),u2);
        takeCard(0,c);
        Undo u3;place((CEN+x3)*G+CEN+y3,(uint8_t)c,u3);
        Key k;makeKey(1,0,k);Val l=scaledFraction(lower),h=scaledFraction(upper);
        saveProof(k,LOWER,l);saveProof(k,UPPER,h);
        ++count;
    }
    fprintf(stderr,"seeded third placement bounds: %zu positions\n",count);
}
// All rotated and reflected placements have the same value. Load the saved
// bounds for their geometric representatives and search only undecided moves.
static ScoreRange probeReplies(int a,int b,ScoreRange prior,bool peek=false,unsigned attempt=0,int divisor=2){
    struct Reply { int i; Key key; ScoreRange first; };
    std::vector<Reply> moves;
    for(int shape=0;shape<3;shape++){
        if(shape==0 && b<=a)continue;
        int i=(CEN+(shape>0))*G+CEN+(shape==2);
        Undo u;place(i,(uint8_t)(32+b),u);Key k;makeKey(0,0,k);unplace(i,u);
        std::shared_lock<std::shared_mutex> guard(proofMutex);
        moves.push_back({i,k,knownProof(k)});
    }
    auto intersect=[&](){
        Val lower=-ONE,upper=-ONE;
        for(auto &m:moves){
            lower=std::max(lower,-m.first.hi);upper=std::max(upper,-m.first.lo);
        }
        prior.lo=std::max(prior.lo,lower);prior.hi=std::min(prior.hi,upper);
        if(prior.lo>prior.hi) std::abort();
    };
    intersect();
    if(peek || prior.lo==prior.hi)return prior;
    // Work in first-seat units. A single low-valued reply can prove a
    // second-seat lower bound, so try the smallest midpoint first.
    std::sort(moves.begin(),moves.end(),[](const Reply &l,const Reply &r){
        return l.first.lo+l.first.hi < r.first.lo+r.first.hi;
    });
    Val beta=probeThreshold(prior,attempt,divisor);
    for(auto &m:moves){
        if(-m.first.lo<beta)continue;
        Undo u;place(m.i,(uint8_t)(32+b),u);
        Val v=node(0,0,-beta,1-beta,&m.key,true,0);unplace(m.i,u);
        if(aborted)return prior;                                  /* stopped helper: v is not a result */
        if(v<=-beta){m.first.hi=std::min(v,m.first.hi);saveProof(m.key,UPPER,v);break;}
        m.first.lo=std::max(m.first.lo,v);saveProof(m.key,LOWER,v);
    }
    intersect();
    if(prior.lo<beta && prior.hi>=beta)std::abort();
    return prior;
}
static ScoreRange openingRange(int b){
    ScoreRange r{-ONE,ONE};
#ifdef PS_CORRIDOR_FFI
    if (corridorLimit){
        r.hi=-ONE;
        for (BB moves=emptyLegal()|ltMask(b); moves; moves&=moves-1){
            int i=ctz128(moves);
            Undo u; place(i,(uint8_t)(32+b),u);
            Val lo=-ONE,hi=ONE; corridorBounds(0,lo,hi);
            unplace(i,u);
            r.lo=std::max(r.lo,-hi);r.hi=std::max(r.hi,-lo);
        }
    }
#endif
    return r;
}
#ifdef PS_SMALL3_RANKS
#include "opening_frontier.hpp"
#include "opening_graph.hpp"
#endif
// Condition on both opening ranks. The forced first placement leaves only the
// second player's choice of square. A one-unit search tests an integer score.
// Save each certified endpoint and let other opening ranks take the next slot.
static Key openingRankKey(int a,int b){
    Key key{};key.a=1ULL<<63;key.b=a;key.c=b;
    key.h=mix(key.a ^ mix(key.b ^ mix(key.c ^ mix(key.e ^ mix(key.d)))));
    return key;
}
static void seedRankBounds(const char *path){
    std::ifstream file(path);int a,b;std::string left,right;
    std::set<std::pair<int,int>> seen;
    while(file>>a>>b>>left>>right){
        if(a<1 || a>V || b<1 || b>V || !seen.emplace(a,b).second)std::abort();
        Val lo=scaledFraction(left),hi=scaledFraction(right);
        auto key=openingRankKey(a,b);
        saveProof(key,LOWER,-hi);saveProof(key,UPPER,-lo);
    }
    if(!file.eof() || seen.size()!=V*V)std::abort();
}
static Val openingPairs(bool probes){
    const char *seed=getenv("PS_OPENING_BOUNDS");
    if (seed) seedOpeningReplies(seed);
    if (const char *third=getenv("PS_THIRD_BOUNDS")) seedThirdBounds(third);
    if(const char *path=getenv("PS_PUBLIC_BOUNDS"))seedRankBounds(path);
    int slice=envi("PS_PAIR_SLICE_NODES",0),edge=envi("PS_PAIR_EDGE_DIVISOR",2);
    std::vector<unsigned> attempts(V*V,0);
    std::deque<int> waiting;
    for (int i=0;i<V*V;i++) waiting.push_back(i);
    int pairOrder=envi("PS_PAIR_ORDER",0);
    if (pairOrder){
        std::vector<std::pair<Val,int>> keyed;
        std::shared_lock<std::shared_mutex> lock(proofMutex);
        for (int i=0;i<V*V;i++){
            int a=1+i/V, b=1+i%V;
            auto r=knownProof(openingRankKey(a,b));
            keyed.push_back({r.hi-r.lo, i});
        }
        std::stable_sort(keyed.begin(),keyed.end(),[&](auto &x,auto &y){
            return pairOrder==1 ? x.first>y.first : x.first<y.first;
        });
        waiting.clear();
        for (auto &kv:keyed) waiting.push_back(kv.second);
    }
    std::vector<ScoreRange> bounds(V*V,ScoreRange{-ONE,ONE});
    std::mutex schedule;
    tTotal=bounds.size();
    /* PS_PAIR_HELPERS=1: a worker that finds no pair waiting repeats the probe of a pair in flight as a Lazy-SMP
       helper (other card order, shared table) until that probe's owner finishes. Without it such workers exit and
       the last, hardest pairs run on one thread each. A helper records nothing unless its own search completed. */
    bool helpers=envi("PS_PAIR_HELPERS",0);
    bool finishFirst=envi("PS_PAIR_FINISH",0);
    int maxFlying=envi("PS_MAX_FLYING",0);
    Val pairWindow=envi("PS_PAIR_WINDOW",0);
    /* PS_PAIR_EPS=k: stop refining a rank pair once its proven interval is at most 1/k wide. The result is then a
       proven interval for the opening (printed), at most 1/k wide, instead of the exact value. */
    int eps=envi("PS_PAIR_EPS",0);
    Val epsWidth=eps>0?ONE/eps:0;
    std::vector<std::atomic<unsigned>> gen(V*V);
    std::vector<unsigned> flightTurn(V*V,0);
    std::vector<int> flying; unsigned helpNext=0;
    auto worker=[&](int w){
        TBL=TBLG; NBUCKET=NBG;
        for (;;){
            int ix; bool help=false; unsigned seen=0,helpTurn=0;
            {
                std::lock_guard<std::mutex> lock(schedule);
                if (waiting.empty() || (helpers && maxFlying>0 && (int)flying.size()>=maxFlying)){
                    if (!helpers || flying.empty()) break;
                    ix=flying[helpNext++%flying.size()]; help=true;
                    seen=gen[ix].load(); helpTurn=flightTurn[ix];
                } else {
                    ix=waiting.front();waiting.pop_front();
                    if (helpers){ flying.push_back(ix); flightTurn[ix]=attempts[ix]; }
                }
            }
            int a=1+ix/V,b=1+ix%V;
            // Board words contain nine 7-bit cells, leaving this tag available.
            Key key=openingRankKey(a,b);
            Ctx cx;openingCards(a,b,cx);
            ScoreRange r;
            {
                std::shared_lock<std::shared_mutex> lock(proofMutex);
                r=knownProof(key);
            }
            if (help){
                tid=w+1; helpGen=&gen[ix]; helpGenSeen=seen; aborted=false;
                if (r.lo<r.hi && gen[ix].load()==seen){
                    if (probes && pairWindow && r.hi-r.lo<=ONE/pairWindow) (void)maxNode(1,0,b,0,r.lo-1,r.hi+1,false,cx,0);
                    else if (!probes) (void)maxNode(1,0,b,0,-ONE,ONE,false,cx,0);
                    else if (seed){
                        ScoreRange hr=probeReplies(a,b,r,false,helpTurn,edge);
                        if (!aborted && (hr.lo>r.lo || hr.hi<r.hi)){
                            saveProof(key,LOWER,hr.lo);saveProof(key,UPPER,hr.hi);
                            unsigned exp=seen; gen[ix].compare_exchange_strong(exp,seen+1);
                        }
                    }
                    else { Val threshold=r.lo+(r.hi-r.lo+1)/2; (void)maxNode(1,0,b,0,threshold-1,threshold,false,cx,0); }
                }
                if (!aborted) std::this_thread::sleep_for(std::chrono::milliseconds(5));   /* finished first: let the owner catch up */
                tid=0; helpGen=nullptr; aborted=false;
                continue;
            }
            if (probes && !seed && r.lo==-ONE && r.hi==ONE){
                r=openingRange(b);saveProof(key,LOWER,r.lo);saveProof(key,UPPER,r.hi);
                fprintf(stderr,"opening ranks %d %d: initial second-player interval [%s,%s]\n",a,b,frac(r.lo).c_str(),frac(r.hi).c_str());
            }
            if (!probes && r.lo<r.hi){
                Val value=maxNode(1,0,b,0,-ONE,ONE,false,cx,0);
                r={value,value};saveProof(key,EXACT,value);
#ifdef PS_SMALL3_TWO
            } else if(frontCut && r.lo<r.hi){
                r=frontOpening(a,b,r);saveProof(key,LOWER,r.lo);saveProof(key,UPPER,r.hi);
#endif
            } else if (pairWindow && r.lo<r.hi && r.hi-r.lo<=ONE/pairWindow){
                /* PS_PAIR_WINDOW=k: once the interval is at most 1/k wide, one search inside it returns the exact
                   value; the threshold probes would walk the same tree several times. */
                Val value=maxNode(1,0,b,0,r.lo-1,r.hi+1,false,cx,0);
                if (value<r.lo || value>r.hi) abort();
                r={value,value};saveProof(key,EXACT,value);
            } else if (seed && r.lo<r.hi){
                unsigned turn=attempts[ix]++;
                if(slice>0)openingSliceEnd=nodes+((uint64_t)slice<<std::min(20U,turn/(edge>2?6:2)));
                auto before=r;
                if (helpers){ helpGen=&gen[ix]; helpGenSeen=gen[ix].load(); aborted=false; }
                try{
                    r=probeReplies(a,b,r,false,turn,edge);
                    if(slice && !aborted && (r.lo>before.lo || r.hi<before.hi))
                        fprintf(stderr,"opening ranks %d %d: completed probe at slice %u\n",a,b,turn+1);
                }
                catch(const OpeningSliceExpired &){
                    // Unwind without backing up an unfinished value. The next
                    // slice shares the table and all completed disk proofs.
                    openingSliceEnd=0;
#ifdef PS_SMALL3_TWO
                    inLook=false;
#endif
                    openingCards(a,b,cx);r=probeReplies(a,b,r,true);
                }
                if (helpers){
                    bool wasAborted=aborted;
                    helpGen=nullptr; aborted=false;
                    if (wasAborted){
                        { std::shared_lock<std::shared_mutex> lock(proofMutex); r=knownProof(key); }
                        openingCards(a,b,cx); r=probeReplies(a,b,r,true);
                    }
                }
                openingSliceEnd=0;saveProof(key,LOWER,r.lo);saveProof(key,UPPER,r.hi);
            } else if (r.hi-r.lo>epsWidth){
                Val threshold=r.lo+(r.hi-r.lo+1)/2;
                Val value=maxNode(1,0,b,0,threshold-1,threshold,false,cx,0);
                if (value>=threshold){r.lo=std::max(r.lo,value);saveProof(key,LOWER,r.lo);}
                else {r.hi=std::min(r.hi,value);saveProof(key,UPPER,r.hi);}
            }
            if (r.lo>r.hi) abort();
            {
                std::lock_guard<std::mutex> lock(schedule);
                if(bounds[ix].lo!=r.lo || bounds[ix].hi!=r.hi)
                    fprintf(stderr,"opening ranks %d %d: second-player interval [%s,%s]\n",a,b,frac(r.lo).c_str(),frac(r.hi).c_str());
                bounds[ix]=r;
                if (helpers){ gen[ix]++; flying.erase(std::find(flying.begin(),flying.end(),ix)); }
                if (r.hi-r.lo<=epsWidth) ++tDone; else if (finishFirst) waiting.push_front(ix); else waiting.push_back(ix);
            }
        }
        nodesAll+=nodes;
#ifdef PS_CORRIDOR_FFI
        if (corridorLimit){ uint64_t st[2]; punto_corridor_stats(st); fprintf(stderr,"corridor memo when worker %d ended: largest %llu entries%s\n",w,(unsigned long long)st[0],st[1]?", ENTRY LIMIT HIT (bounds weakened: raise PS_CORRIDOR_ENTRIES)":""); }
#endif
    };
    std::vector<std::thread> workers;
    for (int i=0;i<(helpers?THREADS:std::min(THREADS,V*V));i++) workers.emplace_back(worker,i);
    for (auto &w:workers) w.join();
    Val sum=0,sumHi=0;for (auto r:bounds){if(r.hi-r.lo>epsWidth)abort();sum+=r.lo;sumHi+=r.hi;}
    if (epsWidth){                                                /* start player's value = -(mean over the pairs) */
        double lo=-(double)sumHi/(double)(V*V)/(double)ONE, hi=-(double)sum/(double)(V*V)/(double)ONE;
        printf("opening interval (start player): [%.9f, %.9f] width %.9f (PS_PAIR_EPS=%d)\n",lo-1e-9,hi+1e-9,hi-lo,eps);
        return -(sum+sumHi)/(2*V*V);
    }
    if (sum%(V*V)) abort();
    return -sum/(V*V);
}
static ScoreRange horizonInterval(int p,int passes,int depth,int side){
    ScoreRange r{-ONE,ONE};LEAFR=p;
    if(side<=0){LEAFC=-1;hdep=depth;r.lo=node(p,passes,-ONE,ONE,nullptr,true,0);}
    if(side>=0){LEAFC=1;hdep=depth;r.hi=node(p,passes,-ONE,ONE,nullptr,true,0);}
    hdep=-1;LEAFC=0;return r;
}
#ifdef PS_SMALL3_RANKS
static ScoreRange horizonTarget(int p,int passes,int depth,int side,ScoreRange r,int divisor){
    LEAFR=p;LEAFC=side;hdep=depth;
    for(int trial=0;trial<2 && r.lo<r.hi;trial++,divisor*=4){
        Val step=cdiv(r.hi-r.lo,divisor);
        Val t=side<0?r.lo+step:r.hi-step+1;
        Val v=node(p,passes,t-1,t,nullptr,true,0);
        if(side<0 && v>=t){r.lo=std::max(r.lo,v);break;}
        if(side>0 && v<t){r.hi=std::min(r.hi,v);break;}
        if(step==1)break;
    }
    if(r.lo>r.hi)std::abort();
    hdep=-1;LEAFC=0;return r;
}
#ifndef PS_SMALL3_TWO
static ScoreRange horizonDraw(int p,int passes,int rank,int depth,int side,ScoreRange prior){
    LEAFR=p;LEAFC=side;hdep=depth-1;
    Key key;makeKey(p,passes,key);
    key.c|=(1ULL<<62) | ((uint64_t)rkv[rank]<<56);hashBoardKey(key);
    ScoreRange r=intersectRange(prior,frontCached(key));
    if(r.lo<r.hi){
        Ctx cx;prepareCtx(p,cx);
        if(useForkMoves && hdep>=2 && ncard[p]>=2 && ncard[1-p] && nocc+1<B*B)
            thirdTurnLower(p,cx.el,threatMin(2*p,cx.el),nullptr,&cx);
        takeCard(2*p,rank);
        Val v=std::clamp(maxNode(p,0,rank,passes,r.lo,r.hi,false,cx,0),r.lo,r.hi);
        putCard(2*p,rank);
        if(side<0){r.lo=v;if(proofFile)saveProof(key,LOWER,v);}
        else{r.hi=v;if(proofFile)saveProof(key,UPPER,v);}
    }
    hdep=-1;LEAFC=0;return r;
}
#endif
static int horizonBatch(int depth,int side){
    int divisor=envi("PS_HORIZON_TARGETS",0);
    if(divisor && (divisor<2 || divisor>1024 || !side))return 1;
    bool byRank=envi("PS_HORIZON_RANKS",0),drawBounds=envi("PS_HORIZON_DRAW_BOUNDS",0);
    if(drawBounds && !byRank)return 1;
    if(byRank && (C!=1 || !side || depth<1 || divisor))return 1;
    struct Job {State state;ScoreRange prior{-ONE,ONE};int rank=0;};
    std::vector<Job> boards;int p,passes;
    while(readPos(p,passes)){
        boards.emplace_back();auto &job=boards.back();saveState(job.state,p,passes);
        if(byRank && (scanf("%d",&job.rank)!=1 || job.rank<1 || job.rank>V || !cnt[2*p][job.rank]))return 1;
        if(divisor || drawBounds){
            char low[96],high[96];
            if(scanf("%95s %95s",low,high)!=2)return 1;
            job.prior={scaledFraction(low),scaledFraction(high)};
            if(job.prior.lo>job.prior.hi)return 1;
        }
    }
    std::atomic<size_t> cursor{0};std::mutex output;
    auto worker=[&](){
        TBL=TBLG;NBUCKET=NBG;
        for(size_t i;(i=cursor++)<boards.size();){
            auto start=std::chrono::steady_clock::now();const auto &s=boards[i].state;
            loadState(s);
            ScoreRange r;
#ifndef PS_SMALL3_TWO
            if(byRank)r=horizonDraw(s.p,s.passes,boards[i].rank,depth,side,boards[i].prior);
            else
#endif
                r=divisor?horizonTarget(s.p,s.passes,depth,side,boards[i].prior,divisor)
                         :horizonInterval(s.p,s.passes,depth,side);
            double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            std::lock_guard<std::mutex> guard(output);
            printf("%zu %s %s %.6f\n",i,frac(r.lo).c_str(),frac(r.hi).c_str(),elapsed);fflush(stdout);
        }
        nodesAll+=nodes;
    };
    std::vector<std::thread> threads;
    for(size_t i=1;i<std::min<size_t>(THREADS,boards.size());i++)threads.emplace_back(worker);
    worker();for(auto &t:threads)t.join();
    fprintf(stderr,"horizon batch: %zu positions, %llu nodes\n",boards.size(),(unsigned long long)nodesAll.load());
    return 0;
}
#endif
#if PS_SMALL3_RANKS == 8 && defined(PS_VERIFY_PAIRS)
#include "replay_boards.hpp"
#endif
static int run(bool posMode, int lg){
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
#if PS_SMALL3_RANKS >= 8
    useFourthLeaf=envi("PS_FOURTH_LEAF",0);
    orderChance=envi("PS_CHANCE_WIDTH",envi("PS_VERIFY_HORIZON",0)) && !USE_STAR2;
#endif
    for(size_t d=1;d<std::size(pointUnit);d++)
        if(ONE%(Val)d==0)pointUnit[d]=ONE/(Val)d;
#endif
    if constexpr(compactSeven){
#if defined(PS_COMPACT_EIGHT) && PS_SMALL3_RANKS==8
        const __int128 expectedOne = (__int128)81729648000LL * 81729648000LL;
        if(ONE!=expectedOne){
            fprintf(stderr,"compact eight-rank table requires the full multiset scale\n");return 1;
        }
#else
        if(ONE!=(Val)7421928180226560000LL){
            fprintf(stderr,"compact seven-rank table requires the full multiset scale\n");return 1;
        }
#endif
    }
    uint64_t slots = 1ULL << lg; NBUCKET = NBG = slots / EPB;
    size_t bytes = NBUCKET * 128;
    TBL = (uint64_t *)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (TBL == MAP_FAILED){ fprintf(stderr, "out of memory\n"); return 1; }
    if (USE_HUGE) madvise(TBL, bytes, MADV_HUGEPAGE);
    TBLG = TBL;
#ifdef PS_SMALL3_RANKS
    progressiveFrom=envi("PS_PROGRESSIVE_FROM",99);decisionFrom=envi("PS_DECISION_FROM",99);
#ifdef PS_VERIFY_PAIRS
    decisionFrom=99;
#endif
    frontCut=envi("PS_FRONTIER_CUT",0);frontBatch=envi("PS_FRONTIER_BATCH",12);frontLimit=envi("PS_FRONTIER_LIMIT",100000);
    frontProportional=envi("PS_FRONTIER_PROPORTIONAL",1);frontCompress=envi("PS_FRONTIER_COMPRESS",0);
    int frontExactDiv=envi("PS_FRONTIER_EXACT",0);
    frontExactWidth=frontExactDiv<0?(2*ONE+1):frontExactDiv>0?(ONE/frontExactDiv):0;
    frontExactVisits=envi("PS_FRONTIER_EXACT_VISITS",0);
    poolPermanent=envi("PS_PERMANENT_POOL",1);
    thresholdBelow=envi("PS_THRESHOLD_BELOW",16);
    initDeckCodes();initPacked();
#endif
#ifdef PS_SMALL3_TWO
    useTriples=V==4 && !WIDE && ONE<=INT32_MAX && envi("PS_TRIPLES",1) && envi("PS_ONEDECK",2*V)>=2*V;
    swapDominance=envi("PS_SWAP_DOM",1);raceFrom=envi("PS_COMMITTED_RACE_FROM",0);useDominance=envi("PS_DOMINANCE",1);
    useFlexibleEnds=envi("PS_FLEXIBLE_ENDS",1);
    drawCapFrom=envi("PS_DRAW_CAP_FROM",99);twinFrom=envi("PS_TWIN_FROM",99);physicalRaceFrom=envi("PS_PHYSICAL_RACE_FROM",99);physicalDrawFrom=envi("PS_PHYSICAL_DRAW_FROM",99);physicalDefenseFrom=envi("PS_PHYSICAL_DEFENSE_FROM",99);
    useDoubleFinish=envi("PS_DOUBLE_FINISH",1);
    useLooseRace=envi("PS_LOOSE_RACE",1);
    useSplitRace=envi("PS_SPLIT_RACE",1);
    buildFrom=envi("PS_TWO_STEP_FROM",99);seedFrom=envi("PS_SEED_FROM",99);
    scoutFrom=envi("PS_SCOUT_FROM",99);scoutCount=envi("PS_SCOUT_COUNT",3);
    poolFillers=envi("PS_POOL_FILLERS",0);groupDraws=envi("PS_GROUP_DRAWS",1);
    poolOutside=envi("PS_POOL_OUTSIDE",0);
#ifdef PS_VERIFY_PAIRS
    decisionFrom=99;poolOutside=false;poolFillers=false;groupDraws=false;
#endif
    if(const char *path=getenv("PS_DOM_AUDIT")){if(THREADS!=1 || !(dominanceAudit=fopen(path,"w")))return 1;}
    tacticalFrom=envi("PS_TACTICAL_FROM",0);
    lookFrom=envi("PS_LOOK_FROM",9);lookMoves=envi("PS_LOOK_MOVES",1);earlyKeys=envi("PS_EARLY_KEYS",6);
    useFinishCaps=envi("PS_FINISH_CAPS",0);useReplyUtility=envi("PS_REPLY_UTILITY",1);useReplyRegions=useReplyUtility && envi("PS_REPLY_REGIONS",0);useColourRace=envi("PS_COLOUR_RACE",1);ignoreSpent=envi("PS_IGNORE_SPENT",1);useColourForks=envi("PS_COLOUR_FORKS",1);useColourGroups=envi("PS_COLOUR_GROUPS",1);eagerFrom=envi("PS_EAGER_FROM",0);
    useChoices=useTriples && envi("PS_TRIPLE_CHOICES",0);choiceMin=envi("PS_CHOICE_MIN",7);
    smallEndCards=useTriples?envi("PS_SMALL_END",4):0;
    if(useTriples){initTriples();initPairEnds();initBrokenLines();}
    if(useChoices)initChoices();
#endif
    HYPER = envi("PS_HYPER", 0); MEASURE_GEN = envi("PS_MEASURE_GEN", 0);
    REMHIST = envi("PS_REMHIST", 0);
    fullKeys = envi("PS_FULL_KEYS", 0);
    ttAlways = std::min(envi("PS_TT_ALWAYS", 0), (int)EPB);
    PROBE = envi("PS_PROBE", 0);
    histAge = envi("PS_HIST_AGE", 0); histRank = envi("PS_HIST_RANK", 0); histMalus = envi("PS_HIST_MALUS", 0);
    drawOrder = envi("PS_DRAW_ORDER", 0); probeMin = envi("PS_PROBE_MIN", 0);
    END3 = envi("PS_END3", 0); END4 = envi("PS_END4", 0);
    indexRem = envi("PS_INDEX_REM", 99);
    indexDecisionFrom = envi("PS_INDEX_DECISION", 99);
    ordOwn = envi("PS_ORD_OWN", 4); ordOpp = envi("PS_ORD_OPP", 3); ordScale = envi("PS_ORD_SCALE", 4096); ordCover = envi("PS_ORD_COVER", 0);
    inertKey = envi("PS_INERT_KEY", 1); capPerm = envi("PS_CAP_PERM", 1);
    oppForkSearch = envi("PS_OPP_FORK_SEARCH", 8); lazyFork = envi("PS_LAZY_FORK", 5);
    fiveProbe = envi("PS_FIVE_PROBE", 11); fiveMoves = std::clamp(envi("PS_FIVE_MOVES", 3), 1, 6);
    sixCeil = envi("PS_SIX_CEIL", 14);
    oppForkMax = envi("PS_OPP_FORK_MAX", 99); fiveMax = envi("PS_FIVE_MAX", 99); sixMax = envi("PS_SIX_MAX", 99);
    ttProtect = envi("PS_TT_PROTECT", 14);
    hfloorFrom = envi("PS_HFLOOR", 0); hfloorDepth = envi("PS_HFLOOR_DEPTH", 3); VALHIST = envi("PS_VALHIST", 0);
    hboundFrom = envi("PS_HBOUND", 0); hboundMax = envi("PS_HBOUND_MAX", 99); hboundDepth = envi("PS_HBOUND_DEPTH", 4);
    /* PS_LINE_CAP=2 also enables the token bound with two or more spare cards and up to nine ranks (same table). */
    USE_LINE_CAP = K == 1 && C == 1 && V >= L && envi("PS_ONEDECK", V) >= V &&
        (envi("PS_LINE_CAP", 1) >= 2 ? V <= 9 : (V <= 6 && V - L <= 1 && envi("PS_LINE_CAP", 1)));
    if (USE_LINE_CAP) initLineCap();
    USE_PAIR_CAP = K == 1 && C == 2 && V == L && V <= 5 && envi("PS_ONEDECK", 2*V) >= 2*V && envi("PS_LINE_CAP", 1);
    USE_PAIR_MOVES = USE_PAIR_CAP && envi("PS_LINE_MOVES", 1);
    USE_NEUTRAL = USE_PAIR_MOVES && envi("PS_NEUTRAL", 1);
    if (USE_PAIR_CAP) initPairCap();
    bool positionProofs=posMode && !POSQ && ((K==1 && C==2 && V==4) || (K==2 && C==1 && V<=8)) && L==3 && B==4 && envi("PS_HORIZON",-1)<0 && envi("PS_POSITION_PROOFS",0);
    if (const char *path = getenv("PS_PROOF_FILE")){
        if ((ONE%proofUnit || ONE/proofUnit>INT64_MAX) || !(USE_PAIR_CAP || (K==1 && C==2 && V==4 && L==3 && B==4) || (K == 2 && C == 1 && V <= 8) || (K == 1 && C == 1)) || HYPER ||
            (posMode && !positionProofs && !(!POSQ && envi("PS_HORIZON",-1)>=0 && ((K==2 && C==1) || (K==1 && C==2 && V==4 && L==3 && B==4)))) || !openProof(path)){
            fprintf(stderr,"cannot open compatible proof file %s\n",path); return 1;
        }
    }
    if (const char *paths=getenv("PS_PEER_PROOFS")){
        if((posMode && !positionProofs) || !proofFile){fprintf(stderr,"PS_PEER_PROOFS requires a compatible proof file\n");return 1;}
        std::istringstream list(paths);std::string path;
        while(std::getline(list,path,','))peers.push_back({path});
        importProofs();
        fprintf(stderr,"including peer proofs: %zu positions\n",proofCache.size());
    }
#ifdef PS_SMALL3_RANKS
    if(const char *paths=getenv("PS_FROZEN_FILES")){
        if(!posMode || POSQ || !proofFile || envi("PS_HORIZON",-1)<0 || !peers.empty())return 1;
#ifdef PS_SMALL3_TWO
        if(!useTriples || !envi("PS_POLICY_WIDTH",0))return 1;
#else
        frozenBackup=envi("PS_FROZEN_BACKUP",2);
        frozenSampleCache=envi("PS_FROZEN_SAMPLE_CACHE",V==8);
        if(frozenBackup<1 || frozenBackup>2 || getenv("PS_ORACLE"))return 1;
        // A table entry bounds the recursion before the current board is clamped.
        // Child lookups must go through node() to apply its frozen endpoints.
        USE_ETC=0;
#endif
        int previousMin=residentMin;size_t previousLimit=proofKeyLimit;
        frozenBounds.swap(proofCache);
        residentMin=envi("PS_FROZEN_MIN",11);proofKeyLimit=std::max(1,envi("PS_FROZEN_LIMIT",2000000));
        std::istringstream list(paths);std::string path;
        while(std::getline(list,path,','))peers.push_back({path});
        importProofs();
        for(auto &peer:peers)if(peer.file)fclose(peer.file);
        peers.clear();frozenMin=(index64 || packedIndex || compactRows || previousRankIndex)?envi("PS_FROZEN_MIN",11):residentMin;residentMin=previousMin;proofKeyLimit=previousLimit;
#ifndef PS_SMALL3_TWO
        int orderFrom=envi("PS_FROZEN_ORDER_FROM",0);
        if(orderFrom && frozenBackup==2)frozenOrderFrom=std::max(frozenMin,orderFrom);
        int drawFrom=envi("PS_FROZEN_DRAW_FROM",0);
        if(drawFrom && frozenBackup==2)frozenDrawFrom=std::max(frozenMin,drawFrom);
        frozenPolicyWidth=std::max(0,envi("PS_FROZEN_POLICY_WIDTH",0));
        frozenCeilingWidth=std::max(0,envi("PS_FROZEN_CEILING_WIDTH",0));
#endif
        frozenBounds.swap(proofCache);
        fprintf(stderr,"using %zu fixed proof bounds from %d cards left\n",frozenBounds.size(),frozenMin);
    }
#endif
    USE_LAST_RACE = USE_PAIR_CAP && V >= 3 && B == V+1 && envi("PS_LAST_RACE",1);
    useTightEnd = USE_LAST_RACE && 4*V < B*B && envi("PS_TIGHT_END",1);
    mergeNeutral = USE_PAIR_MOVES && V >= 3 && envi("PS_MERGE_NEUTRAL",1); mergeQuiet = envi("PS_MERGE_QUIET",0);
    int horizon = envi("PS_HORIZON",-1);
#if defined(PS_SMALL3_TWO) && !defined(PS_VERIFY_PAIRS)
    dualTable=V==4 && !WIDE && horizon<0 && ONE==1625702400 && !getenv("PS_ORACLE") && envi("PS_INTERVAL_TT",1);
    if(dualTable){
        int fact[9]={1};
        for(int n=1;n<=8;n++)fact[n]=n*fact[n-1];
        for(int a=0;a<=8;a++)for(int b=0;b<=8;b++)deckUnit[a][b]=(int64_t)ONE/(fact[a]*fact[b]);
    }
#elif !defined(PS_SMALL3_RANKS) && !defined(PS_VERIFY_PAIRS)
    /* PS_INTERVAL_TT=1 (general build, one colour, one copy): keep a proven lower AND upper bound per position, as
       the two-colour build does, instead of one bound that the next threshold probe overwrites. A position with
       a and b cards left has a value on the grid ONE/(a! b!) (ONE = V!^2), so both numerators fit in 27 bits. */
    dualTable=K==1 && C==1 && !WIDE && V<=9 && horizon<0 && !getenv("PS_ORACLE") && !getenv("PS_STORE") && envi("PS_INTERVAL_TT",0);
    if(dualTable){
        long long fact[10]={1};
        for(int n=1;n<=9;n++)fact[n]=n*fact[n-1];
        for(int a=0;a<=9;a++)for(int b=0;b<=9;b++)
            deckUnit[a][b]=(a<=V && b<=V && ONE%(Val)(fact[a]*fact[b])==0)?(int64_t)(ONE/(Val)(fact[a]*fact[b])):0;   /* 0: not stored */
    }
#endif
    int horizonSide = envi("PS_HORIZON_SIDE",0);
#ifdef PS_SMALL3_TWO
    policyWidth=envi("PS_POLICY_WIDTH",0);policyFrom=envi("PS_POLICY_FROM",0);
    rawPolicyKey=policyWidth && horizon>=0;
    if(policyWidth && (horizon<0 || !useTriples || USE_HIST || ignoreSpent)){
        fprintf(stderr,"policy endpoints require horizon mode and original rank keys without history or spent-card merging\n");
        return 1;
    }
#endif
    if (horizon>=0 && (!posMode || POSQ || std::abs(horizonSide)>1 || envi("PS_ONEDECK",C*V*K)<C*V*K)){
        fprintf(stderr,"PS_HORIZON requires pos mode, full arithmetic scale and PS_HORIZON_SIDE in -1..1\n");
        return 1;
    }
#ifdef PS_SMALL3_RANKS
    forkMin=envi("PS_FORK_MIN",0);
    forkWindow=C==1 && envi("PS_FORK_WINDOW",0);
    useForkMoves=envi("PS_FORK_MOVES",0);
    int thirdMode=envi("PS_THIRD_LEAF",0);
    useThirdLeaf=C==1 && (horizon>=0 || envi("PS_GRAPH_LIMIT",0)) && thirdMode>0;
    if(C==1 && thirdMode==2 && horizon>0 && ((horizonSide<0 && horizon%2) || (horizonSide>0 && !(horizon%2))))
        --horizon;
#endif
    useDeadlineLeaf = (horizon>=0 || hfloorFrom || hboundFrom) && C==1 && L==3 && envi("PS_FAST_LEAF",1);
#ifndef PS_SMALL3_RANKS
    if (useTightEnd || mergeNeutral || useDeadlineLeaf)
#endif
    for (int i = 0; i < NCELL; i++) for (int j = 0; j < NCELL; j++)
        if (std::abs(XOF[i]-XOF[j]) < B && std::abs(YOF[i]-YOF[j]) < B) compatible[i] |= BIT[j];
    if (USE_LAST_RACE
#ifdef PS_SMALL3_TWO
        || useTriples
#endif
    ) initLastRace();
#ifdef PS_CORRIDOR_FFI
    corridorLimit = USE_PAIR_CAP ? std::max(0,envi("PS_CORRIDOR_ENTRIES",0)) : 0;
    committedLines = envi("PS_COMMITTED_LINES",1);
    corridorMin = envi("PS_CORRIDOR_MIN",4);
#ifdef PS_CORRIDOR_CHECK
    corridorCheckMax = envi("PS_CORRIDOR_CHECK_MAX",6);
#endif
    corridorMoveMin = envi("PS_CORRIDOR_MOVES",5);
#else
    if (envi("PS_CORRIDOR_ENTRIES",0) > 0){
        fprintf(stderr, "PS_CORRIDOR_ENTRIES requires a build linked with PS_CORRIDOR_FFI\n"); return 1;
    }
#endif
#if defined(PS_COMPACT_INNER) && !defined(PS_VERIFY_PAIRS)
    mixedRem=envi("PS_MIXED_REM",0);
    if(compactSeven && mixedRem){
        if(HYPER || ORC || PLAY || SERVE || STORE_REM>=0 || MEASURE)return 1;
        initSevenInner();
    }
#endif
    int lineDepth = envi("PS_LINE_DEPTH", -1);
    if (lineDepth >= 0){
        if (!USE_PAIR_CAP || POSQ || PLAY || SERVE || lineDepth > 4*V+2){
            fprintf(stderr, "PS_LINE_DEPTH requires the tight two-colour model and game or pos mode, depth <= 4V+2\n"); return 1;
        }
        rangeCache.resize(lineDepth+1); rangeLimit = slots;
        int p=0, passes=0;
        if (!posMode) initialState();
        do {
            if (posMode && !readPos(p,passes)) break;
            auto r=prefixRange(p,passes,lineDepth);
            printf("%s %s\n", frac(r.lo).c_str(),frac(r.hi).c_str()); fflush(stdout);
        } while (posMode);
        fprintf(stderr,"prefix depth %d, nodes %llu, cached %zu\n",lineDepth,(unsigned long long)nodes,rangeEntries);
        return 0;
    }
    if ((MEASURE = envi("PS_MEASURE", 0))){
        SETMASK = (1ULL << MEASURE) - 1;
        SETA = (uint64_t *)mmap(nullptr, 8ULL << MEASURE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        SETB = (uint64_t *)mmap(nullptr, 8ULL << MEASURE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        SETC = (uint64_t *)mmap(nullptr, 8ULL << MEASURE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        SETD = (uint64_t *)mmap(nullptr, 8ULL << MEASURE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        SETE = (uint64_t *)mmap(nullptr, 8ULL << MEASURE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    }
    auto t0 = std::chrono::steady_clock::now();
#ifdef PS_VERIFY_PAIRS
    bool checkedHorizon=envi("PS_VERIFY_HORIZON",0) && C==1 && horizon>=0 && horizon<=30;
    bool checkedGraph=envi("PS_VERIFY_GRAPH",0) && C==1 && envi("PS_GRAPH_LIMIT",0)>0 && horizon<0;
    if((!posMode && !checkedGraph) || POSQ || THREADS<1 || (C!=1 && USE_NEUTRAL) || L!=3 || B!=4 ||
       (ONE%proofUnit || ONE/proofUnit>INT64_MAX) || HYPER || (!checkedHorizon && !checkedGraph && (proofFile || horizon>=0)) ||
       std::getenv("PS_ORACLE") || std::getenv("PS_STORE") || thresholdBelow ||
       envi("PS_ONEDECK",C*V*K)<C*V*K){
        fprintf(stderr,"pair verification requires pos mode, original geometric keys and a complete arithmetic scale that fits signed 64-bit proof records\n");
        return 1;
    }
    if(!checkedGraph && !checkedHorizon && !envi("PS_VERIFY_POS",0)){
    struct Trial {int a,b;bool check;Val value;};
    std::vector<Trial> trials;
    int first,second;
    char target[80];
    while(scanf("%d %d %79s",&first,&second,target)==3){
        if(first<1 || first>V || second<1 || second>V)return 1;
        bool check=std::string(target)!="?";
        trials.push_back({first,second,check,check?scaledFraction(target):0});
    }
    std::atomic<unsigned> next{0};
    std::atomic<bool> failed{false};
    const auto worker=[&](){
        TBL=TBLG;NBUCKET=NBG;
        unsigned i;
        while(!failed && (i=next++)<trials.size()){
            auto t=trials[i];
            Ctx cx;openingCards(t.a,t.b,cx);
            Val lo=t.check?t.value-1:-ONE, hi=t.check?t.value+1:ONE;
            Val answer=maxNode(1,0,t.b,0,lo,hi,false,cx,0);
            if(t.check && answer!=t.value){
                fprintf(stderr,"opening fraction mismatch at %d %d: %s vs %s\n",t.a,t.b,frac(answer).c_str(),frac(t.value).c_str());
                failed=true;return;
            }
            printf("%d %d %s\n",t.a,t.b,frac(answer).c_str());fflush(stdout);
        }
        nodesAll+=nodes;
    };
    std::vector<std::thread> workers;
    for(size_t i=1;i<std::min<size_t>(THREADS,trials.size());i++)workers.emplace_back(worker);
    worker();for(auto &w:workers)w.join();
    fprintf(stderr,"full-key verification: %llu nodes, %llu inserts, %llu replacements\n",
            (unsigned long long)nodesAll.load(),(unsigned long long)stored.load(),(unsigned long long)replaced.load());
    return failed?1:0;
    }
#endif
#ifdef PS_SMALL3_RANKS
#if PS_SMALL3_RANKS == 8 && defined(PS_VERIFY_PAIRS)
    if(int ranks=envi("PS_REPLAY_PREDECESSORS",0))return posMode && checkedHorizon && ranks>=1 && ranks<=8 ? printPredecessors(ranks) : 1;
    if(envi("PS_REPLAY_ORDERED",0))return posMode && !POSQ && checkedHorizon ? replayOrdered() : 1;
    if(envi("PS_REPLAY_BOARDS",0))return posMode && !POSQ ? replayBoards(horizon) : 1;
#endif
    if(envi("PS_HORIZON_BATCH",0)){
        if(!posMode || POSQ || horizon<0)return 1;
        return horizonBatch(horizon,horizonSide);
    }
    if(int limit=envi("PS_GRAPH_LIMIT",0))return openingGraph(limit,posMode);
#endif
    if (PLAY){ playMode(); return 0; }
    if (SERVE){ serveMode(); return 0; }
    if (posMode){
        int p, passes, np = 0;
        while (readPos(p, passes)){
            if (!POSQ && envi("PS_FEATURES", 0)){                 /* features of the position for the player to move */
                double f[NF]; leafFeatures(p, f);
                for (int i = 0; i < NF; i++) printf("%s%.4f", i ? " " : "", f[i]); printf("\n"); fflush(stdout); np++; continue;
            }
#ifdef PS_SMALL3_TWO
            if(int each=envi("PS_POSITION_SLICE",0)){
                if(!useTriples || passes || horizon>=0 || POSQ || each<1)return 1;
                State saved;saveState(saved,p,0);Key key;makeKey(p,0,key);
                ScoreRange r=intersectRange(frontCached(key),localRange(p,0));
                int trials=envi("PS_SLICE_TRIALS",6),edge=envi("PS_PAIR_EDGE_DIVISOR",2);
                unsigned finished=0;
                for(int j=0;j<trials && r.lo<r.hi;j++){
                    Val t=probeThreshold(r,j,edge);openingSliceEnd=nodes+(unsigned)each;
                    auto before=r;
                    try {
                        Val v=node(p,0,t-1,t,&key,true,0);
                        if(v<t)r.hi=std::min(r.hi,v);else r.lo=std::max(r.lo,v);
                        ++finished;
                    }catch(const OpeningSliceExpired &){inLook=false;loadState(saved);}
                    openingSliceEnd=0;r=intersectRange(r,frontCached(key));saveRange(key,before,r);
                }
                printf("%s %s\n",frac(r.lo).c_str(),frac(r.hi).c_str());fflush(stdout);++np;
                fprintf(stderr,"position completed %u threshold tests\n",finished);continue;
            }
            if(frontCut){
                if(passes || !useTriples || horizon>=0 || POSQ)return 1;
                Key key;makeKey(p,0,key);std::unique_ptr<FrontPoint> point;
                ScoreRange r=frontCached(key);int rounds=0,limit=envi("PS_FRONTIER_ROUNDS",0);
                while(r.lo<r.hi && (!limit || rounds<limit)){
                    r=frontRefine(p,point,key,r,r.lo+(r.hi-r.lo+1)/2);
                    ++rounds;
                }
                if(limit)printf("%s %s\n",frac(r.lo).c_str(),frac(r.hi).c_str());
                else printf("%s\n",frac(r.lo).c_str());
                fflush(stdout);np++;
                fprintf(stderr,"frontier rounds %d, resident nodes %d\n",rounds,(int)frontNodes.load());continue;
            }
#endif
            if (horizon>=0){
                auto r=horizonInterval(p,passes,horizon,horizonSide);
                printf("%s %s\n",frac(r.lo).c_str(),frac(r.hi).c_str());fflush(stdout);
                np++; continue;
            }
            if (!POSQ){ Val r = node(p, passes, -ONE, ONE, nullptr, true, 0); printf("%s\n", frac(r).c_str()); fflush(stdout); np++; continue; }
            /* posq: the drawn card (col v, not in the listed deck) and the played cell (x y); prints
               V*(s,c) Q*(played) [doubles] number_of_legal_moves number_of_optimal_moves seconds */
            int col, v, x = 0, y = 0;
            if (POSQ >= 2){                                     /* posbest or best among the supplied candidates */
                if (scanf("%d %d", &col, &v) != 2) break;
                auto tb = std::chrono::steady_clock::now();
                BB mvs = emptyLegal() | (occ & ltMask(v));
                if (POSQ == 3){
                    int n;
                    if (scanf("%d", &n) != 1 || n < 0 || n > pop128(mvs) || (!n && mvs)){
                        fprintf(stderr, "invalid candidate count\n"); return 1;
                    }
                    BB allowed = 0;
                    for (int j = 0; j < n; j++){
                        if (scanf("%d %d", &x, &y) != 2 || x < -CEN || x >= G-CEN || y < -CEN || y >= G-CEN){
                            fprintf(stderr, "invalid candidate coordinates\n"); return 1;
                        }
                        BB cell = BIT[(CEN+x)*G+CEN+y];
                        if (!(mvs & cell) || (allowed & cell)){ fprintf(stderr, "illegal or duplicate candidate\n"); return 1; }
                        allowed |= cell;
                    }
                    mvs = allowed;
                }
                if (!mvs){ printf("pass\n"); fflush(stdout); continue; }
                int cl[128], nm = 0; BB m = mvs;
                while (m){ int i = ctz128(m); m &= m - 1; cl[nm++] = i; }
                Val best; int bk = parallelBest(p, col, v, cl, nm, best); int bc = cl[bk];
                printf("%d %d %.9f %.2f\n", XOF[bc] - CEN, YOF[bc] - CEN, (double)best / (double)ONE,
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count());
                fflush(stdout); np++; continue;
            }
            if (scanf("%d %d %d %d", &col, &v, &x, &y) != 4) break;
            auto ta = std::chrono::steady_clock::now();
            if (int D = envi("PS_BOUNDS", 0)){                 /* certified [lo, hi] per move at depth D (leaves -1 / +1) */
                int cell0 = (CEN + x) * G + CEN + y;
                BB mvs = emptyLegal() | (occ & ltMask(v));
                Val bestLo = -2 * ONE, maxHi = -2 * ONE, loP = 0, hiP = 0; int nl = 0;
                BB m = mvs;
                while (m){
                    int i = ctz128(m); m &= m - 1; nl++;
                    Val lo, hi;
                    if (winsAt(i, col)) lo = hi = ONE;
                    else {
                        Undo u; place(i, (uint8_t)(col * 16 + v), u);
                        for (int c = 0; c < 4; c++) wit[c] = -1;
                        LEAFR = p;
                        LEAFC = -1; hdep = D - 1; lo = -node(1 - p, 0, -ONE - 1, ONE + 1, nullptr, true, 0);   /* leaves -1 for p */
                        LEAFC = +1; hdep = D - 1; hi = -node(1 - p, 0, -ONE - 1, ONE + 1, nullptr, true, 0);   /* leaves +1 for p */
                        hdep = -1; LEAFC = 0;
                        unplace(i, u);
                    }
                    if (lo > bestLo) bestLo = lo; if (hi > maxHi) maxHi = hi;
                    if (i == cell0){ loP = lo; hiP = hi; }
                }
                /* played move: lo hi; best certified lo; max hi; certified regret bounds of played and of best-lo move */
                printf("%.6f %.6f %.6f %.6f %.6f %.6f %d %.2f\n", (double)loP / ONE, (double)hiP / ONE, (double)bestLo / ONE, (double)maxHi / ONE,
                       (double)(maxHi - loP) / ONE, (double)(maxHi - bestLo) / ONE, nl, std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count());
                fflush(stdout); np++; continue;
            }
            int cell = (CEN + x) * G + CEN + y;
            BB mvs = emptyLegal() | (occ & ltMask(v));
            if (envi("PS_HFEAT", 0)){                          /* structured features of the decision position */
                double hf[NHF]; hyperFeatures(p, col, v, hf);
                for (int i = 0; i < NHF; i++) printf("%s%.4g", i ? " " : "", hf[i]); printf("\n"); fflush(stdout); np++; continue;
            }
            if (envi("PS_VONLY", 0)){                          /* exact V*(s,c) only (played cell ignored) */
                Val bv = 0;
                if (!mvs) bv = passes + 1 >= 2 ? 0 : -node(1 - p, passes + 1, -ONE - 1, ONE + 1, nullptr, true, 0);
                else { Ctx cx; prepareCtx(p, cx); bv = maxNode(p, col & 1, v, passes, -ONE - 1, ONE + 1, false, cx, 0); }
                printf("%.9f %.2f\n", (double)bv / (double)ONE, std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count());
                fflush(stdout); np++; continue;
            }
            if (!(mvs & BIT[cell])){ printf("illegal\n"); fflush(stdout); continue; }
            Ctx cx; prepareCtx(p, cx);
            Val best = maxNode(p, col & 1, v, passes, -ONE - 1, ONE + 1, false, cx, 0);
            Val qa = exactQ(p, col, v, cell);
            int nl = 0, nopt = 0;
            if (envi("PS_NOPT", 0)){ BB m = mvs; while (m){ int i = ctz128(m); m &= m - 1; nl++; if (exactQ(p, col, v, i) == best) nopt++; } }
            else nl = pop128(mvs);
            printf("%.9f %.9f %d %d %.2f\n", (double)best / (double)ONE, (double)qa / (double)ONE, nl, nopt,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count());
            fflush(stdout); np++;
        }
        if (MEASURE) printMeasure();
        flushTTStats();
        fprintf(stderr, "psolve14 pos: %d positions, nodes %llu, stored %llu, replaced %llu, idxQ %llu hit %llu ex %llu, prevQ %llu hit %llu ex %llu tight %llu, %.1fs, %s\n", np, (unsigned long long)nodes,
                (unsigned long long)stored.load(), (unsigned long long)replaced.load(),
                (unsigned long long)idxQueriesAll.load(), (unsigned long long)idxHitsAll.load(), (unsigned long long)idxExactAll.load(),
                (unsigned long long)prevIdxQueriesAll.load(), (unsigned long long)prevIdxHitsAll.load(), (unsigned long long)prevIdxExactAll.load(), (unsigned long long)prevIdxTightAll.load(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), WIDE ? "int128" : "int64");
        return 0;
    }
    std::atomic<bool> finished{false};
    std::thread mon([&](){
        int k = 0, imports=0;
        while (!finished.load()){
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            if (!peers.empty() && ++imports%60==0)importProofs();
            if (finished.load() || !PROGSEC || ++k % (2 * PROGSEC)) continue;
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            size_t d = tDone.load(), tt = tTotal.load();
            if (tt && d < tt) fprintf(stderr, "  [%.0fs] split tasks %zu/%zu (%.1f%%)  stored %llu  replaced %llu  idxQ %llu hit %llu ex %llu  prevQ %llu hit %llu ex %llu tight %llu\n", el, d, tt, 100.0 * d / tt,
                                      (unsigned long long)stored.load(), (unsigned long long)replaced.load(),
                                      (unsigned long long)idxQueriesAll.load(), (unsigned long long)idxHitsAll.load(), (unsigned long long)idxExactAll.load(),
                                      (unsigned long long)prevIdxQueriesAll.load(), (unsigned long long)prevIdxHitsAll.load(), (unsigned long long)prevIdxExactAll.load(), (unsigned long long)prevIdxTightAll.load());
            else fprintf(stderr, "  [%.0fs] %s  stored %llu  replaced %llu\n", el, tt ? "root search" : "search",
                         (unsigned long long)stored.load(), (unsigned long long)replaced.load());
        }
    });
    initialState();
    std::vector<std::thread> helpers;
    if (int NS = envi("PS_SAMPLE", 0)){
        /* size estimate: solve NS uniformly sampled positions PS_SPLITD placements deep (node budget PS_BUDGET each,
           in millions; over budget = censored) and scale by the number of distinct positions at that depth. */
        int SD = envi("PS_SPLITD", 4); SPLIT = SD;
        uint64_t bud = (uint64_t)envi("PS_BUDGET", 200) * 1000000ULL;
        rngS = (uint64_t)envi("PS_SEED", 1) * 0x9E3779B97F4A7C15ULL + 12345;
        std::vector<double> wts;
        if (envi("PS_PATH", 0)){
            /* random walks: uniform over (card type, non-winning move) at every ply; weight = product of the branching
               (Knuth's estimator of the number of depth-SD paths; transpositions between paths are NOT merged) */
            for (int tries = 0; (int)tasks.size() < NS && tries < 100 * NS; tries++){
                initialState(); int p = 0; double w = 1; bool ok = true;
                for (int d = 0; d < SD && ok; d++){
                    int oc[2048], ov[2048], oi[2048], no = 0;
                    BB el = emptyLegal();
                    for (int pc = 0; pc < C; pc++) for (int v = 1; v <= V; v++){
                        int col = 2 * p + pc; if (!cnt[col][v]) continue;
                        BB mvs = el | (occ & ltMask(v));
                        while (mvs){ int i = ctz128(mvs); mvs &= mvs - 1; if (!winsAt(i, col) && no < 2048){ oc[no] = col; ov[no] = v; oi[no] = i; no++; } }
                    }
                    if (!no){ ok = false; break; }
                    int k = (int)(rnd() % (uint64_t)no); w *= no;
                    takeCard(oc[k], ov[k]); Undo u; place(oi[k], (uint8_t)(oc[k] * 16 + ov[k]), u); p = 1 - p;
                }
                if (!ok) continue;
                State s; saveState(s, p, 0); tasks.push_back(s); wts.push_back(w);
            }
            NS = (int)tasks.size();
        } else if (envi("PS_LAYERED", 0)){
            /* distinct positions SD placements deep, merged at every layer (collect() merges only at the last one,
               so it walks every path): lets the sample sit deeper, where positions are small enough to finish */
            std::vector<State> cur, next; initialState(); { State s0; saveState(s0, 0, 0); cur.push_back(s0); }
            for (int d = 0; d < SD; d++){
                std::set<std::pair<uint64_t, uint64_t>> seen; next.clear();
                for (const State &st : cur){
                    loadState(st); int p = st.p;
                    if (!ncard[p]) continue;
                    BB el = emptyLegal();
                    for (int pc = 0; pc < C; pc++) for (int v = 1; v <= V; v++){
                        int col = 2 * p + pc; if (!cnt[col][v]) continue;
                        takeCard(col, v); uint8_t code = (uint8_t)(col * 16 + v);
                        BB mvs = el | (occ & ltMask(v));
                        while (mvs){
                            int i = ctz128(mvs); mvs &= mvs - 1;
                            if (winsAt(i, col)) continue;
                            Undo u; place(i, code, u);
                            Key k; makeKey(1 - p, 0, k);
                            if (seen.insert({k.h, k.h2}).second){ State t; saveState(t, 1 - p, 0); next.push_back(t); }
                            if (next.size() > (size_t)envi("PS_LAYER_CAP", 30000000)){ fprintf(stderr, "layer %d too large (PS_LAYER_CAP)\n", d + 1); return 3; }
                            unplace(i, u);
                        }
                        putCard(col, v);
                    }
                }
                cur.swap(next);
                fprintf(stderr, "  layer %d: %zu distinct positions\n", d + 1, cur.size());
                if (cur.size() > (size_t)envi("PS_LAYER_CAP", 30000000)){ fprintf(stderr, "layer too large (PS_LAYER_CAP)\n"); return 3; }
            }
            tasks = cur;
        } else collect(0, 0, 0);
        size_t NT = tasks.size(); if ((size_t)NS > NT) NS = (int)NT;
        std::vector<size_t> idx(NT); for (size_t i = 0; i < NT; i++) idx[i] = i;
        if (wts.empty()) for (size_t i = 0; i < (size_t)NS; i++){ size_t j = i + (size_t)(rnd() % (NT - i)); std::swap(idx[i], idx[j]); }
        fprintf(stderr, "  sample: %d of %zu distinct positions at depth %d, budget %llu nodes, %d threads\n", NS, NT, SD, (unsigned long long)bud, THREADS);
        std::atomic<size_t> next{0}; std::mutex mu; std::vector<double> cn; int ncens = 0; double tsum = 0, kn = 0;
        auto worker = [&](){
            TBL = TBLG; NBUCKET = NBG;
            for (;;){
                size_t i = next++; if (i >= (size_t)NS) break;
                const State &st = tasks[idx[i]]; loadState(st);
                uint64_t n0 = nodes; budgetEnd = n0 + bud; aborted = false;
                auto ta = std::chrono::steady_clock::now();
                Val v = node(st.p, st.passes, -ONE, ONE, nullptr, true, 0);
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
                bool cens = aborted; aborted = false; budgetEnd = 0;
                std::lock_guard<std::mutex> lk(mu);
                cn.push_back((double)(nodes - n0)); ncens += cens; tsum += sec; if (!wts.empty()) kn += wts[idx[i]] * (double)(nodes - n0);
                printf("task %zu nodes %llu sec %.2f %s value %.6f\n", idx[i], (unsigned long long)(nodes - n0), sec, cens ? "CENSORED" : "ok", cens ? 0.0 : (double)v / (double)ONE); fflush(stdout);
            }
        };
        std::vector<std::thread> th; for (int i = 0; i < THREADS; i++) th.emplace_back(worker);
        for (auto &t : th) t.join();
        finished = true; mon.join();
        double m = 0, m2 = 0; for (double x : cn){ m += x; m2 += x * x; } m /= cn.size(); m2 = m2 / cn.size() - m * m;
        double se = sqrt(m2 / cn.size());
        std::sort(cn.begin(), cn.end());
#ifdef PS_CORRIDOR_FFI
        if (corridorLimit){ uint64_t st[2]; punto_corridor_stats(st); fprintf(stderr,"corridor memo: largest %llu entries%s\n",(unsigned long long)st[0],st[1]?", ENTRY LIMIT HIT (bounds weakened: raise PS_CORRIDOR_ENTRIES)":""); }
#endif
        printf("SAMPLE V=%d L=%d B=%d K=%d C=%d depth %d: tasks %zu sampled %zu censored %d  nodes/task mean %.3g (se %.2g) median %.3g max %.3g  => total nodes %s %.3g (+- %.2g)  cpu-sec/task %.2f => total cpu-h %.3g  stored(sample) %llu\n",
               V, L, B, K, C, SD, NT, cn.size(), ncens, m, se, cn[cn.size() / 2], cn.back(), ncens ? ">=" : "~", m * NT, se * NT, tsum / cn.size(), tsum / cn.size() * NT / 3600.0, (unsigned long long)stored.load());
        if (!wts.empty()) printf("PATHS: Knuth estimate of total nodes below all depth-%d paths (no merging) %s %.3g\n", SD, ncens ? ">=" : "~", kn / cn.size());
        return 0;
    }
    bool pairs = envi("PS_OPEN_PAIRS",0);
    Val pairValue=0;
    if (pairs){
        if (!proofFile || HYPER){ fprintf(stderr,"PS_OPEN_PAIRS requires PS_PROOF_FILE and geometric keys\n"); abort(); }
        pairValue = openingPairs(envi("PS_PAIR_PROBES",0));
    } else if (int SD = envi("PS_SPLITD", 0)){
        /* split mode: every distinct position SD placements deep is solved exactly on its own (tasks in parallel,
           one shared table with generations so finished subtrees cannot clog it), each value appended to the
           store file PS_STORE as it finishes (restart = resume); then the root search reads those values. */
        const char *sp = getenv("PS_STORE"); if (!sp){ fprintf(stderr, "PS_SPLITD needs PS_STORE=file\n"); return 1; }
        SPLIT = SD; collect(0, 0, 0);
        if (envi("PS_REVERSE",0)) std::reverse(tasks.begin(),tasks.end());
        if (FILE *fs = fopen(sp, "r")){                         /* resume: values solved earlier */
            char a[64], b[64], c[80]; size_t nl = 0;
            while (fscanf(fs, "%63s %63s %79s", a, b, c) == 3){
                __int128 x = 0; bool neg = c[0] == '-'; for (const char *t = c + neg; *t; t++) x = x * 10 + (*t - '0');
                STOREMAP[strtoull(a, 0, 10)] = {strtoull(b, 0, 10), (Val)(neg ? -x : x)}; nl++;
            }
            fclose(fs); fprintf(stderr, "  store %s: %zu values loaded\n", sp, nl);
        }
        FILE *fo = fopen(sp, "a"); std::mutex mu;
        fprintf(stderr, "  split: %zu distinct positions at depth %d, %d threads\n", tasks.size(), SD, THREADS);
        tTotal = tasks.size();
        std::atomic<size_t> next{0}; std::atomic<uint64_t> bumpBase{0};
        const uint64_t cap = NBG * EPB;
        auto worker = [&](){
            TBL = TBLG; NBUCKET = NBG;
            for (;;){
                size_t i = next++; if (i >= tasks.size()) break;
                loadState(tasks[i]);
                Key kg; makeKey(tasks[i].p, tasks[i].passes, kg);
                bool have; { std::lock_guard<std::mutex> lk(mu); auto it = STOREMAP.find(kg.h); have = it != STOREMAP.end() && it->second.first == kg.h2; }
                if (!have){
                    Val v = node(tasks[i].p, tasks[i].passes, -ONE, ONE, nullptr, true, 0);
                    std::lock_guard<std::mutex> lk(mu);
                    STOREMAP[kg.h] = {kg.h2, v};
                    fprintf(fo, "%llu %llu %s\n", (unsigned long long)kg.h, (unsigned long long)kg.h2, i2s((__int128)v).c_str()); fflush(fo);
                }
                ++tDone;
                if (stored.load() - bumpBase.load() > cap / 2){            /* half the table refilled: older entries become stale */
                    std::lock_guard<std::mutex> lk(mu);
                    if (stored.load() - bumpBase.load() > cap / 2){ bumpBase = stored.load(); TTGEN = (TTGEN + 1) & 7; }
                }
            }
            nodesAll += nodes; flushTTStats();
        };
        std::vector<std::thread> th; for (int i = 0; i < THREADS; i++) th.emplace_back(worker);
        for (auto &t : th) t.join();
        fclose(fo);
        initialState();
        STORE_REM = ncard[0] + ncard[1] - SD;                  /* the root search reads frontier values from the store */
    } else if (THREADS > 1 && SPLIT > 0){
        collect(0, 0, 0);
        fprintf(stderr, "  split: %zu distinct positions at depth %d, %d threads\n", tasks.size(), SPLIT, THREADS);
        tTotal = tasks.size();
        std::atomic<size_t> next{0};
        auto worker = [&](){
            TBL = TBLG; NBUCKET = NBG;
            for (;;){
                size_t i = next++; if (i >= tasks.size()) break;
                loadState(tasks[i]);
                node(tasks[i].p, tasks[i].passes, -ONE, ONE, nullptr, true, 0);
                ++tDone;
            }
            nodesAll += nodes; flushTTStats();
        };
        std::vector<std::thread> th; for (int i = 0; i < THREADS; i++) th.emplace_back(worker);
        for (auto &t : th) t.join();
        initialState();
    } else if (THREADS > 1){                                   /* Lazy SMP: helpers search the root too, shared table */
        fprintf(stderr, "  lazy SMP: %d threads, card rotation at >= %d cards left\n", THREADS, PAR_MIN);
        for (int t = 1; t < THREADS; t++) helpers.emplace_back([t](){
            tid = t; TBL = TBLG; NBUCKET = NBG; initialState();
            node(0, 0, -ONE, ONE, nullptr, true, 0);
            nodesAll += nodes; flushTTStats();
        });
    }
    Val r = pairs ? pairValue : node(0, 0, -ONE, ONE, nullptr, true, 0);
    nodesAll += nodes;
    flushTTStats();
    stopAll = true; for (auto &t : helpers) t.join();
    finished = true; mon.join();
    if (MEASURE) printMeasure();
    if (false){
        uint64_t a = 0, b = 0, d = 0, c3 = 0;
        fprintf(stderr, "MEASURE distinct stored positions: exact key vs dead-cell abstraction, by cards left\n");
        for (int r = 79; r >= 0; r--){ if (!distA[r]) continue; a += distA[r]; b += distB[r]; d += withDead[r]; c3 += distC[r];
            fprintf(stderr, "  rem %2d: %12llu -> dead %12llu (x%.2f) -> relevance %12llu (x%.2f)\n", r, (unsigned long long)distA[r].load(),
                    (unsigned long long)distB[r].load(), (double)distA[r] / std::max<uint64_t>(1, distB[r]),
                    (unsigned long long)distC[r].load(), (double)distA[r] / std::max<uint64_t>(1, distC[r])); }
        fprintf(stderr, "  total : %12llu -> dead %12llu (x%.2f) -> relevance %12llu (x%.2f)\n", (unsigned long long)a, (unsigned long long)b,
                (double)a / std::max<uint64_t>(1, b), (unsigned long long)c3, (double)a / std::max<uint64_t>(1, c3));
    }
    if (envi("PS_CERT", 0)){
        CERTCAP = envi("PS_CERT", 0) >= 2;
        uint64_t st0 = stored.load(), tot = 0;
        for (int side = 0; side < 2; side++){
            CERTSEEN.clear(); memset(certN, 0, sizeof certN); certLeaf = 0;
            initialState(); certDFS(0, 0, side, 0);
            uint64_t n = 0, nbig = 0; for (int r = 0; r < 80; r++){ n += certN[r]; if (r > NOSTORE) nbig += certN[r]; }
            fprintf(stderr, "CERT side %d: positions %llu (rem > %d: %llu), leaves %llu\n", side, (unsigned long long)n, NOSTORE, (unsigned long long)nbig, (unsigned long long)certLeaf);
            for (int r = 79; r >= 0; r--) if (certN[r]) fprintf(stderr, "   rem %2d: %llu\n", r, (unsigned long long)certN[r]);
            tot += nbig;
        }
        fprintf(stderr, "CERT total (both sides, rem > %d): %llu   solver stored before: %llu   after: %llu\n", NOSTORE, (unsigned long long)tot, (unsigned long long)st0, (unsigned long long)stored.load());
    }
    if (envi("PS_ORACLE", 0)){
        fprintf(stderr, "oracle run 1: nodes %llu positions %llu\n", (unsigned long long)nodesAll.load(), (unsigned long long)stored.load());
        ORC = TBL;
        TBL = TBLG = (uint64_t *)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        stored = 0; replaced = 0; nodesAll = 0; nodes = 0; memset(hist, 0, sizeof hist);
        initialState();
        Val r2 = node(0, 0, -ONE, ONE, nullptr, true, 0);
        nodesAll += nodes; flushTTStats();
        fprintf(stderr, "oracle run 2 (perfect-ish ordering): value %s nodes %llu positions %llu\n", frac(r2).c_str(), (unsigned long long)nodesAll.load(), (unsigned long long)stored.load());
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("V=%d L=%d B=%d K=%d C=%d: value(start player) = %+.6f = %s   positions %llu (+%llu replaced)   nodes %llu   %.1fs   threads %d   psolve14 %s\n",
           V, L, B, K, C, (double)r / (double)ONE, frac(r).c_str(), (unsigned long long)stored.load(), (unsigned long long)replaced.load(),
           (unsigned long long)nodesAll.load(), el, THREADS, WIDE ? "int128" : "int64");
    if (idxQueriesAll.load() || prevIdxQueriesAll.load())
        fprintf(stderr, "INDEX SUMMARY: idxQ %llu hit %llu ex %llu | prevQ %llu hit %llu ex %llu tight %llu\n",
                (unsigned long long)idxQueriesAll.load(), (unsigned long long)idxHitsAll.load(), (unsigned long long)idxExactAll.load(),
                (unsigned long long)prevIdxQueriesAll.load(), (unsigned long long)prevIdxHitsAll.load(), (unsigned long long)prevIdxExactAll.load(), (unsigned long long)prevIdxTightAll.load());

    if (VALHIST){
        fprintf(stderr, "VALHIST results of positions searched, by cards left: exact 0 | exact other | >=0 | bound on the win side | <=0 | bound on the loss side\n");
        for (int r = 39; r >= 0; r--){ uint64_t t = 0; for (int j = 0; j < 6; j++) t += valHist[r][j];
            const uint64_t M = (1ULL << 40) - 1;
            if (t) fprintf(stderr, "  %2d left: %12llu %12llu %12llu %12llu %12llu %12llu | floors %llu above -1 %llu above alpha %llu cutoffs %llu\n", r, (unsigned long long)(valHist[r][0] & M), (unsigned long long)(valHist[r][1] & M),
                           (unsigned long long)(valHist[r][2] & M), (unsigned long long)(valHist[r][3] & M), (unsigned long long)valHist[r][4], (unsigned long long)valHist[r][5],
                           (unsigned long long)(valHist[r][0] >> 40), (unsigned long long)(valHist[r][1] >> 40), (unsigned long long)(valHist[r][2] >> 40), (unsigned long long)(valHist[r][3] >> 40)); }
    }
    if (REMHIST){
        fprintf(stderr, "REMHIST new table keys by cards left (dropped because the bucket held deeper entries):\n");
        for (int r = 63; r >= 0; r--) if (remNew[r].load()) fprintf(stderr, "  rem %2d: %14llu  (%llu dropped, %llu on a full board)\n", r, (unsigned long long)remNew[r].load(), (unsigned long long)remDrop[r].load(), (unsigned long long)remFull[r].load());
    }
    return 0;
}
#endif

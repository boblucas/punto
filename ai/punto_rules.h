/* punto_rules.h — exact rule predicates for the REAL game (2 players x 2 colours, values 1..9 twice,
 * L = 5 of ONE own colour, 6x6 bounding box), used by punto_arena_opt.cpp and tested against naive
 * implementations in rules_test.cpp.
 *
 *   segAlive / alive / deadMask   dead lines: a length-5 segment is alive for (player, colour X) iff it fits
 *                                 the 6x6 box together with the current bounding box and its cells can be
 *                                 made X by DISTINCT remaining X cards: an empty cell needs any X card, a
 *                                 cell showing another colour with top t needs an X card of value > t, a cell
 *                                 already showing X needs nothing.  This is a NECESSARY condition for a win
 *                                 (tops only rise, decks only shrink, the box only grows), so
 *                                 "no alive segment for either player" => the round is an exact draw.
 *                                 Dead is permanent along any continuation.
 *   winCells                     cells where placing card (col,v) wins now (legal + completes 5).
 *   forcedLossKnown              rollout version (known future): every legal move of the mover leaves the
 *                                 opponent's KNOWN next card a winning cell -> the opponent wins for sure.
 *   forcedLossAll                root version (unknown draw): every legal move leaves EVERY card the
 *                                 opponent may draw a winning cell.
 *   sureWinAll                   the player to move (before drawing) wins with every card he may draw.
 *   forcedWin2                   after the mover's move m: the opponent cannot win with any card, and for
 *                                 every opponent card and reply (or discard / pass) the mover then has a sure
 *                                 win -> the move wins with probability 1.
 * All functions take the remaining (undrawn) card counts cnt[colour][value]; a card in hand is passed
 * separately where it matters.
 */
#pragma once
#include "punto_core.h"

namespace rules {

static inline int colA(int p){ return p==0 ? 1 : 3; }      /* first colour of player p; second = colA+1 */
static inline int ownerOf(int col){ return col<=2 ? 0 : 1; }

/* segment (r0,c0) + k*(DR[d],DC[d]), k = 0..4, alive for colour X with remaining counts cx[1..9] */
static inline bool segAlive(const GS&g,int X,const int*cx,int r0,int c0,int d){
    int r4=r0+4*DR[d], c4=c0+4*DC[d];
    if(r0<0||r0>=GRID||c0<0||c0>=GRID||r4<0||r4>=GRID||c4<0||c4>=GRID) return false;
    int sr0=std::min(r0,r4), sr1=std::max(r0,r4), sc0=std::min(c0,c4), sc1=std::max(c0,c4);
    if(g.nocc>0){
        if(std::max(g.maxR,sr1)-std::min(g.minR,sr0)+1>MAXSZ) return false;
        if(std::max(g.maxC,sc1)-std::min(g.minC,sc0)+1>MAXSZ) return false;
    }
    int need[10]={0};                         /* need[t]: cells that require an X card of value > t */
    for(int k=0;k<5;k++){ int cell=(r0+k*DR[d])*GRID+c0+k*DC[d]; int col=g.color[cell];
        if(col==X) continue;
        int t = col ? g.value[cell] : 0;
        if(t>=9) return false;
        need[t]++;
    }
    /* Hall's condition for nested (upward-closed) acceptable sets: for every t, the cells with threshold
       >= t must not outnumber the cards of value > t */
    int cards=0, cells=0;
    for(int t=8;t>=0;t--){ cards+=cx[t+1]; cells+=need[t]; if(cells>cards) return false; }
    return true;
}
/* can player p still complete a line? cnt = remaining counts (+ the card in hand hc/hv if hc>0).
   wit (optional, 2 ints, one per own colour): last alive segment encoded r0*64+c0*4+d+1 (0 = none), tried first. */
static bool alive(const GS&g,const int cnt[5][10],int p,int hc=0,int hv=0,int*wit=nullptr){
    if(g.nocc==0) return true;
    int r0lo=std::max(0,g.maxR-(MAXSZ-1)), r0hi=std::min(GRID-1,g.minR+(MAXSZ-1));
    int c0lo=std::max(0,g.maxC-(MAXSZ-1)), c0hi=std::min(GRID-1,g.minC+(MAXSZ-1));
    for(int xi=0;xi<2;xi++){
        int X=colA(p)+xi; int cx[10]; int tot=0;
        for(int v=1;v<=9;v++){ cx[v]=cnt[X][v]; tot+=cx[v]; }
        cx[0]=0;
        if(hc==X){ cx[hv]++; tot++; }
        if(tot==0) continue;
        if(wit && wit[xi]){ int w=wit[xi]-1; if(segAlive(g,X,cx,w>>6,(w>>2)&15,w&3)) return true; }
        for(int r=r0lo;r<=r0hi;r++) for(int c=c0lo;c<=c0hi;c++) for(int d=0;d<4;d++)
            if(segAlive(g,X,cx,r,c,d)){ if(wit) wit[xi]=r*64+c*4+d+1; return true; }
    }
    return false;
}
/* bit p set <=> player p can no longer win. known: bits already proven dead (dead is permanent). */
static inline int deadMask(const GS&g,const int cnt[5][10],int hc=0,int hv=0,int known=0,int*wit4=nullptr){
    int m=known;
    for(int p=0;p<2;p++) if(!(m>>p&1)) if(!alive(g,cnt,p,hc,hv,wit4?wit4+2*p:nullptr)) m|=1<<p;
    return m;
}

/* legality of a single cell for value v (same rule as genMoves) */
static inline bool cellLegal(const GS&g,int cell,int v){
    if(g.nocc==0) return cell==CENTER;
    if(g.color[cell]) return g.value[cell]<v;
    int r=cell/GRID, c=cell%GRID; bool adj=false;
    for(int k=0;k<8 && !adj;k++){ int nr=r+NR8[k], nc=c+NC8[k];
        if(nr<0||nr>=GRID||nc<0||nc>=GRID) continue; if(g.color[nr*GRID+nc]) adj=true; }
    if(!adj) return false;
    int mnR=std::min(r,g.minR), mxR=std::max(r,g.maxR), mnC=std::min(c,g.minC), mxC=std::max(c,g.maxC);
    return mxR-mnR+1<=MAXSZ && mxC-mnC+1<=MAXSZ;
}
/* winning cells of card (col,v) in g (legal + completes 5 of col); returns the count */
static inline int winCells(const GS&g,int col,int v,int*out){
    int lm[MAXMV]; int n=genMoves(g,v,lm), k=0;
    for(int i=0;i<n;i++) if(findWin(g,lm[i],col)) out[k++]=lm[i];
    return k;
}
/* after the mover's move: does card (col,v) still have a winning cell?  cands = its winning cells BEFORE
   the move (a move can only remove winning cells: it never adds a cell of col, never makes a cell legal
   that completes a line, only grows the box and raises tops). */
static inline bool stillWins(const GS&g2,int col,int v,const int*cands,int nc){
    for(int i=0;i<nc;i++) if(cellLegal(g2,cands[i],v) && findWin(g2,cands[i],col)) return true;
    return false;
}

/* rollout version (known future). Mover p holds (cc,cv) with legal cells legal[0..nl) and NO immediate
   win; the opponent's known next card is (qc,qv) (caller checks that the opponent has a next card).
   true => every legal move of p lets the opponent win immediately. */
static bool forcedLossKnown(const GS&g,const int*legal,int nl,int cc,int cv,int qc,int qv){
    int own=0; for(int i=0;i<g.nocc && own<4;i++) own += g.color[g.occ[i]]==qc;   /* a 5-line needs 4 tops of qc */
    if(own<4) return false;
    int W[MAXMV]; int nw=winCells(g,qc,qv,W);
    if(nw==0) return false;
    for(int i=0;i<nl;i++){ GS g2=g; applyMove(g2,legal[i],cc,cv); if(!stillWins(g2,qc,qv,W,nw)) return false; }
    return true;
}
/* root version (unknown draw): every legal move of the mover p leaves EVERY card type the opponent q may
   draw (cnt, undrawn) a winning cell.  q without cards -> false. */
static bool forcedLossAll(const GS&g,const int cnt[5][10],int p,const int*legal,int nl,int cc,int cv){
    int q=p^1; int types=0; static thread_local int W[18][MAXMV]; int nw[18], tc[18], tv[18];
    for(int xi=0;xi<2;xi++){ int X=colA(q)+xi; for(int v=1;v<=9;v++) if(cnt[X][v]>0){
        int k=winCells(g,X,v,W[types]); if(k==0) return false; nw[types]=k; tc[types]=X; tv[types]=v; types++; } }
    if(types==0) return false;
    for(int i=0;i<nl;i++){ GS g2=g; applyMove(g2,legal[i],cc,cv);
        for(int t=0;t<types;t++) if(!stillWins(g2,tc[t],tv[t],W[t],nw[t])) return false; }
    return true;
}
/* player p to move (before drawing) wins with every card type he may draw (cnt). No cards -> false. */
static bool sureWinAll(const GS&g,const int cnt[5][10],int p){
    int types=0;
    for(int xi=0;xi<2;xi++){ int X=colA(p)+xi; for(int v=1;v<=9;v++) if(cnt[X][v]>0){ types++;
        int lm[MAXMV]; int n=genMoves(g,v,lm); bool w=false;
        for(int i=0;i<n && !w;i++) w=findWin(g,lm[i],X);
        if(!w) return false; } }
    return types>0;
}
/* the mover p has just played (position g2 = after his move, cnt = undrawn cards; the opponent q draws
   next).  true => p wins with probability 1: q can never win immediately, and after every q card and every
   q reply (discard if q has no legal cell; pass if q has no cards) p has a sure win.
   (Two passes in a row are impossible here: p moves next and has cards by sureWinAll.) */
static bool forcedWin2(const GS&g2,const int cnt[5][10],int p){
    int q=p^1;
    if(!sureWinAll(g2,cnt,p)) return false;          /* necessary: q's reply can only remove p's wins */
    int qTypes=0;
    for(int xi=0;xi<2;xi++){ int X=colA(q)+xi; for(int v=1;v<=9;v++) if(cnt[X][v]>0){ qTypes++;
        int lm[MAXMV]; int n=genMoves(g2,v,lm);
        for(int i=0;i<n;i++) if(findWin(g2,lm[i],X)) return false;          /* q could win at once */
        int c2[5][10]; memcpy(c2,cnt,sizeof c2); c2[X][v]--;
        for(int i=0;i<n;i++){ GS g3=g2; applyMove(g3,lm[i],X,v); if(!sureWinAll(g3,c2,p)) return false; }
        if(n==0 && !sureWinAll(g2,c2,p)) return false;                        /* discard (cards unchanged for p) */
    } }
    return true;   /* qTypes==0: q passes, p moves with a sure win (checked above) */
}

/* ---------------- position keys (NN input identity) ---------------- */
static inline uint64_t mix64(uint64_t x){ x+=0x9E3779B97F4A7C15ULL; x=(x^(x>>30))*0xBF58476D1CE4E5B9ULL; x=(x^(x>>27))*0x94D049BB133111EBULL; return x^(x>>31); }
/* mover-relative colour: 0 my first, 1 my second, 2 opp first, 3 opp second */
static inline int relCol(int col,int player){ int o=ownerOf(col); return (o==player?0:2)+((col-1)&1); }
/* exact key of the NN input (board tops, mover-relative colours, current card, deck counts). The legal
   mask is a function of these, so equal keys <=> equal NN inputs (up to 64-bit collisions). */
static inline uint64_t nnKey(const GS&g,int player,int cc,int cv){
    uint64_t h=0;
    for(int i=0;i<g.nocc;i++){ int cell=g.occ[i]; h^=mix64((uint64_t)cell|((uint64_t)relCol(g.color[cell],player)<<8)|((uint64_t)g.value[cell]<<12)|(1ULL<<20)); }
    uint64_t d=mix64(0xDEC0ULL^(uint64_t)relCol(cc,player)<<4^(uint64_t)cv);
    for(int r=0;r<4;r++){ int col = (r<2 ? colA(player) : colA(player^1)) + (r&1);
        for(int v=1;v<=9;v++) d=mix64(d^((uint64_t)(r*16+v)<<8)^(uint64_t)g.cnt[col][v]); }
    return mix64(h^d);
}
/* canonical key under the 8 square symmetries about the centre x swap of my two colours x swap of the
   opponent's two colours (32 maps, all exact symmetries of the game); trans=true also removes translation
   (board shifted so the bounding box starts at (0,0)): exact for the game, NOT for the net's input. */
static inline uint64_t canonKey(const GS&g,int player,int cc,int cv,bool trans){
    uint64_t best=~0ULL;
    for(int t=0;t<8;t++) for(int sw=0;sw<4;sw++){
        auto rc=[&](int cell,int&r,int&c){ int r0=cell/GRID-6, c0=cell%GRID-6, a=r0, b=c0;
            if(t&4){ int x=a; a=b; b=x; } if(t&1) a=-a; if(t&2) b=-b; r=a+6; c=b+6; };
        int offR=0, offC=0;
        if(trans){ int mr=99, mc=99; for(int i=0;i<g.nocc;i++){ int r,c; rc(g.occ[i],r,c); mr=std::min(mr,r); mc=std::min(mc,c); } offR=mr; offC=mc; }
        auto mapc=[&](int rel){ if(rel<2) return (sw&1)? rel^1 : rel; return (sw&2)? rel^1 : rel; };
        uint64_t h=0;
        for(int i=0;i<g.nocc;i++){ int cell=g.occ[i]; int r,c; rc(cell,r,c); int nc=(r-offR)*GRID+(c-offC);
            h^=mix64((uint64_t)nc|((uint64_t)mapc(relCol(g.color[cell],player))<<8)|((uint64_t)g.value[cell]<<12)|(1ULL<<20)); }
        uint64_t d=mix64(0xDEC0ULL^(uint64_t)mapc(relCol(cc,player))<<4^(uint64_t)cv);
        int cntRel[4][10];
        for(int r=0;r<4;r++){ int col=(r<2 ? colA(player) : colA(player^1)) + (r&1); for(int v=1;v<=9;v++) cntRel[mapc(r)][v]=g.cnt[col][v]; }
        for(int r=0;r<4;r++) for(int v=1;v<=9;v++) d=mix64(d^((uint64_t)(r*16+v)<<8)^(uint64_t)cntRel[r][v]);
        best=std::min(best,mix64(h^d));
    }
    return best;
}

} /* namespace rules */

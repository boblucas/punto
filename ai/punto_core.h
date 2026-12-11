/* punto_core.h — game core of the real game (13x13 engine frame), copied VERBATIM from punto_arena.cpp
 * (state, applyMove, findWin, genMoves, xorshift RNG) so that punto_arena_opt.cpp and the standalone
 * rule tests (rules_test.cpp) share exactly the same move generator. */
#pragma once
#include <cstdint>
#include <cstring>
#include <algorithm>
#define GRID 13
#define NCELL 169
#define CENTER 84
#define MAXSZ 6
#define MAXMV 64

static const int DR[4]={0,1,1,1}, DC[4]={1,0,1,-1};
static const int NR8[8]={-1,-1,-1,0,0,1,1,1}, NC8[8]={-1,0,1,-1,1,-1,0,1};

/* ================= copied from punto_az_r.cpp (game logic, encoder) ================= */
struct RNG{ uint64_t s; };
static inline uint64_t rng_next(RNG&r){ uint64_t x=r.s; x^=x>>12; x^=x<<25; x^=x>>27; r.s=x; return x*0x2545F4914F6CDD1DULL; }
static inline int rng_int(RNG&r,int n){ return (int)(rng_next(r)%(uint64_t)n); }

struct GS {
    int8_t color[NCELL], value[NCELL];
    int occ[NCELL], nocc;
    int minR,maxR,minC,maxC;
    int cnt[5][10];
};
static __thread int mark[NCELL]; static __thread int markGen=0;

static inline void applyMove(GS&b,int cell,int color,int value){
    if(b.color[cell]==0){
        int r=cell/GRID,c=cell%GRID;
        if(b.nocc==0){ b.minR=b.maxR=r; b.minC=b.maxC=c; }
        else { if(r<b.minR)b.minR=r; if(r>b.maxR)b.maxR=r; if(c<b.minC)b.minC=c; if(c>b.maxC)b.maxC=c; }
        b.occ[b.nocc++]=cell;
    }
    b.color[cell]=(int8_t)color; b.value[cell]=(int8_t)value;
}
static inline int findWin(const GS&b,int cell,int color){
    int r=cell/GRID,c=cell%GRID;
    for(int d=0;d<4;d++){ int len=1,nr=r+DR[d],nc=c+DC[d];
        while(nr>=0&&nr<GRID&&nc>=0&&nc<GRID&&b.color[nr*GRID+nc]==color){len++;nr+=DR[d];nc+=DC[d];}
        nr=r-DR[d];nc=c-DC[d];
        while(nr>=0&&nr<GRID&&nc>=0&&nc<GRID&&b.color[nr*GRID+nc]==color){len++;nr-=DR[d];nc-=DC[d];}
        if(len>=5)return 1; }
    return 0;
}
static int genMoves(const GS&b,int pv,int*cells){
    if(b.nocc==0){ cells[0]=CENTER; return 1; }
    markGen++; int g=markGen,m=0;
    for(int i=0;i<b.nocc;i++){ int cell=b.occ[i],r=cell/GRID,c=cell%GRID;
        if(b.value[cell]<pv) cells[m++]=cell;
        for(int k=0;k<8;k++){ int nr=r+NR8[k],nc=c+NC8[k];
            if(nr<0||nr>=GRID||nc<0||nc>=GRID)continue; int nc2=nr*GRID+nc;
            if(b.color[nc2]!=0||mark[nc2]==g)continue;
            int mnR=nr<b.minR?nr:b.minR,mxR=nr>b.maxR?nr:b.maxR,mnC=nc<b.minC?nc:b.minC,mxC=nc>b.maxC?nc:b.maxC;
            if((mxR-mnR+1)<=MAXSZ&&(mxC-mnC+1)<=MAXSZ){ mark[nc2]=g; cells[m++]=nc2; } } }
    return m;
}

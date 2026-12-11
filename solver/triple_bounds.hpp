// One spare rank per colour. A bit in 'family' names the omitted rank:
// the three other physical cards could still form a winning line.
// Each suit is indexed by (remaining hand, family), both four-bit masks.
static bool useTriples,useColourGroups,useColourRace;
static int eagerFrom;
static BB pairEnds[64][64];
static BB through3[64];
struct SeedRay {BB cells;uint8_t unpack[16];};
static SeedRay seedRays[64][4];
static uint16_t seedLayouts[256],seedCoverage[256][4][16][16];
static uint16_t containingBoxes[64];
static bool useFlexibleEnds;
static uint8_t raceKill[81][5],raceBlock[81][5][5];
#include "triple_table.hpp"
#include "triple_choices.hpp"
// Squares on which the third rank can join the first two on a line.
template<int D> static inline BB joinsDir(BB a,BB b){
    return ((a<<D)&(b>>(D))) | ((b<<D)&(a>>D)) |
           (((a<<D)&b | (b<<D)&a)<<D) | (((a>>D)&b | (b>>D)&a)>>D);
}
static inline BB joins(BB a,BB b){
    return joinsDir<1>(a,b)|joinsDir<G>(a,b)|joinsDir<G-1>(a,b)|joinsDir<G+1>(a,b);
}
static void initPairEnds(){
    for(int i=0;i<64;i++)for(int j=0;j<NSEGOF[i];j++)through3[i]|=SEGM[SEGOF[i][j]];
    for(int x=0;x<4;x++)for(int y=0;y<4;y++)
        for(int a=x;a<x+4;a++)for(int b=y;b<y+4;b++)containingBoxes[a*G+b]|=1U<<(4*x+y);
    const int directions[4][2]={{1,0},{0,1},{1,1},{1,-1}},steps[4]={-2,-1,1,2};
    for(int seed=0;seed<64;seed++)for(int axis=0;axis<4;axis++){
        auto &ray=seedRays[seed][axis];unsigned valid=0;
        for(int t=0;t<4;t++){
            int x=seed/G+steps[t]*directions[axis][0],y=seed%G+steps[t]*directions[axis][1];
            if(x<0 || x>6 || y<0 || y>6)continue;
            valid|=1<<t;ray.cells|=BIT[x*G+y];
        }
        for(int mask=0;mask<16;mask++)ray.unpack[mask]=_pdep_u32(mask,valid);
    }
    for(int box=0;box<256;box++)for(int axis=0;axis<4;axis++){
        unsigned fits[4]{};
        for(int x=box&3;x<4-((box>>2)&3);x++)for(int y=(box>>4)&3;y<4-(box>>6);y++){
            unsigned bit=1<<(4*x+y);seedLayouts[box]|=bit;
            for(int t=0;t<4;t++){
                int u=x+steps[t]*directions[axis][0],v=y+steps[t]*directions[axis][1];
                if(u>=0 && u<4 && v>=0 && v<4)fits[t]|=bit;
            }
        }
        for(int last=0;last<16;last++){
            unsigned e[4];for(int t=0;t<4;t++)e[t]=(last&(1<<t))?fits[t]:0;
            unsigned paths[4]={e[1],e[0]|e[2],e[1]|e[3],e[2]};
            for(int first=1;first<16;first++){
                int t=__builtin_ctz((unsigned)first);
                seedCoverage[box][axis][first][last]=seedCoverage[box][axis][first&(first-1)][last]|
                    ((fits[t]&~paths[t])?0:fits[t]);
            }
        }
    }
    for(int i=0;i<64;i++)for(int j=0;j<64;j++)
        if(i!=j)pairEnds[i][j]=allTargets(BIT[i]|BIT[j])&~(BIT[i]|BIT[j]);
    for(int bag=0;bag<81;bag++)for(int weak=1;weak<=4;weak++)for(int r=1;r<=4;r++){
        int kill=0,block=0;
        for(int b=bag,t=1;b;b/=3,t++){
            if(t>weak)kill+=b%3;
            else if(t>=r)block+=b%3;
        }
        raceKill[bag][weak]=kill;raceBlock[bag][weak][r]=block;
    }
}
struct TripleSide { int family[2], hand[2], bag,choices[2]; };
struct TripleOptions {
    TripleSide side[2];BB live;
    // For each triple and rank, squares the rank can occupy in that triple.
    BB at[4][4][4],area[4][16];
};
static void tripleOptions(TripleOptions &o,int dead){
    o.live=0;
    BB area=allowedBox()&0x007f7f7f7f7f7f7fULL, legal[4];
    for(int r=0;r<4;r++)legal[r]=area&(~occ|ltMask(r+1));
    for(int c=0;c<4;c++){
        auto &side=o.side[c/2];int h=vmk[c];
        side.hand[c%2]=h;
        if(c%2)side.bag=bagCode[side.hand[0]]+bagCode[h];
        int &f=side.family[c%2];f=0;side.choices[c%2]=0;
        o.area[c][0]=0;
        if(!h || (dead&(1<<c)))continue;
        BB locations[4];
        for(int r=0;r<4;r++)locations[r]=(h&(1<<r))?legal[r]:colBB[c]&valBB[r+1];
        BB cells[4]{};
        for(int s=0;s<4;s++){
            int a=(s+1)%4,b=(s+2)%4,d=(s+3)%4;
            if(!locations[a] || !locations[b] || !locations[d])continue;
            BB accept=locations[a]&joins(locations[b],locations[d]);
            if(!accept)continue;
            f|=1<<s;
            o.at[c][s][a]=accept;
            o.at[c][s][b]=locations[b]&joins(locations[a],locations[d]);
            o.at[c][s][d]=locations[d]&joins(locations[a],locations[b]);
            cells[s]=accept|o.at[c][s][b]|o.at[c][s][d];o.live|=cells[s];
        }
        if(poolOutside)for(int m=1;m<16;m++)o.area[c][m]=o.area[c][m&(m-1)]|cells[__builtin_ctz(m)];
        if(useChoices && ncard[0]+ncard[1]>=choiceMin && (f&(f-1))){
            for(size_t k=0;k<choiceTables.size();k++){
                auto &x=choiceTables[k];
                if((h&(1<<x.rank)) && (f&x.first) && (f&x.second) &&
                   !(o.at[c][__builtin_ctz(x.first)][x.rank]&o.at[c][__builtin_ctz(x.second)][x.rank]))side.choices[c%2]|=1<<k;
            }
        }
    }
}
static inline int placedFamily(const TripleOptions &o,int c,int rank,int square){
    int f=o.side[c/2].family[c%2], kept=f&(1<<rank);
    for(int m=f&~kept;m;m&=m-1){
        int s=__builtin_ctz(m);
        if(o.at[c][s][rank]&BIT[square])kept|=1<<s;
    }
    return kept;
}

struct FinishGeometry { BB ends[4][4]; };
static int updateFinishes(const TripleOptions &o,int c,int f,int played,int rank,int i,
                          BB empty,FinishGeometry &geometry){
    int live=familyMask(f),guards=f>>4;
    for(int m=live;m;m&=m-1){
        int s=m&-m,need=vmk[c]&~s;
        if(!need || (need&(need-1)))continue;
        int last=lowestV(need),spare=__builtin_ctz(s);
        BB ends;
        if(c!=played || s==(1<<(rank-1))){
            ends=o.at[c][spare][last-1]&compatible[i];
            if(rank>=last)ends&=~BIT[i];
        } else {
            BB anchor=colBB[c]&~(valBB[spare+1]|BIT[i]);
            ends=anchor?pairEnds[i][ctz128(anchor)]&(empty|ltMask(last)):0;
        }
        geometry.ends[c][spare]=ends;
        if(!ends)live&=~s;
        else if(!(ends&(ends-1)))guards|=s;
    }
    return live|((guards&live)<<4);
}
// Minimum number of usable endpoints in any box that still contains the
// board. Later growth only narrows the family of boxes. Blocking one square
// lowers this minimum by at most one, even if the surviving endpoint changes.
static inline int guaranteedEnds(BB ends){
    if(!ends)return 0;
    if(!useFlexibleEnds || bx0>CEN || by0>CEN || bx1<CEN || by1<CEN)
        return pop128(ends&XR[bx0][bx1]&YR[by0][by1]);
    unsigned boxes=containingBoxes[bx0*G+by0]&containingBoxes[bx1*G+by1];
    unsigned a=containingBoxes[ctz128(ends)];ends&=ends-1;
    unsigned b=ends?containingBoxes[ctz128(ends)]:0;
    return (boxes&~(a|b))?0:1+!(boxes&~(a&b));
}
static Val raceFloor(int side,int mover,const TripleSide &us,const TripleSide &them,const FinishGeometry &geometry){
    int limit=4;
    for(int c=0;c<2;c++)for(int m=familyMask(them.family[c]);m;m&=m-1)
        limit=std::min(limit,__builtin_popcount((unsigned)(them.hand[c]&~(m&-m))));
    Val floor=limit==4?0:-ONE;
    if(!limit || ncard[side]>ncard[1-side]+(side==mover))return floor;
    for(int c=0;c<2;c++)for(int m=familyMask(us.family[c]);m;m&=m-1){
        int spare=m&-m,remaining=us.hand[c]&~spare;
        if(!remaining || (remaining&(remaining-1)))continue;
        int finish=lowestV(remaining);
        int slots=guaranteedEnds(geometry.ends[2*side+c][__builtin_ctz(spare)]);
        if(!slots)continue;
        int weak=lowestV(15^spare^remaining);
        int kill=raceKill[them.bag][weak],block=raceBlock[them.bag][weak][finish];
        int a=ncard[side],b=ncard[1-side],first=side==mover;
        Val chance=limit==4?lastRace[a][b][kill][block][slots][first]:
                   raceByDeadline[a][b][kill][block][slots][first][limit];
        floor=std::max(floor,limit==4?chance:2*chance-ONE);
    }
    return floor;
}

#include "committed_race.hpp"

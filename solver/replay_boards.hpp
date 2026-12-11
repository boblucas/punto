// Re-evaluate geometry from a packed eight-rank index. The source scores
// are never consulted, even to decide which boards to visit.
static Key restoreReplayBoard(uint64_t ranks,uint64_t meta){
    int half=(meta>>43)&1,passes=(meta>>42)&1;
    int bags[2]={(int)(meta>>16&8191),(int)(meta>>29&8191)};
    if(bags[0]>=6561 || bags[1]>=6561 || meta>>44)std::abort();
    unsigned codes=0;int copies[2][8]={};
    for(int side=0;side<2;side++){
        int bag=bags[side];
        for(int j=0;j<8;j++,bag/=3)
            if((copies[side][j]=bag%3))codes|=1u<<(2*j+2);
    }
    for(int i=0;i<16;i++){
        int v=((ranks>>(4*i))&15)<<half;
        if(v>16 || (!v && (meta>>i&1)))std::abort();
        if(v)codes|=1u<<v;
    }
    if(__builtin_popcount(codes)>8)std::abort();
    auto rank=[&](int code){return __builtin_popcount(codes&((2u<<code)-1));};
    clearBoard();uint64_t raw[2]={};
    for(int i=0;i<16;i++){
        int v=((ranks>>(4*i))&15)<<half;
        if(!v)continue;
        int owner=(meta>>i)&1;
        Undo u;place((CEN+i/4)*G+CEN+i%4,32*owner+rank(v),u);
        raw[i>=9]|=(uint64_t)(v+64*owner)<<(7*(i<9?i:i-9));
    }
    for(int side=0;side<2;side++)for(int j=0;j<8;j++)
        for(int n=0;n<copies[side][j];n++)putCard(2*side,rank(2*j+2));
    Key k;makeKey(0,passes,k);
    if(k.a!=raw[0] || k.b!=raw[1] || k.c || k.e ||
       k.d!=(bags[0]|((uint64_t)bags[1]<<30)|((uint64_t)passes<<60)))std::abort();
    return k;
}

// After a particular draw the mover chooses the largest negated child value.
// An upper bound for that choice applies to every child. If just one child
// can attain the known lower bound, that child also inherits the lower bound.
struct ReplayChild {Key key;ScoreRange r;};
struct ReplayDraw {
    ReplayChild children[NCELL];int count=0;
    Key key;ScoreRange prior,r;
};
static ScoreRange collectPlacements(int passes,int rank,ScoreRange draw,ReplayDraw &group,bool tactics=false){
    BB moves=emptyLegal()|(occ&ltMask(rank));
    if(moves&threatCells(0))return intersectRange(draw,{ONE,ONE});
    if(!moves && passes)return intersectRange(draw,{0,0});
    auto &children=group.children;auto &count=group.count;
    auto add=[&](int pass){
        Key k;makeKey(1,pass,k);
        for(int j=0;j<count;j++)if(RangeEqual{}(k,children[j].key))return;
        auto r=knownProof(k);
        if(tactics && r.lo<r.hi)
            r=intersectRange(r,{deadlineBound(1,pass,-1),deadlineBound(1,pass,1)});
        children[count++]={k,r};
    };
    takeCard(0,rank);
    if(!moves)add(1);
    for(BB m=moves;m;m&=m-1){
        int i=ctz128(m);Undo u;place(i,rank,u);add(0);unplace(i,u);
    }
    putCard(0,rank);
    ScoreRange choices{-ONE,-ONE};
    for(int i=0;i<count;i++){
        auto r=children[i].r;
        choices.lo=std::max(choices.lo,-r.hi);choices.hi=std::max(choices.hi,-r.lo);
    }
    return intersectRange(draw,choices);
}
static void projectPlacements(ReplayDraw &group,ScoreRange draw,uint64_t &tightened){
    auto &children=group.children;int count=group.count;
    int possible=0;
    for(int i=0;i<count;i++)possible+=-children[i].r.lo>=draw.lo;
    for(int i=0;i<count;i++){
        auto &child=children[i];auto old=child.r;
        bool unique=possible==1 && -old.lo>=draw.lo;
        // Keep the archive sparse. An unrecorded losing alternative can be
        // rediscovered later if it becomes relevant to another position.
        if(!unique && old.lo==-ONE && old.hi==ONE)continue;
        auto r=childFromMaximum(old,draw,unique);
        if(r.lo>old.lo || r.hi<old.hi){saveRange(child.key,old,r);tightened++;}
    }
}

// Resolve the mean and each maximum together. A board proof constrains a
// particular draw after subtracting all other ranks at their opposite bounds.
static ScoreRange replayTurn(const Key &board,ScoreRange parent,uint64_t &drawUpdates,uint64_t &childUpdates){
    int n=ncard[0];if(!n)return parent;
    ReplayDraw groups[8];
    int codes[8];compressValues();
    for(int i=0;i<8;i++)codes[i]=rkv[i+1];
    Val low=0,high=0;
    for(int i=0;i<8;i++)if(int w=cnt[0][i+1]){
        auto &g=groups[i];g.key=board;
        g.key.c=(1ULL<<62)|((uint64_t)codes[i]<<56);hashBoardKey(g.key);
        g.prior=knownProof(g.key);
        g.r=collectPlacements(board.d>>60,i+1,g.prior,g,true);
        low+=w*g.r.lo;high+=w*g.r.hi;
    }
    parent=intersectRange(parent,{cdiv(low,n),fdiv(high,n)});
    for(int i=0;i<8;i++)if(int w=cnt[0][i+1]){
        auto &g=groups[i];
        auto r=drawFromMean(g.r,w,parent,n,low,high);
        bool publish=n+ncard[1]>=fullProofFrom || g.prior.lo>-ONE || g.prior.hi<ONE ||
                     r.lo>g.r.lo || r.hi<g.r.hi;
        if(publish && (r.lo>g.prior.lo || r.hi<g.prior.hi)){
            saveRange(g.key,g.prior,r);drawUpdates++;
        }
        projectPlacements(g,r,childUpdates);
    }
    return parent;
}

static int writeReplayOpening(){
    if(const char *path=getenv("PS_GRAPH_EXPORT")){
        std::string tmp=std::string(path)+".tmp";
        std::ofstream out(tmp);
        for(int a=1;a<=V;a++)for(int b=1;b<=V;b++){
            Ctx cx;openingCards(a,b,cx);
            for(int s=b>a?0:1;s<3;s++){
                Undo u;place((CEN+(s>0))*G+CEN+(s==2),32+b,u);
                Key k;makeKey(0,0,k);auto r=knownProof(k);
                out<<a<<" "<<b<<" "<<(s>0)<<" "<<(s==2)<<" "<<frac(r.lo)<<" "<<frac(r.hi)<<"\n";
                unplace((CEN+(s>0))*G+CEN+(s==2),u);
            }
        }
        out.close();if(!out || std::rename(tmp.c_str(),path))return 1;
    }
    return 0;
}

#include "recent_boards.hpp"

// Visit short continuations before their parents so a proof can reach the
// opening without waiting for a new disk snapshot at every turn.
static int replayOrdered(){
    int low=envi("PS_REPLAY_MIN_CARDS",27),high=envi("PS_REPLAY_MAX_CARDS",30);
    if(!proofFile || !USE_VCOMP || thresholdBelow || !basePackedIndex || !compactRows ||
       low<1 || low>high || high>30)return 1;
    if(envi("PS_REPLAY_RECENT",0))return replayRecent(low,high);
    using Board=std::pair<uint64_t,uint64_t>;
    std::vector<Board> levels[31];
    auto collect=[&](uint64_t ranks,uint64_t meta){
        if(!ranks || meta>>44)return;
        unsigned own=(meta>>16)&8191,enemy=(meta>>29)&8191;
        if(own>=6561 || enemy>=6561)std::abort();
        int n=proofDeckSize[own]+proofDeckSize[enemy];
        if(n>=low && n<=high)levels[n].emplace_back(ranks,meta);
    };
    for(size_t i=0;i<=baseIndexMask;i++)collect(basePackedIndex[i].ranks,basePackedIndex[i].meta);
    for(size_t i=0;i<compactCount;i++)collect(compactRows[i].ranks,compactRows[i].tag&~(3ULL<<49));
    for(int n=low;n<=high;n++){
        auto &keys=levels[n];
        std::sort(keys.begin(),keys.end());
        keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
    }
    uint64_t draws=0,children=0;
    for(int n=low;n<=high;n++){
        unsigned improved=0;
        for(auto [ranks,meta]:levels[n]){
            auto k=restoreReplayBoard(ranks,meta);
            auto old=knownProof(k),r=replayTurn(k,old,draws,children);
            saveRange(k,old,r);improved+=r.lo>old.lo || r.hi<old.hi;
        }
        fflush(proofFile);
        fprintf(stderr,"ordered replay %d cards: %zu boards, %u tightened\n",n,levels[n].size(),improved);
    }
    return writeReplayOpening();
}

#include "hand_order.hpp"

static int replayBoards(int depth){
    char line[160];unsigned lg;
    if(!proofFile || !USE_VCOMP || thresholdBelow || depth<0 || depth>30 ||
       !fgets(line,sizeof(line),stdin) || sscanf(line,"Punto index 3 %u",&lg)!=1 ||
       lg<1 || lg>30 || !fgets(line,sizeof(line),stdin) || proofHeader()!=line)return 1;
    int start=envi("PS_REPLAY_START",0),count=envi("PS_REPLAY_SLOTS",1<<lg);
    if(start<0 || count<1 || (int64_t)start+count>(1LL<<lg) ||
       fseeko(stdin,256+(off_t)start*32,SEEK_SET))return 1;
    bool print=envi("PS_REPLAY_PRINT",0),draws=envi("PS_REPLAY_DRAWS",0);
    int minCards=envi("PS_REPLAY_MIN_CARDS",0),maxCards=envi("PS_REPLAY_MAX_CARDS",32);
    if(minCards<0 || minCards>maxCards || maxCards>32)return 1;
    bool moves=envi("PS_REPLAY_MOVES",draws && (packedIndex || compactRows));
    bool turn=envi("PS_REPLAY_TURN",0);
    bool handOrder=envi("PS_REPLAY_HAND_ORDER",0);
    bool topOrder=envi("PS_REPLAY_TOP_ORDER",0);
    if((handOrder || topOrder) && (draws || turn || depth || (handOrder && topOrder)))return 1;
    if((draws && !depth && !moves) || (moves && !draws) || (turn && draws))return 1;
    unsigned boards=0,improved=0,exact=0;
    uint64_t childUpdates=0,drawUpdates=0;
    uint64_t block[512][4];
    for(int offset=0;offset<count;){
        int n=std::min(count-offset,512);
        if(fread(block,sizeof(block[0]),n,stdin)!=(size_t)n)return 1;
        for(int i=0;i<n;i++){
            uint64_t ranks=block[i][0],meta=block[i][1];
            if(!ranks || meta>>49)continue; // empty slots and opening labels
            int code=(meta>>44)&31,rank=0;
            if(draws!=(code!=0))continue;
            unsigned own=(meta>>16)&8191,enemy=(meta>>29)&8191;
            if(own>=6561 || enemy>=6561)std::abort();
            int remaining=proofDeckSize[own]+proofDeckSize[enemy];
            if(remaining<minCards || remaining>maxCards)continue;
            auto k=restoreReplayBoard(ranks,meta&((1ULL<<44)-1));
            if(draws){
                for(int v=1;v<=8;v++)if(cnt[0][v] && rkv[v]==code)rank=v;
                if(!rank)std::abort();
                k.c=(1ULL<<62)|((uint64_t)code<<56);hashBoardKey(k);
            }
            auto old=frontCached(k);
            if(old.lo==old.hi && !print && !moves && !turn)continue;
            auto r=old;
            if(handOrder)r=handOrderRange(k,old);
            else if(topOrder)r=topOrderRange(k,old);
            else if(draws){
                if(depth && r.lo<r.hi){
                    r=horizonDraw(0,k.d>>60,rank,depth,-1,r);
                    r=horizonDraw(0,k.d>>60,rank,depth,1,r);
                }
                if(moves){
                    ReplayDraw group;
                    r=collectPlacements(k.d>>60,rank,r,group);
                    projectPlacements(group,r,childUpdates);
                }
            }else{
                if(r.lo<r.hi)r=intersectRange(old,horizonInterval(0,k.d>>60,depth,0));
                if(turn)r=replayTurn(k,r,drawUpdates,childUpdates);
            }
            if(print)printf("%d %s %s\n",start+offset+i,frac(r.lo).c_str(),frac(r.hi).c_str());
            saveRange(k,old,r);
            boards++;improved+=r.lo>old.lo || r.hi<old.hi;exact+=r.lo==r.hi;
        }
        offset+=n;
    }
    fprintf(stderr,"replayed %u boards, %u tightened, %u exact\n",boards,improved,exact);
    if(turn)fprintf(stderr,"tightened %llu observed draws\n",(unsigned long long)drawUpdates);
    if(moves || turn)fprintf(stderr,"tightened %llu successor intervals\n",(unsigned long long)childUpdates);
    return 0;
}

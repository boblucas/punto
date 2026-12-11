// Persist true intervals while refining one uncertain descendant at a time.
// The tree keeps physical coordinates. Transpositions share certified bounds.
struct FrontPoint;
struct FrontMove {int i;Key key;ScoreRange r;std::unique_ptr<FrontPoint> next;uint16_t visits=0;};
struct FrontCard {int c,v;ScoreRange r;std::vector<FrontMove> moves;uint64_t visits=0;Key key{};int copies=1;};
static std::atomic<int> frontNodes{0};
struct FrontPoint {
    std::vector<FrontCard> cards;
    FrontPoint(){frontNodes++;}
    ~FrontPoint(){frontNodes--;}
};
static int frontCut,frontLimit,frontBatch,frontExactVisits;
static Val frontExactWidth;
static bool frontProportional,frontCompress;
static ScoreRange intersectRange(ScoreRange a,ScoreRange b){
    ScoreRange r{std::max(a.lo,b.lo),std::min(a.hi,b.hi)};
    if(r.lo>r.hi)std::abort();
    return r;
}
static void saveRange(const Key &key,ScoreRange old,ScoreRange r){
    if(!proofFile)return;
    if(r.lo==r.hi && r.lo!=old.lo && r.hi!=old.hi){saveProof(key,EXACT,r.lo);return;}
    if(r.lo>old.lo)saveProof(key,LOWER,r.lo);
    if(r.hi<old.hi)saveProof(key,UPPER,r.hi);
}
static ScoreRange frontCached(const Key &k){
    if(!proofFile)return {-ONE,ONE};
    std::shared_lock<std::shared_mutex> lock(proofMutex);
    return knownProof(k);
}
static void frontCardBounds(FrontCard &card){
    if(card.moves.empty())return;
    Val lo=-ONE,hi=-ONE;
    for(auto &m:card.moves){lo=std::max(lo,m.r.lo);hi=std::max(hi,m.r.hi);}
    card.r=intersectRange(card.r,{lo,hi});
}
static ScoreRange frontBack(FrontPoint &point){
    Val lo=0,hi=0;
    int n=0;
    for(auto &c:point.cards){frontCardBounds(c);lo+=c.copies*c.r.lo;hi+=c.copies*c.r.hi;n+=c.copies;}
    return {cdiv(lo,n),fdiv(hi,n)};
}
#ifdef PS_SMALL3_TWO
static void frontExpand(int p,FrontPoint &point){
    Ctx cx;prepareCtx(p,cx);tripleOptions(cx.triples,0);cx.triplesReady=true;
    for(int c=2*p;c<2*p+2;c++)for(int h=vmk[c];h;h&=h-1){
        int v=lowestV(h),card=(c%2)*4+v-1;
        point.cards.push_back({c,v,{-ONE,ONE},{}});
        auto &branch=point.cards.back();
        bool marked=ncard[0]+ncard[1]>=decisionFrom;
        if(marked)makeKey(p,0,branch.key,0,0,0,card+1);
        takeCard(c,v);cx.rangeBestHi=(int64_t)ONE;
        inLook=true;
        Val lo=maxNode(p,c%2,v,0,-ONE,ONE,false,cx,0,2);
        inLook=false;
        branch.r={lo,(Val)cx.rangeBestHi};
        if(marked)branch.r=intersectRange(branch.r,frontCached(branch.key));
        if(branch.r.lo!=branch.r.hi){
            if(!cx.ranged[card])std::abort();
            for(BB m=cx.survivors[card];m;m&=m-1){
                int i=ctz128(m);
                ScoreRange r{(Val)cx.rangeLo[card][i],(Val)cx.rangeHi[card][i]};
                if(r.hi<branch.r.lo)continue;
                Undo u;placeLight(i,c*16+v,u);Key key;makeKey(1-p,0,key);
                unsigned spent=ignoreSpent?cx.rangeUnused[card][i]:0;
                if(frontCompress && (spent || cx.rangeDump[card][i])){
                    auto raw=frontCached(key);
                    r=intersectRange(r,{-raw.hi,-raw.lo});
                    makeKey(1-p,0,key,0,0,spent,0,cx.rangeDump[card][i]);
                }
                unplaceLight(i,u);
                auto found=std::find_if(branch.moves.begin(),branch.moves.end(),[&](const FrontMove &item){
                    return RangeEqual{}(item.key,key);
                });
                if(found!=branch.moves.end()){found->r=intersectRange(found->r,r);continue;}
                auto cached=frontCached(key);
                branch.moves.push_back({i,key,intersectRange(r,{-cached.hi,-cached.lo}),nullptr});
            }
        }
        putCard(c,v);
    }
}
#else
static thread_local bool inLook;
static int frontDrawFrom=99;
static ScoreRange localRange(int p,int){
    return {deadlineBound(p,0,-1),deadlineBound(p,0,1)};
}
static void frontExpand(int p,FrontPoint &point){
    int col=2*p;BB empty=emptyLegal(),threat=threatCells(col);
    Key board;makeKey(p,0,board);
    for(int mask=vmk[col];mask;mask&=mask-1){
        int rank=lowestV(mask);
        point.cards.push_back({col,rank,{-ONE,ONE},{}});
        auto &c=point.cards.back();c.copies=cnt[col][rank];
        bool marked=ncard[p]+ncard[1-p]>=std::min(decisionFrom,frontDrawFrom);
        if(marked){
            c.key=board;compressValues();
            c.key.c|=(1ULL<<62) | ((uint64_t)rkv[rank]<<56);
            hashBoardKey(c.key);c.r=frontCached(c.key);
        }
        if(c.r.lo==c.r.hi)continue;
        BB moves=empty|(occ&ltMask(rank));
        if(threat&moves){c.r=intersectRange(c.r,{ONE,ONE});continue;}
        takeCard(col,rank);
        if(!moves){
            Val result=-node(1-p,1,-ONE,ONE,nullptr,true,0);
            c.r=intersectRange(c.r,{result,result});
        }
        for(BB m=moves;m;m&=m-1){
            int i=ctz128(m);Undo u;place(i,col*16+rank,u);
            Key key;makeKey(1-p,0,key);
            auto r=frontCached(key);
            if(r.lo!=r.hi){
                Val tlo=-ONE,thi=ONE;
                if(ttBounds(key,tlo,thi))r=intersectRange(r,{tlo,thi});
            }
            if(r.lo!=r.hi)r=intersectRange(r,localRange(1-p,0));
            unplace(i,u);
            if(-r.lo>=c.r.lo)c.moves.push_back({i,key,{-r.hi,-r.lo},nullptr,0});
        }
        putCard(col,rank);frontCardBounds(c);
    }
}
#endif
static ScoreRange frontRefine(int p,std::unique_ptr<FrontPoint> &point,const Key &key,ScoreRange current,Val threshold,uint16_t leafVisits=0){
    auto before=current;current=intersectRange(current,frontCached(key));
    if(current.lo!=current.hi){
        Val tlo=-ONE,thi=ONE;
        if(ttBounds(key,tlo,thi))current=intersectRange(current,{tlo,thi});
    }
    if(current.lo>=threshold || current.hi<threshold)return current;
    int rem=ncard[0]+ncard[1];
    if(rem<=frontCut || !ncard[p]){
        bool doExact=(frontExactWidth>0 && current.hi-current.lo<=frontExactWidth) ||
                     (frontExactVisits>0 && (int)leafVisits>=frontExactVisits);
        if(doExact){
            Val value=node(p,0,current.lo-1,current.hi+1,&key,true,0);
            if(value<current.lo || value>current.hi)std::abort();
            current={value,value};
        } else {
            Val value=node(p,0,threshold-1,threshold,&key,true,0);
            if(value>=threshold)current.lo=std::max(current.lo,value);
            else current.hi=std::min(current.hi,value);
            if(current.lo>current.hi)std::abort();
        }
        saveRange(key,before,current);return current;
    }
    if(!point){
        point=std::make_unique<FrontPoint>();frontExpand(p,*point);
        auto r=intersectRange(current,frontBack(*point));
        if(r.lo>current.lo || r.hi<current.hi){
            saveRange(key,before,r);return r;
        }
    }
    current=intersectRange(current,frontBack(*point));
    if(current.lo>=threshold || current.hi<threshold){saveRange(key,before,current);return current;}
    FrontCard *chosen=nullptr;long double priority=-1;Val midSum=0,totalLow=0,totalWidth=0;int draws=0;
    for(auto &c:point->cards){
        draws+=c.copies;midSum+=c.copies*(c.r.lo+(c.r.hi-c.r.lo)/2);
        totalLow+=c.copies*c.r.lo;totalWidth+=c.copies*(c.r.hi-c.r.lo);
        long double importance=c.copies*(long double)(c.r.hi-c.r.lo)/std::sqrt(1.0L+c.visits);
        if(c.r.lo<c.r.hi && importance>priority){priority=importance;chosen=&c;}
    }
    if(!chosen)std::abort();
    auto &c=*chosen;c.visits++;
    Val mid=c.r.lo+(c.r.hi-c.r.lo)/2;
    Val test=std::clamp(cdiv(threshold*draws-midSum,c.copies)+mid,c.r.lo+1,c.r.hi);
    if(frontProportional){
        Val goal=threshold*draws-totalLow;
        Val offset;
        if constexpr(WIDE)offset=(Val)((long double)goal/totalWidth*(c.r.hi-c.r.lo));
        else offset=(Val)((__int128)goal*(c.r.hi-c.r.lo)/totalWidth);
        test=std::clamp(c.r.lo+offset,c.r.lo+1,c.r.hi);
    }
    FrontMove *move=nullptr;
    for(auto &m:c.moves)if(m.r.hi>=test && (!move || m.r.lo+m.r.hi>move->r.lo+move->r.hi))move=&m;
    if(!move)std::abort();
    move->visits++;
    takeCard(c.c,c.v);Undo u;place(move->i,c.c*16+c.v,u);
    auto child=frontRefine(1-p,move->next,move->key,{-move->r.hi,-move->r.lo},1-test,move->visits);
    unplace(move->i,u);putCard(c.c,c.v);
    move->r={-child.hi,-child.lo};
    if(move->r.lo==move->r.hi || (rem==frontCut+2 && frontNodes.load()>frontLimit))move->next.reset();
    if(rem>=decisionFrom){
        auto old=c.r;frontCardBounds(c);saveRange(c.key,old,c.r);
    }
    auto r=intersectRange(current,frontBack(*point));saveRange(key,before,r);return r;
}
struct PhysicalRoot {Key key;ScoreRange r;std::unique_ptr<FrontPoint> point;int i;};
static std::vector<PhysicalRoot> physicalRoots[V][V];
static ScoreRange frontOpening(int a,int b,ScoreRange previous){
    auto &roots=physicalRoots[a-1][b-1];
    if(roots.empty())for(int shape=0;shape<3;shape++){
        if(!shape && b<=a)continue;
        int i=(CEN+(shape>0))*G+CEN+(shape==2);
        Undo u;place(i,32+b,u);Key k;makeKey(0,0,k);unplace(i,u);
        roots.push_back({k,frontCached(k),nullptr,i});
    }
    for(int trial=0;trial<=frontBatch;trial++){
        Val lo=-ONE,hi=-ONE;
        for(auto &r:roots){r.r=intersectRange(r.r,frontCached(r.key));lo=std::max(lo,-r.r.hi);hi=std::max(hi,-r.r.lo);}
        previous=intersectRange(previous,{lo,hi});
        if(trial==frontBatch || previous.lo==previous.hi)break;
        Val t=previous.lo+(previous.hi-previous.lo+1)/2;
        PhysicalRoot *selected=nullptr;
        for(auto &r:roots)if(-r.r.lo>=t && (!selected || r.r.lo+r.r.hi<selected->r.lo+selected->r.hi))selected=&r;
        if(!selected)std::abort();
        Undo u;place(selected->i,32+b,u);
        selected->r=frontRefine(0,selected->point,selected->key,selected->r,1-t);
        unplace(selected->i,u);
    }
    return previous;
}

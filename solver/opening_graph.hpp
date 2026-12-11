// Two actual draws after each physical opening. Merge boards by the solver's
// full canonical key. Influence weights only order work and never enter a bound.
struct GraphCard {
    ScoreRange r;std::vector<unsigned> children;Key key;int copies,rank;
    bool constrained=false;Val foldedFloor=-ONE-1;
};
struct GraphBoard {
    Key key;
    ScoreRange r;
    State position;
    std::vector<GraphCard> cards;
    double weight[2]{};
    unsigned batches=0;int lastVisit=-1;
    std::unique_ptr<FrontPoint> tree;
};
static bool graphPublish,graphProject,graphFold;
static int graphExplore,graphPressure;
struct GraphLayer {
    std::vector<GraphBoard> boards;
    std::vector<unsigned> active;
    size_t scanned=0;
    void give(unsigned id,int side,double value){
        if(!value)return;
        auto &n=boards[id];
        if(!n.weight[0] && !n.weight[1])active.push_back(id);
        n.weight[side]+=value;
    }
    std::unordered_map<Key,unsigned,RangeHash,RangeEqual> index;
    unsigned add(int p,const Key &key,ScoreRange r){
        auto [it,fresh]=index.try_emplace(key,boards.size());
        if(fresh){
            boards.push_back({key,frontCached(key),{},{}});
            saveState(boards.back().position,p,0);
        }
        auto &n=boards[it->second];
        auto before=n.r;n.r=intersectRange(n.r,r);
        if(graphPublish)saveRange(n.key,before,n.r);
        return it->second;
    }
};
static void expandGraph(GraphBoard &n,GraphLayer &next){
    if(n.r.lo==n.r.hi || !n.cards.empty())return;
    int p=n.position.p;
    loadState(n.position);FrontPoint point;frontExpand(p,point);
    for(auto &draw:point.cards){
        frontCardBounds(draw);
        n.cards.push_back({draw.r,{},draw.key,draw.copies,draw.v});auto &card=n.cards.back();
        if(draw.r.lo==draw.r.hi)continue;
        takeCard(draw.c,draw.v);
        for(auto &m:draw.moves){
            if(m.r.hi<draw.r.lo)continue;
            if(graphFold && m.r.hi==draw.r.lo){
                // The true maximum is already at least this score. A placement
                // capped here can be replaced by the guaranteed floor.
                card.foldedFloor=draw.r.lo;
                if(graphPublish)saveRange(m.key,frontCached(m.key),{-m.r.hi,-m.r.lo});
                continue;
            }
            Undo u;place(m.i,draw.c*16+draw.v,u);
            auto child=next.add(1-p,m.key,{-m.r.hi,-m.r.lo});
            card.children.push_back(child);
            unplace(m.i,u);
        }
        putCard(draw.c,draw.v);
    }
}
// Evaluate every newly discovered boundary once. Each lookup backs up one
// actual draw and all its placements, even when the graph never expands it.
static void scanGraph(GraphLayer &layer,int mode){
    size_t end=layer.boards.size();
    if(layer.scanned==end)return;
    std::atomic<size_t> cursor{layer.scanned};
    auto scan=[&](){
        TBL=TBLG;NBUCKET=NBG;inLook=true;
        for(size_t i;(i=cursor++)<end;){
            auto &n=layer.boards[i];
            if(n.r.lo==n.r.hi || !n.cards.empty())continue;
            loadState(n.position);
            auto before=n.r;
            if(mode==1)n.r=intersectRange(n.r,localRange(n.position.p,0));
            else {
                FrontPoint point;frontExpand(n.position.p,point);
                n.r=intersectRange(n.r,frontBack(point));
                for(auto &card:point.cards)if(card.key.c>>62)
                    saveRange(card.key,frontCached(card.key),card.r);
            }
            saveRange(n.key,before,n.r);
        }
        inLook=false;
    };
    std::vector<std::thread> workers;
    for(size_t j=1;j<std::min<size_t>(THREADS,end-layer.scanned);j++)workers.emplace_back(scan);
    scan();for(auto &w:workers)w.join();
    layer.scanned=end;
}
static ScoreRange drawFromMean(ScoreRange draw,int w,ScoreRange parent,int count,Val low,Val high){
    Val a=count*parent.lo-(high-w*draw.hi),b=count*parent.hi-(low-w*draw.lo);
    if(a>w*draw.lo)draw.lo=cdiv(a,w);
    if(b<w*draw.hi)draw.hi=fdiv(b,w);
    if(draw.lo>draw.hi)std::abort();
    return draw;
}
static ScoreRange childFromMaximum(ScoreRange child,ScoreRange draw,bool only){
    return intersectRange(child,{-draw.hi,only?-draw.lo:ONE});
}
static bool projectGraph(GraphBoard &n,GraphLayer &next,int count,Val low,Val high){
    bool changed=false;
    for(auto &c:n.cards){
        auto old=c.r;c.r=drawFromMean(old,c.copies,n.r,count,low,high);
        changed|=c.r.lo!=old.lo || c.r.hi!=old.hi;
        if(graphPublish && c.key.c>>62)saveRange(c.key,old,c.r);
        if(c.children.empty() || (!c.constrained && c.r.lo==old.lo && c.r.hi==old.hi))continue;
        // A folded tie can still attain its original floor. Above that floor,
        // a sole remaining physical successor inherits the draw's lower bound.
        int only=-2;
        if(c.foldedFloor<c.r.lo){
            only=-1;
            for(unsigned id:c.children)if(-next.boards[id].r.lo>=c.r.lo){
                if(only>=0 && only!=(int)id){only=-2;break;}
                only=(int)id;
            }
            if(only==-1)std::abort();
        }
        for(unsigned id:c.children){
            auto &child=next.boards[id];old=child.r;
            child.r=childFromMaximum(old,c.r,(int)id==only);
            changed|=child.r.lo!=old.lo || child.r.hi!=old.hi;
            if(graphPublish)saveRange(child.key,old,child.r);
        }
    }
    return changed;
}
static bool backGraph(GraphLayer &layer,GraphLayer &next,bool refresh){
    bool changed=false;
    for(auto &n:layer.boards){
        if(n.cards.empty())continue;
        Val lo=0,hi=0;int draws=0;
        for(auto &c:n.cards){
            auto before=c.r;
            if(refresh && c.key.c>>62)c.r=intersectRange(c.r,frontCached(c.key));
            if(!c.children.empty()){
                Val floor=std::max(-ONE,c.foldedFloor);
                ScoreRange r{floor,floor};
                for(unsigned id:c.children){
                    auto bounds=next.boards[id].r;
                    r.lo=std::max(r.lo,-bounds.hi);r.hi=std::max(r.hi,-bounds.lo);
                }
                c.r=intersectRange(c.r,r);
                if(graphProject)c.constrained=c.r.lo>r.lo || c.r.hi<r.hi;
            }
            lo+=c.copies*c.r.lo;hi+=c.copies*c.r.hi;draws+=c.copies;
            changed|=c.r.lo!=before.lo || c.r.hi!=before.hi;
        }
        auto r=intersectRange(n.r,{cdiv(lo,draws),fdiv(hi,draws)});
        changed|=r.lo!=n.r.lo || r.hi!=n.r.hi;
        saveRange(n.key,n.r,r);n.r=r;
        if(graphProject)changed|=projectGraph(n,next,draws,lo,hi);
    }
    return changed;
}
// Follow both endpoint policies. If a direct proof is tighter than a policy
// endpoint, still rank the best currently available policy witnesses.
static void passGraphWeight(const std::vector<unsigned> &choices,GraphLayer &layer,
                            int side,double weight){
    if(choices.empty() || !weight)return;
    auto endpoint=[&](unsigned id){auto r=layer.boards[id].r;return side?r.hi:r.lo;};
    Val best=ONE;int ties=0;
    for(auto id:choices){
        Val v=endpoint(id);
        if(v<best){best=v;ties=0;}
        ties+=v==best;
    }
    for(auto id:choices)if(endpoint(id)==best)layer.give(id,side,weight/ties);
    if(graphPressure){
        Val lo=ONE,hi=ONE;
        for(auto id:choices){auto r=layer.boards[id].r;lo=std::min(lo,r.lo);hi=std::min(hi,r.hi);}
        if(hi>lo){
            // Raising a minimum needs every contender above the target.
            // Lowering it can use whichever alternative crosses first.
            double target=0.5*(double(lo)+double(hi));
            auto pressure=[&](unsigned id){
                auto r=layer.boards[id].r;
                if(r.lo>=hi || r.lo==r.hi)return 0.0;
                double margin=double(hi-r.lo);
                return side?margin*margin/double(r.hi-r.lo):std::max(0.0,target-double(r.lo));
            };
            double total=0;for(auto id:choices)total+=pressure(id);
            if(total)for(auto id:choices)layer.give(id,side,weight*pressure(id)/total);
        }
    }
    if(!graphExplore)return;
    // A different move can eventually overtake today's strongest guaranteed
    // move. Keep both endpoints of every such unresolved alternative reachable.
    Val cutoff=ONE;
    for(auto id:choices)cutoff=std::min(cutoff,layer.boards[id].r.hi);
    unsigned live=0;
    for(auto id:choices){auto r=layer.boards[id].r;live+=r.lo<r.hi && r.lo<=cutoff;}
    if(live)for(auto id:choices){
        auto &n=layer.boards[id];
        if(n.r.lo<n.r.hi && n.r.lo<=cutoff){
            double part=weight/(2.0*graphExplore*live);
            layer.give(id,0,part);layer.give(id,1,part);
        }
    }
}
static void printGraphBoard(const State &s){
    printf("%d 0 %d",s.p,(int)std::count_if(s.top,s.top+NCELL,[](int v){return v!=0;}));
    for(int i=0;i<NCELL;i++)if(s.top[i])
        printf(" %d %d %d %d",XOF[i]-CEN,YOF[i]-CEN,s.top[i]>>4,s.top[i]&15);
    for(int c=0;c<4;c++)for(int v=1;v<=V;v++)printf(" %d",s.cnt[c][v]);
    puts("");
}
static int openingGraph(int limit,bool positions){
    if(HYPER || POSQ)return 1;
#ifdef PS_SMALL3_TWO
    if(!useTriples)return 1;
#endif
    int depth=envi("PS_GRAPH_PLIES",2);
    int maxDepth=envi("PS_GRAPH_MAX_PLIES",depth),rounds=envi("PS_GRAPH_ROUNDS",0);
    int controls=envi("PS_GRAPH_CONTROL_SWEEPS",0),capacity=envi("PS_GRAPH_BOARDS",1000000);
    if(depth<1 || maxDepth<depth || maxDepth>7 || limit<1 || capacity<1)return 1;
    if(rounds && (!frontCut || (!positions && !proofFile)))return 1;
    int edge=envi("PS_GRAPH_EDGE_DIVISOR",2);
    int exploration=envi("PS_GRAPH_EXPLORE",16);bool stalled=false;
    int scanBoundary=envi("PS_GRAPH_SCAN",0);graphPressure=envi("PS_GRAPH_PRESSURE",0);
    graphPublish=envi("PS_GRAPH_PUBLISH",0);
#if PS_SMALL3_RANKS == 8 && defined(PS_VERIFY_PAIRS)
    graphProject=envi("PS_GRAPH_PROJECT",0);
    graphFold=envi("PS_GRAPH_FOLD",0);
#endif
    int propagation=graphProject?envi("PS_GRAPH_PASSES",1):1;
    if(propagation<1)return 1;
    const char *exportPath=getenv("PS_GRAPH_EXPORT"),*positionPath=getenv("PS_GRAPH_POS_EXPORT");
    struct ReplyRow {int a,b,x,y;unsigned id;};
    const char *drawPath=getenv("PS_GRAPH_DRAW_EXPORT");
    if(drawPath && (C!=1 || positions))return 1;
#ifndef PS_SMALL3_TWO
    frontDrawFrom=envi("PS_GRAPH_DRAW_FROM",99);
#endif
    int first=envi("PS_GRAPH_FIRST",0),second=envi("PS_GRAPH_SECOND",0);
    int timebox=envi("PS_GRAPH_TIMEBOX",0);
    if(first<0 || first>V || second<0 || second>V || (positions && (first || second)))return 1;
    auto started=std::chrono::steady_clock::now();
    std::vector<std::pair<int,int>> labels;
    std::vector<ReplyRow> physical;
    std::vector<GraphLayer> layers(maxDepth+1);
    std::vector<std::vector<unsigned>> roots;
    auto add=[&](int p){
        Key k;makeKey(p,0,k);
        roots.back().push_back(layers.front().add(p,k,{-ONE,ONE}));
    };
    if(positions){
        int p,passes;
        while(readPos(p,passes)){
            if(passes || 2*std::min(ncard[0],ncard[1])<=maxDepth)return 1;
            roots.emplace_back();add(p);
        }
    }else{
        if(const char *path=getenv("PS_OPENING_BOUNDS"))seedOpeningReplies(path);
        for(int a=1;a<=V;a++)for(int b=1;b<=V;b++){
            if((first && a!=first) || (second && b!=second))continue;
            labels.emplace_back(a,b);roots.emplace_back();Ctx cx;openingCards(a,b,cx);
            for(int shape=0;shape<3;shape++){
                if(!shape && b<=a)continue;
                int i=(CEN+(shape>0))*G+CEN+(shape==2);
                Undo u;place(i,32+b,u);add(0);unplace(i,u);
                physical.push_back({a,b,shape>0,shape==2,roots.back().back()});
            }
        }
    }
    std::vector<bool> needed(layers[0].boards.size(),true);
    if(!positions && envi("PS_GRAPH_PRUNE_OPENING",0)){
        std::fill(needed.begin(),needed.end(),false);
        for(auto &ids:roots){
            Val ceiling=ONE;
            for(unsigned id:ids)ceiling=std::min(ceiling,layers[0].boards[id].r.hi);
            for(unsigned id:ids)if(layers[0].boards[id].r.lo<=ceiling)needed[id]=true;
        }
    }
    size_t initial=layers[0].boards.size();
    bool guided=envi("PS_GRAPH_GUIDED",0);
    for(int d=0;d<depth;d++){
        auto &layer=layers[d];auto &next=layers[d+1];
        auto expand=[&](size_t id){
            if(!d && !needed[id])return;
            size_t before=next.boards.size();
            expandGraph(layer.boards[id],next);
            initial+=next.boards.size()-before;
        };
        if(!guided){
            for(size_t i=0;i<layer.boards.size() && initial<(size_t)capacity;i++)expand(i);
            continue;
        }
        // Reserve room for deeper turns. Among boards at the same depth,
        // expand those that can move the most opening probability mass.
        for(int level=d-1;level>=0;level--)backGraph(layers[level],layers[level+1],false);
        for(int j=0;j<=d;j++){
            for(auto id:layers[j].active)for(auto &w:layers[j].boards[id].weight)w=0;
            layers[j].active.clear();
        }
        graphExplore=exploration;
        for(auto &ids:roots)for(int side=0;side<2;side++)
            passGraphWeight(ids,layers[0],side,1.0/roots.size());
        for(int j=0;j<d;j++)for(auto id:layers[j].active){
            auto &n=layers[j].boards[id];if(n.r.lo==n.r.hi || n.cards.empty())continue;
            int total=0;for(auto &c:n.cards)total+=c.copies;
            for(auto &c:n.cards)for(int side=0;side<2;side++)
                passGraphWeight(c.children,layers[j+1],1-side,n.weight[side]*c.copies/total);
        }
        auto priority=[&](unsigned id){
            auto &n=layer.boards[id];return (n.weight[0]+n.weight[1])*double(n.r.hi-n.r.lo);
        };
        std::sort(layer.active.begin(),layer.active.end(),[&](unsigned a,unsigned b){
            auto x=priority(a),y=priority(b);return x!=y?x>y:a<b;
        });
        size_t target=(size_t)capacity*(d+1)/depth;
        for(auto id:layer.active){
            if(initial>=target || priority(id)<=0)break;
            expand(id);
        }
    }
    struct Task {int layer;unsigned id;double priority;};
    std::vector<Task> order;
    std::vector<ScoreRange> previous(roots.size(),{-ONE,ONE});
    fprintf(stderr,"distinct boards per layer:");
    for(auto &layer:layers)fprintf(stderr," %zu",layer.boards.size());
    fputc('\n',stderr);
    auto lastReport=std::chrono::steady_clock::now();
    for(int sweep=0;;sweep++){
        auto now=std::chrono::steady_clock::now();
        bool expired=timebox>0 && now-started>=std::chrono::seconds(timebox);
        bool report=!sweep || expired || now-lastReport>=std::chrono::seconds(60);
        if(report)lastReport=now;
        graphExplore=(stalled || sweep%16==0)?exploration:0;
        if(sweep && report)importProofs();
        for(auto &layer:layers){
            if(scanBoundary)scanGraph(layer,scanBoundary);
            for(unsigned id:layer.active)layer.boards[id].weight[0]=layer.boards[id].weight[1]=0;
            layer.active.clear();
            if(report)for(auto &n:layer.boards)n.r=intersectRange(n.r,frontCached(n.key));
        }
        for(int iteration=0;iteration<propagation;iteration++){
            bool changed=false;
            for(int d=maxDepth-1;d>=0;d--)
                changed|=backGraph(layers[d],layers[d+1],report && !iteration);
            if(!changed)break;
        }
        Val sumLo=0,sumHi=0;
        for(size_t pair=0;pair<roots.size();pair++){
            auto &ids=roots[pair];
            ScoreRange r{ONE,ONE};
            for(auto id:ids){
                auto b=layers[0].boards[id].r;
                r.lo=std::min(r.lo,b.lo);r.hi=std::min(r.hi,b.hi);
            }
            sumLo+=r.lo;sumHi+=r.hi;
            if(!positions && report && (!sweep || r.lo!=previous[pair].lo || r.hi!=previous[pair].hi))
                fprintf(stderr,"opening ranks %d %d: second-player interval [%s,%s]\n",
                        labels[pair].first,labels[pair].second,frac(-r.hi).c_str(),frac(-r.lo).c_str());
            if(report || positions)previous[pair]=r;
            if(r.lo<r.hi)for(int side=0;side<2;side++)passGraphWeight(ids,layers[0],side,1.0/roots.size());
        }
        bool reached=(sumHi-sumLo)*2500<=(Val)roots.size()*ONE;
        if((report || reached) && exportPath && !positions){
            std::string tmp=std::string(exportPath)+".tmp";
            std::ofstream file(tmp);
            for(auto row:physical){
                auto r=layers.front().boards[row.id].r;
                file<<row.a<<" "<<row.b<<" "<<row.x<<" "<<row.y<<" "<<frac(r.lo)<<" "<<frac(r.hi)<<"\n";
            }
            file.close();if(!file || std::rename(tmp.c_str(),exportPath)){perror("graph bounds");return 1;}
        }
        if((report || reached) && drawPath){
            std::string tmp=std::string(drawPath)+".tmp";
            std::ofstream file(tmp);
            for(auto row:physical)for(auto &c:layers[0].boards[row.id].cards){
                if(graphPublish && c.key.c>>62)saveRange(c.key,frontCached(c.key),c.r);
                file<<row.a<<" "<<row.b<<" "<<row.x<<" "<<row.y<<" "<<c.rank<<" "
                    <<frac(c.r.lo)<<" "<<frac(c.r.hi)<<"\n";
            }
            file.close();if(!file || std::rename(tmp.c_str(),drawPath))return 1;
        }
        if(positions && positionPath && (report || sweep>=controls || sumHi==sumLo)){
            std::string tmp=std::string(positionPath)+".tmp";std::ofstream file(tmp);
            for(auto r:previous)file<<frac(r.lo)<<" "<<frac(r.hi)<<"\n";
            file.close();if(!file || std::rename(tmp.c_str(),positionPath)){perror("position bounds");return 1;}
        }
        if(positions && (!rounds || sweep>=controls || sumHi==sumLo)){
            for(auto r:previous)printf("%s %s\n",frac(r.lo).c_str(),frac(r.hi).c_str());
            return 0;
        }
        if(!positions && rounds && (expired || reached)){
            printf("opening signed interval %s %s\n",frac(cdiv(sumLo,roots.size())).c_str(),frac(fdiv(sumHi,roots.size())).c_str());
            return 0;
        }
        for(int d=0;d<maxDepth;d++)for(unsigned id:layers[d].active){
            auto &n=layers[d].boards[id];
            if(n.r.lo==n.r.hi || !(n.weight[0]+n.weight[1]))continue;
            int draws=0;for(auto &c:n.cards)draws+=c.copies;
            for(auto &c:n.cards)for(int side=0;side<2;side++)
                passGraphWeight(c.children,layers[d+1],1-side,n.weight[side]*c.copies/draws);
        }
        order.clear();size_t totalBoards=0;
        for(int d=0;d<=maxDepth;d++){
            auto &boards=layers[d].boards;totalBoards+=boards.size();
            for(unsigned i:layers[d].active){
                auto &n=boards[i];double influence=n.weight[0]+n.weight[1];
                if(!n.cards.empty() || !influence || n.r.lo==n.r.hi)continue;
                double value=influence*double(n.r.hi-n.r.lo)/double(ONE);
                // A deeper boundary is cheaper to prove. This multiplier
                // orders candidates only, independently of the interval proof.
                order.push_back({d,i,std::ldexp(value,d-depth)/std::sqrt(1.0+n.batches)});
            }
        }
        auto board=[&](const Task &t)->GraphBoard&{return layers[t.layer].boards[t.id];};
        size_t batch=std::min<size_t>(limit,order.size());
        std::partial_sort(order.begin(),order.begin()+batch,order.end(),[&](const Task &a,const Task &b){
            return a.priority!=b.priority?a.priority>b.priority:board(a).key.h<board(b).key.h;
        });
        order.resize(batch);
        if(!rounds){
            for(size_t j=0;j<batch;j++){
                auto &n=board(order[j]);printGraphBoard(n.position);
                fprintf(stderr,"frontier %zu weight %.8g bounds %s %s\n",j+1,order[j].priority,frac(n.r.lo).c_str(),frac(n.r.hi).c_str());
            }
            return 0;
        }
        if(!batch){
            if(!graphExplore && exploration){stalled=true;continue;}
            fprintf(stderr,"no influential boundary position found\n");return 2;
        }
        stalled=false;
        size_t count=0,expandedBoards=0;
        for(auto t:order){
            if(t.layer<maxDepth && totalBoards<(size_t)capacity){
                auto &next=layers[t.layer+1];auto old=next.boards.size();
                expandGraph(board(t),next);totalBoards+=next.boards.size()-old;++expandedBoards;
            }else order[count++]=t;
        }
        batch=count;
        std::atomic<size_t> next{0};std::atomic<unsigned> improved{0};
        auto refine=[&](){
            TBL=TBLG;NBUCKET=NBG;
            for(size_t j;(j=next++)<batch;){
                auto &n=board(order[j]);
                auto before=n.r;loadState(n.position);++n.batches;n.lastVisit=sweep;
                for(int k=0;k<rounds && n.r.lo<n.r.hi;k++){
                    Val t=probeThreshold(n.r,(n.batches-1)*rounds+k,edge);
                    n.r=frontRefine(n.position.p,n.tree,n.key,n.r,t);
                }
                if(n.r.lo>before.lo || n.r.hi<before.hi)++improved;
                if(n.r.lo==n.r.hi)n.tree.reset();
            }
        };
        std::vector<std::thread> workers;
        for(size_t j=1;j<std::min<size_t>(batch,THREADS);j++)workers.emplace_back(refine);
        refine();for(auto &w:workers)w.join();
        // Only the in-memory expansion is disposable. Bounds survive on disk.
        if(frontNodes.load()>frontLimit){
            std::vector<GraphBoard*> expanded;
            for(auto &layer:layers)for(auto &n:layer.boards)if(n.tree)expanded.push_back(&n);
            std::sort(expanded.begin(),expanded.end(),[](auto a,auto b){return a->lastVisit<b->lastVisit;});
            for(auto n:expanded){
                if(frontNodes.load()<3*frontLimit/4)break;
                n->tree.reset();
            }
        }
        if(report)fprintf(stderr,"opening graph sweep %d: %u/%zu improved, %zu expanded, %zu boards, signed interval %s %s, %d live tree nodes\n",
            sweep+1,improved.load(),batch,expandedBoards,totalBoards,frac(cdiv(sumLo,roots.size())).c_str(),
            frac(fdiv(sumHi,roots.size())).c_str(),frontNodes.load());
    }
}

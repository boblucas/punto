// Called after the first placement. The responder sees their own card, but
// must choose one square before seeing the final attacker's colour and rank.
// wins[t] counts winning final cards guaranteed against every rank-t reply,
// provided that reply cannot already win for its colour.
struct ReplyUtility {
    Val floor[2][5];
    Val fallback[2][5];
};
static bool useReplyUtility,useReplyRegions;
static Val regionLoss(const TripleOptions &opts,const TripleSide &us,const TripleSide &enemy,
                      int q,int d,int rank,BB region){
    int h[2]={enemy.hand[0],enemy.hand[1]},f[2]={enemy.family[0],enemy.family[1]};
    int bit=1<<(rank-1);
    h[d]^=bit;
    for(int j=0;j<2;j++)f[j]=ongoing(h[j],f[j]);
    int full=familyMask(f[d]),test=full&~bit;
    BB common=region;
    for(int m=test;m;m&=m-1)common&=opts.at[2*q+d][__builtin_ctz(m)][rank-1];
    if(common)return tripleEntry(h[0],h[1],us.bag,f[0],f[1]).defend;
    Val worst=0;
    // Split the legal squares by the exact set of triples left available
    // to this reply. Distinct squares with the same set need one table read.
    while(region){
        int i=ctz128(region),kept=full&bit;
        BB group=region;
        for(int m=test;m;m&=m-1){
            BB at=opts.at[2*q+d][__builtin_ctz(m)][rank-1];
            if(at&BIT[i]){kept|=m&-m;group&=at;}
            else group&=~at;
        }
        int potential=selectFamily(f[d],kept);
        worst=std::max(worst,(Val)tripleEntry(h[0],h[1],us.bag,d?f[0]:potential,d?potential:f[1]).defend);
        region&=~group;
    }
    return worst;
}
static inline Val forkUtility(int count,int n,Val loss){
    Val win=ONE/n*count;
    return win-std::min(loss,ONE-win);
}
static inline void replyWins(int p,BB empty,int wins[5],const TripleOptions &opts,
                             const TripleSide &us,const TripleSide &enemy,ReplyUtility &scores){
    int base[2],hands[2]={vmk[2*p],vmk[2*p+1]};
    BB candidates=0, threats[2],stones[2];
    for(int c=0;c<2;c++){
        stones[c]=colBB[2*p+c];
        threats[c]=hands[c]?allTargets(stones[c])&~stones[c]:0;
        candidates|=witnessBlockers(stones[c],threats[c],empty,occ,base[c]);
    }
    auto above=[](int hand,int threshold){return __builtin_popcount((unsigned)hand>>std::min(4,threshold));};
    int unchanged=above(hands[0],base[0])+above(hands[1],base[1]);
    std::fill(wins,wins+5,unchanged);
    int n=ncard[p],q=1-p;
    for(int d=0;d<2;d++)for(int h=enemy.hand[d];h;h&=h-1){
        int bit=h&-h,t=lowestV(bit);
        int a=enemy.hand[0]^(d?0:bit),b=enemy.hand[1]^(d?bit:0);
        Val lose=choiceBound(a,b,us.bag,ongoing(a,enemy.family[0]),ongoing(b,enemy.family[1]),enemy.choices,1);
        scores.fallback[d][t]=lose;
        BB region=(empty|ltMask(t))&~(unchanged?candidates:0);
        scores.floor[d][t]=useReplyRegions?(region?forkUtility(unchanged,n,regionLoss(opts,us,enemy,q,d,t,region)):ONE):
                           forkUtility(unchanged,n,lose);
    }
    if(!unchanged)return;
    int ranks=vmk[2*(1-p)]|vmk[2*(1-p)+1];
    for(BB moves=candidates&(empty|occ);moves;moves&=moves-1){
        int i=ctz128(moves),old=top[i]&15;
        int playable=ranks & ~((1<<old)-1);
        if(!playable)continue;
        BB cell=BIT[i];int threshold[2];bool at[2];
        for(int c=0;c<2;c++){
            BB claims=threats[c];
            if(stones[c]&cell)claims=allTargets(stones[c]&~cell)&~(stones[c]&~cell);
            at[c]=(claims&cell)!=0;
            BB rest=claims&~cell;
            threshold[c]=(rest&empty&compatible[i])?0:minVal(rest&occ);
        }
        for(int m=playable;m;m&=m-1){
            int t=lowestV(m);
            int count=above(hands[0],at[0]?std::min(t,threshold[0]):threshold[0])+
                      above(hands[1],at[1]?std::min(t,threshold[1]):threshold[1]);
            if(useReplyUtility && (useReplyRegions || count<unchanged)){
                // This square is the same physical reply for both decisions:
                // spoiling our finish and preserving an enemy winning triple.
                int bit=1<<(t-1);
                for(int d=0;d<2;d++)if(enemy.hand[d]&bit){
                    if(forkUtility(count,n,scores.fallback[d][t])>=scores.floor[d][t])continue;
                    int hand[2]={enemy.hand[0],enemy.hand[1]},f[2]={enemy.family[0],enemy.family[1]};
                    hand[d]^=bit;
                    int c=2*q+d,prior=familyMask(f[d]),kept=prior&placedFamily(opts,c,t-1,i);
                    f[d]=selectFamily(f[d],kept);
                    if(top[i] && (top[i]>>5)==q){
                        int z=(top[i]>>4)&1, remain=familyMask(f[z])&(1<<((top[i]&15)-1));
                        f[z]=selectFamily(f[z],remain);
                    }
                    Val loss=choiceBound(hand[0],hand[1],us.bag,ongoing(hand[0],f[0]),ongoing(hand[1],f[1]),enemy.choices,1);
                    scores.floor[d][t]=std::min(scores.floor[d][t],forkUtility(count,n,loss));
                }
            }
            wins[t]=std::min(wins[t],count);
        }
    }
}
static bool useColourForks;

// A real replying square can destroy final-rank threats in both attacking
// suits at once. An endpoint beyond the old box can also disappear for free.
static bool useFinishCaps;
static void replyAttackCaps(int p,const TripleSide &us,const TripleSide &enemy,BB empty,const FinishGeometry &geometry,Val cap[5]){
    struct Finish { int suit,spare,rank;BB ends; };
    Finish rows[8];int nr=0;
    BB relevant=0,interior=XR[bx0][bx1]&YR[by0][by1];
    int ranks=enemy.hand[0]|enemy.hand[1];
    for(int h=ranks;h;h&=h-1){
        int t=lowestV(h);
        cap[t]=choiceBound(us.hand[0],us.hand[1],enemy.bag-bagCode[h&-h],us.family[0],us.family[1],us.choices,1+t);
    }
    if(!useFinishCaps)return;
    for(int d=0;d<2;d++)for(int m=familyMask(us.family[d]);m;m&=m-1){
        int spare=m&-m,need=us.hand[d]&~spare;
        if(!need || (need&(need-1)))continue;
        int r=lowestV(need);
        BB ends=geometry.ends[2*p+d][__builtin_ctz(spare)];
        BB affected=ends;
        for(BB out=ends&~interior;out;out&=out-1)affected|=empty&~compatible[ctz128(out)];
        rows[nr++]={d,spare,r,ends};relevant|=affected;
    }
    for(BB moves=relevant&(empty|occ);moves;moves&=moves-1){
        int i=ctz128(moves),old=top[i],legal=ranks&~((1<<(old&15))-1);
        BB cell=BIT[i];
        for(int h=legal;h;h&=h-1){
            int t=lowestV(h);
            if(!cap[t])continue;
            int f[2]={familyMask(us.family[0]),familyMask(us.family[1])},guard[2]={0,0};
            for(int d=0;d<2;d++)guard[d]=us.family[d]>>4;
            if(old && (old>>5)==p)f[(old>>4)&1]&=1<<((old&15)-1);
            for(int k=0;k<nr;k++){
                auto &a=rows[k];if(!(f[a.suit]&a.spare))continue;
                BB ends=a.ends&compatible[i];
                if(t>=a.rank)ends&=~cell;
                if(!ends)f[a.suit]&=~a.spare;
                else if(!(ends&(ends-1)))guard[a.suit]|=a.spare;
            }
            for(int d=0;d<2;d++)f[d]|=(guard[d]&f[d])<<4;
            cap[t]=std::min(cap[t],(Val)tripleEntry(us.hand[0],us.hand[1],enemy.bag-bagCode[h&-h],f[0],f[1]).attack);
        }
    }
}

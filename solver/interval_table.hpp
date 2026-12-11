// Two certified endpoints in the same 16 bytes as a single bound.
// Once the two opening cards are played the largest residual denominator
// is 7!². Each signed numerator therefore fits in 27 bits.
static bool dualTable;
static int64_t deckUnit[10][10];
static inline Val intervalUnit(){
    return deckUnit[ncard[0]][ncard[1]];
}
static inline int64_t intervalNumerator(uint64_t word){
    return (int64_t)(word<<37)>>37;
}
static inline bool intervalRead(const Key &k,Val &lo,Val &hi){
    if(!intervalUnit())return false;                             // deck sizes without a unit are never stored
    uint64_t *bucket=bucketOf(k),tag=chkOf(k);
    for(int i=0;i<8;i++){
        uint64_t a=ld(bucket+2*i),b=ld(bucket+2*i+1);
        if(!(a|b))return false;
        if((a^b)==tag){
            Val unit=intervalUnit();
            lo=std::max(lo,unit*(Val)intervalNumerator(b));
            hi=std::min(hi,unit*(Val)intervalNumerator(b>>27));
            return true;
        }
    }
    return false;
}
static inline void intervalStore(const Key &k,int flag,Val v,int rem){
    Val unit=intervalUnit();
    if(!unit || ONE/unit >= (Val(1)<<26))return;
    int64_t lo=(int64_t)(-ONE/unit),hi=-lo;
    if(flag!=UPPER)lo=(int64_t)cdiv(v,unit);
    if(flag!=LOWER)hi=(int64_t)fdiv(v,unit);
    uint64_t *bucket=bucketOf(k),tag=chkOf(k);
    int weakest=100,slot=0,loose=-1,looseAge=100,gen=TTGEN.load(std::memory_order_relaxed)&7;
    const int keep=8-ttAlways;                                  // PS_TT_ALWAYS: see ttStore in psolve15.cpp
    for(int i=0;i<8;i++){
        uint64_t a=ld(bucket+2*i),b=ld(bucket+2*i+1);
        if(!(a|b)){weakest=-1;slot=i;break;}
        if((a^b)==tag){
            lo=std::max(lo,intervalNumerator(b));hi=std::min(hi,intervalNumerator(b>>27));
            if(lo==intervalNumerator(b) && hi==intervalNumerator(b>>27))return;
            weakest=-2;slot=i;break;
        }
        int age=(b>>61)==(unsigned)gen?(b>>54)&127:0;
        if(i<keep){if(age<weakest){weakest=age;slot=i;}}
        else if(age<looseAge){looseAge=age;loose=i;}
    }
    if(lo>hi)std::abort();
    if(weakest>rem && loose>=0){slot=loose;weakest=std::min(looseAge,rem);}
    if(weakest>rem)return;
    if(weakest==-1)stored++;else if(weakest>=0)replaced++;
    constexpr uint64_t mask=(1ULL<<27)-1;
    uint64_t word=((uint64_t)lo&mask)|(((uint64_t)hi&mask)<<27)|((uint64_t)rem<<54)|((uint64_t)gen<<61);
    st(bucket+2*slot,tag^word);st(bucket+2*slot+1,word);
}

// Persist shallow exact, lower and upper bounds while a split task is in flight.
// Included in both arithmetic namespaces of psolve15.
static FILE *proofFile;
static bool smallLog;
static int proofRem, residentMin, fullProofFrom, diskProofFrom;
static int indexRem = 99, indexDecisionFrom = 99;
static uint64_t proofSampleMask;
static size_t proofKeyLimit;
static uint8_t proofDeckSize[6561];
static std::shared_mutex proofMutex;
static std::unordered_map<Key,ScoreRange,RangeHash,RangeEqual> proofCache;
#ifdef PS_SMALL3_RANKS
static decltype(proofCache) frozenBounds;
static int frozenMin,frozenBackup,frozenOrderFrom,frozenDrawFrom,frozenPolicyWidth,frozenCeilingWidth;
static bool frozenSampleCache;
#endif

struct ProofRecord {
    uint64_t a,b,c,e,d,h;
    int64_t value,flag;
};

// The single-colour, two-copy key stores the decks as base-three integers.
static int proofCards(const Key &k){
    if(k.a>>63)return 2*C*V*K+1;
    if(K==1 && C==2){
        int total=0;
        if(V==4 && L==3 && B==4 && (k.c>>61)==1)for(int shift:{0,8})
            for(int bag=(k.c>>shift)&255;bag;bag/=3)total+=bag%3;
        for(int c=0;c<4;c++){
            int field=(k.d>>(15*c))&0x7fff;
            if(field&(1<<13)){
                for(int bag=field&255;bag;bag/=3)total+=bag%3;
            } else total+=__builtin_popcount((unsigned)field);
        }
        return total;
    }
    if(K==1)return __builtin_popcount((unsigned)(k.d&0x7fff))+__builtin_popcount((unsigned)((k.d>>30)&0x7fff));  // one copy: deck bitmasks
    return proofDeckSize[k.d&0x7fff]+proofDeckSize[(k.d>>30)&0x7fff];
}

template<class T> struct IndexSlot { uint64_t a,b,c,e,d; T lo,hi; };
static_assert(sizeof(IndexSlot<uint32_t>)==48 && sizeof(IndexSlot<uint64_t>)==56);
static const IndexSlot<uint32_t> *index32;
static const IndexSlot<uint64_t> *index64;
struct PackedIndexSlot {uint64_t ranks,meta,lo,hi;};
static const PackedIndexSlot *packedIndex;
struct CompactBlock {uint64_t bits,first;};
struct CompactRow {uint64_t ranks,tag,value;};
static const CompactBlock *compactBlocks;
static const CompactRow *compactRows;
static const uint64_t *compactPairs;
static size_t compactCount,compactPairCount;
static const PackedIndexSlot *basePackedIndex;
static size_t baseIndexMask;
static uint64_t baseDevice,baseInode;
static size_t indexMask;
static const IndexSlot<uint64_t> *previousRankIndex;
static size_t previousRankMask;
struct IndexedPrefix {uint64_t dev,ino,bytes;};
static const IndexedPrefix *indexedFiles;
static unsigned indexedCount;
static bool skipIndexedPrefix(FILE *f){
    if(!indexedCount)return true;
    struct stat st{};
    if(fstat(fileno(f),&st))return false;
    uint64_t skip=0;
    for(unsigned i=0;i<indexedCount;i++){
        auto &p=indexedFiles[i];
        if(p.dev==st.st_dev && p.ino==st.st_ino && p.bytes<=(uint64_t)st.st_size)
            skip=std::max(skip,p.bytes);
    }
    return !skip || fseeko(f,(off_t)skip,SEEK_SET)==0;
}
template<class T> static ScoreRange readIndex(const IndexSlot<T> *slots,size_t mask,const Key &k){
    size_t i=k.h&mask;
    while(slots[i].lo){
        const auto &s=slots[i];
        if(s.a==k.a && s.b==k.b && s.c==k.c && s.e==k.e && s.d==k.d)
            return {((Val)s.lo-ONE/proofUnit-1)*proofUnit,((Val)s.hi-ONE/proofUnit-1)*proofUnit};
        i=(i+1)&mask;
    }
    return {-ONE,ONE};
}
#if PS_SMALL3_RANKS == 8
static ScoreRange readCompact(uint64_t hash,uint64_t ranks,uint64_t meta){
    size_t i=hash&indexMask;
    for(;;){
        auto block=compactBlocks[i>>6];
        uint64_t bit=1ULL<<(i&63);
        if(!(block.bits&bit))return {-ONE,ONE};
        auto pos=block.first+__builtin_popcountll(block.bits&(bit-1));
        if(pos>=compactCount)std::abort();
        const auto &row=compactRows[pos];
        if(row.ranks==ranks && (row.tag&~(3ULL<<49))==meta){
            uint64_t l=row.value,h=l;
            switch((row.tag>>49)&3){
                case 1:h=2*(uint64_t)(ONE/proofUnit)+1;break;
                case 2:l=1;break;
                case 3:
                    if(l>=compactPairCount)std::abort();
                    h=compactPairs[2*l+1];l=compactPairs[2*l];break;
            }
            return {((Val)l-ONE/proofUnit-1)*proofUnit,((Val)h-ONE/proofUnit-1)*proofUnit};
        }
        i=(i+1)&indexMask;
    }
}
static ScoreRange readPacked(const PackedIndexSlot *slots,size_t mask,uint64_t hash,uint64_t ranks,uint64_t meta){
    size_t i=hash&mask;
    while(slots[i].lo){
        const auto &s=slots[i];
        if(s.ranks==ranks && s.meta==meta)
            return {((Val)s.lo-ONE/proofUnit-1)*proofUnit,((Val)s.hi-ONE/proofUnit-1)*proofUnit};
        i=(i+1)&mask;
    }
    return {-ONE,ONE};
}
static bool packProofKey(const Key &k,uint64_t &ranks,uint64_t &meta){
    if(k.a>>63){
        if(k.a!=(1ULL<<63) || k.b<1 || k.b>8 || k.c<1 || k.c>8 || k.e || k.d)return false;
        ranks=k.b;meta=(1ULL<<63)|k.c;
    }else{
        uint64_t card=(k.c>>56)&31, own=k.d&8191, enemy=(k.d>>30)&8191,pass=k.d>>60;
        if(k.e || k.b>>49 || pass>1 || k.d!=(own|(enemy<<30)|(pass<<60)) ||
           card>16 || k.c!=(card?((1ULL<<62)|(card<<56)):0))return false;
        constexpr uint64_t cells=0x0102040810204081ULL;
        int half=((k.a|k.b)&(cells<<4))!=0;
        // Rank 16 occurs only if all eight ranks remain active. In that case
        // all encoded top ranks are even, hence four bits still suffice.
        ranks=_pext_u64(k.a>>half,cells*15) | (_pext_u64(k.b>>half,cells*15)<<36);
        uint64_t owners=_pext_u64(k.a,cells<<6) | (_pext_u64(k.b,cells<<6)<<9);
        meta=owners|(own<<16)|(enemy<<29)|(pass<<42)|((uint64_t)half<<43)|(card<<44);
    }
    return true;
}
static ScoreRange packedIndexProof(const Key &k){
    uint64_t ranks,meta;
    if(!packProofKey(k,ranks,meta))return {-ONE,ONE};
    uint64_t hash=mix(ranks^mix(meta));
    if(basePackedIndex)__builtin_prefetch(basePackedIndex+(hash&baseIndexMask),0,1);
    auto r=compactRows?readCompact(hash,ranks,meta):readPacked(packedIndex,indexMask,hash,ranks,meta);
    if(basePackedIndex){
        auto base=readPacked(basePackedIndex,baseIndexMask,hash,ranks,meta);
        r.lo=std::max(r.lo,base.lo);r.hi=std::min(r.hi,base.hi);
        if(r.lo>r.hi)std::abort();
    }
    return r;
}
#endif
static inline bool hasProofIndex(){
    return index32 || index64 || packedIndex || compactRows || previousRankIndex;
}
static inline bool hasAnyIndex(){
#if defined(PS_COMPACT_INNER) && !defined(PS_VERIFY_PAIRS)
    if constexpr(!WIDE) return innerHasIndex;
#endif
    return hasProofIndex();
}
static ScoreRange indexedProof(const Key &k){
    ScoreRange r{-ONE,ONE};
    if(index32)r=readIndex(index32,indexMask,k);
    else if(index64)r=readIndex(index64,indexMask,k);
#if PS_SMALL3_RANKS == 8
    if(packedIndex || compactRows)r=packedIndexProof(k);
    // Opening labels refer to a particular initial deck. Physical keys encode
    // only visible rank comparisons, the remaining decks, and the player to move.
    if(previousRankIndex && r.lo<r.hi && !(k.a>>63) && !k.e &&
       (!k.c || k.c>>62==1) && (k.d&0x7fff)<2187 && ((k.d>>30)&0x7fff)<2187){
        static thread_local uint64_t pq=0, ph=0, pe=0, pt=0;
        auto previous=readIndex(previousRankIndex,previousRankMask,k);
        ++pq;
        if(previous.lo>-ONE || previous.hi<ONE){
            ++ph;
            if(previous.lo==previous.hi)++pe;
            if(previous.lo>r.lo || previous.hi<r.hi)++pt;
        }
        if((pq & 1023) == 0){
            prevIdxQueriesAll.fetch_add(pq, std::memory_order_relaxed);
            prevIdxHitsAll.fetch_add(ph, std::memory_order_relaxed);
            prevIdxExactAll.fetch_add(pe, std::memory_order_relaxed);
            prevIdxTightAll.fetch_add(pt, std::memory_order_relaxed);
            pq = ph = pe = pt = 0;
        }
        r.lo=std::max(r.lo,previous.lo);r.hi=std::min(r.hi,previous.hi);
        if(r.lo>r.hi)std::abort();
    }
#endif
    return r;
}
static inline ScoreRange readAnyIndex(const Key &k){
    static thread_local uint64_t lq=0, lh=0, le=0;
    ScoreRange r;
#if defined(PS_COMPACT_INNER) && !defined(PS_VERIFY_PAIRS)
    if constexpr(!WIDE){
        long long lo, hi;
        innerIndexProof(k, lo, hi);
        r = {(Val)lo, (Val)hi};
    } else
#endif
    r = indexedProof(k);
    ++lq;
    if (r.lo > -ONE || r.hi < ONE){ ++lh; if (r.lo == r.hi) ++le; }
    if ((lq & 4095) == 0){
        idxQueriesAll.fetch_add(lq, std::memory_order_relaxed);
        idxHitsAll.fetch_add(lh, std::memory_order_relaxed);
        idxExactAll.fetch_add(le, std::memory_order_relaxed);
        lq = lh = le = 0;
    }
    return r;
}
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
static ScoreRange fixedProof(const Key &k){
    auto it=frozenBounds.find(k);
    return it==frozenBounds.end()?indexedProof(k):it->second;
}
#endif
// A mutable entry starts with both indexed endpoints, so it subsumes the snapshot.
static ScoreRange knownProof(const Key &k){
#if defined(PS_COMPACT_INNER) && !defined(PS_VERIFY_PAIRS)
    if constexpr(!WIDE)if(sevenShared){
        long long lo,hi;sevenInnerProof(k,lo,hi);return {(Val)lo,(Val)hi};
    }
#endif
    auto it=proofCache.find(k);
    return it==proofCache.end()?indexedProof(k):it->second;
}
static bool mergeProof(const Key &k, int flag, Val v){
    ScoreRange initial=indexedProof(k);
    if((flag==UPPER || v<=initial.lo) && (flag==LOWER || v>=initial.hi))return false;
    if(proofKeyLimit){
        if(proofCards(k)<residentMin)return false;
        if(proofCache.size()>=proofKeyLimit && !proofCache.count(k)){
            while(proofCache.size()>=proofKeyLimit && residentMin<=2*C*V*K){
                ++residentMin;
                for(auto it=proofCache.begin();it!=proofCache.end();){
                    if(proofCards(it->first)<residentMin)it=proofCache.erase(it);
                    else ++it;
                }
                fprintf(stderr,"resident proof cache: %zu keys from %d cards left\n",proofCache.size(),residentMin);
            }
            if(proofCards(k)<residentMin)return false;
        }
    }
    auto &r = proofCache.try_emplace(k,initial).first->second;
    auto old = r;
    if (flag != UPPER) r.lo = std::max(r.lo,v);
    if (flag != LOWER) r.hi = std::min(r.hi,v);
    if (r.lo > r.hi){ fprintf(stderr,"inconsistent proof bounds\n"); abort(); }
    return r.lo != old.lo || r.hi != old.hi;
}

static std::string proofHeader(bool previous=false,int format=1){
    return "Punto proof " + std::to_string(format) + " " + std::to_string(previous?V-1:V) + " " + std::to_string(L) + " " +
        std::to_string(B) + " " + std::to_string(K) + " " + std::to_string(C) + " " + i2s(previous?ONE/proofUnit:ONE) +
        " " + std::to_string(USE_VCOMP) + " " + std::to_string(USE_CSYM) + " " + std::to_string(USE_SYM) +
        " " + std::to_string(USE_NEUTRAL) + "\n";
}

static void *mapProofIndex(FILE *f,size_t bytes,bool compact){
    int fd=fileno(f);
#if PS_SMALL3_RANKS == 8 && defined(PS_VERIFY_PAIRS) && defined(MADV_COLLAPSE)
    // The x86-64 page-table entry above a 4 KiB page spans 2 MiB. File and
    // virtual addresses must align for several workers to share that mapping.
    constexpr size_t huge=2ULL<<20;
    if(compact && bytes>=huge && envi("PS_INDEX_PAGES",1)){
        size_t page=sysconf(_SC_PAGESIZE),length=(bytes+page-1)&~(page-1);
        auto *range=(char*)mmap(nullptr,length+huge,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(range!=MAP_FAILED){
            auto *aligned=(char*)(((uintptr_t)range+huge-1)&~(huge-1));
            size_t prefix=aligned-range;
            if(prefix)munmap(range,prefix);
            munmap(aligned+length,huge-prefix);
            // MAP_FIXED only replaces the region this process just reserved.
            if(mmap(aligned,bytes,PROT_READ,MAP_SHARED|MAP_FIXED,fd,0)!=MAP_FAILED){
                madvise(aligned,bytes,MADV_HUGEPAGE);
                if(envi("PS_INDEX_PROMOTE",0)){
                    size_t regions=bytes/huge,ready=0;
                    for(size_t i=0;i<regions;i++)
                        ready+=madvise(aligned+i*huge,huge,MADV_COLLAPSE)==0;
                    fprintf(stderr,"large index pages ready: %zu/%zu\n",ready,regions);
                }
                return aligned;
            }
            munmap(aligned,length);
        }
    }
#endif
    return mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);
}

static bool openIndex(const char *path,bool previous=false,bool baseline=false){
    FILE *f=fopen(path,"rb");
    if(!f)return false;
    unsigned lg=0,version=0,files=0;
    unsigned long long count=0,dev=0,ino=0,pairs=0;
    char prefix[96]{},header[160]{};
    int fields=fgets(prefix,sizeof(prefix),f)?sscanf(prefix,"Punto index %u %u %llu %u %llu %llu %llu",&version,&lg,&count,&files,&dev,&ino,&pairs):0;
    bool compact=version==5 && fields==7 && pairs<=count;
    bool layer=((version==4 && fields==6) || compact) && basePackedIndex && baseDevice==dev && baseInode==ino;
    bool packed=(version==3 || layer) && !previous && proofUnit==900;
    bool ok=((version==1 && fields==3) || ((version==2 || packed) && fields==4) || (layer && packed)) &&
        (!baseline || (packed && version==3)) && (!basePackedIndex || layer) &&
        lg>0 && lg<=30 && (count>0 || layer) && count<(1ULL<<lg) && fgets(header,sizeof(header),f) &&
        proofHeader(previous)==header && ((ONE==1625702400 && !getenv("PS_FROZEN_FILES")) ||
                                  (WIDE && ONE/proofUnit==7421928180226560000LL));
    if(ok){
        bool large=ONE>INT32_MAX;
        size_t slots=size_t(1)<<lg, bytes=256+slots*(packed?sizeof(*packedIndex):large?sizeof(*index64):sizeof(*index32));
        size_t blocks=(slots+63)/64;
        if(compact)bytes=256+blocks*sizeof(CompactBlock)+count*sizeof(CompactRow)+pairs*16;
        size_t prefixOffset=bytes;
        bytes+=sizeof(IndexedPrefix)*(size_t)files;
        ok=fseeko(f,0,SEEK_END)==0 && ftello(f)==(off_t)bytes;
        if(ok){
            const void *mem=mapProofIndex(f,bytes,compact);
            ok=mem!=MAP_FAILED;
            if(ok){
                const char *data=(const char*)mem+256;
                if(previous){
                    previousRankIndex=(const IndexSlot<uint64_t>*)data;previousRankMask=slots-1;
                    fprintf(stderr,"previous-rank proof index: %llu full keys\n",count);
                    fclose(f);return true;
                }
                if(baseline){
                    struct stat st{};
                    if(fstat(fileno(f),&st)){fclose(f);return false;}
                    baseDevice=st.st_dev;baseInode=st.st_ino;
                    basePackedIndex=(const PackedIndexSlot*)data;baseIndexMask=slots-1;
                    fprintf(stderr,"immutable proof index: %llu full keys\n",count);
                    fclose(f);return true;
                }
                if(compact){
                    compactBlocks=(const CompactBlock*)data;
                    compactRows=(const CompactRow*)(compactBlocks+blocks);
                    compactPairs=(const uint64_t*)(compactRows+count);
                    compactCount=count;compactPairCount=pairs;
                }else if(packed)packedIndex=(const PackedIndexSlot*)data;
                else if(large)index64=(const IndexSlot<uint64_t>*)data;
                else index32=(const IndexSlot<uint32_t>*)data;
                indexMask=slots-1;
                indexedFiles=(const IndexedPrefix*)((const char*)mem+prefixOffset);indexedCount=files;
                fprintf(stderr,"shared proof index: %llu full keys\n",count);
            }
        }
    }
    fclose(f);
    return ok;
}

static bool readProofRecord(const ProofRecord &rec){
    Key k{rec.a,rec.b,rec.c,rec.e,rec.d,rec.h,0,0};
    if (rec.flag < EXACT || rec.flag > UPPER || rec.value < -ONE/proofUnit || rec.value > ONE/proofUnit ||
        k.h != mix(k.a ^ mix(k.b ^ mix(k.c ^ mix(k.e ^ mix(k.d)))))) return false;
    if(proofKeyLimit && K==2 && !(k.a>>63) && ((k.d&0x7fff)>=POWK[V] || ((k.d>>30)&0x7fff)>=POWK[V]))return false;
    mergeProof(k,(int)rec.flag,(Val)rec.value*proofUnit);
    return true;
}

struct SmallRecord {uint64_t ranks,tag;int64_t value;uint64_t check;};
static bool logFormat(const char *line,bool &packed){
    packed=false;
    if(proofHeader()==line)return true;
#if PS_SMALL3_RANKS == 8
    if(WIDE && proofUnit==900 && USE_VCOMP && !thresholdBelow && proofHeader(false,2)==line){packed=true;return true;}
#endif
    return false;
}
static bool readProofRecord(const SmallRecord &rec){
#if PS_SMALL3_RANKS == 8
    auto [ranks,tag,value,check]=rec;
    if(check!=mix(ranks^mix(tag^mix((uint64_t)value))))return false;
    uint64_t flag=(tag>>49)&3,meta=tag^(flag<<49);
    Key k{};
    if(meta>>63){k.a=1ULL<<63;k.b=ranks;k.c=meta^k.a;}
    else{
        constexpr uint64_t cells=0x0102040810204081ULL;
        int half=(meta>>43)&1;
        k.a=(_pdep_u64(ranks,cells*15)<<half)|_pdep_u64(meta,cells<<6);
        k.b=(_pdep_u64(ranks>>36,cells*15)<<half)|_pdep_u64((meta>>9)&127,cells<<6);
        uint64_t card=(meta>>44)&31;
        if(card)k.c=(1ULL<<62)|(card<<56);
        k.d=((meta>>16)&8191)|(((meta>>29)&8191)<<30)|(((meta>>42)&1)<<60);
    }
    uint64_t a,b;
    if(!packProofKey(k,a,b) || a!=ranks || b!=meta)return false;
    hashBoardKey(k);
    return readProofRecord({k.a,k.b,k.c,k.e,k.d,k.h,value,(int64_t)flag});
#else
    return false;
#endif
}
// At EOF retain any partial record for the producer's next flush. Only the
// exclusive writer repairs a torn tail before it resumes appending.
template<class Record> static bool loadProofPrefix(FILE *file,bool writer){
    Record rows[512];
    for(;;){
        auto start=ftello(file);
        size_t bytes=fread(rows,1,sizeof(rows),file),count=bytes/sizeof(Record);
        if(ferror(file))return false;
        {
            std::unique_lock<std::shared_mutex> lock(proofMutex);
            for(size_t i=0;i<count;i++)if(!readProofRecord(rows[i]))return false;
        }
        if(bytes<sizeof(rows)){
            auto end=start+(off_t)(count*sizeof(Record));
            if(writer && bytes%sizeof(Record) && ftruncate(fileno(file),end))return false;
            return fseeko(file,end,SEEK_SET)==0;
        }
    }
}

static bool openProof(const char *path){
    proofRem = envi("PS_PROOF_REM",2*C*V*K-5);
    proofKeyLimit=(size_t)std::max(0,envi("PS_PROOF_KEY_LIMIT",0));
    if(proofKeyLimit && !(K==2 && C==1 && V<=8) && !(K==1 && C==2 && !USE_NEUTRAL && V==4) && !(K==1 && C==1))return false;
    for(int n=1;n<(int)sizeof(proofDeckSize);n++)proofDeckSize[n]=proofDeckSize[n/3]+n%3;
    residentMin=proofRem;
    fullProofFrom=envi("PS_PROOF_FULL_FROM",0);
    diskProofFrom=envi("PS_PROOF_DISK_FROM",0);
    if(diskProofFrom && (V!=8 || K!=2 || C!=1 || diskProofFrom<1 || diskProofFrom>32))return false;
    int sample=envi("PS_PROOF_SAMPLE",1);
    if(sample<1 || (sample&(sample-1)) || (sample>1 && !(K==2 && C==1 && V<=8)))return false;
    proofSampleMask=sample-1;
    if (proofRem < 1 || proofRem > 2*C*V*K) return false;
    if(const char *parent=getenv("PS_PREVIOUS_RANK_INDEX")){
#if PS_SMALL3_RANKS == 8
        if(!USE_VCOMP || !WIDE || ONE/proofUnit!=7421928180226560000LL ||
           !openIndex(parent,true))return false;
#else
        return false;
#endif
    }
    if(const char *base=getenv("PS_PROOF_BASE_INDEX")){
        if(!getenv("PS_PROOF_INDEX") || !openIndex(base,false,true))return false;
    }
    if(const char *idx=getenv("PS_PROOF_INDEX"))if(!openIndex(idx))return false;
    proofFile = fopen(path,"a+b");
    if(!proofFile){perror(path);return false;}
    if(flock(fileno(proofFile),LOCK_EX|LOCK_NB)){perror("lock proof file");return false;}
    rewind(proofFile);
    char line[160];
    if (!fgets(line,sizeof(line),proofFile)){
        smallLog=envi("PS_PACKED_LOG",0);
        if(smallLog && (V!=8 || !WIDE || proofUnit!=900))return false;
#if PS_SMALL3_RANKS == 8
        if(smallLog && (!USE_VCOMP || thresholdBelow))return false;
#endif
        auto header=proofHeader(false,smallLog?2:1);
        if (ferror(proofFile) || fputs(header.c_str(),proofFile)<0 || fflush(proofFile)) return false;
    } else if (!logFormat(line,smallLog)) return false;
    if(!skipIndexedPrefix(proofFile))return false;
    if(!(smallLog?loadProofPrefix<SmallRecord>(proofFile,true):loadProofPrefix<ProofRecord>(proofFile,true)))return false;
    if (fseek(proofFile,0,SEEK_END)) return false;
    fprintf(stderr,"proof cache: %zu positions loaded, saving from %d cards left\n",proofCache.size(),proofRem);
    return true;
}

static void saveProof(const Key &k, int flag, Val v){
#if defined(PS_COMPACT_INNER) && !defined(PS_VERIFY_PAIRS)
    if constexpr(!WIDE)if(sevenShared){sevenSaveProof(k,flag,(long long)v);return;}
#endif
    if(!proofFile)std::abort();
    const bool unsampled=proofSampleMask && ((k.h>>32)&proofSampleMask) && proofCards(k)<fullProofFrom;
#if defined(PS_SMALL3_RANKS) && !defined(PS_SMALL3_TWO)
    // Frozen horizons read their immutable snapshot. Omitted records only
    // need a private slot if this endpoint proves equality with its opposite.
    if(frozenSampleCache && hdep>=0 && unsampled && flag!=EXACT){
        auto r=fixedProof(k);
        if((flag==LOWER && v>r.hi) || (flag==UPPER && v<r.lo))std::abort();
        if(r.lo==r.hi || v!=(flag==LOWER?r.hi:r.lo))return;
        flag=EXACT;
    }
#endif
    std::unique_lock<std::shared_mutex> lock(proofMutex);
    if (!mergeProof(k,flag,v)) return;
    if(diskProofFrom && proofCards(k)<diskProofFrom)return;
    if(unsampled){
        // The private cache still learns both endpoints. For unsampled disk
        // keys, publish an exact equality as soon as both endpoints meet.
        const auto &r=proofCache.at(k);
        if(r.lo!=r.hi)return;
        v=r.lo;flag=EXACT;
    }
    auto writeDisk=[&](int df, int64_t score){
        size_t wrote;
#if PS_SMALL3_RANKS == 8
        if(smallLog){
            uint64_t ranks,tag;
            if(!packProofKey(k,ranks,tag))std::abort();
            tag|=(uint64_t)df<<49;
            SmallRecord rec{ranks,tag,score,mix(ranks^mix(tag^mix((uint64_t)score)))};
            wrote=fwrite(&rec,sizeof(rec),1,proofFile);
        }else
#endif
        {
            ProofRecord rec{k.a,k.b,k.c,k.e,k.d,k.h,score,df};
            wrote=fwrite(&rec,sizeof(rec),1,proofFile);
        }
        if (wrote!=1 || fflush(proofFile)){
            perror("write Punto proof"); abort();
        }
    };
    if constexpr(proofUnit>1){
        if(flag==EXACT && v%proofUnit){
            writeDisk(LOWER,(int64_t)fdiv(v,proofUnit));
            writeDisk(UPPER,(int64_t)cdiv(v,proofUnit));
            return;
        }
        int64_t score=(int64_t)(flag==UPPER?cdiv(v,proofUnit):fdiv(v,proofUnit));
        writeDisk(flag,score);
    } else {
        writeDisk(flag,(int64_t)v);
    }
}

// One writer per checkpoint. Other processes may read any complete prefix.
struct PeerProof { std::string path; FILE *file=nullptr; bool packed=false; };
static std::vector<PeerProof> peers;

static void importProofs(){
    for (auto &peer:peers){
        if (!peer.file){
            peer.file=fopen(peer.path.c_str(),"rb");
            if (!peer.file){if(errno==ENOENT)continue;perror("open peer proof");abort();}
            char header[160];
            if (!fgets(header,sizeof(header),peer.file)){
                fclose(peer.file);peer.file=nullptr;continue;
            }
            if (!logFormat(header,peer.packed)){fprintf(stderr,"incompatible peer proof %s\n",peer.path.c_str());abort();}
            if(!skipIndexedPrefix(peer.file)){perror("seek indexed peer");abort();}
        }
        if(!(peer.packed?loadProofPrefix<SmallRecord>(peer.file,false):loadProofPrefix<ProofRecord>(peer.file,false))){
            fprintf(stderr,"invalid peer proof %s\n",peer.path.c_str());abort();
        }
    }
}

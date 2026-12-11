// Lines that cease to be straight if a specified pair of squares is swapped.
static BB brokenLines[64][64][4];
static bool swapDominance;
static void initBrokenLines(){
    constexpr int directions[4]={1,G,G-1,G+1};
    for(int i=0;i<64;i++)for(int j=0;j<64;j++)if(i!=j){
        BB change=BIT[i]|BIT[j];
        for(int k=0;k<NSEG;k++){
            BB line=SEGM[k],one=line&change;
            if(!one || one==change)continue;
            BB pair=line&~change;int x=ctz128(pair),y=ctz128(pair&(pair-1));
            if(pairEnds[x][y]&(change^one))continue;
            int start=ctz128(line),step=ctz128(line&(line-1))-start;
            for(int d=0;d<4;d++)if(directions[d]==step)brokenLines[i][j][d]|=BIT[start];
        }
    }
}
struct LiveWindows { BB side[2][4]; };
static void liveWindows(LiveWindows &lines){
    memset(&lines,0,sizeof(lines));
    BB area=allowedBox()&0x007f7f7f7f7f7f7fULL;
    for(int c=0;c<4;c++)if(vmk[c]){
        BB own=colBB[c],ranks[3];
        for(int k=0;k<3;k++){
            int rank=best3[handCode[c]][k];
            ranks[k]=rank?(own|~occ|ltMask(rank))&area:own;
        }
        auto out=lines.side[c/2];
        out[0]|=viable<1>(ranks[0],ranks[1],ranks[2]);
        out[1]|=viable<G>(ranks[0],ranks[1],ranks[2]);
        out[2]|=viable<G-1>(ranks[0],ranks[1],ranks[2]);
        out[3]|=viable<G+1>(ranks[0],ranks[1],ranks[2]);
    }
}

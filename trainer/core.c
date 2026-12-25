// FPGA Tetris: game engine + PPO with exactly five actions, one per game tick:
//   0 LEFT  1 RIGHT  2 ROTATE LEFT  3 ROTATE RIGHT  4 STAY
// One file, no dependencies. Built natively (train.c) and as WebAssembly (browser).
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
// Each core trains with its own copy of everything marked TL. The browser build uses one worker per core instead.
#ifdef __wasm__
#define TL
#else
#define TL _Thread_local
#endif
#define OBS 40
#define ACT 5
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef float f32;

// ---------------------------------------------------------------- engine
static const u8 BASE[7][2][4]={{{1,1,1,1}},{{1,1},{1,1}},{{0,1,0},{1,1,1}},{{1,1,0},{0,1,1}},{{0,1,1},{1,1,0}},{{1,0,0},{1,1,1}},{{0,0,1},{1,1,1}}};
static const u8 BH[7]={1,2,2,2,2,2,2},BW[7]={4,2,3,3,3,3,3};
static TL u16 SH[7][4][4]; static TL u8 PH[7][4],PW[7][4],BT[7][4][4]; // row bit masks, height, width, lowest cell per column
static void init_shapes(void){
  for(int t=0;t<7;t++){
    u8 m[4][4]={{0}};int h=BH[t],w=BW[t];
    for(int y=0;y<h;y++)for(int x=0;x<w;x++)m[y][x]=BASE[t][y][x];
    for(int r=0;r<4;r++){
      PH[t][r]=h;PW[t][r]=w;
      for(int y=0;y<4;y++){SH[t][r][y]=0;if(y<h)for(int x=0;x<w;x++)if(m[y][x])SH[t][r][y]|=1<<x;}
      for(int x=0;x<w;x++)for(int y=0;y<h;y++)if(m[y][x])BT[t][r][x]=y;
      u8 n[4][4]={{0}};for(int y=0;y<w;y++)for(int x=0;x<h;x++)n[y][x]=m[h-1-x][y]; // clockwise
      memcpy(m,n,16);int q=h;h=w;w=q;
    }
  }
}
typedef struct{u16 row[20];u8 h[10],holes[10];int next,type,rot,x,y,t,lines,placed,done,grav,nbag;u8 bag[7];u32 rng;f32 pv[4][10];int cached;}Env;
typedef struct{f32 line,hole,height,bump,over,shape,alive;int refund;f32 tall;}Reward; // row reward, board-quality weights, game-over penalty, shaping scale, reward per piece placed
static u32 lcg(u32*s){return *s=*s*1664525u+1013904223u;}     // same generator as game.js seeded()
static double rnd(u32*s){return lcg(s)/4294967296.0;}
static int valid(const u16*row,int t,int r,int x,int y){
  if(x<0||x+PW[t][r]>10||y+PH[t][r]>20)return 0;
  for(int i=0;i<PH[t][r];i++)if(row[y+i]&(SH[t][r][i]<<x))return 0;
  return 1;
}
static void features(const u16*row,u8*h,u8*holes){
  memset(h,0,10);memset(holes,0,10);u16 seen=0;
  for(int y=0;y<20;y++){u16 b=row[y],nw=b&~seen,ho=seen&~b;
    while(nw){int x=__builtin_ctz(nw);h[x]=20-y;nw&=nw-1;}
    while(ho){int x=__builtin_ctz(ho);holes[x]++;ho&=ho-1;}
    seen|=b;}
}
static int draw(Env*e){
  if(!e->nbag){for(int i=0;i<7;i++)e->bag[i]=i;e->nbag=7;for(int i=6;i>0;i--){int j=(int)floor(rnd(&e->rng)*(i+1));u8 q=e->bag[i];e->bag[i]=e->bag[j];e->bag[j]=q;}}
  return e->bag[--e->nbag];
}
static void spawn(Env*e){e->cached=0;e->type=e->next;e->next=draw(e);e->rot=0;e->x=3;e->y=0;}
static void reset(Env*e,u32 seed,int grav){memset(e,0,sizeof *e);e->rng=seed;e->grav=grav;e->next=draw(e);spawn(e);}
static int place(u16*row,int t,int r,int x,int y){
  for(int i=0;i<PH[t][r];i++)row[y+i]|=SH[t][r][i]<<x;
  int k=19,c=0;for(int i=19;i>=0;i--){if(row[i]==1023)c++;else row[k--]=row[i];}
  while(k>=0)row[k--]=0;
  return c;
}
static f32 board_value(const u8*h,const u8*holes,const Reward*w){
  int a=0,b=0,c=0;for(int i=0;i<10;i++){a+=h[i];b+=holes[i];if(i)c+=abs(h[i]-h[i-1]);}
  return -(w->height*a+w->hole*b+w->bump*c);
}
// Value of a placement: board quality if the piece falls straight down from here.
// Used only for training-time shaping. Never sent to the actor.
static f32 landing(const Env*e,int r,int x,int y,const Reward*w){
  while(valid(e->row,e->type,r,x,y+1))y++;
  u16 b[20];memcpy(b,e->row,40);int c=place(b,e->type,r,x,y);u8 h[10],o[10];features(b,h,o);
  return w->shape*(c*w->line+board_value(h,o,w));
}
// Best board quality reachable after also dropping piece t (the previewed piece) on this board.
static f32 best_next(const u16*row,int t,const Reward*w){
  u8 h[10],o[10],hh[10],oo[10];features(row,h,o);f32 best=-1e9f;int turns=t==1?1:t==0||t==3||t==4?2:4;
  for(int r=0;r<turns;r++)for(int x=0;x<=10-PW[t][r];x++){
    int y=20;for(int c=0;c<PW[t][r];c++){int q=19-h[x+c]-BT[t][r][c];if(q<y)y=q;}
    if(y<0)continue;
    u16 b[20];memcpy(b,row,40);int c=place(b,t,r,x,y);features(b,hh,oo);f32 v=c*w->line+board_value(hh,oo,w);if(v>best)best=v;}
  return best<-1e8f?board_value(h,o,w)-20:best; // nowhere to go: close to game over
}
static f32 landing2(const Env*e,int r,int x,int y,const Reward*w){
  while(valid(e->row,e->type,r,x,y+1))y++;
  u16 b[20];memcpy(b,e->row,40);int c=place(b,e->type,r,x,y);return w->shape*(c*w->line+best_next(b,e->next,w));
}
static int step(Env*e,int a){ // returns bit0 = piece locked, bits1.. = rows cleared
  int x=e->x,r=e->rot;e->t++;
  if(a==0)x--;else if(a==1)x++;else if(a==2)r=(r+3)&3;else if(a==3)r=(r+1)&3;
  if(valid(e->row,e->type,r,x,e->y)){e->x=x;e->rot=r;}
  if(e->t%e->grav)return 0;
  if(valid(e->row,e->type,e->rot,e->x,e->y+1)){e->y++;return 0;}
  int c=place(e->row,e->type,e->rot,e->x,e->y);e->lines+=c;e->placed++;
  features(e->row,e->h,e->holes);spawn(e);
  if(!valid(e->row,e->type,0,3,0))e->done=1;
  return 1|c<<1;
}
// The 40 UART bytes sent to the actor (browser or FPGA). Pure game state, no lookahead:
//   0-6  piece one-hot (I O T S Z J L)       7-10 rotation one-hot
//   11-20 piece left column, one-hot          21-30 skyline steps seen FROM the piece:
//         byte 21+i = 128 + 31*clip(height[k+1]-height[k], -4, 4), k=(x+i)%10, right wall = +4
//   31   tallest column (0-20 -> 0-255)       32   piece row (0-19 -> 0-255)
//   33-39 next piece one-hot (I O T S Z J L)
static void uart(const Env*e,u8*o){
  memset(o,0,OBS);o[e->type]=255;o[7+e->rot]=255;o[11+e->x]=255;int top=0;
  for(int i=0;i<10;i++){if(e->h[i]>top)top=e->h[i];
    int k=(e->x+i)%10,d=k==9?4:e->h[k+1]-e->h[k];o[21+i]=128+31*(d>4?4:d<-4?-4:d);}
  o[31]=(u8)floor(255.0*top/20+.5);o[32]=(u8)floor(255.0*e->y/19+.5);o[33+e->next]=255;
}
// Training-time input gains, folded into the first-layer weights on export so the
// FPGA still sees plain byte/255 inputs.
static TL f32 GAIN[OBS];
static void init_gain(void){for(int i=0;i<OBS;i++)GAIN[i]=i>=21&&i<31?4:i==31?2:1;}
static void observe(const Env*e,f32*x){u8 o[OBS];uart(e,o);for(int i=0;i<OBS;i++)x[i]=GAIN[i]*o[i]/255.f;}

// ---------------------------------------------------------------- networks (weights stored [in][out])
#define ML 5
typedef struct{int n,s[ML+1];int np;f32*w,*g,*m,*v;int off[ML],boff[ML];}Net;
static TL u32 R=12345;static f32 uni(void){R^=R<<13;R^=R>>17;R^=R<<5;return (R>>8)*(1.f/16777216);}
static f32 gauss(void){return sqrtf(-2*logf(uni()+1e-9f))*cosf(6.2831853f*uni());}
static void net_init(Net*n,int L,const int*s,f32 last){
  n->n=L;memcpy(n->s,s,sizeof(int)*(L+1));int p=0;
  for(int l=0;l<L;l++){n->off[l]=p;p+=s[l]*s[l+1];n->boff[l]=p;p+=s[l+1];}
  n->np=p;n->w=calloc(p,4);n->g=calloc(p,4);n->m=calloc(p,4);n->v=calloc(p,4);
  for(int l=0;l<L;l++){f32 sd=l==L-1?last/sqrtf(s[l]):sqrtf(2.f/s[l]);for(int i=0;i<s[l]*s[l+1];i++)n->w[n->off[l]+i]=sd*gauss();}
}
typedef struct{f32 a[ML+1][256];}Act;
static f32* fwd(const Net*n,const f32*x,Act*A){
  memcpy(A->a[0],x,4*n->s[0]);
  for(int l=0;l<n->n;l++){int ni=n->s[l],no=n->s[l+1],nz=0,id[256];f32*restrict y=A->a[l+1];const f32*in=A->a[l],*W=n->w+n->off[l];
    memcpy(y,n->w+n->boff[l],4*no);
    for(int i=0;i<ni;i++){id[nz]=i;nz+=in[i]!=0;}
    int k=0;for(;k+4<=nz;k+=4){const f32*restrict w0=W+id[k]*no,*restrict w1=W+id[k+1]*no,*restrict w2=W+id[k+2]*no,*restrict w3=W+id[k+3]*no;
      f32 a=in[id[k]],b=in[id[k+1]],c=in[id[k+2]],d=in[id[k+3]];for(int j=0;j<no;j++)y[j]+=a*w0[j]+b*w1[j]+c*w2[j]+d*w3[j];}
    for(;k<nz;k++){const f32*restrict w=W+id[k]*no;f32 v=in[id[k]];for(int j=0;j<no;j++)y[j]+=v*w[j];}
    if(l<n->n-1)for(int j=0;j<no;j++)y[j]=y[j]>0?y[j]:0;}
  return A->a[n->n];
}
#define G 8 // samples per backward group
static void bwd(Net*n,const Act*A,f32 (*d)[256],int cnt){
  static TL f32 e[G][256];
  for(int l=n->n-1;l>=0;l--){int ni=n->s[l],no=n->s[l+1];
    f32*restrict gb=n->g+n->boff[l];for(int s=0;s<cnt;s++)for(int j=0;j<no;j++)gb[j]+=d[s][j];
    for(int i=0;i<ni;i++){f32*restrict g=n->g+n->off[l]+i*no;const f32*restrict w=n->w+n->off[l]+i*no;int id[G],nz=0;
      for(int s=0;s<cnt;s++){id[nz]=s;nz+=A[s].a[l][i]!=0;e[s][i]=0;}
      int k=0;for(;k+4<=nz;k+=4){const f32*restrict d0=d[id[k]],*restrict d1=d[id[k+1]],*restrict d2=d[id[k+2]],*restrict d3=d[id[k+3]];
        f32 a=A[id[k]].a[l][i],b=A[id[k+1]].a[l][i],c=A[id[k+2]].a[l][i],q=A[id[k+3]].a[l][i];
        for(int j=0;j<no;j++)g[j]+=a*d0[j]+b*d1[j]+c*d2[j]+q*d3[j];}
      for(;k<nz;k++){const f32*restrict d0=d[id[k]];f32 a=A[id[k]].a[l][i];for(int j=0;j<no;j++)g[j]+=a*d0[j];}
      if(l)for(k=0;k<nz;k++){const f32*restrict d0=d[id[k]];f32 s=0;for(int j=0;j<no;j++)s+=w[j]*d0[j];e[id[k]][i]=s;}}
    for(int s=0;s<cnt;s++)memcpy(d[s],e[s],4*ni);}
}
static void adam(Net*n,int cnt,f32 lr,int t){
  double q=0;for(int i=0;i<n->np;i++)q+=(double)n->g[i]*n->g[i];
  f32 no=sqrt(q)/cnt,sc=(no>.5f?.5f/no:1)/cnt,c1=1-powf(.9f,t),c2=1-powf(.999f,t);
  for(int i=0;i<n->np;i++){f32 g=n->g[i]*sc;n->m[i]=.9f*n->m[i]+.1f*g;n->v[i]=.999f*n->v[i]+.001f*g*g;
    n->w[i]-=lr*(n->m[i]/c1)/(sqrtf(n->v[i]/c2)+1e-5f);n->g[i]=0;}
}
static int argmax(const f32*l){int b=0;for(int i=1;i<ACT;i++)if(l[i]>l[b])b=i;return b;}
static void softmax(const f32*l,f32*p){f32 m=l[argmax(l)],s=0;for(int i=0;i<ACT;i++)s+=p[i]=expf(l[i]-m);for(int i=0;i<ACT;i++)p[i]/=s;}

// ---------------------------------------------------------------- PPO
typedef struct{int N,T,epochs,mb;f32 lr,ent,clip,gamma,lambda;Reward w;int gmin,gmax;f32 move;}Cfg;
typedef struct{f32 ret,rows,over,entropy,kl,clipfrac,vloss,steps,pieces,shaping;}Stats;
static TL Env*envs;static TL Net actor,critic;static TL Cfg C;static TL int adam_t;
static TL f32*bx,*blp,*bv,*badv,*bret;static TL u8*ba;static TL int*perm;
static int rgrav(void){return C.gmin+(int)(uni()*(C.gmax-C.gmin+1));}
// Phi(s) = max over placements [ value(placement) - move * (moves + quarter turns still needed) ].
static TL int LOOK2=1; // shaping looks at the current and the previewed piece
static f32 phi(Env*e){
  if(!e->cached){for(int r=0;r<4;r++)for(int x=0;x<10;x++)e->pv[r][x]=valid(e->row,e->type,r,x,0)?(LOOK2?landing2:landing)(e,r,x,0,&C.w):-1e9f;e->cached=1;}
  f32 b=-1e9f;for(int r=0;r<4;r++){int d=(r-e->rot)&3;if(d==3)d=1;for(int x=0;x<=10-PW[e->type][r];x++){f32 v=e->pv[r][x]-C.move*(d+abs(x-e->x));if(v>b)b=v;}}
  return b;
}
static TL f32*brew,*bdisc,adv_mean,adv_std;static TL Stats ST;
static void ppo_alloc(void){
  int B=C.N*C.T;envs=calloc(C.N,sizeof(Env));bx=malloc(4L*OBS*(B+C.N));blp=malloc(4L*B);bv=malloc(4L*B);badv=malloc(4L*B);bret=malloc(4L*B);brew=malloc(4L*B);bdisc=malloc(4L*B);ba=malloc(B);perm=malloc(4L*B);
  for(int i=0;i<C.N;i++)reset(&envs[i],(u32)(uni()*4e9),rgrav());
}

// ================================ REWARD ================================
//   reward  = row*rows + alive*(piece placed) - tall*(tallest column/20)^2 per piece - over*(game over) + shaping
//   shaping = gamma*Phi(next state) - Phi(state)      Phi: see phi() and landing() above
// Textbook shaping also refunds Phi at game over. Here Phi is negative on a messy board, so that
// refund makes dying look profitable while the actor is weak and the critic inaccurate, so it is off by
// default. Once an actor is strong, "polish" turns it on, which optimizes cleared rows more directly.
// gamma applies once per PIECE, not per tick: waiting for a piece to fall costs nothing.
// Takes one game tick. disc returns the discount for the next state (0 after game over).
static f32 reward_step(Env*e,int a,f32*disc){
  f32 before=phi(e);int r=step(e,a),rows=r>>1,placed=r&1;
  f32 game=C.w.line*rows+C.w.alive*placed-C.w.over*e->done,shaping;
  if(placed){int top=0;for(int i=0;i<10;i++)if(e->h[i]>top)top=e->h[i];f32 q=top/20.f;game-=C.w.tall*q*q;} // tall stacks are dangerous
  if(e->done){*disc=0;shaping=C.w.refund?-before:0;}
  else{*disc=placed?C.gamma:1;shaping=*disc*phi(e)-before;}
  ST.rows+=rows;ST.pieces+=placed;ST.over+=e->done;ST.ret+=game;ST.shaping+=shaping;
  if(e->done)reset(e,(u32)(uni()*4e9),rgrav());
  return game+shaping;
}
// ========================================================================

// The network may run on the CPU or the GPU. These two routines are shared by both.
static void collect(int t,int i,const f32*logits,f32 value){ // sample an action, take it, store the result
  int k=t*C.N+i,a=0;f32 p[ACT],u=uni();softmax(logits,p);while(a<ACT-1&&(u-=p[a])>0)a++;
  ba[k]=a;blp[k]=logf(p[a]+1e-10f);bv[k]=value;brew[k]=reward_step(&envs[i],a,&bdisc[k]);
}
static void advantages(int i,f32 next_value){ // generalized advantage estimation for one game
  f32 ga=0;for(int t=C.T-1;t>=0;t--){int k=t*C.N+i;f32 d=brew[k]+bdisc[k]*next_value-bv[k];ga=d+bdisc[k]*C.lambda*ga;badv[k]=ga;bret[k]=ga+bv[k];next_value=bv[k];}
}
static void normalize_advantages(void){
  int B=C.N*C.T;double m=0,q=0;for(int k=0;k<B;k++){m+=badv[k];q+=(double)badv[k]*badv[k];}
  m/=B;adv_mean=m;adv_std=sqrt(q/B-m*m)+1e-6;
}
static Stats ppo_update(f32 lr,f32 ent){f32 clr=lr<1e-4f?3e-4f:lr;
  int N=C.N,T=C.T,B=N*T;Act A;f32 p[ACT];memset(&ST,0,sizeof ST);
  for(int t=0;t<T;t++)for(int i=0;i<N;i++){f32*x=bx+(long)(t*N+i)*OBS,z[ACT];observe(&envs[i],x);
    memcpy(z,fwd(&actor,x,&A),sizeof z);collect(t,i,z,fwd(&critic,x,&A)[0]);}
  for(int i=0;i<N;i++){f32 x[OBS];observe(&envs[i],x);advantages(i,fwd(&critic,x,&A)[0]);}
  normalize_advantages();Stats S=ST;f32 m=adv_mean,sd=adv_std;
  for(int k=0;k<B;k++)perm[k]=k;
  long cnt=0;
  for(int ep=0;ep<C.epochs;ep++){
    for(int i=B-1;i>0;i--){int j=(int)(uni()*(i+1));int z=perm[i];perm[i]=perm[j];perm[j]=z;}
    for(int o=0;o<B;o+=C.mb){int en=o+C.mb<B?o+C.mb:B;
      for(int z0=o;z0<en;z0+=G){static TL Act AA[G],AC[G];static TL f32 da[G][256],dc[G][256];int n8=en-z0<G?en-z0:G;
       for(int s=0;s<n8;s++){int k=perm[z0+s];const f32*x=bx+(long)k*OBS;softmax(fwd(&actor,x,&AA[s]),p);
        f32 lp[ACT],H=0;for(int j=0;j<ACT;j++){lp[j]=logf(p[j]+1e-10f);H-=p[j]*lp[j];}
        f32 ad=(badv[k]-m)/sd,lr_=lp[ba[k]]-blp[k],ra=expf(lr_);
        int on=ad>=0?ra<=1+C.clip:ra>=1-C.clip;f32 co=on?-ad*ra:0;
        for(int j=0;j<ACT;j++)da[s][j]=co*((j==ba[k])-p[j])+ent*p[j]*(lp[j]+H);
        f32 v=fwd(&critic,x,&AC[s])[0],dv=v-bret[k];S.vloss+=dv*dv;dc[s][0]=dv>5?5:dv<-5?-5:dv;
        S.entropy+=H;S.kl+=ra-1-lr_;S.clipfrac+=!on;cnt++;}
       bwd(&actor,AA,da,n8);bwd(&critic,AC,dc,n8);}
      adam_t++;adam(&actor,en-o,lr,adam_t);adam(&critic,en-o,clr,adam_t);}}
  S.entropy/=cnt;S.kl/=cnt;S.clipfrac/=cnt;S.vloss/=cnt;S.steps=B;return S;
}

// ---------------------------------------------------------------- guided phase
// On-policy states labelled with the soft-greedy action of the one-piece lookahead potential.
static int peek(const Env*e,int a,int*x,int*r){*x=e->x;*r=e->rot;int X=*x,Q=*r;if(a==0)X--;else if(a==1)X++;else if(a==2)Q=(Q+3)&3;else if(a==3)Q=(Q+1)&3;
  if(valid(e->row,e->type,Q,X,e->y)){*x=X;*r=Q;return 1;}return 0;}
static TL f32 *gtarget;
static f32 guided_update(f32 lr,f32 tau,f32*acc){
  int N=C.N,T=C.T,B=N*T;Act A;f32 p[ACT];if(!gtarget)gtarget=malloc(4L*B*ACT);
  for(int t=0;t<T;t++)for(int i=0;i<N;i++){Env*e=&envs[i];int k=t*N+i;f32*x=bx+(long)k*OBS,q[ACT];observe(e,x);
    phi(e);int ox=e->x,or_=e->rot;
    for(int a=0;a<ACT;a++){int nx,nr;if(peek(e,a,&nx,&nr)||a==4){e->x=nx;e->rot=nr;q[a]=phi(e)/tau;e->x=ox;e->rot=or_;}else q[a]=-1e9f;}
    softmax(q,gtarget+(long)k*ACT);
    softmax(fwd(&actor,x,&A),p);f32 u=uni();int a=0;while(a<ACT-1&&(u-=p[a])>0)a++;
    if(step(e,a)&&e->done)reset(e,(u32)(uni()*4e9),rgrav());}
  for(int k=0;k<B;k++)perm[k]=k;double L=0,ac=0;
  for(int i=B-1;i>0;i--){int j=(int)(uni()*(i+1));int z=perm[i];perm[i]=perm[j];perm[j]=z;}
  for(int o=0;o<B;o+=C.mb){int en=o+C.mb<B?o+C.mb:B;
    for(int z0=o;z0<en;z0+=G){static TL Act AA[G];static TL f32 da[G][256];int n8=en-z0<G?en-z0:G;
      for(int s=0;s<n8;s++){int k=perm[z0+s];const f32*g=gtarget+(long)k*ACT;f32*l=fwd(&actor,bx+(long)k*OBS,&AA[s]);softmax(l,p);ac+=g[argmax(l)]>=.5f*g[argmax(g)];
        for(int j=0;j<ACT;j++){da[s][j]=p[j]-g[j];L-=g[j]*logf(p[j]+1e-10f);}}
      bwd(&actor,AA,da,n8);}
    adam_t++;adam(&actor,en-o,lr,adam_t);}
  *acc=ac/B;return L/B;
}

// Browser build of the same trainer (runs in a Web Worker).
// python -m ziglang cc -target wasm32-wasi -mexec-model=reactor -O3 -ffast-math -msimd128 wasm.c -o core.wasm
#include "core.c"
#define X(n) __attribute__((export_name(#n)))
static f32 out[16],cfg[16],tmp[300000];static int hid[ML];
X(cfg) f32*x_cfg(void){return cfg;}      // lr, ent, gamma, row, over, height, hole, bump, shape, move, gravity max, alive, refund
X(hid) int*x_hid(void){return hid;}
X(out) f32*x_out(void){return out;}
X(tmp) f32*x_tmp(void){return tmp;}
static void apply(void){C.gamma=cfg[2];C.w=(Reward){cfg[3],cfg[6],cfg[5],cfg[7],cfg[4],cfg[8],cfg[11],(int)cfg[12]};C.move=cfg[9];C.gmin=1;C.gmax=(int)cfg[10];
  if(envs)for(int i=0;i<C.N;i++)envs[i].cached=0;}
X(init) void x_init(u32 seed,int layers){ // hid[] = hidden sizes
  init_shapes();init_gain();R=seed|1;C.clip=.2;C.lambda=.95;apply();
  int s[ML+1]={OBS};for(int i=0;i<layers;i++)s[i+1]=hid[i];s[layers+1]=ACT;net_init(&actor,layers+1,s,.01);
  int c[4]={OBS,64,64,1};net_init(&critic,3,c,1);ppo_alloc();}
// Exchange weights in [out][in] order with input gains folded in (the exported format).
static int xfer(Net*n,int load){int q=0;
  for(int l=0;l<n->n;l++){int ni=n->s[l],no=n->s[l+1];f32*w=n->w+n->off[l],*b=n->w+n->boff[l];
    for(int j=0;j<no;j++)for(int i=0;i<ni;i++,q++){f32 g=l?1:GAIN[i];if(load)w[i*no+j]=tmp[q]/g;else tmp[q]=w[i*no+j]*g;}
    for(int j=0;j<no;j++,q++){if(load)b[j]=tmp[q];else tmp[q]=b[j];}}
  return q;}
X(transfer) int x_transfer(int which,int load){return xfer(which?&critic:&actor,load);}
X(guided) void x_guided(f32 lr){apply();f32 a;out[0]=guided_update(lr,.015f,&a);out[1]=a;out[2]=C.N*C.T;}
X(ppo) void x_ppo(f32 actor_scale){apply();Stats s=ppo_update(cfg[0]*actor_scale,cfg[1]);
  f32 v[]={s.ret,s.rows,s.over,s.entropy,s.kl,s.clipfrac,s.vloss,s.steps,s.pieces,s.shaping};memcpy(out,v,sizeof v);}
// Greedy games; same seeds and rules as game.js evaluate().
X(play) void x_play(u32 seed,int maxp,int grav){Env e;static Act A;f32 x[OBS];reset(&e,seed,grav);
  while(!e.done&&e.placed<maxp){observe(&e,x);step(&e,argmax(fwd(&actor,x,&A)));}
  out[0]=e.lines;out[1]=e.placed;out[2]=e.done;out[3]=e.t;}
// ---- GPU mode: games, reward and advantages run here; the network runs in gpu.js.
static f32*meta;
X(size) void x_size(int games,int ticks,int batch,int epochs){C.N=games;C.T=ticks;C.mb=batch;C.epochs=epochs;}           // before init
X(gain) f32*x_gain(void){return GAIN;}
X(vec_obs) f32*x_vec_obs(int t){f32*x=bx+(long)t*C.N*OBS;for(int i=0;i<C.N;i++)observe(&envs[i],x+i*OBS);return x;}
X(vec_begin) void x_vec_begin(void){apply();memset(&ST,0,sizeof ST);}
X(vec_act) void x_vec_act(int t){for(int i=0;i<C.N;i++)collect(t,i,tmp+i*6,tmp[i*6+5]);} // tmp: 5 logits + value per game
X(vec_finish) f32*x_vec_finish(void){int B=C.N*C.T;if(!meta)meta=malloc(16L*B);
  for(int i=0;i<C.N;i++)advantages(i,tmp[i*6+5]);normalize_advantages();
  for(int k=0;k<B;k++){meta[k*4]=ba[k];meta[k*4+1]=blp[k];meta[k*4+2]=(badv[k]-adv_mean)/adv_std;meta[k*4+3]=bret[k];}
  f32 v[]={ST.ret,ST.rows,ST.over,B,ST.pieces,ST.shaping};memcpy(out,v,sizeof v);return meta;}
// ---- All-cores mode: each worker trains on its own games; parallel.js averages weights and Adam moments.
X(params) int x_params(int which){return (which?&critic:&actor)->np;}
X(state) f32*x_state(int which,int k){Net*n=which?&critic:&actor;return k==0?n->w:k==1?n->m:n->v;}

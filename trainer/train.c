// Native trainer. Uses all fast cores.
//   cc -O3 -ffast-math train.c -lm -lpthread -o train           (Mac or Linux; add -march=native on Intel/AMD)
//   ./train --out a.json --hidden 64,64 --ppo 300 --entropy .01              RL from scratch on all fast cores
//   ./train --out b.json --hidden 64,64 --ppo 200 --init a.json --polish 1   polish a strong actor
//   Add --threads 12 to choose the number of cores, --guided 40 for the optional supervised warm-up.
// Phase 1 "guided": the actor plays; each visited state is labelled with the best one-piece-lookahead move.
// Phase 2 "PPO":    reinforcement learning only. No labels, no lookahead at play time.
#include <stdio.h>
#include <time.h>
#include "core.c"
typedef struct{double rows,pieces;int clear,alive,min;}Ev;
// Development seeds only. The published benchmark uses different seeds (benchmark.mjs).
static Ev evaluate(int n,int maxp){
  Ev r={0};r.min=1<<30;Act A;f32 x[OBS];
  for(int i=0;i<n;i++){Env e;reset(&e,7831091u+i*3127u,5);
    while(!e.done&&e.placed<maxp){observe(&e,x);step(&e,argmax(fwd(&actor,x,&A)));}
    r.rows+=e.lines;r.pieces+=e.placed;r.clear+=e.lines>0;r.alive+=!e.done;if(e.lines<r.min)r.min=e.lines;}
  r.rows/=n;r.pieces/=n;return r;
}
static void save(const char*f,const char*meta){ // weights as [out][in], input gains folded in
  FILE*o=fopen(f,"w");if(!o){perror(f);exit(1);}
  Net*nets[2]={&actor,&critic};fprintf(o,"{\"format\":\"fpga-tetris-v20\",%s",meta);
  for(int q=0;q<2;q++){Net*n=nets[q];fprintf(o,",\"%s\":{\"architecture\":[",q?"critic":"actor");
    for(int l=0;l<=n->n;l++)fprintf(o,"%s%d",l?",":"",n->s[l]);
    fprintf(o,"],\"weights\":[");
    for(int l=0;l<n->n;l++){int ni=n->s[l],no=n->s[l+1];fprintf(o,"%s[",l?",":"");
      for(int j=0;j<no;j++)for(int i=0;i<ni;i++)fprintf(o,"%s%.6g",i+j?",":"",n->w[n->off[l]+i*no+j]*(l?1:GAIN[i]));fprintf(o,"]");}
    fprintf(o,"],\"biases\":[");
    for(int l=0;l<n->n;l++){fprintf(o,"%s[",l?",":"");for(int j=0;j<n->s[l+1];j++)fprintf(o,"%s%.6g",j?",":"",n->w[n->boff[l]+j]);fprintf(o,"]");}
    fprintf(o,"]}");}
  fprintf(o,"}\n");fclose(o);
}
// V18/V19 checkpoints have 33 inputs: the 7 next-piece weights start at zero, so they play as before.
static void load(const char*f){ // continue from a checkpoint written by this program or the browser
  FILE*o=fopen(f,"rb");if(!o){perror(f);exit(1);}fseek(o,0,SEEK_END);long z=ftell(o);rewind(o);char*b=calloc(z+1,1);if(fread(b,1,z,o)!=(size_t)z)exit(1);fclose(o);
  Net*nets[2]={&actor,&critic};
  for(int q=0;q<2;q++){Net*n=nets[q];char*p=strstr(b,q?"\"critic\":{":"\"actor\":{");if(!p){if(q)break;fprintf(stderr,"No actor in %s\n",f);exit(1);}
    #define NUM(var) f32 var;while(*p&&!strchr("-0123456789",*p))p++;var=strtof(p,&p)
    p=strstr(p,"\"architecture\"");int inputs=OBS;for(int l=0;l<=n->n;l++){NUM(a);if(!l&&(int)a==33)inputs=33;else if((int)a!=n->s[l]){fprintf(stderr,"--hidden does not match %s\n",f);exit(1);}}
    p=strstr(p,"\"weights\"");for(int l=0;l<n->n;l++){int ni=n->s[l],no=n->s[l+1];for(int j=0;j<no;j++)for(int i=0;i<ni;i++){if(!l&&i>=inputs){n->w[n->off[l]+i*no+j]=0;continue;}NUM(w);n->w[n->off[l]+i*no+j]=w/(l?1:GAIN[i]);}}
    p=strstr(p,"\"biases\"");for(int l=0;l<n->n;l++)for(int j=0;j<n->s[l+1];j++){NUM(w);n->w[n->boff[l]+j]=w;}}
  free(b);
}
// ---- One thread per core. Every thread plays its own games and runs its own PPO update;
// then all threads average their weights and Adam moments and continue from the same point.
#include <pthread.h>
#include <unistd.h>
static int K=1,waiting,phase_no;static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER;static pthread_cond_t cv=PTHREAD_COND_INITIALIZER;
static void barrier(void){pthread_mutex_lock(&mu);int p=phase_no;if(++waiting==K){waiting=0;phase_no++;pthread_cond_broadcast(&cv);}else while(p==phase_no)pthread_cond_wait(&cv,&mu);pthread_mutex_unlock(&mu);}
static struct{int kind;f32 lr,ent;}job;enum{GUIDED,PPO,QUIT};       // written by thread 0 between barriers
static f32*sum,g_loss,g_acc;static Stats total;
static struct{Cfg c;int layers,sizes[ML+1],seed;const char*init;}setup;
static void setup_thread(int id){
  C=setup.c;init_shapes();init_gain();R=setup.seed*2654435761u+1; // same first weights on every thread
  net_init(&actor,setup.layers,setup.sizes,.01);int cs[4]={OBS,64,64,1};net_init(&critic,3,cs,1);if(setup.init)load(setup.init);
  R=(setup.seed*2654435761u+1)^(id*0x9E3779B9u);if(!R)R=1;ppo_alloc();                 // different games on every thread
}
static void work(void){
  Stats S={0};f32 acc=0,loss=0;
  if(job.kind==GUIDED)loss=guided_update(job.lr,.015f,&acc);else S=ppo_update(job.lr,job.ent);
  f32*part[6]={actor.w,actor.m,actor.v,critic.w,critic.m,critic.v};
  pthread_mutex_lock(&mu);int q=0;
  for(int p=0;p<6;p++){int n=p<3?actor.np:critic.np;for(int i=0;i<n;i++)sum[q++]+=part[p][i];}
  f32*a=(f32*)&total,*b=(f32*)&S;for(size_t i=0;i<sizeof(Stats)/4;i++)a[i]+=b[i];g_loss+=loss/K;g_acc+=acc/K;
  pthread_mutex_unlock(&mu);barrier();q=0;
  for(int p=0;p<6;p++){int n=p<3?actor.np:critic.np;for(int i=0;i<n;i++)part[p][i]=sum[q++]/K;}
  barrier();
}
static void*worker(void*id){setup_thread((int)(intptr_t)id);for(;;){barrier();if(job.kind==QUIT)return NULL;work();}}
static void update(int kind,f32 lr,f32 ent){
  memset(sum,0,3L*4*(actor.np+critic.np));memset(&total,0,sizeof total);g_loss=g_acc=0;
  job.kind=kind;job.lr=lr;job.ent=ent;barrier();work();total.entropy/=K;total.kl/=K;
}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int c,char**v){
  const char*out="actor.json",*hidden="64,64",*init=NULL;double guided=0,ppo=100,lr=0,ent=.005;int seed=1;
  int cores=sysconf(_SC_NPROCESSORS_ONLN);K=cores>8?cores-4:cores;         // leaves the slower efficiency cores free on a Mac
  C=(Cfg){.N=128,.clip=.2,.gamma=.985,.lambda=.95,.move=.05,.gmin=1,.gmax=2};
  C.w=(Reward){.line=1,.hole=2,.height=.2,.bump=.4,.over=10,.shape=.3,.alive=.5};
  for(int i=1;i<c;i+=2){const char*k=v[i],*a=i+1<c?v[i+1]:NULL;if(!a){fprintf(stderr,"Missing value for %s\n",k);return 1;}
    #define OPT(n,x) else if(!strcmp(k,n)){x}
    if(!strcmp(k,"--out"))out=a;OPT("--hidden",hidden=a;)OPT("--guided",guided=atof(a);)OPT("--ppo",ppo=atof(a);)OPT("--lr",lr=atof(a);)
    OPT("--entropy",ent=atof(a);)OPT("--gamma",C.gamma=atof(a);)OPT("--lambda",C.lambda=atof(a);)OPT("--seed",seed=atoi(a);)OPT("--gravity-max",C.gmax=atoi(a);)
    OPT("--row",C.w.line=atof(a);)OPT("--hole",C.w.hole=atof(a);)OPT("--height",C.w.height=atof(a);)OPT("--bump",C.w.bump=atof(a);)OPT("--over",C.w.over=atof(a);)OPT("--alive",C.w.alive=atof(a);)OPT("--threads",K=atoi(a);)OPT("--envs",C.N=atoi(a);)OPT("--steps",C.T=atoi(a);)OPT("--batch",C.mb=atoi(a);)OPT("--epochs",C.epochs=atoi(a);)OPT("--init",init=a;)OPT("--polish",if(atoi(a)){C.w.alive=0;C.w.over=2;C.w.refund=1;lr=3e-4;ent=.003;})OPT("--tall",C.w.tall=atof(a);)OPT("--refund",C.w.refund=atoi(a);)OPT("--move",C.move=atof(a);)
    else{fprintf(stderr,"Unknown option %s\n",k);return 1;}}
  if(!C.T)C.T=K>=4?32:64;if(!C.mb)C.mb=K>=4?128:512;if(!C.epochs)C.epochs=K>=4?4:3;if(!lr)lr=(K>=4?2:1)*(init||guided>0?5e-4:K>=4?1.5e-3:1e-3);
  if(K<1||K>256){fprintf(stderr,"Use 1-256 threads\n");return 1;}
  int s[ML+1]={OBS},L=1;char hb[64];snprintf(hb,64,"%s",hidden);
  for(char*t=strtok(hb,",");t;t=strtok(NULL,",")){int n=atoi(t);if(n<2||n>256||L>=ML){fprintf(stderr,"Use 1-4 hidden layers of 2-256\n");return 1;}s[L++]=n;}
  s[L]=ACT;setup.c=C;setup.layers=L;memcpy(setup.sizes,s,sizeof s);setup.seed=seed;setup.init=init;
  setup_thread(0);sum=malloc(3L*4*(actor.np+critic.np));pthread_t id[256];
  for(int i=1;i<K;i++)if(pthread_create(&id[i],NULL,worker,(void*)(intptr_t)i)){perror("thread");return 1;}
  printf("%d threads, actor %d parameters, critic %d parameters\n",K,actor.np,critic.np);
  int B=C.N*C.T*K;double t0=now(),best=-1;char meta[600];
  #define SECS (now()-t0)
  int gn=guided*1e6/B;
  for(int i=0;i<gn;i++){f32 k=1-(f32)i/gn;update(GUIDED,2e-3f*(k>.1f?k:.1f),0);
    if(i%(gn/8+1)==0||i==gn-1){Ev a=evaluate(40,80);printf("guided %6.1fM %5.0fs loss %.3f agree %.2f | rows/80 pieces %.2f\n",(i+1.)*B/1e6,SECS,g_loss,g_acc,a.rows);fflush(stdout);}}
  int un=ppo*1e6/B;double t1=now();double rows=0,pcs=0;Stats S;
  snprintf(meta,600,"\"updates\":0,\"guidedActions\":%.0f,\"trainingActions\":0",(double)gn*B);save(out,meta);
  for(int u=0;u<un;u++){f32 k=1-(f32)u/un;
    // The first 30 updates train only the critic, so PPO does not wreck a guided actor.
    update(PPO,lr*(k>.05f?k:.05f)*((gn||init)&&u<(1<<19)/B+1?1e-6f:1),ent*(k>.1f?k:.1f));S=total;rows+=S.rows;pcs+=S.pieces;
    if(u%(un/30+1)==0||u==un-1){Ev a=evaluate(40,80),b=evaluate(100,1000);
      printf("ppo %6.1fM %5.0fs %4.0fk/s explore rows/piece %.3f | rows/80 pieces %.2f survived %d/40 | 1000-piece games: rows %.1f min %d | entropy %.2f kl %.4f\n",(u+1.)*B/1e6,SECS,(u+1.)*B/1e3/(now()-t1),rows/pcs,a.rows,a.alive,b.rows,b.min,S.entropy,S.kl);fflush(stdout);rows=pcs=0;
      if(b.rows>best){best=b.rows;snprintf(meta,600,"\"updates\":%d,\"guidedActions\":%.0f,\"trainingActions\":%.0f,\"config\":{\"lr\":%g,\"entropy\":%g,\"gammaPerPiece\":%g,\"lambda\":%g,\"seed\":%d}",u+1,(double)gn*B,(u+1.)*B,lr,ent,C.gamma,C.lambda,seed);save(out,meta);}}}
  if(K>1){job.kind=QUIT;barrier();for(int i=1;i<K;i++)pthread_join(id[i],NULL);}
}

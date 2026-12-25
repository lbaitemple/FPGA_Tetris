// Native trainer (about 5x faster than the browser).
//   gcc -O3 -march=native -ffast-math train.c -lm -o train
//   ./train --out a.json --hidden 64,64 --guided 40 --ppo 130                      warm-up, then PPO
//   ./train --out b.json --hidden 64,64 --guided 0 --ppo 80 --init a.json --polish 1   polish a strong actor
//   ./train --out c.json --hidden 64,64 --guided 0 --ppo 60 --lr 1e-3 --entropy .01     PPO from scratch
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
  Net*nets[2]={&actor,&critic};fprintf(o,"{\"format\":\"fpga-tetris-v18\",%s",meta);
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
static void load(const char*f){ // continue from a checkpoint written by this program or the browser
  FILE*o=fopen(f,"rb");if(!o){perror(f);exit(1);}fseek(o,0,SEEK_END);long z=ftell(o);rewind(o);char*b=calloc(z+1,1);if(fread(b,1,z,o)!=(size_t)z)exit(1);fclose(o);
  Net*nets[2]={&actor,&critic};
  for(int q=0;q<2;q++){Net*n=nets[q];char*p=strstr(b,q?"\"critic\":{":"\"actor\":{");if(!p){if(q)break;fprintf(stderr,"No actor in %s\n",f);exit(1);}
    #define NUM(var) f32 var;while(*p&&!strchr("-0123456789",*p))p++;var=strtof(p,&p)
    p=strstr(p,"\"architecture\"");for(int l=0;l<=n->n;l++){NUM(a);if((int)a!=n->s[l]){fprintf(stderr,"--hidden does not match %s\n",f);exit(1);}}
    p=strstr(p,"\"weights\"");for(int l=0;l<n->n;l++){int ni=n->s[l],no=n->s[l+1];for(int j=0;j<no;j++)for(int i=0;i<ni;i++){NUM(w);n->w[n->off[l]+i*no+j]=w/(l?1:GAIN[i]);}}
    p=strstr(p,"\"biases\"");for(int l=0;l<n->n;l++)for(int j=0;j<n->s[l+1];j++){NUM(w);n->w[n->boff[l]+j]=w;}}
  free(b);
}
int main(int c,char**v){
  const char*out="actor.json",*hidden="64,64",*init=NULL;double guided=50,ppo=200,lr=5e-4,ent=.005;int seed=1;
  C=(Cfg){.N=256,.T=64,.epochs=3,.mb=1024,.clip=.2,.gamma=.985,.lambda=.95,.move=.05,.gmin=1,.gmax=2};
  C.w=(Reward){.line=1,.hole=2,.height=.2,.bump=.4,.over=10,.shape=.3,.alive=.5};
  for(int i=1;i<c;i+=2){const char*k=v[i],*a=i+1<c?v[i+1]:NULL;if(!a){fprintf(stderr,"Missing value for %s\n",k);return 1;}
    #define OPT(n,x) else if(!strcmp(k,n))x
    if(!strcmp(k,"--out"))out=a;OPT("--hidden",hidden=a;)OPT("--guided",guided=atof(a);)OPT("--ppo",ppo=atof(a);)OPT("--lr",lr=atof(a);)
    OPT("--entropy",ent=atof(a);)OPT("--gamma",C.gamma=atof(a);)OPT("--lambda",C.lambda=atof(a);)OPT("--seed",seed=atoi(a);)OPT("--gravity-max",C.gmax=atoi(a);)
    OPT("--row",C.w.line=atof(a);)OPT("--hole",C.w.hole=atof(a);)OPT("--height",C.w.height=atof(a);)OPT("--bump",C.w.bump=atof(a);)OPT("--over",C.w.over=atof(a);)OPT("--alive",C.w.alive=atof(a);)OPT("--init",init=a;)OPT("--polish",if(atoi(a)){C.w.alive=0;C.w.over=2;C.w.refund=1;lr=3e-4;ent=.003;})OPT("--move",C.move=atof(a);)
    else{fprintf(stderr,"Unknown option %s\n",k);return 1;}}
  init_shapes();init_gain();R=seed*2654435761u+1;
  int s[ML+1]={OBS},L=1;char hb[64];snprintf(hb,64,"%s",hidden);
  for(char*t=strtok(hb,",");t;t=strtok(NULL,",")){int n=atoi(t);if(n<2||n>256||L>=ML){fprintf(stderr,"Use 1-4 hidden layers of 2-256\n");return 1;}s[L++]=n;}
  s[L]=ACT;net_init(&actor,L,s,.01);int cs[4]={OBS,64,64,1};net_init(&critic,3,cs,1);if(init)load(init);ppo_alloc();
  int B=C.N*C.T;double t0=clock(),best=-1;char meta[600];
  #define SECS ((clock()-t0)/CLOCKS_PER_SEC)
  int gn=guided*1e6/B;
  for(int i=0;i<gn;i++){f32 k=1-(f32)i/gn,acc,l=guided_update(2e-3f*(k>.1f?k:.1f),.015f,&acc);
    if(i%(gn/8+1)==0||i==gn-1){Ev a=evaluate(40,80);printf("guided %6.1fM %5.0fs loss %.3f agree %.2f | rows/80 pieces %.2f\n",(i+1.)*B/1e6,SECS,l,acc,a.rows);fflush(stdout);}}
  int un=ppo*1e6/B;double rows=0,pcs=0;Stats S;
  snprintf(meta,600,"\"updates\":0,\"guidedActions\":%.0f,\"trainingActions\":0",(double)gn*B);save(out,meta);
  for(int u=0;u<un;u++){f32 k=1-(f32)u/un;
    // The first 30 updates train only the critic, so PPO does not wreck a guided actor.
    S=ppo_update(lr*(k>.05f?k:.05f)*((gn||init)&&u<30?1e-6f:1),ent*(k>.1f?k:.1f));rows+=S.rows;pcs+=S.pieces;
    if(u%(un/30+1)==0||u==un-1){Ev a=evaluate(40,80),b=evaluate(100,1000);
      printf("ppo %6.1fM %5.0fs explore rows/piece %.3f | rows/80 pieces %.2f survived %d/40 | 1000-piece games: rows %.1f min %d | entropy %.2f kl %.4f\n",(u+1.)*B/1e6,SECS,rows/pcs,a.rows,a.alive,b.rows,b.min,S.entropy,S.kl);fflush(stdout);rows=pcs=0;
      if(b.rows>best){best=b.rows;snprintf(meta,600,"\"updates\":%d,\"guidedActions\":%.0f,\"trainingActions\":%.0f,\"config\":{\"lr\":%g,\"entropy\":%g,\"gammaPerPiece\":%g,\"lambda\":%g,\"seed\":%d}",u+1,(double)gn*B,(u+1.)*B,lr,ent,C.gamma,C.lambda,seed);save(out,meta);}}}
}

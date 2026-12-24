export class Net {
 constructor(d,h,a){this.d=d;this.h=h;this.a=a;this.layers=[d,...(Array.isArray(h)?h:[h,h]),a+1];this.W=[];this.B=[];for(let l=0;l<this.layers.length-1;l++){let n=this.layers[l]*this.layers[l+1];this.W.push(Array.from({length:n},()=> (Math.random()-.5)*Math.sqrt(8/this.layers[l])));this.B.push(Array(this.layers[l+1]).fill(0))}}
 forward(x){let acts=[x],pre=[];for(let l=0;l<this.layers.length-1;l++){let y=this.B[l].map((b,j)=>{let s=b;for(let i=0;i<acts[l].length;i++)s+=acts[l][i]*this.W[l][j*acts[l].length+i];return s});pre.push(y);acts.push(l===this.layers.length-2?y:y.map(v=>Math.max(0,v)))}let logits=acts.at(-1).slice(0,this.a),m=Math.max(...logits),e=logits.map(v=>Math.exp(v-m)),sum=e.reduce((a,b)=>a+b,0);return {acts,pre,p:e.map(v=>v/sum),v:acts.at(-1)[this.a]}}
 act(x){let z=this.forward(x),r=Math.random(),a=z.p.length-1;for(let i=0;i<z.p.length;i++){r-=z.p[i];if(r<=0){a=i;break}}return {a,logp:Math.log(Math.max(1e-9,z.p[a])),v:z.v}}
 greedy(x){let p=this.forward(x).p;return p.indexOf(Math.max(...p))}
 // Accumulate gradient into a minibatch buffer; hidden trunk is shared.
 zeroGrad(){return {dw:this.W.map(w=>Array(w.length).fill(0)),db:this.B.map(b=>Array(b.length).fill(0))}}
 accumulate(z,dout,g){let delta=dout;for(let l=this.layers.length-2;l>=0;l--){
   let input=z.acts[l];for(let j=0;j<delta.length;j++){g.db[l][j]+=delta[j];const offset=j*input.length;for(let i=0;i<input.length;i++)g.dw[l][offset+i]+=delta[j]*input[i]}
   if(l){let nd=Array(input.length).fill(0);for(let j=0;j<delta.length;j++){const offset=j*nd.length;for(let i=0;i<nd.length;i++)nd[i]+=this.W[l][offset+i]*delta[j]}for(let i=0;i<nd.length;i++)if(z.pre[l-1][i]<=0)nd[i]=0;delta=nd}
 }}
 gradient(x,dout){const g=this.zeroGrad();this.accumulate(this.forward(x),dout,g);return g}
 resetOptimizer(){this.opt=null}
 optimizerState(){return this.opt?JSON.parse(JSON.stringify(this.opt)):null}
 restoreOptimizer(o){
   if(o==null){this.resetOptimizer();return}
   if(!Number.isInteger(o.t)||o.t<0)throw Error('Invalid optimizer step');
   for(const k of ['m','v'])for(const [p,s] of [['dw',this.W],['db',this.B]]){
     if(!Array.isArray(o[k]?.[p])||o[k][p].length!==s.length||!o[k][p].every((a,i)=>Array.isArray(a)&&a.length===s[i].length&&a.every(v=>Number.isFinite(v)&&(k!=='v'||v>=0))))throw Error('Invalid optimizer moments')
   }
   this.opt=JSON.parse(JSON.stringify(o))
 }
 adam(g,count,lr,heightGain=1){
   if(!this.opt)this.opt={t:0,m:this.zeroGrad(),v:this.zeroGrad()};
   let sq=0;for(const p of ['dw','db'])for(const a of g[p])for(const v of a)sq+=(v/count)**2;
   if(!Number.isFinite(sq))throw Error('Non-finite training gradient');
   const scale=Math.min(1,1/(Math.sqrt(sq)+1e-12))/count,o=this.opt,t=++o.t,b1=.9,b2=.999,c1=1-b1**t,c2=1-b2**t;
   for(const [p,params] of [['dw',this.W],['db',this.B]])for(let l=0;l<params.length;l++)for(let j=0;j<params[l].length;j++){
     const d=g[p][l][j]*scale;
     const m=o.m[p][l][j]=b1*o.m[p][l][j]+(1-b1)*d;
     const v=o.v[p][l][j]=b2*o.v[p][l][j]+(1-b2)*d*d;
     const gain=p==="dw"&&l===0&&this.d===33&&j%33>=13&&j%33<23?heightGain:1;
     params[l][j]-=gain*lr*(m/c1)/(Math.sqrt(v/c2)+1e-8);
   }
 }
 update(batch,epochs=4,lr=.0007,entropy=.02,minibatch=64,demonstrations=null,demoCoef=0,heightGain=1){
   if(!batch.length)throw Error('Empty PPO rollout');
   const adv=batch.map(t=>t.adv),mean=adv.reduce((a,b)=>a+b,0)/adv.length,sd=Math.sqrt(adv.reduce((a,b)=>a+(b-mean)**2,0)/adv.length+1e-8);
   const index=Array.from({length:batch.length},(_,i)=>i);let entropySum=0,klSum=0,clips=0,samples=0;
   for(let ep=0;ep<epochs;ep++){
     // Fisher-Yates gives one pass over every sample per epoch, unlike resampling.
     for(let i=index.length-1;i>0;i--){let j=Math.floor(Math.random()*(i+1));[index[i],index[j]]=[index[j],index[i]]}
     for(let offset=0;offset<index.length;offset+=minibatch){
       const g=this.zeroGrad(),end=Math.min(index.length,offset+minibatch);
       for(let k=offset;k<end;k++){
         const t=batch[index[k]],z=this.forward(t.x),logp=Math.log(Math.max(1e-12,z.p[t.a])),logRatio=Math.max(-20,Math.min(20,logp-t.logp)),ratio=Math.exp(logRatio),A=(t.adv-mean)/sd;
         const active=A>=0?ratio<=1.2:ratio>=.8,coef=active?-A*ratio:0,probs=z.p,logs=probs.map(p=>Math.log(Math.max(1e-12,p))),meanLog=probs.reduce((s,p,j)=>s+p*logs[j],0);
         const dout=Array(this.a+1).fill(0);
         for(let j=0;j<this.a;j++)dout[j]=coef*((j===t.a?1:0)-probs[j])+entropy*probs[j]*(logs[j]-meanLog);
         // Huber value loss prevents an unusually large terminal reward from dominating the shared trunk.
         dout[this.a]=.5*Math.max(-5,Math.min(5,z.v-t.ret));
         this.accumulate(z,dout,g);
         if(demoCoef>0&&demonstrations?.length){
           const d=demonstrations[Math.floor(Math.random()*demonstrations.length)],tch=this.forward(d.x);
           const grad=tch.p.map((p,j)=>demoCoef*(p-(j===d.a?1:0)));grad.push(0);
           this.accumulate(tch,grad,g)
         }
         entropySum-=meanLog;klSum+=ratio-1-logRatio;clips+=Math.abs(ratio-1)>.2?1:0;samples++;
       }
       this.adam(g,end-offset,lr,heightGain)
     }
   }
   return {entropy:entropySum/samples,kl:klSum/samples,clipFraction:clips/samples}
 }
 toJSON(){return {architecture:this.layers.slice(),weights:this.W.map(a=>a.slice()),biases:this.B.map(a=>a.slice()),actionCount:this.a}}
 load(o){if(JSON.stringify(o.architecture)!==JSON.stringify(this.layers))throw Error('Architecture mismatch');this.W=o.weights.map(w=>w.slice());this.B=o.biases.map(b=>b.slice());this.resetOptimizer()}
}
export function gae(traj,gamma=.99,lambda=.95,bootstrap=0){let ga=0,next=bootstrap;for(let i=traj.length-1;i>=0;i--){let t=traj[i],nonterminal=t.done?0:1,delta=t.r+gamma*next*nonterminal-t.v;ga=delta+gamma*lambda*nonterminal*ga;t.adv=ga;t.ret=ga+t.v;next=t.v}return traj}
export function exportQ(net){let p=net.toJSON();return {format:'signed Q8.8',architecture:[...p.architecture.slice(0,-1),net.a],weights:p.weights.map((w,i)=>(i===p.weights.length-1?w.slice(0,net.a*p.architecture.at(-2)):w).map(v=>Math.max(-32768,Math.min(32767,Math.round(v*256))))),biases:p.biases.map((w,i)=>(i===p.biases.length-1?w.slice(0,net.a):w).map(v=>Math.max(-32768,Math.min(32767,Math.round(v*256))))),note:'Input features must be reproduced identically on FPGA. RTL implementation is not included.'}}

// Same signed Q8.8 arithmetic originally documented for FPGA export. This
// is a browser-side reference simulation, not a measurement of FPGA RTL.
export function quantizedActor(net){
  const q=exportQ(net);
  return {greedy(x){
    let a=x.map(v=>Math.round(v*256));
    for(let l=0;l<q.weights.length;l++){
      const ni=a.length,no=q.architecture[l+1],b=[];
      for(let j=0;j<no;j++){
        let sum=q.biases[l][j]*256;
        for(let i=0;i<ni;i++)sum+=q.weights[l][j*ni+i]*a[i];
        let v=Math.floor(sum/256);if(l<q.weights.length-1)v=Math.max(0,v);
        b.push(Math.max(-32768,Math.min(32767,v)))
      }
      a=b;
    }
    return a.indexOf(Math.max(...a))
  }};
}
export function actorQuantizationInfo(net){
  const p=net.toJSON(),w=p.weights.flatMap((a,i)=>i===p.weights.length-1?a.slice(0,net.a*net.layers.at(-2)):a),b=p.biases.flatMap((a,i)=>i===p.biases.length-1?a.slice(0,net.a):a);
  const all=[...w,...b];return {clipped:all.filter(v=>v<-128||v>32767/256).length,maxAbs:Math.max(...all.map(Math.abs)),parameters:all.length}
}
// Positive temperature rescale of the actor head, leaving greedy argmax
// unchanged in float arithmetic and leaving the critic unchanged.
export function temperActor(net,maxOutputWeight=24){
  const l=net.W.length-1,n=net.a*net.layers.at(-2);
  const factor=Math.min(1,maxOutputWeight/Math.max(1e-12,...net.W[l].slice(0,n).map(Math.abs),...net.B[l].slice(0,net.a).map(Math.abs)));
  if(factor<1){for(let i=0;i<n;i++)net.W[l][i]*=factor;for(let i=0;i<net.a;i++)net.B[l][i]*=factor;net.resetOptimizer()}return factor;
}

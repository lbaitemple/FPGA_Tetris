// Training session around the WebAssembly core. Runs in a Web Worker (or Node for tests).
export const DEFAULTS={lr:5e-4,entropy:.005,gamma:.985,row:1,alive:.5,over:10,height:.2,hole:2,bump:.4,shape:.3,move:.05,gravityMax:2,refund:0};
// For an actor that already survives: textbook potential-based shaping, aimed directly at cleared rows.
export const POLISH={alive:0,over:2,refund:1,lr:3e-4,entropy:.003};
export const DEV_GAMES=20;
export class Session{
  static async create(bytes,{hidden,net=null,critic=null,seed=1,config={},games=128,ticks=64,batch=512,epochs=3}){
    const s=new Session(),{instance}=await WebAssembly.instantiate(bytes,{wasi_snapshot_preview1:new Proxy({},{get:()=>()=>0})});
    s.x=instance.exports;s.x._initialize?.();s.architecture=[40,...hidden,5];s.configure(config);s.games=games;s.ticks=ticks;s.x.size(games,ticks,batch,epochs);
    new Int32Array(s.x.memory.buffer,s.x.hid(),hidden.length).set(hidden);s.x.init(seed>>>0,hidden.length);
    if(net)s.write(0,net);if(critic)s.write(1,critic);
    return s;
  }
  configure(c){const v=this.config={...DEFAULTS,...c};new Float32Array(this.x.memory.buffer,this.x.cfg(),13).set([v.lr,v.entropy,v.gamma,v.row,v.over,v.height,v.hole,v.bump,v.shape,v.move,v.gravityMax,v.alive,v.refund])}
  gain(){return Array.from(new Float32Array(this.x.memory.buffer,this.x.gain(),40))}
  out(n){return Array.from(new Float32Array(this.x.memory.buffer,this.x.out(),n))}
  read(which){
    const n=this.x.transfer(which,0),t=new Float32Array(this.x.memory.buffer,this.x.tmp(),n),a=which?[40,64,64,1]:this.architecture,r={architecture:a.slice(),weights:[],biases:[]};
    for(let l=0,p=0;l<a.length-1;l++){const w=a[l]*a[l+1];r.weights.push(Array.from(t.subarray(p,p+=w)));r.biases.push(Array.from(t.subarray(p,p+=a[l+1])))}
    return r;
  }
  write(which,net){
    const a=which?[40,64,64,1]:this.architecture;if(JSON.stringify(net.architecture)!==JSON.stringify(a))throw Error('Architecture mismatch');
    const flat=net.weights.flatMap((w,l)=>[...w,...net.biases[l]]);new Float32Array(this.x.memory.buffer,this.x.tmp(),flat.length).set(flat);this.x.transfer(which,1);
  }
  // Weights and Adam moments of both networks as one flat array, for averaging across cores.
  *parts(){for(const which of [0,1])for(const k of [0,1,2])yield new Float32Array(this.x.memory.buffer,this.x.state(which,k),this.x.params(which))}
  state(){const p=[...this.parts()],r=new Float32Array(p.reduce((n,a)=>n+a.length,0));let o=0;for(const a of p){r.set(a,o);o+=a.length}return r}
  setState(r){let o=0;for(const a of this.parts()){a.set(r.subarray(o,o+a.length));o+=a.length}}
  guided(lr=2e-3){this.x.guided(lr);const [loss,agreement,steps]=this.out(3);return {loss,agreement,steps}}
  ppo(actorScale=1){this.x.ppo(actorScale);const [reward,rows,gameOvers,entropy,kl,clipFraction,valueLoss,steps,pieces,shaping]=this.out(10);return {reward,rows,gameOvers,entropy,kl,clipFraction,valueLoss,steps,pieces,shaping}}
  play(seed,maxPieces=80,gravity=5){this.x.play(seed>>>0,maxPieces,gravity);const [lines,placed,done,t]=this.out(4);return {lines,placed,done:!!done,t}}
  // Development seeds: used to keep the best actor. The 20 published test seeds are separate.
  evaluate(maxPieces=80,games=DEV_GAMES){
    let rows=0,survived=0,cleared=0,pieces=0;
    for(let i=0;i<games;i++){const g=this.play(7831091+i*3127,maxPieces);rows+=g.lines/games;pieces+=g.placed/games;survived+=+!g.done;cleared+=+(g.lines>0)}
    return {rows,pieces,survived,cleared,games};
  }
}
// Warm-up with the actor frozen while a fresh critic learns, then PPO.
export const CRITIC_WARMUP=160000; // actions
export async function runTraining(session,{guidedActions,ppoActions,freshCritic},post,shouldStop,pause,engine=null){
  // engine: null (this core), GpuPPO or CpuPool. Only the pool can also run the guided phase.
  const uses=phase=>engine&&(phase==='ppo'||engine.guided);
  let actions=0,updates=0,best=-1,lastEval=-1e9;
  const check=async phase=>{if(uses(phase)&&phase!=='start')await engine.sync();const e=session.evaluate(),improved=e.rows>best;if(improved)best=e.rows;
    post({type:'eval',phase,actions,updates,...e,improved,...(improved?{net:session.read(0),critic:session.read(1)}:{})});lastEval=performance.now()};
  await check('start');
  for(const [phase,total] of [['guided',guidedActions],['ppo',ppoActions]]){
    let done=0;if(uses(phase))engine.upload();
    while(done<total&&!shouldStop()){
      const left=Math.max(.1,1-done/total),r=phase==='guided'?await (uses(phase)?engine:session).guided(2e-3*left):await (engine??session).ppo(freshCritic&&done<CRITIC_WARMUP?1e-6:Math.max(.2,left));
      done+=r.steps;actions+=r.steps;if(phase==='ppo')updates++;
      post({type:'update',phase,actions,updates,progress:Math.min(1,done/total),...r});
      if(performance.now()-lastEval>6000)await check(phase);
      await pause();
    }
    if(done)await check(phase);
    if(shouldStop())break;
  }
  post({type:'done',actions,updates,stopped:shouldStop()});
}

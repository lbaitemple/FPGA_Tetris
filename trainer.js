import {gae} from './ppo.js';
import * as game from './game.js';
export const ROLLOUT=500,GAMMA=.995,LAMBDA=.97;
export function trainingRollout(net,e,steps,practice,weights,gravity,guidance,stage="mixed"){
  const traj=[];let reward=0,lines=0,episodes=0,shaped=0,successes=0;
  const start=()=>practice?game.trainingStart(1,Math.random,stage):game.create(Math.random,e.allowedPieces);
  const rotationAware=practice&&game.newStage(stage);
  const potential=s=>guidance*(game.landingPotential(s,weights)+(practice&&stage!=="mixed"?(rotationAware?12:4)*game.practicePotential(s):0));
  let phi=guidance?potential(e):0;
  for(let i=0;i<steps;i++){
    const x=game.obs(e),act=net.act(x),t=game.step(e,act.a,weights,gravity),done=t.done||(practice&&t.locked);
    const next=done||!guidance?0:potential(t.env);
    const r=t.reward+GAMMA*next-phi+(practice&&stage!=="mixed"&&!done ? (rotationAware ? 0.75 : 0.15)*guidance*game.practicePotential(t.env) : 0)+(rotationAware&&done&&t.env.lines>0?3*guidance:0); // Training-only placement guidance; excluded from actual game reward.
    reward+=t.reward;shaped+=r;lines+=t.env.lines-e.lines;
    traj.push({x,...act,r,done});
    if(practice&&done&&t.env.lines>0)successes++;
    e=done?start():t.env;episodes+=+done;phi=done?(guidance?potential(e):0):next;
  }
  if(traj.length)gae(traj,GAMMA,LAMBDA,net.forward(game.obs(e)).v);
  return {traj,e,reward,lines,episodes,shaped,successes};
}
export function newTrainingEnvs(stage="mixed"){return [game.create(),game.trainingStart(1,Math.random,stage)]}
export function trainUpdate(net,envs,weights,config,lr,demonstrations=null){
  const practiceSteps=Math.round(ROLLOUT*config.practice/100);
  const a=trainingRollout(net,envs[0],ROLLOUT-practiceSteps,false,weights,config.gravity,config.guidance);
  const b=trainingRollout(net,envs[1],practiceSteps,true,weights,config.gravity,config.guidance,config.stage??"mixed");
  const metrics=net.update([...a.traj,...b.traj],4,lr,config.entropy,64,demonstrations,config.demoAssist??0,game.newStage(config.stage)&&config.practice>0?8:1);
  const stats={reward:a.reward+b.reward,normalLines:a.lines,practiceLines:b.lines,normalReward:a.reward,practiceReward:b.reward,normalSteps:ROLLOUT-practiceSteps,practiceSteps,practiceTrials:b.episodes,practiceSuccesses:b.successes,episodes:a.episodes,shapedReward:a.shaped+b.shaped,...metrics};
  if(Object.values(stats).some(v=>!Number.isFinite(v)))throw Error('PPO produced non-finite metrics. Lower the learning rate or restore a checkpoint.');
  return {envs:[a.e,b.e],stats};
}

// Optional supervised initialization, separate from PPO and its update counter.
// Rescale first-layer feature steps during this warm-start only: column heights
// of a one-row gap are small (1/20), but the actual actor inputs remain q/255.
// This is equivalent to optimizing a reparameterized first layer and folding
// the feature gain into its weights. The exported actor never needs extra inputs.
export function makeDemonstrations(stage,count=12000,rng=Math.random){
  const group=game.STAGES[stage].pieces;if(!game.newStage(stage))throw Error('Select Stage 3A–3D for demonstration warm-start.');
  const data=[];
  for(let i=0;i<count*3&&data.length<count;i++){
    const d=game.sampleDemonstration(stage,rng,group[data.length%group.length]);if(d)data.push(d)
  }
  if(data.length!==count)throw Error('Could not generate enough legal demonstrations');
  return data;
}
export function imitationEpoch(net,data,lr=.0015,minibatch=64){
  const order=Array.from({length:data.length},(_,i)=>i);let loss=0,correct=0;
  for(let i=order.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
  for(let offset=0;offset<order.length;offset+=minibatch){
    const end=Math.min(offset+minibatch,order.length),g=net.zeroGrad();
    for(let i=offset;i<end;i++){
      const d=data[order[i]],z=net.forward(d.x),out=[...z.p,0];out[d.a]-=1;
      net.accumulate(z,out,g);loss-=Math.log(Math.max(1e-9,z.p[d.a]));correct+=+(z.p.indexOf(Math.max(...z.p))===d.a);
    }
    net.adam(g,end-offset,lr,8);
  }
  return {loss:loss/data.length,accuracy:correct/data.length};
}

// Parallel environment lanes are independent trajectories. CPU game physics are
// stepped in batches on the browser thread; the neural network can predict each
// batch on CPU or WebGPU. Each lane's GAE is computed separately.
export const DEFAULT_COMPUTE={backend:'cpu',parallel:1,rollout:ROLLOUT,minibatch:64,gpuInference:false};
export function validCompute(c){
  return c&&['cpu','webgpu'].includes(c.backend)&&[1,8,16,32,64].includes(c.parallel)&&Number.isInteger(c.rollout)&&c.rollout>=64&&c.rollout<=8192&&[32,64,128,256].includes(c.minibatch)&&typeof c.gpuInference==='boolean';
}
export function newRolloutPool(config,compute=DEFAULT_COMPUTE,sampling=null){
  const practiceSteps=Math.round(compute.rollout*config.practice/100),normalSteps=compute.rollout-practiceSteps;
  const n=compute.parallel;
  const normalCount=normalSteps===0?0:practiceSteps===0?n:Math.max(1,Math.round(n*normalSteps/compute.rollout));
  const practiceCount=practiceSteps===0?0:normalSteps===0?n:Math.max(1,n-normalCount);
  function group(count,steps,practice){
    count=Math.min(count,steps);
    return Array.from({length:count},(_,i)=>({practice,steps:Math.floor(steps/count)+(i<steps%count?1:0),env:practice?startPractice(config.stage,sampling):game.create(Math.random,config.allowedPieces??null)}));
  }
  return [...group(normalCount,normalSteps,false),...group(practiceCount,practiceSteps,true)];
}
export async function collectParallelRollout(net,pool,weights,config,gpu=null,gpuInference=false,sampling=null){
  const lanes=pool.map(l=>({...l,traj:[],phi:0,rotationAware:l.practice&&game.newStage(config.stage)}));
  const potential=(lane,e)=>config.guidance*(game.landingPotential(e,weights)+(lane.practice&&config.stage!=='mixed'?(lane.rotationAware?12:4)*game.practicePotential(e):0));
  for(const lane of lanes)lane.phi=config.guidance?potential(lane,lane.env):0;
  const stats={reward:0,normalLines:0,practiceLines:0,normalReward:0,practiceReward:0,normalSteps:0,practiceSteps:0,practiceTrials:0,practiceSuccesses:0,episodes:0,shapedReward:0};
  function take(lane,x,pred){
    let a=pred.p.length-1,rnd=Math.random();
    for(let i=0;i<pred.p.length;i++){rnd-=pred.p[i];if(rnd<=0){a=i;break}}
    const act={a,logp:Math.log(Math.max(1e-9,pred.p[a])),v:pred.v},e=lane.env;
    const t=game.step(e,a,weights,config.gravity),done=t.done||(lane.practice&&t.locked),next=done||!config.guidance?0:potential(lane,t.env);
    const r=t.reward+GAMMA*next-lane.phi+(lane.practice&&config.stage!=='mixed'&&!done?(lane.rotationAware?0.75:0.15)*config.guidance*game.practicePotential(t.env):0)+(lane.rotationAware&&done&&t.env.lines>0?3*config.guidance:0);
    stats.reward+=t.reward;stats.shapedReward+=r;
    if(lane.practice){stats.practiceReward+=t.reward;stats.practiceLines+=t.env.lines-e.lines;stats.practiceSteps++;stats.practiceTrials+=+done;if(done&&t.env.lines>0)stats.practiceSuccesses++}
    else{stats.normalReward+=t.reward;stats.normalLines+=t.env.lines-e.lines;stats.normalSteps++;stats.episodes+=+done}
    lane.traj.push({x,...act,r,done});lane.env=done?(lane.practice?startPractice(config.stage,sampling):game.create(Math.random,config.allowedPieces??null)):t.env;
    lane.phi=done?(config.guidance?potential(lane,lane.env):0):next;
  }
  const maxSteps=Math.max(...lanes.map(l=>l.steps));
  if(gpuInference&&gpu)gpu.begin(net);
  for(let step=0;step<maxSteps;step++){
    const active=lanes.filter(l=>step<l.steps),inputs=active.map(l=>game.obs(l.env));
    const predictions=gpuInference&&gpu?await gpu.predictBatch(inputs):inputs.map(x=>net.forward(x));
    for(let i=0;i<active.length;i++)take(active[i],inputs[i],predictions[i]);
  }
  // GAE bootstrap comes from each lane's own final observation; terminal flags
  // stop propagation at resets. No reward or value is carried between lanes.
  const endObs=lanes.map(l=>game.obs(l.env));
  const finalPred=gpuInference&&gpu?await gpu.predictBatch(endObs):endObs.map(x=>net.forward(x));
  lanes.forEach((l,i)=>gae(l.traj,GAMMA,LAMBDA,finalPred[i].v));
  return {batch:lanes.flatMap(l=>l.traj),pool:lanes.map(({practice,steps,env})=>({practice,steps,env})),stats};
}
export async function trainBatchUpdate(net,pool,weights,config,compute,lr,demonstrations=null,gpu=null,sampling=null){
  const t0=performance.now();
  const r=await collectParallelRollout(net,pool,weights,config,gpu,compute.gpuInference&&compute.backend==='webgpu',sampling);
  const t1=performance.now(),heightGain=game.newStage(config.stage)&&config.practice>0?8:1;
  const args=[r.batch,4,lr,config.entropy,compute.minibatch,demonstrations,config.demoAssist??0,heightGain];
  const metrics=compute.backend==='webgpu'?await gpu.update(net,...args):net.update(...args);
  const stats={...r.stats,...metrics};if(Object.values(stats).some(v=>!Number.isFinite(v)))throw Error('PPO produced non-finite metrics.');
  return {pool:r.pool,stats,rolloutMs:t1-t0,optimizerMs:performance.now()-t1};
}

// Adaptive training distribution: retain at least 40% uniform rehearsal
// overall, allocate the rest to weaker pieces. Fixed evaluation is unchanged.
export function pieceSampling(stage,evaluation,enabled=true){
  const group=game.STAGES[stage].pieces,probs=Array(7).fill(0);
  if(!enabled||!game.newStage(stage)||!evaluation?.byPiece){for(const type of group)probs[type]=1/group.length;return probs}
  const deficits=group.map(i=>{const row=evaluation.byPiece[i];return row?.trials?(1-row.cleared/row.trials)**2:1});
  const sum=deficits.reduce((a,v)=>a+v,0);
  group.forEach((type,i)=>probs[type]=.4/group.length+.6*(sum?deficits[i]/sum:1/group.length));
  return probs;
}
export function sampledPiece(probs,rng=Math.random){
  if(!probs)return null;
  let r=rng(),last=null;for(let i=0;i<probs.length;i++)if(probs[i]>0){last=i;r-=probs[i];if(r<=0)return i}return last;
}
function startPractice(stage,sampling){return game.trainingStart(1,Math.random,stage,game.newStage(stage)?sampledPiece(sampling):null)}
export function evaluationScore(result,stage){
  if(!result?.trials)return -Infinity;
  const rows=game.STAGES[stage].pieces.map(i=>result.byPiece?.[i]);
  // Worst piece is the primary criterion; aggregate is the tie-break.
  const worst=rows.every(r=>r?.trials)?Math.min(...rows.map(r=>r.cleared/r.trials)):result.cleared/result.trials;
  return worst*1000+result.cleared/result.trials;
}
export function weightedDemoBank(bank,probs,count=12000){
  if(!probs)return bank;
  const rows=Array.from({length:7},()=>[]);for(const d of bank)rows[d.type]?.push(d);
  const rng=game.seeded(79321),result=[];
  for(let i=0;i<count;i++){const group=rows[sampledPiece(probs,rng)]??[];if(group.length)result.push(group[Math.floor(rng()*group.length)])}
  return result.length?result:bank;
}
// Optional CPU-only correction pass. The teacher is not used at inference;
// it supplies any shortest legal motion, not an arbitrary one-hot tie break.
export function repairEpoch(net,bank,probs,count=18000,lr=.0005){
  const data=weightedDemoBank(bank,probs,count),order=Array.from({length:data.length},(_,i)=>i);
  for(let i=order.length-1;i>0;i--){let j=Math.floor(Math.random()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
  let loss=0;for(let off=0;off<order.length;off+=128){
    const end=Math.min(order.length,off+128),grad=net.zeroGrad();
    for(let k=off;k<end;k++){
      const d=data[order[k]],z=net.forward(d.x),allowed=d.allowed?.length?d.allowed:[d.a];
      const mass=Math.max(1e-12,allowed.reduce((s,a)=>s+z.p[a],0));
      const delta=z.p.map((p,j)=>p-(allowed.includes(j)?p/mass:0));delta.push(0);net.accumulate(z,delta,grad);loss-=Math.log(mass)
    }
    net.adam(grad,end-off,lr,8)
  }
  return loss/data.length;
}
export function makeRepairBank(net,stage,weights,gravity,randomCount=18000,episodes=600,rng=Math.random){
  const data=[],group=game.STAGES[stage].pieces;
  if(!game.newStage(stage))throw Error('Select Stage 3A–3D for targeted correction.');
  for(let k=0;k<randomCount;k++){
    const type=group[k%group.length];let d;for(let q=0;q<40&&!d;q++)d=game.sampleDemonstration(stage,rng,type);
    if(d)data.push(d)
  }
  for(let ep=0;ep<episodes;ep++){
    const type=group[ep%group.length];let e=game.trainingStart(1,rng,stage,type);
    for(let j=0;j<300;j++){
      const allowed=game.demonstrationActions(e);if(!allowed.length)break;
      data.push({x:game.obs(e),a:allowed[0],allowed,type});
      const t=game.step(e,ep%2?net.greedy(game.obs(e)):allowed[0],weights,gravity);
      e=t.env;if(t.locked||t.done)break
    }
  }
  return data;
}

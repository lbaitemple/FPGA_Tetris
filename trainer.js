import {gae} from './ppo.js';
import * as game from './game.js';
export const ROLLOUT=500,GAMMA=.995,LAMBDA=.97;
export function trainingRollout(net,e,steps,practice,weights,gravity,guidance,stage="mixed"){
  const traj=[];let reward=0,lines=0,episodes=0,shaped=0,successes=0;
  const start=()=>practice?game.trainingStart(1,Math.random,stage):game.create();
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

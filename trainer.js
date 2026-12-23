import {gae} from './ppo.js';
import * as game from './game.js';
export const ROLLOUT=500,GAMMA=.995,LAMBDA=.97;
export function trainingRollout(net,e,steps,practice,weights,gravity,guidance,stage="mixed"){
  const traj=[];let reward=0,lines=0,episodes=0,shaped=0,successes=0;
  const start=()=>practice?game.trainingStart(1,Math.random,stage):game.create();
  const potential=s=>guidance*(game.landingPotential(s,weights)+(practice&&stage!=="mixed"?4*game.practicePotential(s):0));
  let phi=guidance?potential(e):0;
  for(let i=0;i<steps;i++){
    const x=game.obs(e),act=net.act(x),t=game.step(e,act.a,weights,gravity),done=t.done||(practice&&t.locked);
    const next=done||!guidance?0:potential(t.env);
    const r=t.reward+GAMMA*next-phi+(practice&&stage!=="mixed"&&!done ? .15*guidance*game.practicePotential(t.env) : 0); // Training-only placement guidance; excluded from actual game reward.
    reward+=t.reward;shaped+=r;lines+=t.env.lines-e.lines;
    traj.push({x,...act,r,done});
    if(practice&&done&&t.env.lines>0)successes++;
    e=done?start():t.env;episodes+=+done;phi=done?(guidance?potential(e):0):next;
  }
  if(traj.length)gae(traj,GAMMA,LAMBDA,net.forward(game.obs(e)).v);
  return {traj,e,reward,lines,episodes,shaped,successes};
}
export function newTrainingEnvs(stage="mixed"){return [game.create(),game.trainingStart(1,Math.random,stage)]}
export function trainUpdate(net,envs,weights,config,lr){
  const practiceSteps=Math.round(ROLLOUT*config.practice/100);
  const a=trainingRollout(net,envs[0],ROLLOUT-practiceSteps,false,weights,config.gravity,config.guidance);
  const b=trainingRollout(net,envs[1],practiceSteps,true,weights,config.gravity,config.guidance,config.stage??"mixed");
  const metrics=net.update([...a.traj,...b.traj],4,lr,config.entropy,64);
  const stats={reward:a.reward+b.reward,normalLines:a.lines,practiceLines:b.lines,normalReward:a.reward,practiceReward:b.reward,normalSteps:ROLLOUT-practiceSteps,practiceSteps,practiceTrials:b.episodes,practiceSuccesses:b.successes,episodes:a.episodes,shapedReward:a.shaped+b.shaped,...metrics};
  if(Object.values(stats).some(v=>!Number.isFinite(v)))throw Error('PPO produced non-finite metrics. Lower the learning rate or restore a checkpoint.');
  return {envs:[a.e,b.e],stats};
}

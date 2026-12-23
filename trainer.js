import {gae} from './ppo.js';
import * as game from './game.js';
export const ROLLOUT=500,GAMMA=.995,LAMBDA=.97;
export function trainingRollout(net,e,steps,practice,weights,gravity,guidance){
  const traj=[];let reward=0,lines=0,episodes=0,shaped=0;
  const start=()=>practice?game.trainingStart(1):game.create();
  let phi=guidance?guidance*game.landingPotential(e,weights):0;
  for(let i=0;i<steps;i++){
    const x=game.obs(e),act=net.act(x),t=game.step(e,act.a,weights,gravity),done=t.done||(practice&&t.locked);
    const next=done||!guidance?0:guidance*game.landingPotential(t.env,weights);
    const r=t.reward+GAMMA*next-phi; // Potential shaping, not counted as actual game reward.
    reward+=t.reward;shaped+=r;lines+=t.env.lines-e.lines;
    traj.push({x,...act,r,done});
    e=done?start():t.env;episodes+=+done;phi=done?(guidance?guidance*game.landingPotential(e,weights):0):next;
  }
  if(traj.length)gae(traj,GAMMA,LAMBDA,net.forward(game.obs(e)).v);
  return {traj,e,reward,lines,episodes,shaped};
}
export function newTrainingEnvs(){return [game.create(),game.trainingStart(1)]}
export function trainUpdate(net,envs,weights,config,lr){
  const practiceSteps=Math.round(ROLLOUT*config.practice/100);
  const a=trainingRollout(net,envs[0],ROLLOUT-practiceSteps,false,weights,config.gravity,config.guidance);
  const b=trainingRollout(net,envs[1],practiceSteps,true,weights,config.gravity,config.guidance);
  const metrics=net.update([...a.traj,...b.traj],4,lr,config.entropy,64);
  const stats={reward:a.reward+b.reward,normalLines:a.lines,practiceLines:b.lines,normalReward:a.reward,practiceReward:b.reward,normalSteps:ROLLOUT-practiceSteps,practiceSteps,episodes:a.episodes,shapedReward:a.shaped+b.shaped,...metrics};
  if(Object.values(stats).some(v=>!Number.isFinite(v)))throw Error('PPO produced non-finite metrics. Lower the learning rate or restore a checkpoint.');
  return {envs:[a.e,b.e],stats};
}

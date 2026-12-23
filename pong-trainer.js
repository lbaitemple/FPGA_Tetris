import {Game,W,H,PH,RANGES,quant} from './engine.js';
import {Net,gae,exportQ} from './ppo.js';
export const defaults={win:20,loss:15,score:2,concede:2,return:0.1,timeout:8};
export const STEPS=1000,GAMMA=.99,LAMBDA=.95;
export function seeded(seed){let a=seed>>>0;return()=>{a=(a+0x6D2B79F5)|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
export const inputs=g=>g.observations().map((v,i)=>quant(v,...RANGES[i])/127.5-1);
export function actorParams(h){return [5,...h].reduce((s,n,i)=>s+(n+1)*[...h,3][i],0)}
export function floatActor(net){const p=net.toJSON();p.architecture[p.architecture.length-1]=3;p.weights[p.weights.length-1]=p.weights.at(-1).slice(0,3*p.architecture.at(-2));p.biases[p.biases.length-1]=p.biases.at(-1).slice(0,3);return p}
export function fixedActor(net){return exportQ(net)}
export function flatten(p){return p.weights.flatMap((a,i)=>[...a,...p.biases[i]])}
export function fixedChoose(actor,g){let x=inputs(g).map(v=>Math.round(v*256));for(let l=0;l<actor.weights.length;l++){
 const w=actor.weights[l],b=actor.biases[l],y=b.map((v,j)=>{let s=v*256;for(let i=0;i<x.length;i++)s+=w[j*x.length+i]*x[i];s=Math.floor(s/256);if(l<actor.weights.length-1)s=Math.max(0,s);return Math.max(-32768,Math.min(32767,s))});x=y
 }return x.indexOf(Math.max(...x))}
export function makeEpisode(practice=false,rng=Math.random){
 const g=new Game(rng);
 if(practice){g.ball.vx=Math.abs(g.ball.vx);g.ball.x=60+420*rng();g.ball.y=15+(H-30)*rng();g.ball.vy=(rng()*2-1)*270;g.right=(H-PH)*rng()}
 return {g,ticks:0,practice};
}
export function predictedY(g){
 const b=g.ball;if(b.vx<=0)return H/2;
 const t=Math.max(0,(604-b.x)/b.vx),size=H-12,period=2*size;
 const y=((b.y-6+b.vy*t)%period+period)%period;return 6+(y>size?period-y:y);
}
export function potential(g){return g.ball.vx>0?-Math.abs(predictedY(g)-(g.right+PH/2))/(H/2):0}
export function eventStep(e,a,w=defaults){
 const g=e.g,oldVx=g.ball.vx,oldL=g.score[0],oldR=g.score[1],oldRally=g.rally;
 g.step(g.computerLeft(),a);e.ticks++;
 const scored=g.score[1]-oldR,conceded=g.score[0]-oldL,hit=!scored&&!conceded&&oldVx>0&&g.ball.vx<0&&g.rally>oldRally;
 let reward=w.score*scored-w.concede*conceded+w.return*+hit;
 let done=false,win=false,draw=false;
 if(e.practice){done=!!(hit||conceded||e.ticks>=220);if(done&&!hit&&!conceded)reward-=w.concede}
 else if(g.score[0]>=3||g.score[1]>=3||e.ticks>=2000){
  done=true;win=g.score[1]>g.score[0];draw=g.score[1]===g.score[0];reward+=win?w.win:draw?-w.timeout:-w.loss;
 }
 return {reward,done,hit:+hit,scored,conceded,win:+win,draw:+draw};
}
export function newEnvs(){return [makeEpisode(false),makeEpisode(true)]}
function rollout(net,e,steps,w,guide){
 let reward=0,hits=0,misses=0,points=0,matches=0,wins=0,shots=0;
 const traj=[];let phi=guide*potential(e.g);
 for(let i=0;i<steps;i++){
  const x=inputs(e.g),act=net.act(x),t=eventStep(e,act.a,w),next=t.done?0:guide*potential(e.g);
  traj.push({x,...act,r:t.reward+GAMMA*next-phi+0.04*next,done:t.done});reward+=t.reward;hits+=t.hit;misses+=t.conceded;points+=t.scored;
  if(t.done){if(e.practice)shots++;else{matches++;wins+=t.win}e=makeEpisode(e.practice);phi=guide*potential(e.g)}else phi=next;
 }
 if(traj.length)gae(traj,GAMMA,LAMBDA,net.forward(inputs(e.g)).v);
 return {e,traj,reward,hits,misses,points,matches,wins,shots};
}
export function trainUpdate(net,envs,w,config,lr){
 const practice=Math.round(STEPS*config.practice/100),a=rollout(net,envs[0],STEPS-practice,w,config.guide),b=rollout(net,envs[1],practice,w,config.guide);
 const m=net.update([...a.traj,...b.traj],4,lr,config.entropy,64);
 const stats={reward:a.reward+b.reward,hits:a.hits+b.hits,misses:a.misses+b.misses,points:a.points,matches:a.matches,wins:a.wins,practiceShots:b.shots,practiceHits:b.hits,...m};
 if(Object.values(stats).some(v=>!Number.isFinite(v)))throw Error('Non-finite training metric');
 return {envs:[a.e,b.e],stats};
}
export function evaluate(net,w=defaults,fixed=false,count=12,seedOffset=0,shotCount=count*4){
 const q=fixed?fixedActor(net):null;let reward=0,wins=0,draws=0,returns=0,misses=0;
 for(let i=0;i<count;i++){
  const e=makeEpisode(false,seeded(9297+seedOffset+i*31));
  for(let j=0;j<2000;j++){const t=eventStep(e,fixed?fixedChoose(q,e.g):net.greedy(inputs(e.g)),w);reward+=t.reward;returns+=t.hit;misses+=t.conceded;if(t.done){wins+=t.win;draws+=t.draw;break}}
 }
 let shotHits=0;
 for(let i=0;i<shotCount;i++){const e=makeEpisode(true,seeded(62303+seedOffset+i*197));for(let j=0;j<220;j++){const t=eventStep(e,fixed?fixedChoose(q,e.g):net.greedy(inputs(e.g)),w);if(t.done){shotHits+=t.hit;break}}}
 return {reward:reward/count,wins,draws,matches:count,returns,misses,shotHits,shotCount};
}

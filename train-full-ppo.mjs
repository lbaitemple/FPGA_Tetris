// Real normal-game PPO with optional normal-game demonstration auxiliary loss.
// Evaluate development seeds only when selecting best weights.
import fs from 'node:fs';import * as g from './game.js';import {Net,quantizedActor} from './ppo.js';import {newRolloutPool,trainBatchUpdate} from './trainer.js';
const [input='full-checkpoint.json',output='full-ppo.json',count='150']=process.argv.slice(2);
const c=JSON.parse(fs.readFileSync(input)),n=new Net(33,c.hidden,5);n.load(c.network);n.resetOptimizer();
const config={gravity:5,entropy:.008,guidance:3,practice:0,stage:'all',demoAssist:.3},compute={backend:'cpu',parallel:16,rollout:1024,minibatch:128,gpuInference:false},weights={line:12,hole:2,height:.25,over:20,survive:0};
const dev=Array.from({length:12},(_,i)=>9375843+i*9311),score=r=>r.avgLines+.25*r.successes/r.games.length;let best=-Infinity;
let pool=newRolloutPool(config,compute),history=[],diagnostics=[],bank=g.normalDemonstrations(n,5,801209,5000);const seeded=g.seeded(986522);Math.random=seeded;
function test(updates){const r=g.evaluateFull(n,weights,5,dev);console.log({updates,avgLines:r.avgLines,success:r.successes,pieces:r.avgPieces});if(score(r)>best){best=score(r);fs.writeFileSync(output,JSON.stringify({...c,source:"Normal-game imitation followed by true PPO with full-game auxiliary demonstrations; best on development seeds",network:n.toJSON(),optimizer:n.optimizerState(),weights,config,compute,updates,totalActions:updates*compute.rollout,history,diagnostics,lr:.00016}))}}
test(0);
for(let u=1;u<=Number(count);u++){const r=await trainBatchUpdate(n,pool,weights,config,compute,.00016,bank);pool=r.pool;history.push(r.stats.reward);diagnostics.push({shaped:r.stats.shapedReward,success:null,entropy:r.stats.entropy,greedy:null});if(u%10===0||u===Number(count))test(u);if(u%50===0)bank=g.normalDemonstrations(n,5,801209+u,5000)}

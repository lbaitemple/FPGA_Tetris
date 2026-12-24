import * as g from './game.js';import {Net} from './ppo.js';import fs from 'node:fs';
const [input,output='planner-ppo.json',count='50']=process.argv.slice(2);const c=JSON.parse(fs.readFileSync(input)),net=new Net(33,c.hidden,40);net.load(c.network);
// Sharpen actor logits for initial exploration; identical greedy rankings.
const l=net.W.length-1;for(let i=0;i<40*c.hidden.at(-1);i++)net.W[l][i]*=5;for(let i=0;i<40;i++)net.B[l][i]*=5;
const rng=g.seeded(1183103),seeds=Array.from({length:10},(_,i)=>9173381+7137*i);let pool=null,best=-1;
function ev(u){const r=g.evaluatePlanner(net,g.defaults,5,seeds);console.log({u,lines:r.avgLines,games:r.successes,pieces:r.avgPieces});if(r.avgLines>best){best=r.avgLines;fs.writeFileSync(output,JSON.stringify({...c,network:net.toJSON(),ppoUpdates:u,optimizer:net.optimizerState(),method:'Placement-score supervised pretraining then CPU masked placement-level PPO, selected on development seeds'}))}}
ev(0);for(let u=1;u<=Number(count);u++){const r=g.plannerPPOUpdate(net,pool,{pieces:128,lanes:8,lr:.000025,entropy:.002,rng});pool=r.pool;if(u%5===0)ev(u)}

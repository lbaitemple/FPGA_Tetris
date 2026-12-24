import fs from 'node:fs';import * as g from './game.js';import {Net} from './ppo.js';import {newRolloutPool,trainBatchUpdate} from './trainer.js';
const [input='student-io.json',out='student-io-ppo.json',count='20']=process.argv.slice(2);
const c=JSON.parse(fs.readFileSync(input)),net=new Net(33,c.hidden,5);net.load(c.network);net.restoreOptimizer(c.optimizer);
const config=c.config,compute=c.compute,weights=c.weights,lr=c.lr;let pool=newRolloutPool(config,compute);
let demos=g.normalDemonstrations(net,config.gravity,6731001,7000,config.allowedPieces);
const dev=Array.from({length:20},(_,i)=>7831091+i*3127);
let best=-Infinity,history=[],diagnostics=[],saved=0;
function ev(u){const r=g.evaluateFull(net,weights,config.gravity,dev,80,18000,false,config.allowedPieces);console.log('update',u,'dev',r.avgLines,r.successes);if(r.avgLines>best+1e-9){best=r.avgLines;saved=u;fs.writeFileSync(out,JSON.stringify({...c,network:net.toJSON(),optimizer:net.optimizerState(),updates:c.updates+u,totalActions:c.totalActions+u*compute.rollout,history:[...c.history,...history],diagnostics:[...c.diagnostics,...diagnostics],source:'Empty-board curriculum imitation followed by PPO; best development-set policy'}))}}
Math.random=g.seeded(99721);ev(0);
for(let u=1;u<=+count;u++){const r=await trainBatchUpdate(net,pool,weights,config,compute,lr,demos);pool=r.pool;history.push(r.stats.reward);diagnostics.push({shaped:r.stats.shapedReward,success:null,entropy:r.stats.entropy,greedy:null});if(u%5===0||u===+count)ev(u)}
console.log('retained PPO updates',saved);

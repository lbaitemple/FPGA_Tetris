// Reproducible learning diagnostic; not a convergence claim.
import * as g from './game.js';
import {Net} from './ppo.js';
import {trainUpdate,newTrainingEnvs} from './trainer.js';
const count=+(process.argv[2]||400),seed=+(process.argv[3]||42),practice=+(process.argv[4]||50);
Math.random=g.seeded(seed);
const net=new Net(33,[16,16],5),config={gravity:5,entropy:.02,guidance:1,practice};
let envs=newTrainingEnvs(),history=[],baseline=g.evaluate(net),evaluation=[];
for(let i=1;i<=count;i++){
  const t=trainUpdate(net,envs,g.defaults,config,.0007);envs=t.envs;history.push(t.stats);
  if(i%25===0||i===count)evaluation.push({update:i,...g.evaluate(net)});
}
const avg=(rows,k)=>rows.reduce((s,r)=>s+r[k],0)/rows.length;
const summarize=rows=>Object.fromEntries(['reward','normalLines','practiceLines'].map(k=>[k,avg(rows,k)]));
console.log(JSON.stringify({seed,count,architecture:[33,16,16,5],config,initialEvaluation:baseline,first20:summarize(history.slice(0,20)),last20:summarize(history.slice(-20)),finalEvaluation:evaluation.at(-1),bestEvaluationLines:Math.max(baseline.lines,...evaluation.map(v=>v.lines)),evaluation},null,2));

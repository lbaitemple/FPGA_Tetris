import fs from 'node:fs';
import {Net} from './ppo.js';import * as g from './game.js';import {newTrainingEnvs,trainUpdate,makeDemonstrations,imitationEpoch} from './trainer.js';
const source=JSON.parse(fs.readFileSync('./samples/tetris-one-line-stage1-checkpoint.json','utf8'));
Math.random=g.seeded(6373);
const n=new Net(33,source.hidden,5);n.load(source.network);
let records=[],history=[],latestStats,diagnostics=[],demonstrationRecords=[];
const config={gravity:5,entropy:.002,guidance:3,practice:100,stage:'io',demoAssist:8}, lr=.00005;
let es=newTrainingEnvs(config.stage);
const evaluate=update=>({...g.evaluatePractice(n,config.stage,g.defaults,config.gravity,100),update});
const baseline=evaluate(0);console.log('Initial 3A',baseline.cleared);const demoData=makeDemonstrations(config.stage,12000);
for(let i=1;i<=15;i++){
 const m=imitationEpoch(n,demoData), ev=evaluate(0);demonstrationRecords.push({epoch:i,...m,...ev});console.log('Warm start',i,ev.cleared,ev.byPiece.slice(0,2).map(x=>x.cleared+'/'+x.trials).join(' '))
}
n.resetOptimizer();const afterDemo=evaluate(0);records.push(afterDemo);let bestPractice=afterDemo,bestNetwork=n.toJSON();
const count=Number(process.argv[2]||200);
for(let i=1;i<=count;i++){
 const r=trainUpdate(n,es,g.defaults,config,lr,demoData);es=r.envs;latestStats=r.stats;history.push(r.stats.reward);
 diagnostics.push({shaped:r.stats.shapedReward,success:r.stats.practiceTrials?100*r.stats.practiceSuccesses/r.stats.practiceTrials:null,entropy:r.stats.entropy,greedy:null});
 if(i%50===0||i===count){const ev=evaluate(i);records.push(ev);if(ev.cleared>bestPractice.cleared){bestPractice=ev;bestNetwork=n.toJSON()}diagnostics.at(-1).greedy=100*ev.cleared/ev.trials;console.log('PPO',i,ev.cleared,ev.byPiece.map(x=>x.trials?x.cleared+'/'+x.trials:'-').join(' '))}
}
fs.writeFileSync('samples/v9-stage3a-benchmark.json',JSON.stringify({source:'V7 stage 1 sample, not user checkpoint',config,lr,baseline,demonstrationRecords,records,bestPractice},null,2));
fs.writeFileSync('samples/v9-stage3a-checkpoint.json',JSON.stringify({version:2,hidden:source.hidden,network:n.toJSON(),optimizer:n.optimizerState(),weights:g.defaults,history,diagnostics,updates:count,lr,gravity:config.gravity*100,config,latestStats,bestPractice,bestNetwork,lastWarmStart:{stage:'io',epochs:15,before:baseline.cleared/baseline.trials,after:afterDemo.cleared/afterDemo.trials},practiceBaseline:afterDemo,practiceLatest:records.at(-1)},null,2));

import fs from 'node:fs';import {Net} from './ppo.js';import * as g from './game.js';import {newTrainingEnvs,trainUpdate} from './trainer.js';
Math.random=g.seeded(42);const hidden=[32,32],net=new Net(33,hidden,5),config={gravity:3,entropy:.02,guidance:2,practice:100,stage:'center'};let envs=newTrainingEnvs(config.stage),history=[],latestStats=null;
const practiceBaseline={...g.evaluatePractice(net,config.stage,g.defaults,config.gravity),update:0},evalBaseline={...g.evaluate(net,g.defaults,config.gravity),update:0};let records=[];
for(let i=1;i<=200;i++){let r=trainUpdate(net,envs,g.defaults,config,.0007);envs=r.envs;latestStats=r.stats;history.push(r.stats.reward);if(i%25===0)records.push({...g.evaluatePractice(net,config.stage,g.defaults,config.gravity),update:i})}
const practiceLatest=records.at(-1),evalLatest={...g.evaluate(net,g.defaults,config.gravity),update:200};
fs.mkdirSync('samples',{recursive:true});fs.writeFileSync('samples/tetris-one-line-stage1-checkpoint.json',JSON.stringify({version:2,hidden,network:net.toJSON(),optimizer:net.optimizerState(),weights:g.defaults,history,updates:200,lr:.0007,gravity:300,config,latestStats,evalBaseline,evalLatest,practiceBaseline,practiceLatest},null,2));
fs.writeFileSync('samples/one-line-benchmark.json',JSON.stringify({seed:42,config,architecture:[33,32,32,5],practiceBaseline,practiceLatest,evalBaseline,evalLatest,records},null,2));
console.log({practiceBaseline,practiceLatest,evalLatest})

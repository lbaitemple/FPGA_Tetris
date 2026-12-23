import fs from 'node:fs';import {Net} from './ppo.js';import * as T from './pong-trainer.js';
const h=(process.argv[2]||'16,16').split(',').map(Number),count=+(process.argv[3]||400);
Math.random=T.seeded(42);const net=new Net(5,h,3),weights={...T.defaults},config={guide:2,practice:75,entropy:.02};let envs=T.newEnvs(),history=[],latest=null,base={...T.evaluate(net,weights),update:0},checks=[];
for(let i=1;i<=count;i++){let t=T.trainUpdate(net,envs,weights,config,.0007);envs=t.envs;latest=t.stats;history.push(latest.reward);if(i%25===0||i===count)checks.push({...T.evaluate(net,weights),update:i})}
const evalFloat={...T.evaluate(net,weights),update:count},evalFixed={...T.evaluate(net,weights,true),update:count};
const c={format:'fpga-pong-ppo-checkpoint-v2',hidden:h,network:net.toJSON(),optimizer:net.optimizerState(),weights,config,lr:.0007,updates:count,history,latest,base,evalFloat,evalFixed};
fs.mkdirSync('samples',{recursive:true});fs.writeFileSync('samples/pong-ppo-16x16-demo-checkpoint.json',JSON.stringify(c,null,2));
fs.writeFileSync('samples/benchmark-results.json',JSON.stringify({seed:42,architecture:[5,...h,3],updates:count,config,base,evalFloat,evalFixed,checks},null,2));console.log({base,evalFloat,evalFixed})

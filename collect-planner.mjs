import * as g from './game.js';import fs from 'node:fs';
const out=process.argv[2]||'/tmp/planner.bin',num=Number(process.argv[3]||600),rng=g.seeded(7778671),buf=[];
for(let i=0;i<num;i++){let e=g.create(g.seeded(852721+i*1103)),controller=g.placementController(),last=-1;while(!e.done&&e.placed<100&&e.t<18000){const a=controller(e);if(e.placed!==last){let p=g.placementPlan(e);if(Number.isInteger(p.targetX))buf.push(...g.uartObs(e),p.targetRot*10+p.targetX);last=e.placed}e=g.step(e,rng()<.012?Math.floor(rng()*5):a,g.defaults,5).env}}
fs.writeFileSync(out,Buffer.from(buf));console.log('planner demos',buf.length/34)

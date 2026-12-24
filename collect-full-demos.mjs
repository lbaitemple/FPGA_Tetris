// Generate demonstrations only from empty-board normal games. Optional DAgger
// actor controls some moves while the teacher labels actual visited states.
import * as g from './game.js';import {Net} from './ppo.js';import fs from 'node:fs';
const [out='full-demos.bin',count='70',seed0='2710003',model='',actorMix='0']=process.argv.slice(2);
const c=model?JSON.parse(fs.readFileSync(model)):null,n=c?new Net(33,c.hidden,5):null;if(n)n.load(c.network);
const rng=g.seeded(Number(seed0)+1490),buf=[],counts=Array(5).fill(0);let totalLines=0,totalPieces=0;
for(let i=0;i<Number(count);i++){
 let e=g.create(g.seeded(Number(seed0)+i*1777)),teacher=g.placementController();
 while(!e.done&&e.placed<80&&e.t<18000){
  const a=teacher(e);
  // Keep all direction/rotation labels, subsample redundant STAY labels.
  if(a!==4||rng()<.080){buf.push(...g.uartObs(e),a);counts[a]++}
  let move=n&&rng()<Number(actorMix)?n.greedy(g.obs(e)):a;
  if(rng()<.012)move=Math.floor(rng()*5);
  e=g.step(e,move,g.defaults,5).env;
 }
 totalLines+=e.lines;totalPieces+=e.placed;
}
fs.writeFileSync(out,Buffer.from(buf));console.log({samples:buf.length/34,counts,avgLines:totalLines/Number(count),avgPieces:totalPieces/Number(count)});

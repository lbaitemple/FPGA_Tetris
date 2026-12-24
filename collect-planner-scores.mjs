import * as g from './game.js';import fs from 'node:fs';import {Net} from './ppo.js';
const out=process.argv[2]||'/tmp/planner-scores.bin',num=Number(process.argv[3]||200),model=process.argv[4],rng=g.seeded(7778671),buf=[];
let actor=null;if(model){const c=JSON.parse(fs.readFileSync(model));actor=new Net(33,c.hidden,40);actor.load(c.network)}
for(let i=0;i<num;i++){
 let e=g.create(g.seeded(1852721+i*1103+(model?9892358:0))),controller=actor&&i%2?g.neuralPlacementController(actor):g.placementController(),last=-1;
 while(!e.done&&e.placed<85&&e.t<18000){
  if(e.placed!==last){const candidates=g.placementCandidates(e),max=Math.max(...candidates.map(q=>q.score)),scores=Array(40).fill(-999);for(const q of candidates)scores[q.targetRot*10+q.targetX]=q.score-max;buf.push(...g.obs(e),...scores);last=e.placed}
  const a=controller(e);e=g.step(e,rng()<.008?Math.floor(rng()*5):a,g.defaults,5).env;
 }
}
fs.writeFileSync(out,Buffer.from(new Float32Array(buf).buffer)); console.log('planner score demos',buf.length/73)

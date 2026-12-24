import * as g from './game.js';import fs from 'node:fs';import {Net} from './ppo.js';
const [out,types,count='100',offset='374011',student='',mix='0']=process.argv.slice(2),allowed=types.split(',').map(Number),r=g.seeded(+offset+599);let rows=[],lines=0,pieces=0;
const c=student?JSON.parse(fs.readFileSync(student)):null,n=c?new Net(33,c.hidden,5):null;if(n)n.load(c.network);
for(let i=0;i<+count;i++){let e=g.create(g.seeded(+offset+i*1741),allowed);
 while(!e.done&&e.placed<80){const target=g.placementPlan(e);if(!Number.isFinite(target.score))break;
 const configs=g.reachableTargets(e),add=p=>{let a=g.queueToTarget({...e,p},target.targetX,target.targetRot);if(a!=null)rows.push(...g.uartObs({...e,p}),a)};
 for(let j=0;j<20;j++){let p=configs[Math.floor(r()*configs.length)],y=p.y;while(g.valid(e.board,{...p,y:y+1}))y++;add({...p,y:j%3===0?0:Math.floor(r()*(y+1))})}
 let goal=configs.find(p=>p.x===target.targetX&&p.rot===target.targetRot);if(goal){let y=goal.y;while(g.valid(e.board,{...goal,y:y+1}))y++;for(let j=0;j<8;j++)add({...goal,y:Math.floor(r()*(y+1))})}
 if(n&&r()<+mix){let k=e.placed;while(!e.done&&e.placed===k){if(r()<.4)add(e.p);e=g.step(e,n.greedy(g.obs(e)),g.defaults,5).env}}
 else e=g.placeAction(e,target.targetX+10*target.targetRot,g.defaults,5).env;
 }
 lines+=e.lines;pieces+=e.placed;
}
fs.writeFileSync(out,Buffer.from(rows));console.log({allowed,rows:rows.length/34,lines:lines/+count,pieces:pieces/+count})

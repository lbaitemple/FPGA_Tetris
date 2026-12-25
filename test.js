import assert from 'node:assert/strict';import fs from 'node:fs';
import * as g from './src/game.js';import {Actor,QActor,checkNet,fpgaExport} from './src/actor.js';import {Session,runTraining} from './src/trainer.js';
const read=p=>fs.readFileSync(new URL(p,import.meta.url)),wasm=read('./trainer/core.wasm'),ok=m=>console.log('PASS '+m);
{ // rules
  assert.equal(g.ACTIONS.length,5);
  let e=g.create(g.seeded(1));for(let i=0;i<4;i++)g.step(e,4);assert.equal(e.p.y,0);g.step(e,4);assert.equal(e.p.y,1);
  const x=e.p.x;g.step(e,0);assert.equal(e.p.x,x-1);g.step(e,1);assert.equal(e.p.x,x);const r=e.p.rot;g.step(e,3);assert.equal(e.p.rot,(r+1)%4);g.step(e,2);assert.equal(e.p.rot,r);
  for(let n=1;n<=4;n++){e=g.create(g.seeded(1));for(let y=20-n;y<20;y++){e.board[y].fill(1);e.board[y][4]=0}
    e.p={type:0,rot:1,m:[[1],[1],[1],[1]],x:4,y:16};e.t=4;const s=g.step(e,4);assert.deepEqual([s.locked,s.cleared,e.lines],[true,n,n]);assert.equal(e.board.flat().filter(Boolean).length,4-n)}
  ok('five actions, gravity, and clearing 1 to 4 rows');
}
{ // observation
  const e=g.create(g.seeded(3));for(let i=0;i<9000&&!e.done;i++){const b=g.uartObs(e);assert.equal(b.length,40);assert(b.every(v=>Number.isInteger(v)&&v>=0&&v<=255));
    for(const [a,n] of [[0,7],[7,4],[11,10],[33,7]])assert.equal(b.slice(a,a+n).reduce((s,v)=>s+v),255);g.step(e,(i*7)%5)}
  ok('40 bytes stay in range');
}
for(const f of ['actor-128','actor-64']){ // models: JS and WebAssembly must play identical games
  const m=JSON.parse(read('./models/'+f+'.json'));checkNet(m.actor,5);const a=new Actor(m.actor),q=new QActor(m.actor);
  const s=await Session.create(wasm,{hidden:m.actor.architecture.slice(1,-1),net:m.actor,critic:m.critic});
  for(const seed of g.TEST_SEEDS.slice(0,8)){const x=s.play(seed,80),y=g.playGame(b=>a.greedy(b),seed,80);assert.deepEqual([x.lines,x.placed,x.t],[y.lines,y.placed,y.t])}
  const back=s.read(0);back.weights.forEach((w,l)=>w.forEach((v,i)=>assert(Math.abs(v-m.actor.weights[l][i])<1e-4)));
  const r=g.evaluate(b=>q.greedy(b));assert.equal(q.saturations,0);assert(r.rows>(f==='actor-128'?24:21),f+' '+r.rows);
  const x=fpgaExport(m.actor,8);assert.equal(x.architecture.at(-1),5);for(const t of x.testVectors)assert.equal(q.greedy(t.input),t.action);
  ok(f+': JS and WebAssembly agree, Q8.8 plays '+r.rows.toFixed(1)+' rows per game');
}
{ // training changes weights, improves, stops
  const s=await Session.create(wasm,{hidden:[32],seed:5}),log=[];
  await runTraining(s,{guidedActions:5e5,ppoActions:2.5e5,freshCritic:true},m=>log.push(m),()=>false,async()=>{});
  const g0=log.filter(m=>m.phase==='guided'&&m.type==='update'),p=log.filter(m=>m.phase==='ppo'&&m.type==='update');
  assert(g0.at(-1).loss<g0[0].loss);assert(p.length>20&&p.every(m=>Number.isFinite(m.reward+m.valueLoss+m.kl)));assert.equal(log.at(-1).type,'done');
  let n=0;const s2=await Session.create(wasm,{hidden:[8]}),l2=[];await runTraining(s2,{guidedActions:0,ppoActions:1e9,freshCritic:true},m=>l2.push(m),()=>++n>4,async()=>{});assert(l2.at(-1).stopped);
  ok('guided warm-up and PPO run, learn, and stop on request');
}

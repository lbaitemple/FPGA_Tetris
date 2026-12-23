import assert from 'node:assert/strict';import * as g from './game.js';import {Net,gae,exportQ} from './ppo.js';for(const h of [[4,4],[8,8],[16,16],[16,32],[8],[8,8,8]]){let n=new Net(33,h,5),e=g.create(),t=[];for(let i=0;i<100;i++){let x=g.obs(e);assert.equal(x.length,33);let a=n.act(x),r=g.step(e,a.a);t.push({x,...a,r:r.reward,done:r.done});e=r.done?g.create():r.env}gae(t,.99,.95,n.forward(g.obs(e)).v);n.update(t);let q=exportQ(n);assert.equal(q.architecture.at(-1),5);assert.equal(q.biases.at(-1).length,5);assert(q.weights.flat().every(Number.isFinite));let m=new Net(33,h,5);m.load(n.toJSON());assert.deepEqual(m.forward(g.obs(e)).p,n.forward(g.obs(e)).p)}let e=g.create();for(let i=0;i<4;i++)e=g.step(e,4).env;assert.equal(e.p.y,0);e=g.step(e,4).env;assert.equal(e.p.y,1);console.log('Architecture, rollout, update, export, restore and gravity smoke tests passed');

for(const stage of ['center','square','mixed']){for(let i=0;i<5;i++){const e=g.trainingStart(1,g.seeded(i+1),stage);assert.equal(g.obs(e).length,33);assert(e.practice);if(stage!=='mixed'){assert.equal(e.p.type,1);assert.equal(e.board[19].filter(x=>!x).length,2);e.p.x=e.targetX;let state=e;for(let j=0;j<30;j++){const t=g.step(state,g.STAY,g.defaults,3);state=t.env;if(t.locked)break}assert.equal(state.lines,1)}}}
console.log('Valid one-line curriculum starts and real line clearing verified');

// Exhaustive seeded practice generator / teacher sanity checks for all new stages.
for(const stage of ['io','iot','iotjl','all']){
 const active=new Set(g.STAGES[stage].pieces),seen=new Set();
 for(let i=0;i<100;i++){
  let state=g.trainingStart(1,g.seeded(9347+151*i),stage);seen.add(state.p.type);
  assert(active.has(state.p.type));assert(state.clearTargets.length>0);assert.equal(g.obs(state).length,33);
  for(let j=0;j<100;j++){const a=g.demonstrationAction(state);assert(a!==null,'Teacher has a reachable clearing target');const t=g.step(state,a,g.defaults,5);state=t.env;if(t.locked)break}
  assert.equal(state.lines,1,'Every generated one-line exercise must be solvable by real movement and rotations');
 }
 assert.deepEqual([...seen].sort(),[...active].sort());
 const r=g.evaluatePractice({greedy:()=>g.STAY},stage,g.defaults,5,100);
 assert.equal(r.byPiece.reduce((n,x)=>n+x.trials,0),100);assert.equal(r.byPiece.reduce((n,x)=>n+x.cleared,0),r.cleared);
 assert(active.size===r.byPiece.filter(x=>x.trials).length);
}
const perfect={cleared:100,trials:100,byPiece:g.PIECE_NAMES.map((_,i)=>({cleared:i<2?50:0,trials:i<2?50:0}))};
assert(g.mastery(perfect,'io'));assert(!g.mastery({...perfect,cleared:94},'io'));assert(!g.mastery(perfect,'all'));
console.log('All V9 stages generate solvable exercises; stratified evaluation and mastery checks passed');

// Adjustable success criteria: 90% aggregate with a weak piece must only
// qualify if the user explicitly disables/reduces the per-piece threshold.
const uneven={cleared:90,trials:100,byPiece:g.PIECE_NAMES.map((_,i)=>({cleared:i===0?40:i===1?50:0,trials:i<2?50:0}))};
assert(g.mastery(uneven,'io',90,0));assert(g.mastery(uneven,'io',90,80));assert(!g.mastery(uneven,'io',90,90));assert(!g.mastery(uneven,'io',91,0));
console.log('Adjustable overall and per-piece mastery thresholds verified');

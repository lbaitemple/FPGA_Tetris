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

// V12: training can bias weak pieces without changing balanced evaluation.
const {pieceSampling,sampledPiece,evaluationScore,weightedDemoBank,repairEpoch}=await import('./trainer.js');
const {quantizedActor,actorQuantizationInfo,temperActor}=await import('./ppo.js');
const weak={cleared:87,trials:100,byPiece:[20,20,19,0,0,15,13].map((cleared,i)=>({cleared,trials:[3,4].includes(i)?0:20}))};
const probs=pieceSampling('iotjl',weak);assert(Math.abs(probs.reduce((a,v)=>a+v,0)-1)<1e-10);assert(probs[6]>probs[5]&&probs[5]>probs[0]);assert.equal(probs[3],0);assert.equal(probs[4],0);assert(probs[0]>=.08);assert.deepEqual(pieceSampling('iotjl',weak,false),[.2,.2,.2,0,0,.2,.2]);
let draws=Array(7).fill(0),rng=g.seeded(42);for(let i=0;i<10000;i++)draws[sampledPiece(probs,rng)]++;assert(draws[6]>draws[5]&&draws[5]>draws[0]);
const balanced={cleared:87,trials:100,byPiece:[18,18,17,0,0,17,17].map((cleared,i)=>({cleared,trials:[3,4].includes(i)?0:20}))};assert(evaluationScore(balanced,'iotjl')>evaluationScore(weak,'iotjl'));
const qn=new Net(33,[4,4],5);qn.W.at(-1)[0]=300;assert.equal(actorQuantizationInfo(qn).clipped,1);const input=g.obs(g.create());const a=qn.greedy(input);assert(temperActor(qn)<1);assert.equal(qn.greedy(input),a);assert.equal(actorQuantizationInfo(qn).clipped,0);assert(quantizedActor(qn).greedy(input)>=0);
const bank=[];for(let i=0;i<100;i++){let d;while(!d)d=g.sampleDemonstration('iotjl',rng,g.STAGES.iotjl.pieces[i%5]);bank.push(d)}assert(weightedDemoBank(bank,probs,1000).filter(d=>d.type===6).length>300);assert(Number.isFinite(repairEpoch(qn,bank,probs,128,.0001)));
console.log('Adaptive sampling, worst-piece checkpoint ranking, targeted repair and Q8.8 reference verified');

// V13 independent frozen-policy verification (no update and no training counter).
const v13Frozen=new Net(33,[4,4],5),v13Before=JSON.stringify(v13Frozen.toJSON());
const v13Target={overall:100,perPiece:100,confirmations:3};
const v13Result=g.masteryValidation(v13Frozen,'all',g.defaults,5,v13Target);
assert.equal(v13Result.batches.length,3);
assert.equal(new Set(v13Result.batches.map(r=>r.seedOffset)).size,3);
for(const batch of v13Result.batches){assert.equal(batch.trials,700);assert(batch.byPiece.every(r=>r.trials===100))}
assert.equal(JSON.stringify(v13Frozen.toJSON()),v13Before);assert.equal(v13Result.mastered,v13Result.batches.every(r=>r.passed));
const v13Stop=g.masteryValidation(v13Frozen,'all',g.defaults,5,v13Target,false);
assert.equal(v13Stop.batches.length,1);assert.equal(v13Stop.mastered,false);
console.log('V13 frozen actor, balanced validation cohorts and fail-fast verified');

const clearTests=g.lineClearTest();assert(clearTests.every(t=>t.passed));assert.deepEqual(clearTests.map(t=>t.cleared),[1,2,3,4]);
const baseline=g.evaluateFull(null,g.defaults,5,g.FULL_SEEDS.slice(0,5),80,18000,true);assert.equal(baseline.successes,5);assert(baseline.minLines>=10);console.log('V15 engine row-lock/removal tests and empty-board placement-search baseline passed.');

const fs=await import('node:fs');for(const [f,avg] of [['planner-checkpoint.json',22.35],['planner-compact.json',18.95]]){const c=JSON.parse(fs.readFileSync(new URL(f,import.meta.url))),n=new Net(33,c.hidden,40);n.load(c.network);const r=g.evaluatePlanner(n);assert.equal(r.successes,20);assert.equal(r.avgLines,avg);const before=JSON.stringify(n.toJSON());const update=g.plannerPPOUpdate(n,null,{pieces:12,lanes:3,lr:.00005,rng:g.seeded(781)});assert.equal(update.pieces,12);assert(Number.isFinite(update.reward));assert.notEqual(JSON.stringify(n.toJSON()),before);assert(n.optimizerState().t>0)}console.log('Both placement networks clear rows in every one of 20 full games; real masked placement PPO updates verified.');

const falling=g.lineClearFixture(1);falling.board[18][0]=1;assert.equal(falling.lines,0);assert(falling.board[19].some(x=>!x));const locked=g.step(falling,g.STAY,g.defaults,5);assert.equal(locked.cleared,1);assert.equal(locked.env.board[19][0],1);assert.equal(locked.env.board[19].filter(Boolean).length,1);console.log('Blocks above cleared row shift down correctly; active piece does not mutate board before lock.');

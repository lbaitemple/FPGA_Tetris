import assert from 'node:assert/strict';import {Game,encode,ReplyParser,RANGES,quant} from './engine.js';import {Net} from './ppo.js';import * as T from './pong-trainer.js';
const g=new Game(T.seeded(42));assert.equal(g.packet().trim().split(',').length,5);assert.equal(encode(g.observations()),g.packet());
assert.deepEqual(T.inputs(g),g.observations().map((v,i)=>quant(v,...RANGES[i])/127.5-1));
const p=new ReplyParser();assert.deepEqual(p.push('2\r'),[]);assert.equal(p.push('\n4\n')[0].action,2);assert.equal(p.push('0\n')[0].action,0);
for(const h of [[4,4],[8,8],[16,16],[16,32],[4],[4,4,4]]){
 const n=new Net(5,h,3),z=T.trainUpdate(n,T.newEnvs(),T.defaults,{guide:2,entropy:.02,practice:75},.0007);
 assert(Number.isFinite(z.stats.reward));const a=T.floatActor(n),q=T.fixedActor(n);assert.equal(a.architecture.at(-1),3);assert.equal(T.flatten(a).length,T.actorParams(h));assert.equal(T.flatten(q).length,T.actorParams(h));assert([0,1,2].includes(T.fixedChoose(q,g)));assert.equal(n.optimizerState().t>0,true);
 const n2=new Net(5,h,3);n2.load(n.toJSON());n2.restoreOptimizer(n.optimizerState());assert.deepEqual(n.forward(T.inputs(g)),n2.forward(T.inputs(g)));assert.deepEqual(n.optimizerState(),n2.optimizerState())
}
assert.equal(T.actorParams([4,4]),59);
const n=new Net(5,[4,4],3),r1=T.evaluate(n,T.defaults,false,2),r2=T.evaluate(n,T.defaults,false,2);assert.deepEqual(r1,r2);assert.equal(r1.matches,2);assert.equal(r1.shotCount,8);
const e=T.makeEpisode(true,T.seeded(8));assert(e.g.ball.vx>0);let terminal=false;for(let i=0;i<220;i++){const t=T.eventStep(e,1,T.defaults);if(t.done){terminal=true;break}}assert(terminal);
console.log('Pong physics/UART, input normalization, configurable PPO, Adam restore, fixed-point export, and reproducible evaluation passed.');

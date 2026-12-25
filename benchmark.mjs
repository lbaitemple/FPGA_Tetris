// node benchmark.mjs models/actor-128.json [pieces=80]   Float and Q8.8 play on the 20 test seeds.
import fs from 'node:fs';
import {evaluate} from './src/game.js';
import {Actor,QActor} from './src/actor.js';
const [file='models/actor-128.json',pieces='80']=process.argv.slice(2),net=JSON.parse(fs.readFileSync(file)).actor;
for(const [name,a] of [['float',new Actor(net)],['Q8.8',new QActor(net)]]){
  const r=evaluate(b=>a.greedy(b),undefined,+pieces);
  console.log(`${file} ${name}: ${r.rows.toFixed(2)} rows/game, ${r.pieces.toFixed(1)}/${pieces} pieces, survived ${r.survived}/20, min ${r.min} rows${a.saturations?', '+a.saturations+' saturated words':''}`);
}

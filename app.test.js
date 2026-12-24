// DOM/Web Serial integration smoke test without browser binaries or hardware.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {Script} from 'node:vm';
import {Net} from './ppo.js';
import {defaults} from './game.js';
const html=readFileSync(new URL('./index.html',import.meta.url),'utf8');
class Element {
  constructor(id=''){this.id=id;this.children=[];this.dataset={};this.value='';this.disabled=false;this.hidden=false;this.textContent='';this.classList={toggle(){}}}
  append(e){this.children.push(e);if(e.id)elements.set(e.id,e)}
  click(){if(!this.disabled)return this.onclick?.()}
  querySelectorAll(selector){return this.children.filter(e=>e.tagName==='button')}
  querySelector(selector){const tab=selector.match(/data-tab=(\w+)/)?.[1];return this.children.find(e=>e.dataset.tab===tab)}
  getContext(){return new Proxy({}, {get:(o,p)=>o[p]??(()=>{})})}
}
const elements=new Map([...html.matchAll(/id="([^"]+)"/g)].map(m=>[m[1],new Element(m[1])]));
const $=id=>elements.get(id);
for(const [id,value] of Object.entries({mode:'manual',gravity:'500','game-gravity':'500',lr:'0.0007',updates:'1'}))$(id).value=value;
$('rl').hidden=true;
for(const tab of ['play','rl']){const el=new Element();el.tagName='button';el.dataset.tab=tab;$('tabs').append(el)}
globalThis.document={getElementById:$,createElement(tag){const e=new Element();e.tagName=tag;return e},querySelectorAll(s){return s==='.tab'?[$('play'),$('rl')]:s==='#controls button'?$('controls').children:[]},addEventListener(){},hidden:false};
globalThis.window={addEventListener(){}};
globalThis.confirm=()=>true;const storage=new Map();globalThis.localStorage={setItem:(k,v)=>storage.set(k,v),getItem:k=>storage.get(k)};
let tick;globalThis.setInterval=fn=>{tick=fn;return 1};
const packets=[];let respond=true,opened=0,closed=0;
const fakeSerial={async requestPort(){
  let reader;
  return {
    readable:new ReadableStream({start(c){reader=c}}),
    writable:new WritableStream({write(b){packets.push(new TextDecoder().decode(b));if(respond)reader.enqueue(new TextEncoder().encode('3\n'))}}),
    open:async()=>{opened++},close:async()=>{closed++}
  }
},addEventListener(){}};
const blocked=process.argv.includes('--serial-blocked');
const nav=blocked?Object.defineProperty({},'serial',{get(){throw new Error('Serial disabled by browser security policy')}}):{serial:fakeSerial};
Object.defineProperty(globalThis,'navigator',{value:nav,configurable:true});
// Execute the actual delivered index.html's inline scripts, not app.js source.
assert(!/<script[^>]*\bsrc=|<link[^>]*rel="stylesheet"/i.test(html),'Offline HTML must have no external JS or CSS');
const scripts=[...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/gi)].map(m=>m[1]);
assert.equal(scripts.length,2);
scripts.forEach((script,i)=>new Script(script,{filename:'index-inline-'+i+'.js'}).runInThisContext());
assert.equal(window.__tetrisReady,true,$('boot-status').textContent);
assert.equal($('boot-status').hidden,true);

// V17 default is a genuine empty-board I+O student. Legacy full game still works.
assert.match($('reference-source').textContent,/Curriculum Stage B/);
assert.equal($('normal-piece-set').value,'io');
assert(Number($('full-mean').textContent)>10);
assert.equal($('full-success').textContent,'20/20');
$('qtest').click();assert.match($('qresult').textContent,/I \+ O.*Q8.8/);
$('student-o').click();assert.equal($('normal-piece-set').value,'o');
assert.equal(Number($('full-mean').textContent),32);
$('student-play').click();for(let i=0;i<600;i++)tick();assert(Number($('lines').textContent)>0);
$('pause').click();$('tabs').querySelector('[data-tab=rl]').click();
$('student-io').click();$('updates').value='1';$('rollout-size').value='128';$('parallel-envs').value='1';$('minibatch-size').value='32';
await $('student-train').click();assert.match($('progress').textContent,/1 PPO updates/);
assert.match($('applied-stage').textContent,/I \+ O/);
assert.match($('training-notice').textContent,/Run recorded 1 additional PPO updates/);
console.log('V17 empty-board student UI, row clear, Q8.8 and restricted PPO start passed');
$('full-load').click();
// Verify V15 starts with a normal-game actor, not the one-row practice model.
assert.match($('reference-source').textContent,/Normal-game starter actor/);
assert.match($('full-success').textContent,/^[0-9]+\/20$/);
assert(Number($('full-mean').textContent)>0);
assert.match($('engine-results').textContent,/1 row PASS.*4 rows PASS/);
assert.equal($('planner-success').textContent,'20/20');
assert.equal(Number($('planner-mean').textContent),18.95);
// Regression: V15 rejected normal-game target mode. The actual bundled trainer
// must now execute two updates from the embedded 10-update direct starter.
assert.match($('progress').textContent,/10 PPO updates/);
$('training-mode').value='target';$('target-cap').value='2';$('training-mode').onchange();
$('full-target-lines').value='32';$('full-target-rate').value='100';
await $('train').click();assert.match($('progress').textContent,/12 PPO updates/);
assert.match($('training-notice').textContent,/Update cap reached after 2 additional PPO updates/);
assert.match($('target-progress').textContent,/Full-game evaluation/);
$('verify-target').click();assert.match($('training-notice').textContent,/No PPO updates/);
$('training-mode').value='fixed';$('training-mode').onchange();
console.log('V16 normal target regression passed: actual movement PPO updates 10 -> 12.');
// Verify planner training button executes real optimization, independently of movement PPO.
$('planner-mode').value='fixed';$('planner-mode').onchange();$('planner-updates').value='2';
await $('planner-train').click();
assert.equal($('planner-attempted').textContent,'57');
assert.match($('planner-train-status').textContent,/2 new PPO updates executed/);
assert(Number.isFinite(Number($('planner-reward').textContent)));
assert.match($('progress').textContent,/12 PPO updates/);
$('planner-mode').value='target';$('planner-mode').onchange();$('planner-target-lines').value='32';$('planner-target-rate').value='100';$('planner-cap').value='1';
await $('planner-train').click();assert.equal($('planner-attempted').textContent,'58');assert.match($('planner-train-status').textContent,/Update cap reached; target not met/);
$('planner-mode').value='fixed';$('planner-mode').onchange();
console.log('V16 placement PPO regression passed: 3 actual optimizer updates, separate attempted count and reward.');
$('planner-compact').click();assert.equal($('planner-success').textContent,'20/20');assert.equal(Number($('planner-mean').textContent),18.95);
$('planner-reference').click();assert.equal(Number($('planner-mean').textContent),22.35);$('planner-compact').click();assert.equal(Number($('planner-mean').textContent),18.95);
$('planner-qtest').click();assert.match($('planner-qresult').textContent,/Software Q8.8/);
console.log($('planner-qresult').textContent);
$('planner-play').click();for(let i=0;i<260;i++)tick();assert(Number($('lines').textContent)>0,'neural planner demo must clear actual rows');
$('pause').click();$('tabs').querySelector('[data-tab=rl]').click();

assert.equal(storage.size,0);
$('full-compare').click();assert.match($('full-baseline').textContent,/20\/20 games clearing a row/);
$('tabs').querySelector('[data-tab=play]').click();$('row-demo').click();assert.equal($('lines').textContent,0);$('row-lock').click();assert.equal($('lines').textContent,1);assert.match($('row-test-status').textContent,/0 full rows remain/);
$('tabs').querySelector('[data-tab=rl]').click();$('reference-load').click();
// Verify the embedded actor in the exact packaged HTML before legacy smoke tests.
assert.match($('reference-source').textContent,/32 → 32/);
assert.match($('reference-identity').textContent,/MATCH.*LOCKED/);
assert.match($('reference-result').textContent,/3\/3 PASSED/);
assert.match($('reference-details').textContent,/695\/700.*I 97.0%/);
assert.match($('reference-details').textContent,/697\/700.*I 98.0%/);
assert.match($('reference-details').textContent,/699\/700.*I 99.0%/);
const startupProgress=$('progress').textContent;
assert.equal(storage.size,0,'startup must never overwrite browser checkpoints');
await $('train').click();assert.equal($('progress').textContent,startupProgress);assert.match($('training-notice').textContent,/protected/);
$('reference-verify').click();assert.match($('reference-result').textContent,/3\/3 PASSED/);assert.equal($('progress').textContent,startupProgress);
$('reference-unlock').checked=true;$('reference-unlock').onchange();assert.match($('reference-identity').textContent,/MATCH.*unlocked/);
$('reference-load').click();assert.match($('reference-identity').textContent,/MATCH.*LOCKED/);
if(process.env.FAIL_CHECKPOINT){
  const actual=readFileSync(process.env.FAIL_CHECKPOINT,'utf8');
  await $('load').onchange({target:{files:[{name:'tetris-checkpoint (13).json',text:async()=>actual}],value:'test'}});
  assert.match($('reference-source').textContent,/16 → 16/);
  assert.match($('reference-identity').textContent,/DIFFER/);
  assert.match($('reference-result').textContent,/0\/3 passed/);
  assert.match($('reference-details').textContent,/581\/700.*J 52.0%/);
  assert.match($('reference-details').textContent,/590\/700.*J 59.0%/);
  assert.match($('reference-details').textContent,/580\/700.*J 54.0%/);
  $('reference-load').click();
  assert.match($('reference-result').textContent,/3\/3 PASSED/);
  assert.match($('reference-identity').textContent,/MATCH.*LOCKED/);
  console.log('Uploaded failing 16×16 reproduced, then embedded 32×32 restored and passed all three validation batches.');
}
// Exercise all existing functionality using a clean network, equivalent to the V13 initial state.
storage.set('tetris-ppo-v2',JSON.stringify({version:2,hidden:[16,16],network:new Net(33,[16,16],5).toJSON(),weights:defaults,history:[],updates:0,totalActions:0,gravity:500,lr:.0007,config:{gravity:5,entropy:.02,guidance:1,practice:0,stage:'all',demoAssist:0}}));
$('restore').click();assert.match($('reference-identity').textContent,/DIFFER/);storage.clear();
$('tabs').querySelector('[data-tab=play]').click();
const flush=()=>new Promise(r=>setImmediate(r));
assert.equal($('observations').children.length,33);
$('start').click();tick();assert.match($('stats').textContent,/ticks: 1/);
$('pause').click();tick();assert.match($('stats').textContent,/ticks: 1/);
if(!blocked){
await $('connect').click();assert.equal(opened,1);assert.equal($('mode').value,'fpga');assert.equal($('serial-status').dataset.state,'connected');
$('start').click();tick();await flush();assert.match($('stats').textContent,/ticks: 1/);assert.equal($('action-display').textContent,'ROTATE RIGHT');assert.equal(packets[0].trim().split(',').length,33);assert.equal($('serial-rx').textContent,1);
$('pause').click();tick();assert.equal(packets.length,1);
$('pause').click();respond=false;tick();await new Promise(r=>setTimeout(r,230));assert.equal($('serial-status').dataset.state,'fault');assert.equal($('status').textContent,'Serial error');assert.match($('stats').textContent,/ticks: 1/);
await $('disconnect').click();assert.equal(closed,1);assert.equal($('serial-status').dataset.state,'disconnected');
await $('connect').click();assert.equal(opened,2);await $('disconnect').click();
}else{
  assert.match($('serial-environment').textContent,/Manual play and training work/);
  await $('connect').click();assert.match($('serial-status').textContent,/USB-UART unavailable/);
  assert.equal($('status').textContent,'Not connected');
  $('start').click();tick();assert.match($('stats').textContent,/ticks: 1/);
  $('pause').click();
}
$('configure-ppo').click();assert.equal($('rl').hidden,false);assert.equal($('play').hidden,true);
// Both configuration panels are present in the static HTML above training.
assert(html.indexOf('id="architecture-title"')<html.indexOf('id="train"'));
assert(html.indexOf('id="reward-title"')<html.indexOf('id="train"'));
assert.equal($('boot-status').hidden,true);
assert.equal(Number($('r_line').value),5);
assert.match($('pending-hidden').textContent,/16 → 16/);
$('preset').value='4,4';$('preset').onchange();
assert.equal($('layer-1').value,'4');assert.equal($('layer-2').value,'4');
$('r_line').value='7';$('r_line').oninput();
$('build').click();assert.match($('arch').textContent,/33 → 4 → 4 → 5/);assert.equal($('r_line').value,'7');
await $('train').click();assert.match($('notice').textContent,/Apply the edited rewards/);
$('apply').click();assert.match($('reward-status').textContent,/weights retained/);
await $('train').click();assert.match($('progress').textContent,/1 PPO updates/);
$('local').click();let saved=JSON.parse(storage.get('tetris-ppo-v2'));assert.equal(saved.weights.line,7);assert.deepEqual(saved.hidden,[4,4]);
$('layer-count').value='3';$('layer-count').onchange();assert.equal($('layer-row-3').hidden,false);
$('layer-3').value='12';$('layer-3').oninput();assert.match($('pending-hidden').textContent,/4 → 4 → 12/);
$('reward-defaults').click();assert.equal($('r_line').value,5);
$('restore').click();assert.match($('notice').textContent,/Checkpoint loaded/);assert.equal($('layer-count').value,'2');assert.equal($('layer-row-3').hidden,true);assert.equal(Number($('r_line').value),7);
// A second Start must append rather than replace; unchanged Apply retains data.
const old=JSON.parse(storage.get('tetris-ppo-v2'));
$('apply').click();assert.match($('reward-status').textContent,/history retained/);
await $('train').click();assert.match($('progress').textContent,/2 PPO updates/);
$('local').click();let twice=JSON.parse(storage.get('tetris-ppo-v2'));
assert.equal(twice.history.length,2);assert.equal(twice.diagnostics.length,2);assert(Number.isFinite(twice.diagnostics[1].shaped));assert(Number.isFinite(twice.diagnostics[1].entropy));assert.equal(twice.diagnostics[1].success,null);assert.equal(twice.history[0],old.history[0]);
assert(twice.optimizer.t>old.optimizer.t);assert.match($('chart-range').textContent,/Updates 1–2/);
assert(Number.isFinite(Number($('latest-reward').textContent)));
assert(Number.isFinite(Number($('mean-reward').textContent)));
assert.match($('eval-latest').textContent,/lines/);
// Simulate a previously imported 500-update history, then record more updates.
twice.history=Array.from({length:500},(_,i)=>-20+(i%9));twice.updates=500;
storage.set('tetris-ppo-v2',JSON.stringify(twice));$('restore').click();
await $('train').click();$('local').click();const long=JSON.parse(storage.get('tetris-ppo-v2'));
assert.equal(long.history.length,501);assert.equal(long.diagnostics.length,501);assert.equal(long.diagnostics[0],null);assert.equal(long.updates,501);assert.equal(long.history[0],-20);
assert.match($('chart-range').textContent,/Updates 1–501/);
// Legacy V2-V5 import has no optimizer state or added settings.
delete long.optimizer;delete long.config;delete long.evalBaseline;delete long.evalLatest;delete long.latestStats;
storage.set('tetris-ppo-v2',JSON.stringify(long));$('restore').click();
assert.match($('notice').textContent,/Checkpoint loaded/);
await $('train').click();$('local').click();const legacy=JSON.parse(storage.get('tetris-ppo-v2'));
assert.equal(legacy.history.length,502);assert.equal(legacy.updates,502);assert(legacy.optimizer.t>0);
$('practice').value='50';await $('train').click();$('local').click();const changed=JSON.parse(storage.get('tetris-ppo-v2'));
assert.equal(changed.history.length,1);assert.equal(changed.diagnostics.length,1);assert(Number.isFinite(changed.diagnostics[0].greedy));assert.equal(changed.updates,503);assert.equal(changed.latestStats.normalSteps,250);assert.equal(changed.latestStats.practiceSteps,250);
$('easy-setup').click();assert.equal($('practice-stage').value,'center');assert.equal($('practice').value,'100');assert.equal($('gravity').value,'300');
// Load the actual trained V7 benchmark, whose greedy stage-1 success is 100%.
const sample=JSON.parse(readFileSync(new URL('./samples/tetris-one-line-stage1-checkpoint.json',import.meta.url),'utf8'));
storage.set('tetris-ppo-v2',JSON.stringify(sample));$('restore').click();
assert.match($('applied-stage').textContent,/Stage 1/);
assert.match($('preview-context').textContent,/Stage 1/);
$('preview-toggle').click();
for(let i=0;i<20;i++)tick();
assert.match($('preview-result').textContent,/Line cleared!/);
assert.match($('previewstats').textContent,/Lines cleared: 1 · Actions: 12/);
assert.match($('preview-record').textContent,/Attempts: 1|attempts: 1/);
const frozen=$('previewstats').textContent;for(let i=0;i<20;i++)tick();
assert.equal($('previewstats').textContent,frozen,'Completed practice result remains visible');
$('local').click();const imported=JSON.parse(storage.get('tetris-ppo-v2'));
assert.deepEqual(imported.history,sample.history);assert.deepEqual(imported.network,sample.network);
assert.equal(imported.diagnostics.length,200);assert.equal(imported.diagnostics[0],null);assert.equal(imported.diagnostics[199].greedy,100);
$('preview-mode').value='normal';$('preview-mode').onchange();
assert.match($('preview-context').textContent,/Normal gameplay/);
assert.match($('previewstats').textContent,/Lines cleared: 0 · Actions: 0/);
$('preview-toggle').click();tick();assert.match($('previewstats').textContent,/Actions: 1/);
$('preview-toggle').click();tick();assert.match($('previewstats').textContent,/Actions: 1/);
$('preview-mode').value='practice';$('preview-mode').onchange();
$('practice-stage').value='square';$('practice-stage').onchange();assert.match($('preview-context').textContent,/Stage 2/);
assert.match($('applied-stage').textContent,/Stage 1/);
// V9 settings from stage 3A, evaluate the actual old checkpoint on the new group.
$('setup-3a').click();assert.equal($('practice-stage').value,'io');assert.equal($('practice').value,'100');assert.equal($('demo-assist').value,'8');
assert.match($('preview-context').textContent,/Stage 3A/);
$('demo-assist').value='0';$('updates').value='1';await $('train').click();
$('local').click();const newStage=JSON.parse(storage.get('tetris-ppo-v2'));
assert.equal(newStage.config.stage,'io');assert.equal(newStage.config.demoAssist,0);assert.equal(newStage.practiceLatest.byPiece[0].trials,50);assert.equal(newStage.practiceLatest.byPiece[1].trials,50);assert.equal(newStage.practiceLatest.byPiece[2].trials,0);
assert.match($('piece-rate-0').textContent,/\/50/);assert.equal($('piece-row-2').hidden,true);assert(newStage.bestNetwork);
$('restore-best').click();assert.match($('notice').textContent,/Best evaluated actor restored/);
$('local').click();const restoredBest=JSON.parse(storage.get('tetris-ppo-v2'));assert.equal(restoredBest.updates,newStage.updates);assert.equal(restoredBest.history.length,0);assert.deepEqual(restoredBest.network,newStage.bestNetwork);
// Run and pause the optional demonstration warm-start. It must not count as PPO.
$('setup-3a').click();
const warmRun=$('warm-start').click();$('stop').click();await warmRun;
$('local').click();const warmed=JSON.parse(storage.get('tetris-ppo-v2'));
assert.equal(warmed.updates,restoredBest.updates);assert.equal(warmed.lastWarmStart.stage,'io');assert.equal(warmed.lastWarmStart.epochs,1);assert.equal(warmed.history.length,0);
assert.match($('warm-status').textContent,/no PPO updates counted/);assert.equal(warmed.config.demoAssist,8);
// Target mode: already-mastered actor must stop before any additional update.
storage.set('tetris-ppo-v2',JSON.stringify(sample));$('restore').click();
$('training-mode').value='target';$('training-mode').onchange();
$('target-success').value='90';$('target-piece').value='90';$('target-confirmations').value='3';$('target-cap').value='0';$('target-confirmations').onchange();
await $('train').click();assert.match($('training-notice').textContent,/Target reached: 100%/);
assert.match($('progress').textContent,/200 PPO updates/);
let targetSaved=JSON.parse(storage.get('tetris-ppo-target-v10'));
assert.equal(targetSaved.updates,200);assert.equal(targetSaved.targetPlan.overall,90);assert.equal(targetSaved.targetPlan.mode,'target');
assert.deepEqual(targetSaved.network,sample.network);assert.equal(targetSaved.targetVerification.passed,3);assert.equal(targetSaved.targetVerification.batches.length,3);assert.equal(new Set(targetSaved.targetVerification.batches.map(b=>b.seedOffset)).size,3);assert.equal(JSON.parse(storage.get('tetris-ppo-v2')).updates,200);
assert.match($('target-progress').textContent,/100% \/ 90% target/);
// A deliberately weak frozen actor must fail; demanding additional confirmations alone cannot force PPO.
const weak=JSON.parse(JSON.stringify(sample));
weak.network.weights=weak.network.weights.map(layer=>layer.map(()=>0));weak.network.biases=weak.network.biases.map(layer=>layer.map(()=>0));weak.network.biases.at(-1)[4]=5;weak.optimizer=null;
weak.bestNetwork=null;weak.bestPractice=null;weak.practiceLatest=null;weak.practiceBaseline=null;weak.targetPlan={mode:'target',overall:95,perPiece:95,confirmations:3,cap:1};
storage.set('tetris-ppo-v2',JSON.stringify(weak));$('restore').click();assert.match($('mastery-status').textContent,/0\/3 independent/);
$('verify-target').click();assert.match($('training-notice').textContent,/Target not met/);
$('local').click();assert.deepEqual(JSON.parse(storage.get('tetris-ppo-v2')).network,weak.network);
$('target-confirmations').value='10';$('target-confirmations').onchange();
$('target-cap').value='1';$('target-cap').onchange();
await $('train').click();assert.match($('training-notice').textContent,/Update cap reached/);
$('local').click();let capped=JSON.parse(storage.get('tetris-ppo-v2'));
assert.equal(capped.updates,201);assert.equal(capped.history.length,201);assert(capped.masteryStreak<10);
assert.equal(JSON.parse(storage.get('tetris-ppo-target-v10')).updates,200);
// Adjust target during active run; the change affects only the success confirmation,
// not the active network or previously recorded reward history.
$('target-cap').value='2';$('target-cap').onchange();
const liveRun=$('train').click();
$('target-success').value='1';$('target-piece').value='0';$('target-confirmations').value='1';$('target-success').onchange();
await liveRun;assert.match($('training-notice').textContent,/Target reached/);
$('local').click();const live=JSON.parse(storage.get('tetris-ppo-v2'));
assert.equal(live.updates,203);assert.equal(live.history.length,203);assert.deepEqual(live.history.slice(0,201),capped.history);
assert.equal(live.targetPlan.overall,1);assert.equal(live.targetPlan.perPiece,0);
assert.equal(JSON.parse(storage.get('tetris-ppo-target-v10')).updates,203);
// No-limit run can be paused, even if the target cannot yet be confirmed.
$('target-success').value='100';$('target-piece').value='100';$('target-confirmations').value='10';$('target-cap').value='0';$('target-success').onchange();
const unlimited=$('train').click();$('stop').click();await unlimited;
assert.match($('training-notice').textContent,/Paused after 1 additional PPO updates/);
$('local').click();const paused=JSON.parse(storage.get('tetris-ppo-v2'));
assert.equal(paused.updates,204);assert.equal(paused.history.length,204);assert.equal(paused.targetPlan.cap,0);
// Restore successful target checkpoint, independent of the regular save.
$('restore-target').click();assert.match($('progress').textContent,/203 PPO updates/);assert.equal($('target-success').value,'1');
storage.set('tetris-ppo-v2',JSON.stringify(sample));$('restore').click();
$('training-mode').value='target';$('target-success').value='90';$('target-piece').value='90';$('target-confirmations').value='1';$('target-cap').value='0';$('training-mode').onchange();
$('auto-advance').checked=true;await $('train').click();
assert.equal($('practice-stage').value,'square');assert.match($('applied-stage').textContent,/Stage 1/);
assert.equal(JSON.parse(storage.get('tetris-ppo-target-v10')).config.stage,'center');
assert.equal(JSON.parse(storage.get('tetris-ppo-target-v10')).updates,200);
assert.match($('training-notice').textContent,/Next stage selected/);
// V11 compute controls, variable rollout count and backwards-compatible checkpoint.
$('auto-advance').checked=false;
storage.set('tetris-ppo-v2',JSON.stringify(sample));$('restore').click();
assert.equal($('compute-backend').value,'cpu');assert.equal($('rollout-size').value,'500');assert.match($('progress').textContent,/100,000 simulated training actions/);
$('m3-preset').click();assert.equal($('compute-backend').value,'webgpu');assert.equal($('parallel-envs').value,'32');assert.equal($('rollout-size').value,'2048');assert.equal($('minibatch-size').value,'128');
await $('test-webgpu').click();assert.match($('gpu-status').textContent,/WebGPU test failed/); // No GPU on mocked DOM.
$('compute-backend').value='cpu';$('compute-backend').onchange();
$('parallel-envs').value='8';$('rollout-size').value='256';$('minibatch-size').value='32';$('training-mode').value='fixed';$('training-mode').onchange();$('updates').value='2';
await $('train').click();$('local').click();
const v11=JSON.parse(storage.get('tetris-ppo-v2'));
assert.equal(v11.updates,202);assert.equal(v11.totalActions,100512);assert.equal(v11.compute.rollout,256);assert.equal(v11.compute.parallel,8);
assert.equal(v11.history.length,2);assert.equal(v11.latestStats.practiceSteps,256);assert.match($('progress').textContent,/100,512 simulated training actions/);assert(Number($('perf-actions').textContent)>0);assert.match($('perf-optimize').textContent,/ms/);
$('restore').click();assert.equal($('rollout-size').value,'256');assert.match($('progress').textContent,/100,512 simulated training actions/);
// GPU initialization failure must be explicit and must not change weights or counts.
$('compute-backend').value='webgpu';$('compute-backend').onchange();$('updates').value='1';
await $('train').click();assert.match($('training-notice').textContent,/Training stopped: WebGPU/);
$('local').click();const failedGPU=JSON.parse(storage.get('tetris-ppo-v2'));assert.equal(failedGPU.updates,202);assert.equal(failedGPU.totalActions,100512);assert.deepEqual(failedGPU.network,v11.network);
console.log('Exact standalone HTML integration passed: '+(blocked?'restricted Web Serial does not block startup or training':'gameplay, mock serial action, pause, timeout and reconnect')+', reward editor, PPO update and checkpoint.');

// V12 plateau stop must not be reported as target mastery or overwrite its save.
$('auto-advance').checked=false;storage.set('tetris-ppo-v2',JSON.stringify(weak));$('restore').click();
$('training-mode').value='target';$('target-success').value='100';$('target-piece').value='100';$('target-confirmations').value='10';$('target-cap').value='0';$('training-mode').onchange();
$('plateau-patience').value='1';$('plateau-patience').onchange();$('lr').value='0.000000000001';$('rollout-size').value='64';$('minibatch-size').value='32';
await $('train').click();assert.match($('training-notice').textContent,/Plateau stop/);
const plateau=JSON.parse(storage.get('tetris-ppo-plateau-v12'));assert.equal(plateau.updates,225);assert.equal(plateau.adaptivePlan.patience,1);assert(plateau.bestNetwork);assert.equal(JSON.parse(storage.get('tetris-ppo-target-v10')).updates,200);
$('restore-plateau').click();assert.match($('progress').textContent,/225 PPO updates/);
$('qtest').click();assert.match($('qresult').textContent,/fresh 1,000 trials: float/);
console.log('V12 plateau save/restore and fixed-point evaluation UI passed');
if(process.env.CHECKPOINT_PATH){
  const repaired=JSON.parse(readFileSync(process.env.CHECKPOINT_PATH,'utf8'));
  storage.set('tetris-ppo-v2',JSON.stringify(repaired));$('restore').click();
  assert.match($('target-progress').textContent,/TARGET REACHED/);
  assert.match($('mastery-status').textContent,/3\/3 independent frozen-policy batches passed/);
  assert.match($('checkpoint-notice').textContent,/target reached/);
  $('verify-target').click();assert.match($('training-notice').textContent,/3\/3 independent batches passed/);
  const verified=JSON.parse(storage.get('tetris-ppo-target-v10'));
  assert.equal(verified.updates,repaired.updates);assert.deepEqual(verified.network,repaired.network);
  assert.equal(verified.targetVerification.batches.reduce((sum,b)=>sum+b.trials,0),2100);
  await $('train').click();assert.match($('training-notice').textContent,/0 additional PPO updates/);
  assert.deepEqual(JSON.parse(storage.get('tetris-ppo-target-v10')).network,repaired.network);
  console.log('V13 delivered Stage 3D checkpoint achieves 3/3 with zero PPO updates, through exact standalone HTML.');
}

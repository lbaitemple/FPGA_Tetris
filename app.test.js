// DOM/Web Serial integration smoke test without browser binaries or hardware.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {Script} from 'node:vm';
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
console.log('Exact standalone HTML integration passed: '+(blocked?'restricted Web Serial does not block startup or training':'gameplay, mock serial action, pause, timeout and reconnect')+', reward editor, PPO update and checkpoint.');

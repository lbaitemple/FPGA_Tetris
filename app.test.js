import assert from 'node:assert/strict';import {readFileSync} from 'node:fs';import {Script} from 'node:vm';
const html=readFileSync(new URL('./index.html',import.meta.url),'utf8');
class El{constructor(id=''){this.id=id;this.value='';this.hidden=false;this.disabled=false;this.children=[];this.dataset={};this.classList={toggle(){}};this.textContent='';this.innerHTML='';this.width=id==='reward-chart'?1000:640;this.height=id==='reward-chart'?320:360}click(){if(!this.disabled)return this.onclick?.()}append(e){this.children.push(e)}setAttribute(){}addEventListener(){}getContext(){return new Proxy({},{get:(o,k)=>o[k]??(()=>{})})}}
const elements=new Map([...html.matchAll(/id="([^"]+)"/g)].map(m=>[m[1],new El(m[1])]));const $=id=>elements.get(id);
for(const [id,value] of Object.entries({mode:'human','ball-speed':'1',updates:'1',lr:'.0007'}))$(id).value=value;
$('rl-panel').hidden=true;
globalThis.document={getElementById:$,createElement:()=>new El(),querySelectorAll:()=>[],addEventListener(){},hidden:false,activeElement:null};globalThis.window={addEventListener(){}};globalThis.requestAnimationFrame=()=>1;globalThis.confirm=()=>true;
const storage=new Map();globalThis.localStorage={setItem:(k,v)=>storage.set(k,v),getItem:k=>storage.get(k)};
const timers=new Map();globalThis.setInterval=(fn,n)=>{timers.set(n,fn);return 1};
let packets=[],closed=0,opened=0;
const serial={async requestPort(){let reader;return {readable:new ReadableStream({start(c){reader=c}}),writable:new WritableStream({write(b){packets.push(new TextDecoder().decode(b));reader.enqueue(new TextEncoder().encode('2\n'))}}),open:async o=>{assert.equal(o.baudRate,115200);opened++},close:async()=>{closed++}}},addEventListener(){}};
const blocked=process.argv.includes('--serial-blocked');Object.defineProperty(globalThis,'navigator',{value:blocked?Object.defineProperty({},'serial',{get(){throw Error('blocked by browser')}}):{serial},configurable:true});
assert(!/<script[^>]*\bsrc=|<link[^>]*rel="stylesheet"/i.test(html));const scripts=[...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/gi)].map(m=>m[1]);assert.equal(scripts.length,2);for(const s of scripts)new Script(s).runInThisContext();assert(window.__pongReady,$('boot-status').textContent);assert($('boot-status').hidden);
$('pause').click();timers.get(20)();timers.get(100)();assert.equal($('game-state').textContent,'In play');$('pause').click();
if(!blocked){await $('connect').click();assert.equal(opened,1);assert.equal($('mode').value,'fpga');$('pause').click();timers.get(20)();await new Promise(r=>setImmediate(r));timers.get(20)();timers.get(100)();assert.equal($('action').textContent,'DOWN');assert.equal(packets[0].trim().split(',').length,5);await new Promise(r=>setImmediate(r));await $('disconnect').click();assert.equal(closed,1)}
else{await $('connect').click();assert.match($('status').textContent,/Web Serial unavailable/)}
$('tab-rl').click();assert.equal($('rl-panel').hidden,false);
$('preset').value='8,8';$('preset').onchange();$('build').click();assert.match($('arch').textContent,/5 → 8 → 8 → 3/);
$('reward-return').value='1';$('apply-rewards').click();await $('train').click();assert.equal($('total-updates').textContent,'1');$('local').click();let c=JSON.parse(storage.get('pong-ppo-v7'));assert.equal(c.history.length,1);const prior=c.history[0];assert(c.optimizer.t>0);
$('apply-rewards').click();await $('train').click();$('local').click();c=JSON.parse(storage.get('pong-ppo-v7'));assert.equal(c.history.length,2);assert.equal(c.history[0],prior);assert.match($('chart-range').textContent,/Updates 1–2/);assert(c.optimizer.t>0);
c.updates=500;c.history=Array(500).fill(-1);storage.set('pong-ppo-v7',JSON.stringify(c));$('restore').click();await $('train').click();$('local').click();c=JSON.parse(storage.get('pong-ppo-v7'));assert.equal(c.history.length,501);assert.equal(c.updates,501);assert.match($('chart-range').textContent,/Updates 1–501/);
assert.match($('eval-current').textContent,/wins/);assert.match($('eval-fixed').textContent,/returns/);$('practice').value='50';await $('train').click();$('local').click();c=JSON.parse(storage.get('pong-ppo-v7'));assert.equal(c.history.length,1);assert.equal(c.updates,502);
console.log('Packaged HTML: startup, '+(blocked?'restricted Web Serial':'mock UART connection and FPGA reply')+', editable rewards/architecture, repeated PPO runs, >500 history, checkpoint restore, fixed evaluation passed.');

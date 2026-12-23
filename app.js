import {Net,gae,exportQ} from './ppo.js';import * as game from './game.js';
import {SerialController} from './serial.js';
const $=id=>document.getElementById(id);let hidden=[16,16],net=new Net(33,hidden,5),env=game.create(),preview=game.create(),trainEnv=game.create(),running=false,training=false,history=[],updates=0,weights={...game.defaults},pending=4;const notice=(s,section)=>{$('notice').textContent=s;if(section)$(''+section+'-notice').textContent=s};const gravity=()=>Math.max(1,Math.round(Number($('gravity').value)/100)||5);const draw=(id,e)=>game.draw($(id).getContext('2d'),e);// The observation display uses the exact same bytes consumed by the PPO actor.
const observationRows=game.OBS_NAMES.map((name,i)=>{
  const row=document.createElement('tr');
  for(const value of [i+' · '+name,'—','—']){
    const cell=document.createElement('td');cell.textContent=value;row.append(cell);
  }
  $('observations').append(row);return row;
});
function render(){
  draw('game',env);$('stats').textContent=game.stats(env);$('lines').textContent=env.lines;
  const raw=game.rawObs(env),q=game.uartObs(env);
  observationRows.forEach((row,i)=>{row.children[1].textContent=raw[i];row.children[2].textContent=q[i]});
}
let session=0,started=false,lastAction=game.STAY;
const mode=()=>$('mode').value;
const setGameStatus=message=>$('status').textContent=message;
function pauseGame(message='Paused'){running=false;pending=game.STAY;session++;setGameStatus(message)}
const serial=new SerialController(s=>{
  $('serial-status').textContent=s.message;$('serial-status').dataset.state=s.state;
  $('connect').disabled=s.state!=='disconnected';$('disconnect').disabled=!['connected','fault'].includes(s.state);
  $('serial-tx').textContent=s.tx;$('serial-rx').textContent=s.rx;$('serial-invalid').textContent=s.invalid;
  $('last-tx').textContent=s.lastTx||'—';
  $('last-rx').textContent=s.lastRx!==''?s.lastRx+' · '+game.ACTIONS[Number(s.lastRx)]:'—';
  if(s.state==='fault'&&mode()==='fpga')pauseGame('Serial error');
});
serial.notify();
const help={manual:'Use ← / → to move, Z / X to rotate. Gravity drops the piece automatically.',ai:'The trained PPO actor runs in the browser using all 33 observations.',fpga:'The browser sends observations to the DE10-Lite. The FPGA calculates the actor output and sends one action back.'};
function updateMode(){pauseGame(started?'Paused':'Ready');$('mode-help').textContent=help[mode()];document.querySelectorAll('#controls button').forEach(b=>b.disabled=mode()!=='manual')}
function validStart(){
  if(mode()==='fpga'&&serial.state!=='connected'){
    setGameStatus('Connect serial first');return false;
  }
  if(mode()==='fpga'&&serial.pending){
    setGameStatus('Waiting for previous reply');return false;
  }
  return true;
}
$('connect').onclick=async()=>{
  pauseGame('Connecting');
  try{
    if(!serialAPI)throw new Error("USB-UART unavailable here. Open using desktop Chrome or Edge on HTTPS or localhost.");
    await serial.connect(serialAPI);
    if(serial.state==='connected'){$('mode').value='fpga';updateMode();setGameStatus('FPGA ready')}
  }catch(err){
    setGameStatus('Not connected');
    $('serial-status').textContent=err.name==='NotFoundError'?'No port selected.':err.message;
  }
};
$('disconnect').onclick=async()=>{if(mode()==='fpga')pauseGame('Disconnected');await serial.disconnect()};
// Some file URLs, embedded browsers, or restricted contexts do not expose
// Web Serial (or throw when reading it). This must not prevent the lab from starting.
let serialAPI;
try{serialAPI=globalThis.navigator?.serial}catch{}
if(serialAPI?.addEventListener){
  serialAPI.addEventListener('disconnect',ev=>{if(ev.target===serial.port||ev.port===serial.port)serial.fail('USB-UART adapter removed. Reconnect to continue.')});
}
if(!serialAPI)$('serial-environment').textContent='Manual play and training work here. For USB-UART, use desktop Chrome or Edge on HTTPS or localhost.';

const playGravity=()=>Math.round(Number($('game-gravity').value)/game.TICK);
$('game-gravity').oninput=()=>$('gravity-display').textContent=$('game-gravity').value+' ms / row';
function applyAction(action){
  lastAction=action;$('action-display').textContent=game.ACTIONS[action];
  const t=game.step(env,action,weights,playGravity());
  env=t.env;render();
  if(t.done)pauseGame('Game over');
}
function chart(){let c=$('chart'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);x.strokeStyle='#62dfc3';x.beginPath();let lo=Math.min(...history),hi=Math.max(...history);history.forEach((v,i)=>{let a=10+i/Math.max(1,history.length-1)*(c.width-20),b=c.height-10-(v-lo)/(hi-lo||1)*(c.height-20);i?x.lineTo(a,b):x.moveTo(a,b)});x.stroke();$('progress').textContent=`${updates} PPO updates · last rollout reward ${history.at(-1)?.toFixed(2)??'—'}`;$('arch').textContent=`Actor: 33 → ${hidden.join(' → ')} → 5 | Critic: shared trunk → 1 | Actor parameters: ${[33,...hidden].reduce((s,n,i)=>s+(n+1)*[...hidden,5][i],0)}`}
$('tabs').querySelectorAll('button').forEach(b=>b.onclick=()=>{
  if(b.dataset.tab!=='play')pauseGame(started?'Paused':'Ready');
  else if(training)training=false;
  document.querySelectorAll('.tab').forEach(t=>t.hidden=t.id!==b.dataset.tab);
  $('tabs').querySelectorAll('button').forEach(x=>x.classList.toggle('active',x===b));
});
$('start').onclick=()=>{
  if(!validStart())return;
  session++;env=game.create();pending=game.STAY;lastAction=game.STAY;
  $('action-display').textContent=game.ACTIONS[lastAction];started=true;running=true;setGameStatus('Playing');render();
};
$('pause').onclick=()=>{
  if(running){pauseGame();return}
  if(!started||env.done||!validStart())return;
  session++;pending=game.STAY;running=true;setGameStatus('Playing');
};
$('mode').onchange=updateMode;
for(let i=0;i<5;i++){let b=document.createElement('button');b.textContent=game.ACTIONS[i];b.onclick=()=>{if(running&&mode()==='manual')pending=i};$('controls').append(b)}
window.addEventListener('keydown',e=>{
  if(e.target?.matches?.('input,select,textarea,button')||$('play').hidden)return;
  let a=game.keys[e.key.toLowerCase()]??game.keys[e.key];
  if(a!==undefined&&running&&mode()==='manual'){e.preventDefault();pending=a}
});
document.addEventListener('visibilitychange',()=>{if(document.hidden&&running)pauseGame()});
setInterval(()=>{
  if(running){
    if(mode()==='fpga'){
      if(serial.ready){
        // Each validated reply advances exactly ONE tick. Do not reuse a stale movement
        // or rotation. A delayed response cannot affect a restarted/paused game.
        const requestSession=session;
        serial.request(game.uartObs(env)).then(action=>{
          if(running&&session===requestSession&&mode()==='fpga')applyAction(action);
        }).catch(()=>{if(running&&session===requestSession&&mode()==='fpga')pauseGame('Serial error')});
      }else if(serial.state!=='connected')pauseGame('Serial error');
    }else{applyAction(mode()==='ai'?net.greedy(game.obs(env)):pending);pending=game.STAY}
  }
  if(!$('rl').hidden){
    if(preview.done)preview=game.create();
    preview=game.step(preview,net.greedy(game.obs(preview)),weights,gravity()).env;
    draw('preview',preview);$('previewstats').textContent=game.stats(preview)
  }
},game.TICK);
$('newpreview').onclick=()=>preview=game.create();
$('playpolicy').onclick=()=>{$('mode').value='ai';updateMode();$('tabs').querySelector('[data-tab=play]').click();$('start').click()};
updateMode();
// Configuration is visible in the initial HTML and edited directly using per-layer controls.
const presets=['4,4','8,8','16,16','16,32','32,32','64,64'];
const layerFields=Array.from({length:4},(_,i)=>$('layer-'+(i+1)));
const layerRows=Array.from({length:4},(_,i)=>$('layer-row-'+(i+1)));
function validHidden(h){return Array.isArray(h)&&h.length>=1&&h.length<=4&&h.every(n=>Number.isInteger(n)&&n>=2&&n<=128)}
function actorParams(h){return [33,...h].reduce((sum,n,i)=>sum+(n+1)*[...h,5][i],0)}
function proposedHidden(){
  return layerFields.slice(0,Number($('layer-count').value)).map(input=>input.value===''?NaN:Number(input.value));
}
function refreshArchitecture(){
  const count=Number($('layer-count').value),h=proposedHidden();
  layerRows.forEach((row,i)=>row.hidden=i>=count);
  $('preset').value=presets.includes(h.join(','))?h.join(','):'';
  if(!validHidden(h)){
    $('pending-hidden').textContent='Invalid';
    $('pending-params').textContent='Enter 2–128 neurons per layer.';
    return;
  }
  const params=actorParams(h);
  $('pending-hidden').textContent=h.join(' → ');
  $('pending-params').textContent=params.toLocaleString()+' actor parameters · '+(params*2).toLocaleString()+' bytes in Q8.8';
  $('architecture-status').textContent=h.join(',')===hidden.join(',')?'Current architecture':'Proposed configuration — click Build new network to apply.';
}
function setProposed(h){
  $('layer-count').value=String(h.length);
  layerFields.forEach((field,i)=>field.value=String(h[i]??16));
  refreshArchitecture();
}
function sync(){
  for(const k of Object.keys(game.defaults))$('r_'+k).value=weights[k];
  setProposed(hidden);$('reward-status').textContent='Current applied rewards';chart();
}
function idle(){if(training){notice('Pause training first.');return false}return true}
$('preset').onchange=()=>{if($('preset').value)setProposed($('preset').value.split(',').map(Number))};
$('layer-count').onchange=refreshArchitecture;
layerFields.forEach(field=>field.oninput=refreshArchitecture);
$('build').onclick=()=>{
  if(!idle())return;
  const h=proposedHidden();
  if(!validHidden(h)){$('architecture-status').textContent='Use 1–4 layers of 2–128 neurons.';return}
  if(!confirm('Discard current network and training history?'))return;
  hidden=h;net=new Net(33,h,5);history=[];updates=0;trainEnv=game.create();setProposed(hidden);chart();
  $('architecture-status').textContent='New network initialized: 33 → '+h.join(' → ')+' → 5';notice('New network initialized');
};
$('reward-defaults').onclick=()=>{
  for(const k of Object.keys(game.defaults))$('r_'+k).value=game.defaults[k];
  $('reward-status').textContent='Defaults entered — click Apply rewards to use them.';
};
for(const k of Object.keys(game.defaults))$('r_'+k).oninput=()=>$('reward-status').textContent='Edited values — click Apply rewards to use them.';
$('apply').onclick=()=>{
  if(!idle())return;
  const w=Object.fromEntries(Object.keys(game.defaults).map(k=>[k,$('r_'+k).value===''?NaN:Number($('r_'+k).value)]));
  if(Object.values(w).some(v=>!Number.isFinite(v)||v<0||v>100)){$('reward-status').textContent='Rewards must be between 0 and 100.';return}
  weights=w;history=[];chart();$('reward-status').textContent='Rewards applied; weights retained';notice('Rewards applied; weights retained');
};
$('configure-ppo').onclick=()=>$('tabs').querySelector('[data-tab=rl]').click();
$('train').onclick=async()=>{if(training)return;if(proposedHidden().join(',')!==hidden.join(',')){notice('Build the proposed network or restore the current architecture first.','training');return}if(Object.keys(game.defaults).some(k=>$('r_'+k).value===''||Number($('r_'+k).value)!==weights[k])){notice('Apply the edited rewards before training.','training');return}let n=Number($('updates').value),lr=Number($('lr').value);if(!Number.isInteger(n)||n<1||n>10000||!(lr>0&&lr<=.01))return notice('Invalid updates or learning rate','training');training=true;$('train').disabled=true;let g=gravity();try{for(let u=0;u<n&&training;u++){let traj=[],reward=0;for(let k=0;k<500;k++){let x=game.obs(trainEnv),act=net.act(x),t=game.step(trainEnv,act.a,weights,g);traj.push({x,...act,r:t.reward,done:t.done});reward+=t.reward;trainEnv=t.done?game.create():t.env}gae(traj,.99,.95,net.forward(game.obs(trainEnv)).v);net.update(traj,3,lr);updates++;history.push(reward);if(history.length>500)history.shift();chart();await new Promise(r=>setTimeout(r,0))}}finally{training=false;$('train').disabled=false;notice('Training paused or complete','training')}};$('stop').onclick=()=>training=false;
function checkpoint(){return {version:2,hidden,network:net.toJSON(),weights,history,updates,lr:Number($('lr').value),gravity:Number($('gravity').value)}}function load(c){if(!idle())return;if(c.version!==2||!validHidden(c.hidden))throw Error('Incompatible checkpoint');let n=new Net(33,c.hidden,5);if(JSON.stringify(c.network.architecture)!==JSON.stringify(n.layers)||!['weights','biases'].every((k)=>Array.isArray(c.network[k])&&c.network[k].length===n.W.length&&c.network[k].every((a,i)=>Array.isArray(a)&&a.length===(k==='weights'?n.W[i]:n.B[i]).length&&a.every(Number.isFinite))))throw Error('Invalid network');if(!Object.keys(game.defaults).every(k=>Number.isFinite(c.weights?.[k])&&c.weights[k]>=0&&c.weights[k]<=100)||!Array.isArray(c.history)||!c.history.every(Number.isFinite)||!Number.isInteger(c.updates)||c.updates<0)throw Error('Invalid checkpoint metadata');n.load(c.network);net=n;hidden=c.hidden;weights=c.weights;history=c.history.slice(-500);updates=c.updates;$('lr').value=c.lr;$('gravity').value=c.gravity;trainEnv=game.create();sync();notice('Checkpoint loaded; ready to continue training','checkpoint')}
function download(name,data){let url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}$('save').onclick=()=>download('tetris-checkpoint.json',checkpoint());$('load').onchange=async e=>{try{load(JSON.parse(await e.target.files[0].text()))}catch(err){notice(err.message)}e.target.value=''};$('local').onclick=()=>{try{localStorage.setItem('tetris-ppo-v2',JSON.stringify(checkpoint()));notice('Saved in browser','checkpoint')}catch(e){notice(e.message)}};$('restore').onclick=()=>{try{load(JSON.parse(localStorage.getItem('tetris-ppo-v2')||'null'))}catch(e){notice('No valid browser checkpoint: '+e.message,'checkpoint')}};$('export').onclick=()=>{let p=net.toJSON();p.architecture[p.architecture.length-1]=5;p.weights[p.weights.length-1]=p.weights.at(-1).slice(0,5*hidden.at(-1));p.biases[p.biases.length-1]=p.biases.at(-1).slice(0,5);download('tetris-actor.json',p)};$('qexport').onclick=()=>download('tetris-actor-q8_8.json',exportQ(net));render();sync();$('boot-status').hidden=true;

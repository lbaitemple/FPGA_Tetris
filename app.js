import {Net,gae,exportQ} from './ppo.js';import * as game from './game.js';
import {SerialController} from './serial.js';
import {ROLLOUT,trainUpdate,newTrainingEnvs} from './trainer.js';
const $=id=>document.getElementById(id);let hidden=[16,16],net=new Net(33,hidden,5),env=game.create(),preview=game.create(),trainEnvs=newTrainingEnvs(),running=false,training=false,history=[],updates=0,weights={...game.defaults},pending=4;let config={gravity:5,entropy:.02,guidance:1,practice:0,stage:"mixed"},latestStats=null,evalBaseline=null,evalLatest=null,practiceBaseline=null,practiceLatest=null,run=0,runGoal=0,runStart=0;const MAX_HISTORY=10000;const notice=(s,section)=>{$('notice').textContent=s;if(section)$(''+section+'-notice').textContent=s};const gravity=()=>Math.max(1,Math.round(Number($('gravity').value)/100)||5);const draw=(id,e)=>game.draw($(id).getContext('2d'),e);// The observation display uses the exact same bytes consumed by the PPO actor.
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
function mean(a){return a.length?a.reduce((sum,v)=>sum+v,0)/a.length:NaN}
const fmt=(n,digits=2)=>Number.isFinite(n)?n.toFixed(digits):'—';
function chart(){
  const c=$('chart'),x=c.getContext('2d'),W=c.width,H=c.height;
  x.clearRect(0,0,W,H);
  const left=66,right=W-17,top=16,bottom=H-40;
  const N=history.length,first=updates-N+1;
  if(N){
    let min=Math.min(...history),max=Math.max(...history);
    if(max===min){min-=Math.max(1,Math.abs(min)*.05);max+=Math.max(1,Math.abs(max)*.05)}
    else{const pad=(max-min)*.08;min-=pad;max+=pad}
    const py=v=>bottom-(v-min)/(max-min)*(bottom-top),px=i=>left+(N===1?1:i/(N-1))*(right-left);
    x.font='12px system-ui';x.textAlign='right';x.textBaseline='middle';
    for(let i=0;i<=4;i++){const val=min+(max-min)*i/4,y=py(val);x.strokeStyle='#293e50';x.lineWidth=1;x.beginPath();x.moveTo(left,y);x.lineTo(right,y);x.stroke();x.fillStyle='#a6b9ca';x.fillText(val.toFixed(1),left-7,y)}
    const start=first;const intervals=N>1?4:0;
    x.textAlign='center';x.textBaseline='top';
    for(let i=0;i<=intervals;i++){const ix=intervals?Math.round(i*(N-1)/intervals):0;x.fillStyle='#a6b9ca';x.fillText((start+ix).toLocaleString(),px(ix),bottom+7)}
    const moving=[],window=25;let sum=0;for(let i=0;i<N;i++){sum+=history[i];if(i>=window)sum-=history[i-window];moving.push(sum/Math.min(i+1,window))}
    // Keep complete history and draw actual first/last samples plus a decimated trend.
    function trace(values,color,width){x.strokeStyle=color;x.lineWidth=width;x.beginPath();const stride=Math.max(1,Math.floor(N/1600));for(let i=0;i<N;i+=stride){if(i===0)x.moveTo(px(i),py(values[i]));else x.lineTo(px(i),py(values[i]))}if(N>1)x.lineTo(px(N-1),py(values[N-1]));x.stroke()}
    trace(history,'#397a83',1);trace(moving,'#70f2c8',2.5);
    x.fillStyle='#f8d16c';x.beginPath();x.arc(px(N-1),py(history[N-1]),3.5,0,Math.PI*2);x.fill();
    x.textAlign='center';x.fillStyle='#a6b9ca';x.fillText('Cumulative PPO update',left+(right-left)/2,H-16);
  }else{x.fillStyle='#a6b9ca';x.font='14px system-ui';x.textAlign='center';x.fillText('Start PPO training to record rollout rewards.',W/2,H/2)}
  $('progress').textContent=updates+' PPO updates · '+(updates*ROLLOUT).toLocaleString()+' simulated training actions'+(training?' · run '+run+' / '+runGoal:'');
  $('arch').textContent='Actor: 33 → '+hidden.join(' → ')+' → 5 | Critic: shared trunk → 1 | Actor parameters: '+actorParams(hidden);
  $('latest-reward').textContent=fmt(history.at(-1));$('mean-reward').textContent=fmt(mean(history.slice(-25)));
  $('chart-range').textContent=N?'Updates '+first.toLocaleString()+'–'+updates.toLocaleString()+' · '+N.toLocaleString()+' recorded rollouts':'No recorded rollouts';
  $('rollout-lines').textContent=latestStats?latestStats.normalLines+' normal / '+latestStats.practiceLines+' practice':'—';
  $('practice-stat').textContent=latestStats?.practiceTrials?((100*latestStats.practiceSuccesses/latestStats.practiceTrials).toFixed(1)+'% · '+latestStats.practiceSuccesses+'/'+latestStats.practiceTrials):'—';
  $('practice-base').textContent=practiceBaseline?practiceBaseline.cleared+'/'+practiceBaseline.trials+' ('+(100*practiceBaseline.cleared/practiceBaseline.trials).toFixed(0)+'%)':'—';
  $('practice-latest').textContent=practiceLatest?practiceLatest.cleared+'/'+practiceLatest.trials+' ('+(100*practiceLatest.cleared/practiceLatest.trials).toFixed(0)+'%)':'—';
  $('entropy-stat').textContent=latestStats?fmt(latestStats.entropy,3)+' / 1.609':'—';
  $('eval-base').textContent=evalBaseline?fmt(evalBaseline.lines)+' lines · '+fmt(evalBaseline.reward)+' reward':'—';
  $('eval-latest').textContent=evalLatest?fmt(evalLatest.lines)+' lines · '+fmt(evalLatest.reward)+' reward':'—';
  $('eval-meta').textContent=evalLatest?'Update '+evalLatest.update.toLocaleString()+' · '+fmt(evalLatest.ticks,0)+' avg steps · '+evalLatest.finished+'/'+evalLatest.games+' games ended before limit':'No evaluation yet';
}
function evaluateNow(){evalLatest={...game.evaluate(net,weights,config.gravity),update:updates};if(!evalBaseline)evalBaseline={...evalLatest};if(config.practice>0){practiceLatest={...game.evaluatePractice(net,config.stage,weights,config.gravity),update:updates};if(!practiceBaseline)practiceBaseline={...practiceLatest}}chart()}
function resetMetrics(){history=[];latestStats=null;evalBaseline=null;evalLatest=null;practiceBaseline=null;practiceLatest=null;chart()}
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
  hidden=h;net=new Net(33,h,5);updates=0;trainEnvs=newTrainingEnvs(config.stage);resetMetrics();setProposed(hidden);chart();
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
  if(Object.keys(w).every(k=>w[k]===weights[k])){$('reward-status').textContent='Rewards unchanged; history retained';return}weights=w;net.resetOptimizer();trainEnvs=newTrainingEnvs(config.stage);resetMetrics();$('reward-status').textContent='Rewards applied; weights retained';notice('Rewards applied; weights retained');
};
$('configure-ppo').onclick=()=>$('tabs').querySelector('[data-tab=rl]').click();
function readConfig(){
  const g=Number($('gravity').value),entropy=Number($('entropy').value),guidance=Number($('guidance').value),practice=Number($('practice').value),stage=$('practice-stage').value;
  if(!Number.isFinite(g)||g<100||g>2000||g%100!==0||!Number.isFinite(entropy)||entropy<0||entropy>.2||!Number.isFinite(guidance)||guidance<0||guidance>5||!Number.isInteger(practice)||practice<0||practice>100||!["center","square","mixed"].includes(stage))throw Error('Invalid gravity, entropy, placement guidance or practice percentage');
  return {gravity:Math.round(g/100),entropy,guidance,practice,stage};
}
function syncConfig(){
  $('gravity').value=config.gravity*100;$('entropy').value=config.entropy;$('guidance').value=config.guidance;$('practice').value=String(config.practice);$('practice-stage').value=config.stage;
}
function sameConfig(a,b){return ['gravity','entropy','guidance','practice','stage'].every(k=>a[k]===b[k])}
$('train').onclick=async()=>{
  if(training)return;
  if(proposedHidden().join(',')!==hidden.join(','))return notice('Build the proposed network or restore the current architecture first.','training');
  if(Object.keys(game.defaults).some(k=>$('r_'+k).value===''||Number($('r_'+k).value)!==weights[k]))return notice('Apply the edited rewards before training.','training');
  const n=Number($('updates').value),lr=Number($('lr').value);
  if(!Number.isInteger(n)||n<1||n>10000||!(lr>0&&lr<=.01))return notice('Invalid updates or learning rate','training');
  let next;try{next=readConfig()}catch(e){return notice(e.message,'training')}
  if(!sameConfig(next,config)){
    config=next;net.resetOptimizer();trainEnvs=newTrainingEnvs(config.stage);resetMetrics();
    notice('Training settings changed: started a new comparison curve; learned weights retained.','training');
  }
  training=true;$('train').disabled=true;run=0;runGoal=n;runStart=updates;
  try{
    if(!evalBaseline)evaluateNow();
    for(let u=0;u<n&&training;u++){
      const result=trainUpdate(net,trainEnvs,weights,config,lr);
      trainEnvs=result.envs;latestStats=result.stats;updates++;run=u+1;history.push(latestStats.reward);if(history.length>MAX_HISTORY)history.shift();
      if(updates%25===0)evaluateNow();else chart();
      // Yield to the UI, so the counter and chart are redrawn during all runs.
      await new Promise(r=>setTimeout(r,0));
    }
    evaluateNow();notice('Run recorded '+run+' additional PPO updates (total '+updates+').','training');
  }catch(e){notice('Training stopped: '+e.message,'training');console.error(e)}
  finally{training=false;$('train').disabled=false;chart()}
};
$('stop').onclick=()=>training=false;
$('easy-setup').onclick=()=>{if(!idle())return;$('practice').value='100';$('practice-stage').value='center';$('gravity').value='300';$('guidance').value='2';$('entropy').value='.02';notice('Easy one-line settings selected. For the benchmark architecture, select 32×32, build it, then Start PPO training.','training')};
$('evaluate').onclick=()=>{if(!idle())return;evaluateNow();notice('Greedy actor evaluated on three fixed empty-board games.','training')};
function checkpoint(){
  return {version:2,hidden,network:net.toJSON(),weights,history,updates,lr:Number($('lr').value),gravity:config.gravity*100,config:{...config},optimizer:net.optimizerState(),latestStats,evalBaseline,evalLatest,practiceBaseline,practiceLatest};
}
function validConfig(c){
  return c&&Number.isInteger(c.gravity)&&c.gravity>=1&&c.gravity<=20&&Number.isFinite(c.entropy)&&c.entropy>=0&&c.entropy<=.2&&Number.isFinite(c.guidance)&&c.guidance>=0&&c.guidance<=5&&Number.isInteger(c.practice)&&c.practice>=0&&c.practice<=100&&["center","square","mixed"].includes(c.stage);
}
function load(c){
  if(!idle())return;
  if(c.version!==2||!validHidden(c.hidden))throw Error('Incompatible checkpoint');
  const n=new Net(33,c.hidden,5);
  if(JSON.stringify(c.network.architecture)!==JSON.stringify(n.layers)||!['weights','biases'].every(k=>Array.isArray(c.network[k])&&c.network[k].length===n.W.length&&c.network[k].every((a,i)=>Array.isArray(a)&&a.length===(k==='weights'?n.W[i]:n.B[i]).length&&a.every(Number.isFinite))))throw Error('Invalid network');
  if(!Object.keys(game.defaults).every(k=>Number.isFinite(c.weights?.[k])&&c.weights[k]>=0&&c.weights[k]<=100)||!Array.isArray(c.history)||!c.history.every(Number.isFinite)||!Number.isInteger(c.updates)||c.updates<0||c.history.length>c.updates)throw Error('Invalid checkpoint metadata');
  const nc={...(c.config??{gravity:Math.max(1,Math.min(20,Math.round(Number(c.gravity)/100)||5)),entropy:.02,guidance:1,practice:0}),stage:c.config?.stage??"mixed"};
  if(!validConfig(nc))throw Error('Invalid training settings');
  n.load(c.network);n.restoreOptimizer(c.optimizer);
  net=n;hidden=c.hidden;weights=c.weights;history=c.history.slice(-MAX_HISTORY);updates=c.updates;config=nc;
  latestStats=c.latestStats&&Object.values(c.latestStats).every(Number.isFinite)?c.latestStats:null;
  const validEval=o=>o&&['reward','lines','ticks','finished','games','limit','update'].every(k=>Number.isFinite(o[k]));
  evalBaseline=validEval(c.evalBaseline)?c.evalBaseline:null;evalLatest=validEval(c.evalLatest)?c.evalLatest:null;const validP=o=>o&&["cleared","trials","reward","ticks","update"].every(k=>Number.isFinite(o[k]));practiceBaseline=validP(c.practiceBaseline)?c.practiceBaseline:null;practiceLatest=validP(c.practiceLatest)?c.practiceLatest:null;
  $('lr').value=Number.isFinite(c.lr)?c.lr:.0007;trainEnvs=newTrainingEnvs(config.stage);syncConfig();sync();notice('Checkpoint loaded; ready to continue training','checkpoint');
}
function download(name,data){let url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}$('save').onclick=()=>download('tetris-checkpoint.json',checkpoint());$('load').onchange=async e=>{try{load(JSON.parse(await e.target.files[0].text()))}catch(err){notice(err.message)}e.target.value=''};$('local').onclick=()=>{try{localStorage.setItem('tetris-ppo-v2',JSON.stringify(checkpoint()));notice('Saved in browser','checkpoint')}catch(e){notice(e.message)}};$('restore').onclick=()=>{try{load(JSON.parse(localStorage.getItem('tetris-ppo-v2')||'null'))}catch(e){notice('No valid browser checkpoint: '+e.message,'checkpoint')}};$('export').onclick=()=>{let p=net.toJSON();p.architecture[p.architecture.length-1]=5;p.weights[p.weights.length-1]=p.weights.at(-1).slice(0,5*hidden.at(-1));p.biases[p.biases.length-1]=p.biases.at(-1).slice(0,5);download('tetris-actor.json',p)};$('qexport').onclick=()=>download('tetris-actor-q8_8.json',exportQ(net));render();syncConfig();sync();$('boot-status').hidden=true;

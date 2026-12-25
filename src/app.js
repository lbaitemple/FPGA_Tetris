import {ACTIONS,STAY,TICK,OBS_NAMES,rawObs,uartObs,create,step,valid,evaluate,shape} from './game.js';
import {Actor,QActor,checkNet,upgradeNet,parameterCount,fpgaExport} from './actor.js';
import {SerialController} from './serial.js';
import {DEFAULTS,POLISH} from './trainer.js';
// MODELS, WASM_BASE64 and WORKER_SOURCE are injected by build.mjs.
const $=id=>document.getElementById(id);
const fault=m=>{$('fault').textContent=m;$('fault').hidden=!m};
const models=Object.fromEntries(MODELS.map(m=>[m.id,m]));let selected=MODELS[0].id;
const netName=n=>n.architecture.slice(1,-1).join(' × ');

// ---- tabs
for(const b of document.querySelectorAll('[data-tab]'))b.onclick=()=>{for(const c of document.querySelectorAll('[data-tab]')){const on=c===b;c.setAttribute('aria-selected',on);$('tab-'+c.dataset.tab).hidden=!on}fault('');drawChart()};

// ---- actor lists
function refreshActors(){
  const list=prefix=>Object.values(models).map(m=>`<option value="${prefix+m.id}">${prefix?'Continue: ':''}${m.label} (${netName(m.actor)})</option>`).join('');
  for(const id of ['actor','x-actor']){const keep=$(id).value;$(id).innerHTML=list('');$(id).value=models[keep]?keep:selected}
  const keep=$('from').value;$('from').innerHTML='<option value="new">New random network</option>'+list('m:');
  if([...$('from').options].some(o=>o.value===keep))$('from').value=keep;
}
let actor=null;
function useActor(id){selected=id;actor=new Actor(models[id].actor);$('actor').value=id;showObs()}

// ---- game
let env=create(),running=false,timer=null,queue=[],lastAction=STAY,flight=0;
const mode=()=>$('mode').value,colors=['#0b121a','#5cc8f2','#f2d45c','#c08cf0','#f07a7a','#7fd97f','#6f95f2','#f2a65c'];
function drawBoard(){
  const c=$('board').getContext('2d'),s=30;c.fillStyle=colors[0];c.fillRect(0,0,300,600);
  c.strokeStyle='#1a2634';c.lineWidth=1;for(let i=1;i<10;i++){c.beginPath();c.moveTo(i*s,0);c.lineTo(i*s,600);c.stroke()}for(let i=1;i<20;i++){c.beginPath();c.moveTo(0,i*s);c.lineTo(300,i*s);c.stroke()}
  const cell=(x,y,k,ghost)=>{if(ghost){c.strokeStyle=colors[k];c.lineWidth=2;c.strokeRect(x*s+3,y*s+3,s-6,s-6)}else{c.fillStyle=colors[k];c.fillRect(x*s+1,y*s+1,s-2,s-2)}};
  env.board.forEach((r,y)=>r.forEach((v,x)=>v&&cell(x,y,v)));
  if(!env.done){let g=env.p;while(valid(env.board,{...g,y:g.y+1}))g={...g,y:g.y+1};
    for(const [p,ghost] of [[g,true],[env.p,false]])p.m.forEach((r,y)=>r.forEach((v,x)=>v&&cell(p.x+x,p.y+y,p.type+1,ghost)))}
  const n=$('next').getContext('2d'),m=shape(env.next);n.fillStyle=colors[0];n.fillRect(0,0,100,60);n.fillStyle=colors[env.next+1];
  m.forEach((r,y)=>r.forEach((v,x)=>v&&n.fillRect(50-m[0].length*10+x*20+1,30-m.length*10+y*20+1,18,18)));
  $('rows').textContent=env.lines;$('pieces').textContent=env.placed;
}
$('bars').innerHTML=ACTIONS.map((a,i)=>`<div class="bar"><span>${a[0]+a.slice(1).toLowerCase()}</span><div><i></i></div><span></span></div>`).join('');
$('obs').innerHTML=OBS_NAMES.map((n,i)=>`<tr><td>${i}</td><td>${n}</td><td></td><td></td></tr>`).join('');
function showObs(){
  const raw=rawObs(env),bytes=uartObs(env);
  if($('obs').closest('details').open)[...$('obs').rows].forEach((r,i)=>{r.cells[2].textContent=raw[i];r.cells[3].textContent=bytes[i]});
  const p=mode()==='ai'?actor.probabilities(bytes):ACTIONS.map((_,i)=>+(i===lastAction)),best=mode()==='ai'?actor.greedy(bytes):lastAction;
  [...$('bars').children].forEach((b,i)=>{b.classList.toggle('on',i===best);b.querySelector('i').style.width=100*p[i]+'%';b.lastElementChild.textContent=mode()==='ai'?Math.round(100*p[i])+'%':''});
}
const gravity=()=>+$('gravity').value;
function render(){drawBoard();showObs()}
function advance(a){lastAction=a;step(env,a,gravity());if(env.done)gameOver()}
let games=0,longest=0,total=0;
function gameOver(){
  games++;total+=env.placed;longest=Math.max(longest,env.placed);$('record').textContent=`${games} finished, longest ${longest.toLocaleString('en-US')} pieces, average ${Math.round(total/games).toLocaleString('en-US')}`;
  if($('again').checked&&mode()!=='manual'){env=create();lastAction=STAY}else stopGame('Game over');
}
function tick(){
  if(!running)return;
  if(mode()==='fpga'){
    if(serial.state!=='connected')return stopGame('Serial lost');
    if(serial.ready){const id=flight;serial.request(uartObs(env)).then(a=>{if(running&&id===flight){advance(a);render()}}).catch(()=>{if(id===flight)stopGame('Serial error')})}
    return;
  }
  const n=mode()==='ai'?+$('speed').value===1000?1e6:+$('speed').value:1;
  const until=performance.now()+70;for(let i=0;i<n&&running&&(n<1000||performance.now()<until);i++)advance(mode()==='ai'?actor.greedy(uartObs(env)):queue.shift()??STAY);
  render();
}
function stopGame(text){running=false;flight++;clearInterval(timer);$('state').textContent=text;$('pause').disabled=env.done||text==='Ready';$('pause').textContent='Resume';$('start').textContent=env.done?'Play again':'Restart game'}
function resume(){
  if(mode()==='fpga'&&serial.state!=='connected'){$('state').textContent='Connect serial';return}
  running=true;$('state').textContent='Playing';$('pause').disabled=false;$('pause').textContent='Pause';$('start').textContent='Restart game';clearInterval(timer);timer=setInterval(tick,TICK);
}
$('start').onclick=()=>{running=false;flight++;env=create();queue=[];lastAction=STAY;render();resume()};
$('pause').onclick=()=>running?stopGame('Paused'):resume();
$('mode').onchange=()=>{if(running)stopGame('Paused');const m=mode();games=longest=total=0;$('record').textContent='None finished yet';$('again-field').hidden=m==='manual';$('actor-field').hidden=$('speed-field').hidden=m!=='ai';$('serial').hidden=m!=='fpga';
  $('mode-help').textContent={ai:'The network picks one action every tick from the current state. There is no search and no placement planner.',fpga:'The board sends 40 bytes and waits for one digit, 0 to 4.',manual:'Arrow left and right move. Z rotates left. X or arrow up rotates right.'}[m];render()};
$('actor').onchange=()=>{useActor($('actor').value);games=longest=total=0;$('record').textContent='None finished yet'};
$('gravity').oninput=()=>$('gravity-out').textContent=gravity()*TICK+' ms per row';
$('obs').closest('details').ontoggle=showObs;
addEventListener('keydown',e=>{
  if(mode()!=='manual'||!running||/INPUT|SELECT/.test(e.target.tagName))return;
  const a={ArrowLeft:0,ArrowRight:1,z:2,Z:2,x:3,X:3,ArrowUp:3}[e.key];if(a===undefined)return;e.preventDefault();if(queue.length<3)queue.push(a);
});

// ---- serial
const serial=new SerialController(s=>{$('serial-state').textContent=s.message;$('connect').disabled=s.state!=='disconnected';$('disconnect').disabled=!['connected','fault'].includes(s.state);$('tx').textContent=s.tx;$('rx').textContent=s.rx;$('bad').textContent=s.invalid;$('last-tx').textContent=s.lastTx||'–'});
$('connect').onclick=async()=>{try{await serial.connect()}catch(e){$('serial-state').textContent=e.name==='NotFoundError'?'No port selected.':e.message}};
$('disconnect').onclick=()=>{if(running&&mode()==='fpga')stopGame('Paused');serial.disconnect()};
try{navigator.serial?.addEventListener('disconnect',e=>{if(e.target===serial.port)serial.fail('USB-UART adapter removed. Reconnect to continue.')})}catch{}

// ---- training
const REWARD=[['row','Rows cleared','+ weight for each row'],['alive','Piece placed','+ weight for each piece'],['over','Game over','− weight, once per game']];
const SHAPING=[['shape','Scale'],['height','Height'],['hole','Hole'],['bump','Bump (skyline steps)'],['move','Move cost'],['gamma','Discount γ, per piece']];
const PPO=[['lr','Learning rate'],['entropy','Entropy bonus (exploration)'],['gravityMax','Slowest training gravity, ticks per row']];
const SETTINGS=[...REWARD,...SHAPING,...PPO];
const field=(k,label)=>`<input id="c-${k}" type="number" min="0" step="any" value="${DEFAULTS[k]}" aria-label="${label}">`;
$('reward').innerHTML=REWARD.map(([k,n,d])=>`<tr><td>${n}<small>${d}</small></td><td>${field(k,n+' weight')}</td><td id="r-${k}">–</td></tr>`).join('')+'<tr><td>Shaping<small>on every action</small></td><td></td><td id="r-shaping">–</td></tr>';
for(const [id,list] of [['shaping',SHAPING],['settings',PPO]])$(id).innerHTML=list.map(([k,n])=>`<label>${n}${field(k,n)}</label>`).join('');
const showFormula=()=>$('formula').innerHTML=['row','alive','over'].map((k,i)=>`${['reward = ',' + ',' − '][i]}<b>${+$('c-'+k).value}</b> × ${['rows cleared','piece placed','game over'][i]}`).join('')+' + shaping';
for(const [k] of REWARD)$('c-'+k).oninput=showFormula;showFormula();
const signed=v=>(v<0?'−':'+')+Math.abs(v).toFixed(3);
let worker=null,points=[],history=[],bestRows=0;
const million=n=>(n/1e6).toFixed(n<1e7?1:0)+'M';
function hiddenSizes(){
  const a=$('hidden').value.split(/[ ,×x]+/).filter(Boolean).map(Number);
  if(a.length<1||a.length>4||a.some(n=>!Number.isInteger(n)||n<2||n>256))throw Error('Enter 1 to 4 hidden layers of 2 to 256 neurons, such as 64,64');return a;
}
function noteHidden(){try{const n=parameterCount([40,...hiddenSizes(),5]);$('hidden-note').textContent=n.toLocaleString('en-US')+' parameters, '+(2*n/1024).toFixed(1)+' KB in Q8.8'+($('from').value==='new'?'':'. Fixed while continuing; choose “New random network” to change it.')}catch(e){$('hidden-note').textContent=e.message}}
$('hidden').oninput=noteHidden;
// Learning rates that worked in testing: many games at once allow larger steps; trained actors need smaller ones.
function suggest(){const fresh=$('from').value==='new',gpu=$('device').value==='gpu',many=!gpu&&+$('cores').value>=4;$('c-lr').value=fresh?(gpu?.002:many?.003:.001):(gpu||many?.001:.0005);$('ppo').value=many?100:60;$('c-entropy').value=fresh?.01:.005}
const detected=navigator.hardwareConcurrency||4;
$('cores').value=detected>8?detected-4:Math.max(1,detected-1); // on a Mac this leaves the slower efficiency cores free
function noteDevice(){const cpu=$('device').value==='cpu';$('cores-field').hidden=!cpu;
  $('device-note').textContent=cpu?'This browser reports '+detected+' cores. Each one you use plays 128 games in parallel.':navigator.gpu?'2,048 games in parallel. The GPU runs the networks and PPO; the game rules run on one CPU core.':'This browser does not offer WebGPU here. Use desktop Chrome or Edge with graphics acceleration on, or train on the CPU.'}
$('device').onchange=()=>{suggest();noteDevice()};$('cores').onchange=suggest;noteDevice();
$('from').onchange=()=>{const fresh=$('from').value==='new';$('hidden').disabled=!fresh;if(!fresh)$('hidden').value=models[$('from').value.slice(2)].actor.architecture.slice(1,-1).join(',');noteHidden();$('guided').value=0;suggest();$('polish-field').hidden=fresh;const m=models[$('from').value.slice(2)];$('polish').checked=!fresh&&m.id!=='trained'};
function drawChart(){
  const cv=$('chart'),c=cv.getContext('2d'),W=720,H=300,L=40,B=36,T=12,Rt=16;c.clearRect(0,0,W,H);c.font='13px system-ui';
  const mx=Math.max(1e6,...points.map(p=>p.x)),X=v=>L+(W-L-Rt)*v/mx,Y=v=>H-B-(H-B-T)*v/32;
  c.lineWidth=1;c.textAlign='right';for(const v of [0,8,16,24,32]){c.strokeStyle='#2b3c4e';c.beginPath();c.moveTo(L,Y(v));c.lineTo(W-Rt,Y(v));c.stroke();c.fillStyle='#a3b4c6';c.fillText(v,L-8,Y(v)+4)}
  c.textAlign='center';for(let i=0;i<=4;i++)c.fillText(i?(mx*i/4e6).toFixed(mx<4e6?2:mx<2e7?1:0)+'M':'0',X(mx*i/4)-(i===4?10:0),H-B+18);
  if(!points.length){c.fillText('Start a run to see progress',(W+L)/2,H/2);return}
  const first=points.find(p=>p.phase==='ppo'),guided=points.filter(p=>p.phase==='guided').at(-1);
  if(first&&guided){c.strokeStyle='#a3b4c6';c.setLineDash([4,4]);c.beginPath();c.moveTo(X(guided.x),T);c.lineTo(X(guided.x),H-B);c.stroke();c.setLineDash([]);c.textAlign=X(guided.x)>W-110?'right':'left';c.fillStyle='#a3b4c6';c.fillText('PPO starts',X(guided.x)+(c.textAlign==='left'?6:-6),H-B-8)}
  c.strokeStyle='#62dfc3';c.lineWidth=2;c.beginPath();points.forEach((p,i)=>i?c.lineTo(X(p.x),Y(p.y)):c.moveTo(X(p.x),Y(p.y)));c.stroke();
  const e=points.at(-1);c.fillStyle='#62dfc3';c.beginPath();c.arc(X(e.x),Y(e.y),4,0,7);c.fill();
}
const lock=on=>{$('train').disabled=on;$('stop').disabled=!on;for(const id of ['device','cores','from','hidden','guided','ppo','polish','load'])$(id).disabled=on;for(const [k] of SETTINGS)$('c-'+k).disabled=on;if($('from').value!=='new')$('hidden').disabled=true};
$('train').onclick=()=>{
  try{
    fault('');const source=$('from').value==='new'?null:models[$('from').value.slice(2)],hidden=source?source.actor.architecture.slice(1,-1):hiddenSizes();
    const config={};for(const [k,n] of SETTINGS){const v=$('c-'+k).valueAsNumber;if(!(v>=0)||(k==='gamma'&&v>=1)||(k==='gravityMax'&&(v<1||v>10||v%1)))throw Error('Check the value of “'+n+'”');config[k]=v}
    if(source&&$('polish').checked)Object.assign(config,POLISH);
    const guidedActions=1e6*$('guided').valueAsNumber,ppoActions=1e6*$('ppo').valueAsNumber;if(!(guidedActions>=0&&ppoActions>=0&&guidedActions+ppoActions>0))throw Error('Enter how many million actions to train');
    const cores=$('cores').valueAsNumber;if($('device').value==='cpu'&&!(Number.isInteger(cores)&&cores>=1&&cores<=64))throw Error('Enter 1 to 64 CPU cores');
    const wasm=Uint8Array.from(atob(WASM_BASE64),c=>c.charCodeAt(0)),url=URL.createObjectURL(new Blob([WORKER_SOURCE],{type:'text/javascript'}));
    worker=new Worker(url);URL.revokeObjectURL(url);points=[];bestRows=-1;lock(true);$('train-note').textContent='Starting…';let t0=performance.now(),a0=0,sum={};for(const [k] of REWARD)$('r-'+k).textContent='–';$('r-shaping').textContent='–';
    const base={updates:source?.updates??0,guidedActions:source?.guidedActions??0,trainingActions:source?.trainingActions??0};let guidedDone=0;
    const end=text=>{worker?.terminate();worker=null;lock(false);$('train-note').textContent=text};
    worker.onerror=e=>{fault('Training worker failed: '+e.message);end('')};
    worker.onmessage=({data:m})=>{
      if(m.type==='error'){fault('Training failed: '+m.message);end('')}
      else if(m.type==='device'){$('device-note').textContent='Training on '+m.name+(', '+m.games.toLocaleString('en-US')+' games in parallel.');t0=performance.now()}
      else if(m.type==='update'){if(m.phase==='guided')guidedDone=m.actions;else for(const k of ['rows','gameOvers','pieces','shaping'])sum[k]=(sum[k]??0)+m[k];const now=performance.now();if(now-t0>1000){$('s-speed').textContent=Math.round((m.actions-a0)/(now-t0))+'k';t0=now;a0=m.actions;
          if(sum.pieces){$('r-row').textContent=signed(config.row*sum.rows/sum.pieces);$('r-alive').textContent=signed(config.alive);$('r-over').textContent=signed(-config.over*sum.gameOvers/sum.pieces);$('r-shaping').textContent=signed(sum.shaping/sum.pieces);sum={}}}
        $('train-note').textContent=(m.phase==='guided'?'Guided warm-up: ':'Reinforcement learning (PPO): ')+Math.floor(100*m.progress)+'%, '+million(m.actions)+' actions in this run'}
      else if(m.type==='eval'){
        $('s-rows').textContent=m.rows.toFixed(1);points.push({x:m.actions,y:m.rows,phase:m.phase});$('s-alive').textContent=m.survived+' / '+m.games;
        if(m.improved){bestRows=m.rows;$('s-best').textContent=m.rows.toFixed(1);
          models.trained={id:'trained',label:'My trained actor',actor:m.net,critic:m.critic,config,updates:base.updates+m.updates,guidedActions:base.guidedActions+guidedDone,trainingActions:base.trainingActions+m.actions-guidedDone};
          refreshActors();if(selected==='trained')useActor('trained');$('save').disabled=false}
        drawChart()}
      else if(m.type==='done'){end((m.stopped?'Stopped':'Finished')+' after '+million(m.actions)+' actions. Best actor: '+bestRows.toFixed(1)+' rows per game. It is now “My trained actor” in every list.');$('from').value='m:trained';$('from').onchange()}
    };
    worker.postMessage({type:'start',device:$('device').value,cores,source:WORKER_SOURCE,wasm,options:{hidden,net:source?.actor??null,critic:source?.critic??null,seed:(Math.random()*2**32)>>>0,config},plan:{guidedActions,ppoActions,freshCritic:!source?.critic||guidedActions>0}});
  }catch(e){worker?.terminate();worker=null;lock(false);fault(e.message)}
};
$('stop').onclick=()=>{worker?.postMessage({type:'stop'});$('train-note').textContent='Stopping after this update…'};
function download(name,data){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
$('save').onclick=()=>{const {id,label,...m}=models.trained;download('tetris-actor-'+m.actor.architecture.slice(1,-1).join('x')+'.json',{format:'fpga-tetris-v20',...m})};
$('load').onclick=()=>$('file').click();
$('file').onchange=async()=>{
  const f=$('file').files[0];$('file').value='';if(!f)return;
  try{fault('');const m=JSON.parse(await f.text());
    if(!['fpga-tetris-v18','fpga-tetris-v20'].includes(m.format))throw Error(m.network?'This is a V17 or older checkpoint. Its network expects different input bytes, so it cannot be used here.':'This is not a checkpoint from this lab');
    m.actor=upgradeNet(m.actor);if(m.critic)m.critic=upgradeNet(m.critic);checkNet(m.actor,5);if(m.critic)checkNet(m.critic,1);if(m.critic&&m.critic.architecture.join()!=='40,64,64,1')m.critic=null;
    models.trained={...m,id:'trained',label:'My trained actor'};refreshActors();useActor('trained');$('from').value='m:trained';$('from').onchange();$('save').disabled=false;$('train-note').textContent='Loaded '+f.name;
  }catch(e){fault('Could not load '+f.name+': '+e.message)}
};

// ---- FPGA tab
function showExport(){const n=models[$('x-actor').value].actor,p=parameterCount(n.architecture);$('x-net').textContent=netName(n);$('x-mem').textContent=(2*p/1024).toFixed(1)+' KB';$('x-time').textContent=(p/5e4).toFixed(2)+' ms';$('x-result').textContent=''}
$('x-actor').onchange=showExport;
$('digits').innerHTML=ACTIONS.map((a,i)=>`<tr><td><b>${i}</b></td><td>${a[0]+a.slice(1).toLowerCase()}</td></tr>`).join('');
$('export').onclick=()=>{const n=models[$('x-actor').value].actor;download('actor-q8.8-'+n.architecture.slice(1,-1).join('x')+'.json',fpgaExport(n))};
$('test').onclick=()=>{$('x-result').textContent='Playing 40 games…';$('test').disabled=true;setTimeout(()=>{
  const n=models[$('x-actor').value].actor,a=new Actor(n),q=new QActor(n),f=evaluate(b=>a.greedy(b)),g=evaluate(b=>q.greedy(b)),t=r=>`${r.rows.toFixed(1)} rows per game, ${r.survived} of 20 survived`;
  $('x-result').textContent=`Float: ${t(f)}. Q8.8: ${t(g)}. 20 test games of 80 pieces at 500 ms per row. This checks the arithmetic in software, not your RTL.`;$('test').disabled=false},30)};

refreshActors();useActor(selected);$('from').value='new';suggest();$('gravity').oninput();$('mode').onchange();noteHidden();showExport();drawChart();render();
globalThis.__ready=true;

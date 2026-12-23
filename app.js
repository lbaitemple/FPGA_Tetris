import {initRL} from './rl-ui.js';
import {Game,W,H,PH,BR,PERIOD,ACTIONS,ReplyParser} from './engine.js';
const $=id=>document.getElementById(id);
const game=new Game(),ctx=$('game').getContext('2d'),keys=new Set();
const names=['Ball X','Ball Y','Velocity X','Velocity Y','Paddle Y'];
let running=false,port=null,reader=null,writer=null,readTask=null,writeTask=null,connecting=false,closing=false,fault=false,pending=null,serialAction=1;
let parser=new ReplyParser(),tx=0,rx=0,bad=0,txTimes=[],lines=[],dirty=true;
const encoder=new TextEncoder();
const isExternal=()=>['arduino','fpga'].includes($('mode').value);
const connected=()=>!!port&&!closing&&!connecting&&!fault;
function log(direction,message){
  lines.push(new Date().toLocaleTimeString('en-GB',{hour12:false})+'  '+direction.padEnd(4)+'  '+message);
  if(lines.length>100)lines.shift();dirty=true;
}
function status(message){$('status').textContent=message;$('serial-dot').classList.toggle('connected',connected());}
function buttons(){
  $('connect').disabled=!!port||connecting||closing;
  $('disconnect').disabled=!port||connecting||closing;
  $('pause').textContent=running?'Pause game':'Start game';
  $('game-state').textContent=running?'In play':'Paused';
}
function stop(){running=false;serialAction=1;game.action=1;keys.clear();if(pending)pending.discard=true;buttons();}
function fail(message){fault=true;stop();status(message+' — disconnect and reconnect.');log('ERR',message);}
function toggle(){
  if(running){stop();return;}
  if(isExternal()&&!connected()){status('Connect your controller before starting.');return;}
  running=true;buttons();
}
function modeChanged(){
  stop();
  const mode=$('mode').value;
  $('opponent-label').textContent={human:'PLAYER 2 · YOU',baseline:'PLAYER 2 · BROWSER',learned:'PLAYER 2 · RL POLICY',fixed:'PLAYER 2 · RL Q8.8',arduino:'PLAYER 2 · ARDUINO',fpga:'PLAYER 2 · DE10-LITE'}[mode];
  $('right-keys').textContent=mode==='human'?'↑ / ↓ or W / S':mode==='baseline'?'Rule-based':mode==='learned'?'Learned policy':mode==='fixed'?'Fixed-point policy':'UART action';
  $('mode-help').textContent={human:'Use the arrow keys or W/S to control Player 2 on the right. Player 1 is always the computer.',baseline:'A simple ball-following controller, not reinforcement learning.',learned:'Current neural policy from the RL Training tab. Train or import first.',fixed:'Same RL network using signed Q8.8 fixed-point inference.',arduino:'Arduino receives five state values and returns an action over USB serial.',fpga:'DE10-Lite receives state via a 3.3 V USB-UART adapter and returns an action.'}[mode];
  if(isExternal()&&!port)status('Serial disconnected — connect to play.');
}
function resetGame(resetScore){
  if(pending)pending.discard=true;
  serialAction=1;
  if(resetScore)game.reset();else game.serve();
}
async function connect(){
  if(!serialAPI){status('Web Serial unavailable. Use desktop Chrome or Edge over HTTPS/localhost.');return;}
  if(port||connecting||closing)return;
  connecting=true;buttons();
  let chosen;let opened=false;
  try{
    chosen=await serialAPI.requestPort();
    await chosen.open({baudRate:115200,dataBits:8,stopBits:1,parity:'none',flowControl:'none'});opened=true;
    reader=chosen.readable.getReader();writer=chosen.writable.getWriter();port=chosen;
    fault=false;parser=new ReplyParser();pending=null;serialAction=1;
    connecting=false;buttons();status('Serial connected — ready');if(!isExternal()){$('mode').value='fpga';modeChanged()}log('INFO','115200 baud · 8-N-1');
    readTask=receive(reader);
  }catch(e){
    if(reader){reader.releaseLock();reader=null;}if(writer){writer.releaseLock();writer=null;}
    if(opened){try{await chosen.close();}catch{}}
    port=null;status(e.name==='NotFoundError'?'No port selected — human mode is available.':'Connection failed: '+e.message);
  }finally{connecting=false;buttons();}
}
async function receive(localReader){
  const decoder=new TextDecoder();
  try{
    while(true){
      const {value,done}=await localReader.read();if(done)break;
      for(const reply of parser.push(decoder.decode(value,{stream:true}))){
        if(reply.action===null){bad++;log('BAD',reply.line);continue;}
        rx++;log('RX',reply.line+'  '+ACTIONS[reply.action]);
        if(pending&&!fault){
          const accept=!pending.discard&&running&&isExternal();
          pending=null;if(accept)serialAction=reply.action;
        }
      }
    }
    if(!closing)fail('Serial stream closed');
  }catch(e){if(!closing)fail('Serial read error: '+e.message);}
}
function send(){
  if(!connected()||!writer||pending||writeTask)return;
  const packet=game.packet();
  pending={at:performance.now(),discard:false};
  tx++;txTimes.push(performance.now());log('TX',packet.trim());
  writeTask=writer.write(encoder.encode(packet)).catch(e=>{if(!closing)fail('Serial write error: '+e.message);}).finally(()=>{writeTask=null;});
}
async function disconnect(){
  if(!port||closing)return;
  closing=true;stop();buttons();status('Closing serial…');
  const old=port;let error=null;
  try{
    if(reader){try{await reader.cancel();}catch(e){error=e;}await readTask;reader.releaseLock();}
    if(writer){if(writeTask){try{await writer.abort();}catch(e){error=e;}await writeTask;}writer.releaseLock();}
    await old.close();
  }catch(e){error=e;}
  finally{reader=writer=port=readTask=writeTask=pending=null;closing=false;fault=false;buttons();status(error?'Disconnect warning: '+error.message:'Serial disconnected');log('INFO','Disconnected');}
}
function humanMovement(){return ((keys.has('arrowup')||keys.has('w'))?-1:0)+((keys.has('arrowdown')||keys.has('s'))?1:0)+1;}
function tick(){
  rl.tick();
  const now=performance.now();
  if(pending&&now-pending.at>200&&!fault&&!closing){fail('No action reply within 200 ms');}
  if(running){
    const mode=$('mode').value;
    if(isExternal()&&!connected()){stop();return;}
    if(isExternal())send();
    const right=mode==='human'?humanMovement():mode==='baseline'?game.baseline():mode==='learned'||mode==='fixed'?rl.choose(game,mode==='fixed'):serialAction;
    const oldScore=game.score.join(',');
    game.step(game.computerLeft(),right);
    if(oldScore!==game.score.join(',')&&isExternal()){serialAction=1;if(pending)pending.discard=true;}
  }
}
function draw(){
  ctx.fillStyle='#070f19';ctx.fillRect(0,0,W,H);
  ctx.strokeStyle='#1a3044';ctx.lineWidth=1;
  for(let x=0;x<W;x+=40){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,H);ctx.stroke();}
  for(let y=0;y<H;y+=40){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke();}
  ctx.fillStyle='#26425a';for(let y=8;y<H;y+=24)ctx.fillRect(W/2-1,y,2,12);
  ctx.fillStyle='#93b8ff';ctx.fillRect(20,game.left,10,PH);
  ctx.fillStyle='#62e6c3';ctx.fillRect(610,game.right,10,PH);
  ctx.fillStyle='#f5fbff';ctx.beginPath();ctx.arc(game.ball.x,game.ball.y,BR,0,Math.PI*2);ctx.fill();
  $('score-left').textContent=game.score[0];$('score-right').textContent=game.score[1];$('rally').textContent=game.rally;
  if(!running){ctx.fillStyle='#070f19b0';ctx.fillRect(0,0,W,H);ctx.fillStyle='#edf5fa';ctx.textAlign='center';ctx.font='bold 23px system-ui';ctx.fillText('Press Start game',W/2,H/2);}
  requestAnimationFrame(draw);
}
function telemetry(){
  const raw=game.observations(),packet=game.packet(),q=packet.trim().split(',');
  $('observations').innerHTML=names.map((name,i)=>'<tr><td>'+name+'</td><td>'+raw[i].toFixed(1)+'</td><td>'+q[i]+'</td></tr>').join('');
  $('packet').textContent=packet.trim()+'\\n';$('action').textContent=ACTIONS[game.action];$('action-code').textContent=game.action;
  $('tx-count').textContent=tx;$('rx-count').textContent=rx;$('bad-count').textContent=bad;
  txTimes=txTimes.filter(t=>performance.now()-t<1000);$('rate').textContent=txTimes.length+' Hz';
  if(dirty){$('log').textContent=lines.length?lines.join('\n'):'No serial messages.';$('log').scrollTop=$('log').scrollHeight;dirty=false;}
}
$('connect').onclick=connect;$('disconnect').onclick=disconnect;$('mode').onchange=modeChanged;
$('ball-speed').oninput=()=>{
  const speed=game.setSpeedScale(Number($('ball-speed').value));
  $('speed-value').textContent=speed.toFixed(1)+'×';
  telemetry();
};
$('pause').onclick=toggle;$('serve').onclick=()=>resetGame(false);$('reset').onclick=()=>resetGame(true);
$('clear-log').onclick=()=>{lines=[];tx=rx=bad=0;txTimes=[];dirty=true;};
window.addEventListener('keydown',e=>{
  if($('game-panel').hidden||['INPUT','SELECT','TEXTAREA'].includes(document.activeElement?.tagName))return;
  const k=e.key.toLowerCase();if(['w','s','arrowup','arrowdown'].includes(k)){e.preventDefault();keys.add(k);}
});
window.addEventListener('keyup',e=>keys.delete(e.key.toLowerCase()));
window.addEventListener('blur',()=>keys.clear());
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
for(const btn of document.querySelectorAll('[data-key]')){
  const k=btn.dataset.key;
  btn.addEventListener('pointerdown',e=>{e.preventDefault();btn.setPointerCapture(e.pointerId);keys.add(k);});
  for(const name of ['pointerup','pointercancel','lostpointercapture'])btn.addEventListener(name,()=>keys.delete(k));
}
let serialAPI;try{serialAPI=globalThis.navigator?.serial}catch{}
if(serialAPI)serialAPI.addEventListener?.('disconnect',e=>{if(port&&(e.target===port||e.port===port))fail('Controller unplugged');});
const rl=initRL({onPlay:()=>{$('mode').value='learned';modeChanged();resetGame(true);},onTab:()=>stop()});
modeChanged();buttons();telemetry();requestAnimationFrame(draw);
setInterval(tick,PERIOD);setInterval(telemetry,100);$('boot-status').hidden=true;

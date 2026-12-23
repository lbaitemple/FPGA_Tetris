import {Game,W,H,PH,BR,ACTIONS} from './engine.js';
import {Net} from './ppo.js';
import * as T from './pong-trainer.js';
export function initRL({onPlay,onTab}){
 const $=id=>document.getElementById(id),presetList=['4,4','8,8','16,16','16,32','32,32','64,64'],fields=[1,2,3,4].map(i=>$('layer-'+i)),rows=[1,2,3,4].map(i=>$('layer-row-'+i));
 const keys=Object.keys(T.defaults),fmt=n=>Number.isFinite(n)?n.toFixed(2):'—',pct=(a,b)=>b?(100*a/b).toFixed(1)+'%':'—';
 let hidden=[4,4],net=new Net(5,hidden,3),weights={...T.defaults},config={guide:2,entropy:.02,practice:75},envs=T.newEnvs(),history=[],updates=0,latest=null,base=null,evalFloat=null,evalFixed=null,training=false,busy=false,validating=false,preview=new Game(),previewTicks=0,active=false,cachedFixed=null;
 const status=(id,message)=>$(id).textContent=message;
 function validHidden(h){return Array.isArray(h)&&h.length>=1&&h.length<=4&&h.every(n=>Number.isInteger(n)&&n>=2&&n<=128)}
 function proposed(){return fields.slice(0,Number($('layer-count').value)).map(x=>x.value===''?NaN:Number(x.value))}
 function showProposed(){const h=proposed();rows.forEach((r,i)=>r.hidden=i>=Number($('layer-count').value));$('preset').value=presetList.includes(h.join(','))?h.join(','):'';status('proposed-arch',validHidden(h)?h.join(' → '):'Invalid');status('proposed-params',validHidden(h)?T.actorParams(h).toLocaleString()+' parameters · '+(2*T.actorParams(h)).toLocaleString()+' bytes Q8.8':'Each layer needs 2–128 neurons');status('arch-status',h.join(',')===hidden.join(',')?'Current architecture':'Proposed architecture — build to apply')}
 function setProposed(h){$('layer-count').value=String(h.length);fields.forEach((f,i)=>f.value=String(h[i]??16));showProposed()}
 function sync(){setProposed(hidden);for(const k of keys)$('reward-'+k).value=String(weights[k]);$('guide').value=String(config.guide);$('entropy').value=String(config.entropy);$('practice').value=String(config.practice);status('reward-status','Current applied rewards');chart()}
 function changed(){cachedFixed=null;evalFixed=null}
 function clearMetrics(){history=[];latest=null;base=null;evalFloat=null;evalFixed=null;status('validation-status','Not yet validated for this configuration.');$('validation-rows').textContent='';chart()}
 function idle(){if(busy||validating){status('train-status','Pause training or finish validation first.');return false}return true}
 function evalText(e){return e?pct(e.wins,e.matches)+' wins · '+pct(e.shotHits,e.shotCount)+' returns · '+fmt(e.reward)+' reward':'—'}
 function chart(){
  const c=$('reward-chart'),x=c.getContext('2d'),N=history.length,first=updates-N+1,L=62,R=c.width-20,B=c.height-40,U=18;
  x.clearRect(0,0,c.width,c.height);x.font='13px system-ui';x.fillStyle='#9baebf';
  if(N){let lo=Math.min(...history),hi=Math.max(...history),pad=Math.max(1,(hi-lo)*.08);lo-=pad;hi+=pad;
   const px=i=>L+(N===1?1:i/(N-1))*(R-L),py=v=>B-(v-lo)/(hi-lo)*(B-U);
   x.textAlign='right';x.textBaseline='middle';for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4,y=py(v);x.strokeStyle='#293e50';x.lineWidth=1;x.beginPath();x.moveTo(L,y);x.lineTo(R,y);x.stroke();x.fillText(v.toFixed(1),L-8,y)}
   x.textAlign='center';x.textBaseline='top';for(let j=0;j<=(N>1?4:0);j++){let k=N>1?Math.round(j*(N-1)/4):0;x.fillText(String(first+k),px(k),B+7)}
   let sum=0,avg=[];for(let i=0;i<N;i++){sum+=history[i];if(i>=25)sum-=history[i-25];avg.push(sum/Math.min(i+1,25))}
   function trace(values,color,width){x.strokeStyle=color;x.lineWidth=width;x.beginPath();let stride=Math.max(1,Math.floor(N/1600));for(let i=0;i<N;i+=stride)i?x.lineTo(px(i),py(values[i])):x.moveTo(px(i),py(values[i]));if(N>1)x.lineTo(px(N-1),py(values[N-1]));x.stroke()}
   trace(history,'#6995c2',1);trace(avg,'#62e6c3',2.5);x.beginPath();x.fillStyle='#f5ce73';x.arc(px(N-1),py(history[N-1]),4,0,Math.PI*2);x.fill();x.fillStyle='#9baebf';x.fillText('Cumulative PPO updates',(L+R)/2,c.height-15);
   status('mean-reward',fmt(avg.at(-1)));status('latest-reward',fmt(history.at(-1)));
  }else{x.textAlign='center';x.textBaseline='middle';x.fillText('Start PPO training to record rewards.',c.width/2,c.height/2);status('mean-reward','—');status('latest-reward','—')}
  status('total-updates',updates.toLocaleString());status('chart-range',N?'Updates '+first.toLocaleString()+'–'+updates.toLocaleString()+' · '+N.toLocaleString()+' rollouts':'No recorded rollouts');
  status('hit-stat',latest?latest.hits+' / '+latest.misses:'—');status('arch','Actor 5 → '+hidden.join(' → ')+' → 3 · '+T.actorParams(hidden).toLocaleString()+' parameters | critic output 1');
  status('eval-base',evalText(base));status('eval-current',evalText(evalFloat));status('eval-fixed',evalText(evalFixed));
 }
 function quickEvaluate(both=false){evalFloat={...T.evaluate(net,weights,false),update:updates};if(!base)base={...evalFloat};if(both)evalFixed={...T.evaluate(net,weights,true),update:updates};status('eval-status','Evaluated at update '+updates+' · '+evalFloat.wins+'/12 wins, '+evalFloat.draws+'/12 draws.');chart()}
 function tab(showRL){active=showRL;$('rl-panel').hidden=!showRL;$('game-panel').hidden=showRL;for(const [key,isActive] of [['tab-game',!showRL],['tab-rl',showRL]]){$(key).classList.toggle('active',isActive);$(key).setAttribute('aria-selected',String(isActive))}onTab();if(!showRL&&training)training=false}
 $('tab-game').onclick=()=>tab(false);$('tab-rl').onclick=()=>tab(true);$('play-trained').onclick=()=>{tab(false);onPlay()};
 $('preview-reset').onclick=()=>{preview=new Game();previewTicks=0};
 $('preset').onchange=()=>{if($('preset').value)setProposed($('preset').value.split(',').map(Number))};$('layer-count').onchange=showProposed;fields.forEach(f=>f.oninput=showProposed);
 $('build').onclick=()=>{if(!idle())return;const h=proposed();if(!validHidden(h))return status('arch-status','Use 1–4 layers of 2–128 neurons.');if(!confirm('Discard existing network weights and training history?'))return;hidden=h;net=new Net(5,h,3);envs=T.newEnvs();updates=0;changed();clearMetrics();setProposed(hidden);status('arch-status','New network initialized')};
 $('reward-defaults').onclick=()=>{for(const k of keys)$('reward-'+k).value=String(T.defaults[k]);status('reward-status','Defaults entered — click Apply rewards')};
 for(const k of keys)$('reward-'+k).oninput=()=>status('reward-status','Edited values — click Apply rewards');
 $('apply-rewards').onclick=()=>{if(!idle())return;const w=Object.fromEntries(keys.map(k=>[k,$('reward-'+k).value===''?NaN:Number($('reward-'+k).value)]));if(Object.values(w).some(v=>!Number.isFinite(v)||v<0||v>100))return status('reward-status','All reward magnitudes must be 0–100.');if(keys.every(k=>w[k]===weights[k]))return status('reward-status','Unchanged; reward history retained.');weights=w;net.resetOptimizer();envs=T.newEnvs();clearMetrics();status('reward-status','Applied; weights retained, new reward curve.')};
 function validConfig(c){return c&&Number.isFinite(c.guide)&&c.guide>=0&&c.guide<=10&&Number.isFinite(c.entropy)&&c.entropy>=0&&c.entropy<=.2&&[0,25,50,75,100].includes(c.practice)}
 $('train').onclick=async()=>{
  if(!idle())return;if(proposed().join(',')!==hidden.join(','))return status('train-status','Build the proposed architecture first.');
  if(keys.some(k=>$('reward-'+k).value===''||Number($('reward-'+k).value)!==weights[k]))return status('train-status','Apply edited rewards first.');
  const n=Number($('updates').value),lr=Number($('lr').value),next={guide:Number($('guide').value),entropy:Number($('entropy').value),practice:Number($('practice').value)};
  if(!Number.isInteger(n)||n<1||n>10000||!(lr>0&&lr<=.01)||!validConfig(next))return status('train-status','Invalid training parameters.');
  if(Object.keys(next).some(k=>next[k]!==config[k])){config=next;net.resetOptimizer();envs=T.newEnvs();clearMetrics()}
  busy=training=true;$('train').disabled=true;let recorded=0;
  try{if(!base)quickEvaluate();for(let i=0;i<n&&training;i++){
   const z=T.trainUpdate(net,envs,weights,config,lr);envs=z.envs;latest=z.stats;updates++;recorded++;history.push(latest.reward);if(history.length>10000)history.shift();changed();status('train-status','Run '+recorded+' / '+n+' · '+updates+' total updates · '+(updates*T.STEPS).toLocaleString()+' simulated actions');
   if(updates%25===0)quickEvaluate();else chart();await new Promise(r=>setTimeout(r,0))
  }quickEvaluate(true);status('train-status','Recorded '+recorded+' additional updates; '+updates+' total.')}
  catch(e){status('train-status','Training stopped: '+e.message);console.error(e)}finally{training=busy=false;$('train').disabled=false;chart()}
 };
 $('train-pause').onclick=()=>training=false;
 $('evaluate').onclick=()=>{if(idle())quickEvaluate(true)};
 function saveFile(name,text,type='application/json'){const url=URL.createObjectURL(new Blob([text],{type})),link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
 function checkpoint(){return {format:'fpga-pong-ppo-checkpoint-v2',hidden: hidden.slice(),network:net.toJSON(),optimizer:net.optimizerState(),weights:{...weights},config:{...config},lr:Number($('lr').value),history:history.slice(),updates,latest,base,evalFloat,evalFixed}}
 function validateNet(c,n){return c&&JSON.stringify(c.architecture)===JSON.stringify(n.layers)&&['weights','biases'].every(k=>Array.isArray(c[k])&&c[k].length===n.W.length&&c[k].every((a,i)=>Array.isArray(a)&&a.length===(k==='weights'?n.W[i]:n.B[i]).length&&a.every(Number.isFinite)))}
 function loadPolicy(c){
  if(!idle())return;
  if(c?.format==='fpga-pong-ppo-checkpoint-v2'){
   if(!validHidden(c.hidden)||!validConfig(c.config)||!keys.every(k=>Number.isFinite(c.weights?.[k])&&c.weights[k]>=0&&c.weights[k]<=100)||!Number.isInteger(c.updates)||c.updates<0||!Array.isArray(c.history)||c.history.length>c.updates||!c.history.every(Number.isFinite))throw Error('Invalid Pong checkpoint metadata');
   const n=new Net(5,c.hidden,3);if(!validateNet(c.network,n))throw Error('Invalid actor/critic parameters');n.load(c.network);n.restoreOptimizer(c.optimizer);
   net=n;hidden=c.hidden;weights=c.weights;config=c.config;updates=c.updates;history=c.history.slice(-10000);latest=c.latest??null;base=c.base??null;evalFloat=c.evalFloat??null;evalFixed=c.evalFixed??null;envs=T.newEnvs();$('lr').value=String(c.lr??.0007);cachedFixed=null;sync();status('checkpoint-status','Loaded checkpoint; PPO can continue.');return;
  }
  // Actor-only export and the original evolutionary Pong JSON can seed PPO.
  const shape=c?.shape??c?.architecture,h=shape?.slice(1,-1);
  if(!Array.isArray(shape)||shape[0]!==5||shape.at(-1)!==3||!validHidden(h))throw Error('Expected Pong policy or PPO checkpoint');
  const n=new Net(5,h,3);let W=[],B=[];
  if(c.weights?.every(Number.isFinite)){let at=0;for(let l=1;l<shape.length;l++){let m=shape[l-1]*shape[l];W.push(c.weights.slice(at,at+m));at+=m;B.push(c.weights.slice(at,at+shape[l]));at+=shape[l]}if(at!==c.weights.length)throw Error('Incorrect actor parameter count')}
  else{W=c.weights;B=c.biases}
  if(!Array.isArray(W)||!Array.isArray(B)||W.length!==shape.length-1||B.length!==W.length||!W.every((a,i)=>Array.isArray(a)&&a.length===shape[i]*shape[i+1]&&a.every(Number.isFinite))||!B.every((a,i)=>Array.isArray(a)&&a.length===shape[i+1]&&a.every(Number.isFinite)))throw Error('Invalid actor weights');
  for(let l=0;l<W.length;l++){for(let i=0;i<W[l].length;i++)n.W[l][i]=W[l][i];for(let i=0;i<B[l].length;i++)n.B[l][i]=B[l][i]}
  net=n;hidden=h;updates=0;envs=T.newEnvs();changed();clearMetrics();sync();status('checkpoint-status','Actor imported; critic initialized separately in shared output layer. Ready to fine-tune with PPO.');
 }
 $('save').onclick=()=>saveFile('pong-ppo-checkpoint.json',JSON.stringify(checkpoint(),null,2));
 $('local').onclick=()=>{try{localStorage.setItem('pong-ppo-v7',JSON.stringify(checkpoint()));status('checkpoint-status','Saved browser checkpoint.')}catch(e){status('checkpoint-status',e.message)}};
 $('restore').onclick=()=>{try{loadPolicy(JSON.parse(localStorage.getItem('pong-ppo-v7')||'null'))}catch(e){status('checkpoint-status',e.message)}};
 $('load').onchange=async e=>{try{loadPolicy(JSON.parse(await e.target.files[0].text()))}catch(err){status('checkpoint-status',err.message)}e.target.value=''};
 $('export-policy').onclick=()=>{const p=T.floatActor(net);saveFile('pong-actor.json',JSON.stringify({format:'fpga-pong-policy-v1',algorithm:'PPO',shape:p.architecture,activation:'relu',input:'UART q / 127.5 - 1',actionOrder:ACTIONS,weights:T.flatten(p),q8_8:T.flatten(T.fixedActor(net)),fractionalBits:8},null,2))};
 $('export-q').onclick=()=>saveFile('pong-actor-q8_8.json',JSON.stringify(T.fixedActor(net),null,2));
 $('export-weights').onclick=()=>saveFile('pong-actor-weights.hex',T.flatten(T.fixedActor(net)).map(v=>(v&65535).toString(16).padStart(4,'0')).join('\n')+'\n','text/plain');
 let cancel=false;
 $('cancel-validation').onclick=()=>cancel=true;
 $('validate').onclick=async()=>{
  if(!idle())return;validating=true;cancel=false;$('validate').disabled=true;$('cancel-validation').disabled=false;$('validation-rows').textContent='';
  try{for(let set=0;set<3&&!cancel;set++){
   let scores=[{wins:0,shotHits:0},{wins:0,shotHits:0}];
   for(let start=0;start<500&&!cancel;start+=20){
    for(let f=0;f<2;f++){const r=T.evaluate(net,weights,!!f,20,1000000*set+start*197,20);scores[f].wins+=r.wins;scores[f].shotHits+=r.shotHits}
    status('validation-status','Set '+(set+1)+' / 3 · '+(start+20)+' / 500 matches in each precision');await new Promise(r=>setTimeout(r,0))
   }
   if(cancel)break;const row=document.createElement('tr');for(const v of [set+1,pct(scores[0].wins,500),pct(scores[1].wins,500),pct(scores[0].shotHits,500),pct(scores[1].shotHits,500)]){let td=document.createElement('td');td.textContent=v;row.append(td)}$('validation-rows').append(row);
  }status('validation-status',cancel?'Validation canceled.':'Validation finished; compare each win rate to the 90% target.')}
  catch(e){status('validation-status','Validation stopped: '+e.message)}finally{validating=false;$('validate').disabled=false;$('cancel-validation').disabled=true}
 };
 function renderPreview(){const c=$('rl-game').getContext('2d');c.fillStyle='#070f19';c.fillRect(0,0,W,H);c.fillStyle='#26425a';for(let y=8;y<H;y+=24)c.fillRect(W/2-1,y,2,12);c.fillStyle='#93b8ff';c.fillRect(20,preview.left,10,PH);c.fillStyle='#62e6c3';c.fillRect(610,preview.right,10,PH);c.fillStyle='#f5fbff';c.beginPath();c.arc(preview.ball.x,preview.ball.y,BR,0,Math.PI*2);c.fill();status('preview-left',preview.score[0]);status('preview-right',preview.score[1]);status('preview-action',ACTIONS[preview.action])}
 sync();
 return {choose(g,fixed=false){if(!fixed)return net.greedy(T.inputs(g));if(!cachedFixed)cachedFixed=T.fixedActor(net);return T.fixedChoose(cachedFixed,g)},tick(){if(!active)return;if(preview.score.some(s=>s>=3)||previewTicks>=2000){status('preview-outcome','Match ended');preview=new Game();previewTicks=0}else{preview.step(preview.computerLeft(),net.greedy(T.inputs(preview)));previewTicks++;status('preview-outcome','In play')}renderPreview()}};
}

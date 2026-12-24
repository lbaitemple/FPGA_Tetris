import {Net,gae,exportQ,quantizedActor,actorQuantizationInfo,temperActor} from './ppo.js';import * as game from './game.js';
import {SerialController} from './serial.js';
import {ROLLOUT,trainUpdate,newTrainingEnvs,makeDemonstrations,imitationEpoch,DEFAULT_COMPUTE,validCompute,newRolloutPool,trainBatchUpdate,pieceSampling,evaluationScore,weightedDemoBank,repairEpoch,makeRepairBank} from './trainer.js';
import {WebGPUPPO} from './webgpu.js';
const $=id=>document.getElementById(id);let hidden=[16,16],net=new Net(33,hidden,5),env=game.create(),preview=game.create(),trainEnvs=null,running=false,training=false,history=[],diagnostics=[],updates=0,totalActions=0,weights={...game.defaults},pending=4;let config={gravity:5,entropy:.02,guidance:1,practice:0,stage:"all",demoAssist:0},latestStats=null,evalBaseline=null,evalLatest=null,practiceBaseline=null,practiceLatest=null,run=0,runGoal=0,runStart=0;const DEFAULT_TARGET={mode:"fixed",overall:90,perPiece:90,confirmations:2,cap:0};let targetPlan={...DEFAULT_TARGET},pauseRequested=false;let masteryStreak=0,lastMasteryUpdate=-1,preparedNext=null,warming=false,warmStop=false,demoBank=null,demoBankStage=null,lastWarmStart=null,bestPractice=null,bestNetwork=null;let compute={...DEFAULT_COMPUTE},gpuEngine=null,gpuTesting=false,perf=[],runActions=0,runClock=0,runElapsed=0;const MAX_HISTORY=10000;
let verification=null;
let plannerNet=null,plannerUpdates=0,plannerAttempted=0,plannerHistory=[],plannerResult=null,plannerRunning=false,plannerStop=false,plannerControl=null,fastFactor=1;
function loadPlanner(c){
 if(!c||!validHidden(c.hidden)||!c.network||c.network.actionCount!==40)throw Error('Invalid 40-output planner checkpoint');
 const n=new Net(33,c.hidden,40);if(JSON.stringify(n.layers)!==JSON.stringify(c.network.architecture)||!['weights','biases'].every(k=>Array.isArray(c.network[k])&&c.network[k].length===n.W.length&&c.network[k].every((a,i)=>Array.isArray(a)&&a.length===(k==='weights'?n.W[i]:n.B[i]).length&&a.every(Number.isFinite))))throw Error('Invalid planner weights');
 n.load(c.network);n.restoreOptimizer(c.optimizer);plannerNet=n;plannerUpdates=Number.isInteger(c.ppoUpdates)&&c.ppoUpdates>=0?c.ppoUpdates:0;plannerAttempted=Number.isSafeInteger(c.attemptedUpdates)&&c.attemptedUpdates>=plannerUpdates?c.attemptedUpdates:plannerUpdates;plannerHistory=plannerAttempted>0&&Array.isArray(c.attemptHistory)&&c.attemptHistory.every(d=>d&&Number.isFinite(d.reward)&&Number.isFinite(d.lines))?c.attemptHistory.slice(-Math.min(MAX_HISTORY,plannerAttempted)):[];plannerControl=game.neuralPlacementController(n);plannerResult=null;$('planner-train-status').textContent='Loaded '+c.hidden.join(' × ')+' planner · retained PPO updates '+plannerUpdates;$('planner-qresult').textContent='';evaluatePlannerNow();
}
function evaluatePlannerNow(){
 plannerResult=game.evaluatePlanner(plannerNet,weights,5);plannerStatus();return plannerResult;
}
function readPlannerGoal(){const lines=Number($('planner-target-lines').value),rate=Number($('planner-target-rate').value);if(!(lines>0&&lines<=32&&rate>=5&&rate<=100))throw Error('Planner target: mean rows 0.05–32 and success 5–100%.');return {lines,rate}}
function meetsGameGoal(r,g){return !!(r&&g&&r.avgLines>=g.lines&&100*r.successes/r.games.length>=g.rate)}
function plannerStatus(){
 if(!plannerNet)return;const r=plannerResult;
 $('planner-arch').textContent=[33,...plannerNet.h,40].join(' → ');
 $('planner-mean').textContent=r?fmt(r.avgLines,2):'—';$('planner-success').textContent=r?r.successes+'/'+r.games.length:'—';$('planner-pieces').textContent=r?fmt(r.avgPieces,1):'—';
 $('planner-result').textContent=r?'500 ms/row · 80-piece limit · actual rows per game: '+r.games.map(g=>g.lines).join(', '):'Evaluation pending';
 const busy=training||warming||gpuTesting||plannerRunning;
 const targetMode=$('planner-mode').value==='target';$('planner-count-field').hidden=targetMode;$('planner-cap-field').hidden=!targetMode;
 $('planner-attempted').textContent=String(plannerAttempted);$('planner-retained').textContent=String(plannerUpdates);$('planner-reward').textContent=fmt(plannerHistory.at(-1)?.reward);$('planner-rollout-lines').textContent=plannerHistory.length?String(plannerHistory.at(-1).lines):'—';
 drawSeries('planner-chart',plannerHistory.map(d=>d.reward),{endUpdate:plannerAttempted,xLabel:'Cumulative attempted placement PPO update',empty:'Start placement PPO to record real rollout rewards.'});
 try{const g=readPlannerGoal();$('planner-goal-status').textContent=(targetMode?'Target: ':'Optional goal: ')+g.lines+' mean rows/game and '+g.rate+'% games clearing a row'+(r?(meetsGameGoal(r,g)?' · MET':' · not met'):' · evaluating')}catch(e){$('planner-goal-status').textContent=e.message}
 for(const id of ['planner-play','planner-eval','planner-reference','planner-compact','planner-updates','planner-lr','planner-mode','planner-cap','planner-target-lines','planner-target-rate','planner-train','planner-save','planner-export','planner-qtest','planner-load'])$(id).disabled=busy;
 $('planner-pause').disabled=!plannerRunning;
}
function plannerCheckpoint(){return {hidden:plannerNet.h,network:plannerNet.toJSON(),ppoUpdates:plannerUpdates,attemptedUpdates:plannerAttempted,attemptHistory:plannerHistory.slice(),optimizer:plannerNet.optimizerState(),method:'Supervised placement-score pretraining with optional masked placement-level PPO'}}
function quantizedPlanner(n){
 const q=exportQ(n);return {forward(x){let a=x.map(v=>Math.round(v*256));for(let l=0;l<q.weights.length;l++){const ni=a.length,no=q.architecture[l+1],b=[];for(let j=0;j<no;j++){let s=q.biases[l][j]*256;for(let i=0;i<ni;i++)s+=q.weights[l][j*ni+i]*a[i];let v=Math.floor(s/256);if(l<q.weights.length-1)v=Math.max(0,v);b.push(Math.max(-32768,Math.min(32767,v)))}a=b}return {acts:[a]}}};
}
const PIECE_SETS={o:[1],io:[0,1],iot:[0,1,2],all:null};
const pieceSetKey=p=>Object.keys(PIECE_SETS).find(k=>JSON.stringify(PIECE_SETS[k])===JSON.stringify(p??null))??'all';
const pieceSetLabel=p=>({o:'O only',io:'I + O',iot:'I + O + T',all:'All seven shapes'})[pieceSetKey(p)];
const allowed=()=>config.practice===0?(config.allowedPieces??null):null;
const fullEval=(actor,teacher=false,seeds=game.FULL_SEEDS)=>game.evaluateFull(actor,weights,config.gravity,seeds,80,18000,teacher,allowed());
let fullResult=null,fullBest=null,fullBank=null,fullGoal=null;
function readFullGoal(){const lines=Number($('full-target-lines').value),rate=Number($('full-target-rate').value);if(!(lines>0&&lines<=32&&rate>=5&&rate<=100))throw Error('Normal-game goal: mean rows 0.05–32 and success 5–100%.');return {lines,rate}}
function syncGoalFields(){
 const normal=Number($('practice').value)===0;
 for(const id of ['practice-overall-field','practice-piece-field','practice-confirm-field','practice-target-note','practice-advance-field'])$(id).hidden=normal;
 $('normal-goal-fields').hidden=!normal;$('full-stop-field').hidden=targetPlan.mode==='target';
}

function fullStatus(){
  const valid=fullResult&&fullResult.update===updates&&fullResult.key===networkKey(net.toJSON())&&fullResult.gravity===config.gravity&&fullResult.pieceSet===pieceSetKey(allowed());
  const r=valid?fullResult:null;
  $('full-mean').textContent=r?fmt(r.avgLines,2):'—';$('full-success').textContent=r?r.successes+'/'+r.games.length:'—';$('full-pieces').textContent=r?fmt(r.avgPieces,1):'—';
  $('full-best').textContent=fullBest?fmt(fullBest.result.avgLines,2):'—';
  $('full-details').textContent=r?pieceSetLabel(allowed())+' · Actual cleared rows by game: '+r.games.map(g=>g.lines).join(', ')+' · '+r.gravity*100+' ms/row · update '+updates:'Evaluate the current actor on the full-game benchmark.';
  for(const id of ['full-load','full-evaluate','full-compare','full-play','full-setup','full-warm','full-restore','full-target-lines','full-target-rate','full-stop'])$(id).disabled=training||warming||gpuTesting;
  $('full-restore').disabled||=!fullBest;
  const busy=training||warming||gpuTesting||plannerRunning;
  for(const id of ['student-o','student-io','student-play','student-train','student-eval','student-save','normal-piece-set'])$(id).disabled=busy;
  $('student-pause').disabled=!training;
  $('student-status').textContent=pieceSetLabel(allowed())+' · '+['33',...hidden,'5'].join(' → ')+' · '+(r?fmt(r.avgLines,2)+' mean rows per game · '+r.successes+'/'+r.games.length+' clear a row':'evaluate current actor')+' · '+updates+' PPO updates'+(training?' · Training…':'');

}
function scoreFull(r){return r.avgLines+0.25*r.successes/r.games.length}
function evaluateFullNow(){
  const r=fullEval(net);
  fullResult={...r,update:updates,pieceSet:pieceSetKey(allowed()),key:networkKey(net.toJSON())};
  if(!fullBest||scoreFull(r)>scoreFull(fullBest.result)){fullBest={result:r,network:net.toJSON(),hidden:hidden.slice()}}
  if(training&&config.practice===0&&plateauLastUpdate!==updates){const score=scoreFull(r);if(score>plateauScore+1e-9){plateauChecks=0;plateauScore=score}else plateauChecks++;plateauLastUpdate=updates}
  return r;
}
function fullGoalMet(){return fullGoal&&fullResult?.update===updates&&meetsGameGoal(fullResult,fullGoal)}

const networkKey=n=>JSON.stringify([n.architecture,n.weights,n.biases,n.actionCount]);
const referenceKey=networkKey(REFERENCE_CHECKPOINT.network);
function fingerprint(key){let h=2166136261;for(let i=0;i<key.length;i++){h^=key.charCodeAt(i);h=Math.imul(h,16777619)}return (h>>>0).toString(16).padStart(8,'0')}
const referenceFingerprint=fingerprint(referenceKey);
let loadedSource='New random network',referenceLocked=false;
function currentReference(){return networkKey(net.toJSON())===referenceKey}
function protectedActor(){
  if(!referenceLocked)return false;
  notice('Verified reference is protected. No PPO updates or weight changes. Use Verify current actor, or explicitly unlock training to modify it.','training');return true;
}
function referenceStatus(){
  const key=networkKey(net.toJSON()),matches=key===referenceKey;
  $('reference-source').textContent='Current source: '+loadedSource+' · '+['33',...hidden,'5'].join(' → ')+' · update '+updates.toLocaleString();
  $('reference-identity').textContent=(matches?'Exact reference weights MATCH':'Current weights DIFFER from reference')+' · fingerprint '+fingerprint(key)+' · reference '+referenceFingerprint+(referenceLocked?' · LOCKED':' · unlocked');
  $('reference-unlock').checked=matches&&!referenceLocked;
  $('reference-unlock').disabled=training||warming||gpuTesting||!matches;
  $('reference-load').disabled=training||warming||gpuTesting;
  $('reference-verify').disabled=training||warming||gpuTesting;
  const valid=verification&&verification.update===updates&&verification.stage===config.stage&&verification.overall===targetPlan.overall&&verification.perPiece===targetPlan.perPiece&&verification.required===targetPlan.confirmations;
  const stageOK=config.stage==='all'&&config.practice===100&&config.gravity===5&&targetPlan.overall===95&&targetPlan.perPiece===95&&targetPlan.confirmations===3;
  $('reference-result').textContent=(stageOK?'Stage 3D · 95% overall / each piece · 3 batches: ':'Applied '+stageNames[config.stage]+' · target '+targetPlan.overall+'% overall / '+targetPlan.perPiece+'% each · '+targetPlan.confirmations+' batches: ')+(valid?verification.passed+'/'+verification.required+(targetMet()?' PASSED — target reached':' passed — target not met'):'not verified for current weights/settings');
  $('reference-result').dataset.result=valid&&targetMet()?'success':'pending';
  $('reference-details').textContent=valid?verification.batches.map((b,i)=>{
    const rows=b.byPiece.map((r,j)=>({...r,name:game.PIECE_NAMES[j]})).filter(r=>r.trials>0);
    rows.sort((a,b)=>a.cleared/a.trials-b.cleared/b.trials);const worst=rows[0];
    return 'Batch '+(i+1)+': '+b.cleared+'/'+b.trials+' ('+fmt(100*b.cleared/b.trials,2)+'%) · weakest '+(worst?worst.name+' '+fmt(100*worst.cleared/worst.trials,1)+'%':'—')+' · '+(b.passed?'PASS':'FAIL');
  }).join('\n'):'Use Verify current actor to run independent tests without changing weights.';
}

let adaptive={enabled:true,patience:20},sampling=null,weightedBank=null,plateauChecks=0,plateauLastUpdate=-1,plateauScore=-Infinity;
function refreshSampling(){
  sampling=config.practice>0&&game.newStage(config.stage)&&adaptive.enabled?pieceSampling(config.stage,practiceLatest):null;
  weightedBank=null;
}
function resetPlateau(){plateauChecks=0;plateauLastUpdate=-1;plateauScore=-Infinity}
function readAdaptive(){const patience=Number($('plateau-patience').value);if(!Number.isInteger(patience)||patience<0||patience>1000||$('plateau-patience').value==='')throw Error('Plateau patience must be 0–1000 evaluations.');return {enabled:!!$('adaptive-sampling').checked,patience}}
function syncAdaptive(){$('adaptive-sampling').checked=adaptive.enabled;$('plateau-patience').value=String(adaptive.patience);$('adaptive-sampling').disabled=training||warming;$('plateau-patience').disabled=training||warming;$('adaptive-repair').disabled=training||warming||gpuTesting;$('qtest').disabled=training||warming||gpuTesting;$('verify-target').disabled=training||warming||gpuTesting}
function updatePlateau(){
  if(!training||!practiceLatest||plateauLastUpdate===updates)return;
  const score=evaluationScore(practiceLatest,config.stage);
  if(score>plateauScore){plateauScore=score;plateauChecks=0}else plateauChecks++;
  plateauLastUpdate=updates;
}
const notice=(s,section)=>{$('notice').textContent=s;if(section)$(''+section+'-notice').textContent=s};const gravity=()=>Math.max(1,Math.round(Number($('gravity').value)/100)||5);const draw=(id,e)=>game.draw($(id).getContext('2d'),e);// The observation display uses the exact same bytes consumed by the PPO actor.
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
let session=0,started=false,lastAction=game.STAY,rowTest=false,teacherControl=game.placementController();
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
const help={manual:'Use ← / → to move, Z / X to rotate. Gravity drops the piece automatically.',ai:'The neural actor runs in the browser using all 33 observations.',planner:'Neural 40-destination placement network, with legal movement FSM. Not the existing 5-action FPGA protocol.',teacher:'A legal placement-search controller; separate from the neural actor and not FPGA inference.',fpga:'The browser sends observations to the DE10-Lite. The FPGA calculates the actor output and sends one action back.'};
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
  if(t.cleared)$('row-test-status').textContent=t.cleared+' row(s) removed on lock · total '+env.lines;
  if(t.done)pauseGame('Game over');
}
function mean(a){return a.length?a.reduce((sum,v)=>sum+v,0)/a.length:NaN}
const fmt=(n,digits=2)=>Number.isFinite(n)?n.toFixed(digits):'—';
// Every diagnostic is aligned with the actual-reward history; null = not recorded.
function recordDiagnostics(stats){
  return {shaped:Number.isFinite(stats.shapedReward)?stats.shapedReward:null,success:stats.practiceTrials&&Number.isFinite(stats.practiceSuccesses)?100*stats.practiceSuccesses/stats.practiceTrials:null,entropy:Number.isFinite(stats.entropy)?stats.entropy:null,greedy:null};
}
function drawSeries(id,values,{fixed=null,extra=null,empty='No recorded data yet',trend=true,threshold=null,endUpdate=updates,xLabel='Cumulative PPO update'}={}){
  const c=$(id),x=c.getContext('2d'),W=c.width,H=c.height;
  x.clearRect(0,0,W,H);
  const left=66,right=W-17,top=16,bottom=H-40,N=values.length,first=endUpdate-N+1;
  const valid=values.filter(Number.isFinite),points=extra?.filter(Number.isFinite)??[];
  if(!valid.length&&!points.length){x.fillStyle='#a6b9ca';x.font='14px system-ui';x.textAlign='center';x.fillText(empty,W/2,H/2);return}
  let min,max;
  if(fixed){[min,max]=fixed}
  else{min=Math.min(...valid,...points);max=Math.max(...valid,...points);let pad=max===min?Math.max(1,Math.abs(min)*.05):(max-min)*.08;min-=pad;max+=pad}
  const py=v=>bottom-(v-min)/(max-min)*(bottom-top),px=i=>left+(N===1?1:i/(N-1))*(right-left);
  x.font='12px system-ui';x.textAlign='right';x.textBaseline='middle';
  for(let i=0;i<=4;i++){const val=min+(max-min)*i/4,y=py(val);x.strokeStyle='#293e50';x.lineWidth=1;x.beginPath();x.moveTo(left,y);x.lineTo(right,y);x.stroke();x.fillStyle='#a6b9ca';x.fillText(val.toFixed(fixed?.[1]<2?2:1),left-7,y)}
  x.textAlign='center';x.textBaseline='top';
  const intervals=N>1?4:0;
  for(let i=0;i<=intervals;i++){const ix=intervals?Math.round(i*(N-1)/intervals):0;x.fillStyle='#a6b9ca';x.fillText((first+ix).toLocaleString(),px(ix),bottom+7)}
  const window=25,moving=[];let sum=0,count=0;
  for(let i=0;i<N;i++){if(Number.isFinite(values[i])){sum+=values[i];count++}if(i>=window&&Number.isFinite(values[i-window])){sum-=values[i-window];count--}moving.push(Number.isFinite(values[i])&&count?sum/count:null)}
  function dot(i,v,color,r=3){x.fillStyle=color;x.beginPath();x.arc(px(i),py(v),r,0,Math.PI*2);x.fill()}
  function trace(arr,color,width){
    x.strokeStyle=color;x.lineWidth=width;x.beginPath();let connected=false;
    for(let i=0;i<N;i++){
      if(!Number.isFinite(arr[i])){connected=false;continue}
      if(connected)x.lineTo(px(i),py(arr[i]));else x.moveTo(px(i),py(arr[i]));connected=true
    }
    x.stroke()
  }
  if(Number.isFinite(threshold)&&threshold>=min&&threshold<=max){
    const y=py(threshold);x.strokeStyle='#e9b96b';x.lineWidth=1.5;x.setLineDash([6,4]);x.beginPath();x.moveTo(left,y);x.lineTo(right,y);x.stroke();x.setLineDash([]);
    x.fillStyle='#e9b96b';x.textAlign='right';x.textBaseline='top';x.fillText('Target '+threshold+'%',right-5,y>top+16?y-15:y+3);
  }
  trace(values,'#397a83',1);if(trend)trace(moving,'#70f2c8',2);
  if(Number.isFinite(values[N-1]))dot(N-1,values[N-1],'#f8d16c',3.5);
  if(extra)extra.forEach((v,i)=>{if(Number.isFinite(v))dot(i,v,'#b1a2fa',3.5)});
  x.textAlign='center';x.fillStyle='#a6b9ca';x.fillText(xLabel,left+(right-left)/2,H-16);
}
function chart(){
  referenceStatus();fullStatus();plannerStatus();syncGoalFields();
  const N=history.length,first=updates-N+1;
  drawSeries('chart',history,{empty:'Start PPO training to record rollout rewards.'});
  const series=key=>diagnostics.map(d=>d?.[key]??null);
  drawSeries('shaped-chart',series('shaped'),{empty:'Shaped rewards recorded on new V8 updates.'});
  drawSeries('success-chart',series('success'),{fixed:[0,100],extra:series('greedy'),threshold:config.practice>0?targetPlan.overall:null,empty:'Enable practice to record clear success.'});
  drawSeries('entropy-chart',series('entropy'),{fixed:[0,Math.log(5)],empty:'Policy entropy recorded on new V8 updates.'});
  $('latest-shaped').textContent=fmt(latestStats?.shapedReward);
  $('applied-stage').textContent='Applied training: '+(config.practice?stageNames[config.stage]+' · '+config.practice+'% practice':'Normal games · '+pieceSetLabel(allowed())+' · 0% practice')+' · '+config.gravity*100+' ms / row'+(config.demoAssist>0?' · PPO + demonstration loss × '+config.demoAssist:' · PPO only');
  $('compute-applied').textContent='Applied: '+(compute.backend==='webgpu'?'WebGPU PPO optimizer'+(compute.gpuInference?' + GPU batched inference':' + CPU rollout inference'):'CPU PPO and inference')+' · '+compute.parallel+' environments · '+compute.rollout+' actions/update · minibatch '+compute.minibatch;
  $('reward-unit').textContent=compute.rollout.toLocaleString();$('shape-unit').textContent=compute.rollout.toLocaleString();
  const ms=perf.reduce((a,b)=>a+b.rolloutMs+b.optimizerMs,0),acts=perf.reduce((a,b)=>a+b.actions,0);
  $('perf-actions').textContent=ms>0?fmt(1000*acts/ms,0):'—';$('perf-updates').textContent=ms>0?fmt(1000*perf.length/ms,2):'—';
  $('perf-rollout').textContent=perf.length?fmt(perf.reduce((a,b)=>a+b.rolloutMs,0)/perf.length,1)+' ms':'—';
  $('perf-optimize').textContent=perf.length?fmt(perf.reduce((a,b)=>a+b.optimizerMs,0)/perf.length,1)+' ms':'—';
  $('perf-wall').textContent=runClock&&runActions?fmt(runActions/Math.max(.001,(training?(performance.now()-runClock):runElapsed)/1000),0):'—';
  $('progress').textContent=updates+' PPO updates · '+totalActions.toLocaleString()+' simulated training actions'+(training?' · run '+run+(Number.isFinite(runGoal)?' / '+runGoal:' / until target')+(pauseRequested?' · pausing…':''):'');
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
  // Distinguish the selected stage from the last applied training environment.
  const group=config.practice>0?game.STAGES[config.stage].pieces:[];
  for(let i=0;i<7;i++){
    const row=practiceLatest?.byPiece?.[i],active=group.includes(i);
    $('piece-rate-'+i).textContent=active&&row?.trials?row.cleared+'/'+row.trials+' ('+fmt(100*row.cleared/row.trials,0)+'%)':'—';
    $('piece-row-'+i).hidden=!active;
  }
  $('piece-table').hidden=!group.length;
  $('piece-eval-note').textContent=group.length?(practiceLatest?.byPiece?'Greedy fixed-seed trials by piece. A dash means no measurement.':'Evaluate current actor to populate the per-piece breakdown.'):'Enable practice to evaluate individual pieces.';
  $('sampling-status').textContent=sampling?game.STAGES[config.stage].pieces.map(i=>game.PIECE_NAMES[i]+' '+fmt(100*sampling[i],1)+'%').join(' · '):'Uniform practice sampling';
  $('plateau-status').textContent=adaptive.patience?('Evaluations without improvement: '+plateauChecks+' / '+adaptive.patience):'Plateau stop disabled.';
  const qi=actorQuantizationInfo(net);$('quant-status').textContent=qi.clipped+' of '+qi.parameters+' actor parameters outside signed Q8.8 · max |parameter| '+fmt(qi.maxAbs,2);
  $('best-practice').textContent=bestPractice?bestPractice.cleared+'/'+bestPractice.trials+' ('+fmt(100*bestPractice.cleared/bestPractice.trials,0)+'%) · update '+bestPractice.update:'—';
  $('restore-best').disabled=!bestNetwork||warming||training;
  const goal=targetPlan.overall,per=targetPlan.perPiece,needed=targetPlan.confirmations;
  const success=practiceLatest?.trials?100*practiceLatest.cleared/practiceLatest.trials:null;
  const validVerification=verification&&verification.update===updates&&verification.stage===config.stage;
  const passed=validVerification?verification.passed:0;
  $('mastery-status').textContent=group.length?'Target: '+passed+'/'+needed+' independent frozen-policy batches passed · ≥'+goal+'% overall'+(per?' and ≥'+per+'% for each active piece':'')+'.':'Select a practice stage (practice actions >0%) to use a line-clear target.';
  $('target-progress').textContent=success===null?'Current greedy success: —':'Current greedy success: '+fmt(success,0)+'% / '+goal+'% target (100-trial monitor)'+(targetMet()?' · TARGET REACHED':'');
  $('target-progress').dataset.result=targetMet()?'success':'pending';
  $('verification-results').textContent=validVerification?verification.batches.map((b,i)=>{const active=group.map(k=>b.byPiece[k]).filter(r=>r.trials>0);const worst=active.length?Math.min(...active.map(r=>100*r.cleared/r.trials)):0;return 'Batch '+(i+1)+': '+b.cleared+'/'+b.trials+' ('+fmt(100*b.cleared/b.trials,2)+'%) · weakest '+fmt(worst,1)+'% · '+(b.passed?'PASS':'FAIL')}).join('  |  ')+(verification.batches.length<needed?' · remaining batches not run after failure':''):'No current frozen-policy verification. Use Verify target or Start PPO training.';
  if(config.practice===0){
    let goal=null;try{goal=readFullGoal()}catch{}
    const r=fullResult?.update===updates?fullResult:null;
    $('target-progress').textContent=r?'Full-game evaluation: '+fmt(r.avgLines,2)+' rows/game · '+r.successes+'/'+r.games.length+' games cleared a row'+(meetsGameGoal(r,goal)?' · TARGET REACHED':''):'Full-game evaluation pending.';
    $('target-progress').dataset.result=meetsGameGoal(r,goal)?'success':'pending';
    $('mastery-status').textContent=goal?'Normal-game target: ≥'+goal.lines+' rows/game and ≥'+goal.rate+'% of games clearing a row.':'Enter valid normal-game goals.';
    $('verification-results').textContent='20 fixed empty-board games, at most 80 locked pieces each. Practice-only confirmation batches do not apply.';
  }
  $('eval-meta').textContent=evalLatest?'Update '+evalLatest.update.toLocaleString()+' · '+fmt(evalLatest.ticks,0)+' avg steps · '+evalLatest.finished+'/'+evalLatest.games+' games ended before limit':'No evaluation yet';
}
function validTarget(t){
  return t&&['fixed','target'].includes(t.mode)&&['overall','perPiece','confirmations','cap'].every(k=>Number.isInteger(t[k]))&&t.overall>=1&&t.overall<=100&&t.perPiece>=0&&t.perPiece<=100&&t.confirmations>=1&&t.confirmations<=10&&t.cap>=0&&t.cap<=1000000;
}
function readTarget(){
  const normal=Number($('practice').value)===0;const t={mode:$('training-mode').value,overall:normal?targetPlan.overall:Number($('target-success').value),perPiece:normal?targetPlan.perPiece:Number($('target-piece').value),confirmations:normal?targetPlan.confirmations:Number($('target-confirmations').value),cap:Number($('target-cap').value)};
  if((normal?['target-cap']:['target-success','target-piece','target-confirmations','target-cap']).some(id=>$(id).value==='')||!validTarget(t))throw Error('Use target 1–100%, per-piece target 0–100%, 1–10 confirmations and cap 0–1,000,000.');
  return t;
}
function syncTarget(){
  $('training-mode').value=targetPlan.mode;$('target-success').value=String(targetPlan.overall);$('target-piece').value=String(targetPlan.perPiece);$('target-confirmations').value=String(targetPlan.confirmations);$('target-cap').value=String(targetPlan.cap);
  syncGoalFields();$('updates').disabled=training||targetPlan.mode==='target';$('target-cap').disabled=training||targetPlan.mode!=='target';$('training-mode').disabled=training||warming;
}
function applyTarget(t){
  if(['overall','perPiece','confirmations'].some(k=>t[k]!==targetPlan[k])){
    masteryStreak=0;lastMasteryUpdate=-1;verification=null;
  }
  targetPlan=t;syncTarget();
}
function targetMet(){
  return config.practice>0&&verification?.update===updates&&verification.stage===config.stage&&verification.overall===targetPlan.overall&&verification.perPiece===targetPlan.perPiece&&verification.required===targetPlan.confirmations&&verification.mastered;
}
function trackMastery(force=false){
  if(config.practice===0||!practiceLatest)return;
  if(!force&&targetPlan.mode!=='target'&&!$('auto-advance').checked)return;
  if(!force&&verification?.update===updates&&verification.stage===config.stage&&verification.overall===targetPlan.overall&&verification.perPiece===targetPlan.perPiece&&verification.required===targetPlan.confirmations)return;
  // Validate a single frozen actor on separate deterministic, scrambled seed cohorts.
  // Never use an optimizer step to create a new confirmation. The 100-trial screen
  // stays a monitoring metric, not a prerequisite or substitute for validation.
  const result=game.masteryValidation(net,config.stage,weights,config.gravity,targetPlan,force);
  verification={...result,update:updates,stage:config.stage,overall:targetPlan.overall,perPiece:targetPlan.perPiece};
  lastMasteryUpdate=updates;masteryStreak=result.passed;
  if(result.mastered){bestPractice={...practiceLatest};bestNetwork=net.toJSON()}
}
for(const id of ['training-mode','target-success','target-piece','target-confirmations','target-cap']){
  $(id).onchange=()=>{
    try{applyTarget(readTarget());chart();if(training)notice('Target updated; next evaluation will apply it without resetting learned weights or reward history.','training')}
    catch(e){syncTarget();notice(e.message,'training')}
  }
}
function selectNextStage(stage){
  $('practice-stage').value=stage;$('practice').value='100';
  if(game.newStage(stage)){
    $('gravity').value='500';$('guidance').value='3';$('entropy').value='0.002';$('lr').value='0.00005';$('demo-assist').value='8';
  }else $('demo-assist').value='0';
  $('updates').value='500';resetPreview(true);
}
function prepareMasteredStage(){
  if(!$('auto-advance').checked||config.practice!==100||!targetMet()||config.stage==='mixed')return false;
  const index=game.STAGE_ORDER.indexOf(config.stage);
  preparedNext=game.STAGE_ORDER[index+1]??'complete';
  // Stop at the mastered checkpoint. Select the next stage after the run, but
  // do not reset this stage's charts or weights until Start is clicked.
  return true;
}
function evaluateNow(forceVerification=false){evalLatest={...game.evaluate(net,weights,config.gravity,[1001,2027,9001],1500,allowed()),update:updates};if(!evalBaseline)evalBaseline={...evalLatest};if(config.practice>0){practiceLatest={...game.evaluatePractice(net,config.stage,weights,config.gravity),update:updates};if(diagnostics.length&&history.length===diagnostics.length){const d=diagnostics.at(-1);if(d)d.greedy=100*practiceLatest.cleared/practiceLatest.trials}if(!practiceBaseline)practiceBaseline={...practiceLatest};if(!bestPractice||evaluationScore(practiceLatest,config.stage)>evaluationScore(bestPractice,config.stage)){bestPractice={...practiceLatest};bestNetwork=net.toJSON()}trackMastery(forceVerification);refreshSampling();updatePlateau()}chart()}
function resetMetrics(){fullResult=null;fullBest=null;fullBank=null;$('qresult').textContent='';history=[];diagnostics=[];bestPractice=null;bestNetwork=null;masteryStreak=0;lastMasteryUpdate=-1;verification=null;latestStats=null;evalBaseline=null;evalLatest=null;practiceBaseline=null;practiceLatest=null;refreshSampling();resetPlateau();chart()}
$('tabs').querySelectorAll('button').forEach(b=>b.onclick=()=>{
  if(b.dataset.tab!=='play')pauseGame(started?'Paused':'Ready');
  else if(training)pauseRequested=true;
  if(b.dataset.tab!=='rl'){previewRunning=false;warmStop=true;renderPreview()}
  document.querySelectorAll('.tab').forEach(t=>t.hidden=t.id!==b.dataset.tab);
  $('tabs').querySelectorAll('button').forEach(x=>x.classList.toggle('active',x===b));
});
$('start').onclick=()=>{
  if(!validStart())return;
  session++;fastFactor=1;plannerControl=plannerNet?game.neuralPlacementController(plannerNet):null;rowTest=false;$('row-lock').disabled=true;$('row-test-status').textContent='';teacherControl=game.placementController();env=game.create(Math.random,mode()==='planner'?null:PIECE_SETS[$('game-piece-set').value]??null);pending=game.STAY;lastAction=game.STAY;
  $('action-display').textContent=game.ACTIONS[lastAction];started=true;running=true;setGameStatus('Playing');render();
};
$('pause').onclick=()=>{
  if(running){pauseGame();return}
  if(!started||env.done||!validStart())return;
  session++;pending=game.STAY;running=true;setGameStatus('Playing');
};
$('mode').onchange=()=>{rowTest=false;$('row-lock').disabled=true;updateMode()};
$('row-demo').onclick=()=>{pauseGame('Diagnostic: ready to lock');started=false;$('mode').value='manual';updateMode();env=game.lineClearFixture(1);rowTest=true;render();$('row-lock').disabled=false;setGameStatus('Diagnostic');$('row-test-status').textContent='Yellow active piece completes the bottom row. Click Lock test piece to commit it.'};
$('row-lock').onclick=()=>{if(!rowTest)return;rowTest=false;$('row-lock').disabled=true;const t=game.step(env,game.STAY,weights,5);env=t.env;render();setGameStatus('Diagnostic complete');$('row-test-status').textContent='Removed '+t.cleared+' complete row · '+env.board.filter(r=>r.every(Boolean)).length+' full rows remain. This diagnostic does not count toward training or evaluation.'};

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
    }else{for(let i=0;i<(['planner','ai'].includes(mode())?fastFactor:1)&&running;i++){applyAction(mode()==='ai'?net.greedy(game.obs(env)):mode()==='teacher'?teacherControl(env):mode()==='planner'?plannerControl(env):pending);pending=game.STAY;if(['planner','ai'].includes(mode())&&fastFactor>1&&env.placed>=80)pauseGame('Demo complete · 80 pieces')}}
  }
  if(!$('rl').hidden&&!training&&!warming&&previewRunning)stepPreview();
},game.TICK);
// Demonstration is a separate game state; never contributes to rollouts.
let previewRunning=false,previewFinished=false,previewKind='normal',previewGravity=5,previewReward=0,previewAttempts=0,previewClears=0;
const stageNames=Object.fromEntries(Object.entries(game.STAGES).map(([k,v])=>[k,v.label]));
function chosenPreview(){
  const mode=$('preview-mode').value||'auto';
  return mode==='normal'||(mode==='auto'&&Number($('practice').value)===0)?'normal':($('practice-stage').value||'mixed');
}
function renderPreview(){
  game.draw($('preview').getContext('2d'),preview,!(previewKind!=='normal'&&previewFinished));
  $('preview-context').textContent=(previewKind==='normal'?'Normal gameplay · empty board · '+pieceSetLabel(allowed()):stageNames[previewKind])+' · '+previewGravity*100+' ms / row';
  $('previewstats').textContent='Lines cleared: '+preview.lines+' · Actions: '+preview.t+' · Reward: '+fmt(previewReward);
  $('preview-result').textContent=previewFinished?(previewKind==='normal'?'Game over':preview.lines?'Line cleared!':'Placement missed — try another exercise'):previewRunning?'Playing greedy actor (no exploration)':'Ready / paused';
  $('preview-result').dataset.result=previewFinished?(preview.lines?'success':'miss'):'ready';
  $('preview-record').textContent=previewKind==='normal'?'':('Practice attempts: '+previewAttempts+' · Cleared: '+previewClears+(previewAttempts?' ('+fmt(100*previewClears/previewAttempts,0)+'%)':''));
  $('preview-toggle').textContent=previewRunning?'Pause preview':previewFinished?'Play another attempt':'Play preview';
  $('preview-toggle').disabled=training||warming;
}
function resetPreview(clearStats=false){
  const kind=chosenPreview(),g=Math.max(1,Math.min(20,gravity()));
  if(clearStats||kind!==previewKind||g!==previewGravity){previewAttempts=0;previewClears=0}
  previewKind=kind;previewGravity=g;
  preview=kind==='normal'?game.create(Math.random,allowed()):game.trainingStart(1,Math.random,kind);
  previewRunning=false;previewFinished=false;previewReward=0;renderPreview();
}
function stepPreview(){
  if(previewFinished)return;
  const t=game.step(preview,net.greedy(game.obs(preview)),weights,previewGravity);
  preview=t.env;previewReward+=t.reward;
  if(t.done||(previewKind!=='normal'&&t.locked)){
    previewFinished=true;previewRunning=false;
    if(previewKind!=='normal'){previewAttempts++;previewClears+=+(preview.lines>0)}
  }
  renderPreview();
}
$('preview-mode').onchange=()=>resetPreview(true);
for(const name of ['practice-stage','practice','gravity'])$(name).onchange=()=>{if(Number($('practice').value)!==0&&(!game.newStage($('practice-stage').value)||Number($('practice').value)!==100))$('demo-assist').value='0';resetPreview(true)};
$('newpreview').onclick=()=>resetPreview();
$('preview-toggle').onclick=()=>{
  if(training||warming)return;
  if(previewFinished)resetPreview();
  previewRunning=!previewRunning;renderPreview();
};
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
  setProposed(hidden);$('reward-status').textContent='Current applied rewards';resetPreview(true);chart();
}
function idle(){if(training||warming||gpuTesting){notice('Pause training first.');return false}return true}
$('preset').onchange=()=>{if($('preset').value)setProposed($('preset').value.split(',').map(Number))};
$('layer-count').onchange=refreshArchitecture;
layerFields.forEach(field=>field.oninput=refreshArchitecture);
$('build').onclick=()=>{
  if(!idle()||protectedActor())return;
  const h=proposedHidden();
  if(!validHidden(h)){$('architecture-status').textContent='Use 1–4 layers of 2–128 neurons.';return}
  if(!confirm('Discard current network and training history?'))return;
  loadedSource='Newly initialized network';referenceLocked=false;hidden=h;net=new Net(33,h,5);updates=0;totalActions=0;trainEnvs=newRolloutPool(config,compute);perf=[];runClock=0;runActions=0;resetMetrics();setProposed(hidden);resetPreview(true);chart();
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
  if(Object.keys(w).every(k=>w[k]===weights[k])){$('reward-status').textContent='Rewards unchanged; history retained';return}weights=w;net.resetOptimizer();trainEnvs=newRolloutPool(config,compute);resetMetrics();resetPreview(true);$('reward-status').textContent='Rewards applied; weights retained';notice('Rewards applied; weights retained');
};
$('configure-ppo').onclick=()=>$('tabs').querySelector('[data-tab=rl]').click();
function readConfig(){
  const demoAssist=Number($('demo-assist').value)||0;const g=Number($('gravity').value),entropy=Number($('entropy').value),guidance=Number($('guidance').value),practice=Number($('practice').value),stage=$('practice-stage').value;
  if(!Number.isFinite(g)||g<100||g>2000||g%100!==0||!Number.isFinite(entropy)||entropy<0||entropy>.2||!Number.isFinite(guidance)||guidance<0||guidance>5||!Number.isInteger(practice)||practice<0||practice>100||!Object.hasOwn(game.STAGES,stage)||!Number.isFinite(demoAssist)||demoAssist<0||demoAssist>10)throw Error('Invalid gravity, entropy, placement guidance or practice percentage');
  if(demoAssist>0&&practice!==0&&(!game.newStage(stage)||practice!==100))throw Error('Demonstration assist requires normal games (0% practice) or Stage 3A–3D at 100% practice.');
  return {gravity:Math.round(g/100),entropy,guidance,practice,stage,demoAssist,allowedPieces:practice===0?PIECE_SETS[$('normal-piece-set').value]??null:null};
}
function syncConfig(){
  $('gravity').value=config.gravity*100;$('entropy').value=config.entropy;$('guidance').value=config.guidance;$('practice').value=String(config.practice);$('practice-stage').value=config.stage;$('demo-assist').value=String(config.demoAssist??0);$('normal-piece-set').value=pieceSetKey(allowed());$('game-piece-set').value=pieceSetKey(allowed());
}
function sameConfig(a,b){return ['gravity','entropy','guidance','practice','stage','demoAssist'].every(k=>a[k]===b[k])&&JSON.stringify(a.allowedPieces??null)===JSON.stringify(b.allowedPieces??null)}
function readCompute(){
  const c={backend:$('compute-backend').value,parallel:Number($('parallel-envs').value),rollout:Number($('rollout-size').value),minibatch:Number($('minibatch-size').value),gpuInference:!!$('gpu-rollout').checked};
  if(!validCompute(c))throw Error('Invalid compute configuration: use 64–8192 rollout actions and a listed environment/minibatch size.');
  if(c.backend==='webgpu'&&c.gpuInference&&c.parallel<8)throw Error('Batched GPU rollout requires at least 8 environments. Leave GPU rollout off to use CPU inference with WebGPU PPO.');
  return c;
}
function syncCompute(){
  $('compute-backend').value=compute.backend;$('parallel-envs').value=String(compute.parallel);$('rollout-size').value=String(compute.rollout);$('minibatch-size').value=String(compute.minibatch);$('gpu-rollout').checked=compute.gpuInference;
  lockCompute();
}
function lockCompute(){
  for(const id of ['compute-backend','parallel-envs','rollout-size','minibatch-size','test-webgpu','m3-preset'])$(id).disabled=training||warming||gpuTesting;
  $('gpu-rollout').disabled=training||warming||gpuTesting||$('compute-backend').value!=='webgpu';
}
$('compute-backend').onchange=lockCompute;
$('m3-preset').onclick=()=>{if(!idle())return;$('compute-backend').value='webgpu';$('parallel-envs').value='32';$('rollout-size').value='2048';$('minibatch-size').value='128';$('gpu-rollout').checked=false;lockCompute();$('gpu-status').textContent='M3 Max starting preset selected. Click Test WebGPU, then Start PPO training. Compare CPU using identical settings.'};
function applyCompute(next){
  const changed=Object.keys(DEFAULT_COMPUTE).some(k=>next[k]!==compute[k]),sizeChanged=next.rollout!==compute.rollout;
  const poolChanged=next.parallel!==compute.parallel||sizeChanged;
  compute=next;
  if(poolChanged||!trainEnvs)trainEnvs=newRolloutPool(config,compute);
  if(changed){perf=[];runClock=0;runActions=0}
  if(sizeChanged){resetMetrics();notice('Rollout size changed: new comparison curves; learned weights and total actions retained.','training')}
}
$('test-webgpu').onclick=async()=>{
  if(!idle())return;
  gpuTesting=true;lockCompute();syncAdaptive();$('train').disabled=true;
  $('gpu-status').textContent='Compiling WebGPU kernels and checking CPU/GPU parity…';
  let engine;
  try{
    engine=await WebGPUPPO.create(net,4);
    const cpu=new Net(net.d,hidden,net.a),gpu=new Net(net.d,hidden,net.a);
    cpu.load(net.toJSON());gpu.load(net.toJSON());
    const inputs=[game.obs(env),game.obs(game.trainingStart(1,Math.random,'all'))];
    engine.begin(gpu);const preds=await engine.predictBatch(inputs);
    const batch=inputs.map((x,i)=>{const p=cpu.forward(x),a=i%cpu.a;return {x,a,logp:Math.log(Math.max(1e-9,p.p[a])),adv:i?1:-1,ret:p.v+.5}});
    const inferDiff=Math.max(...preds.flatMap((r,i)=>[Math.abs(r.v-cpu.forward(inputs[i]).v),...r.p.map((v,j)=>Math.abs(v-cpu.forward(inputs[i]).p[j]))]));
    cpu.update(batch,1,.0001,.01,2);await engine.update(gpu,batch,1,.0001,.01,2);
    const diff=Math.max(...cpu.W.flatMap((w,l)=>w.map((v,i)=>Math.abs(v-gpu.W[l][i]))),...cpu.B.flatMap((b,l)=>b.map((v,i)=>Math.abs(v-gpu.B[l][i]))));
    if(inferDiff>.005||diff>.002)throw Error('CPU/GPU parity error: inference '+inferDiff.toExponential(2)+', weight '+diff.toExponential(2));
    $('gpu-status').textContent='WebGPU test passed on '+engine.adapterName+' · inference error '+inferDiff.toExponential(2)+' · weight error '+diff.toExponential(2)+'. The trained actor was not changed.';
  }catch(e){$('gpu-status').textContent='WebGPU test failed: '+e.message+' Use CPU mode if needed.'}
  finally{engine?.destroy();gpuTesting=false;lockCompute();syncAdaptive();$('train').disabled=false}
};
$('train').onclick=async()=>{
  if(training||warming||gpuTesting||protectedActor())return;
  if(proposedHidden().join(',')!==hidden.join(','))return notice('Build the proposed network or restore the current architecture first.','training');
  if(Object.keys(game.defaults).some(k=>$('r_'+k).value===''||Number($('r_'+k).value)!==weights[k]))return notice('Apply the edited rewards before training.','training');
  let next,t,c,a;try{next=readConfig();t=readTarget();c=readCompute();a=readAdaptive()}catch(e){return notice(e.message,'training')}
  const lr=Number($('lr').value),fixed=Number($('updates').value);
  if(!(lr>0&&lr<=.01)||(t.mode==='fixed'&&(!Number.isInteger(fixed)||fixed<1||fixed>10000)))return notice('Invalid updates or learning rate','training');
  fullGoal=null;if(next.practice===0&&(t.mode==='target'||$('full-stop').checked)){try{fullGoal=readFullGoal()}catch(e){return notice(e.message,'training')}}
  adaptive=a;refreshSampling();resetPlateau();applyTarget(t);applyCompute(c);
  if(!sameConfig(next,config)){
    config=next;net.resetOptimizer();trainEnvs=newRolloutPool(config,compute);resetMetrics();
    notice('Training settings changed: started a new comparison curve; learned weights retained.','training');
  }
  preparedNext=null;pauseRequested=false;training=true;previewRunning=false;renderPreview();$('train').disabled=true;run=0;runGoal=t.mode==='fixed'?fixed:(t.cap||Infinity);runStart=updates;runActions=0;runClock=0;$('qresult').textContent='';syncTarget();lockCompute();syncAdaptive();notice('Starting movement-level PPO · '+(next.practice?'practice curriculum':'normal games')+' · checking baseline…','training');chart();
  let reached=false,plateau=false;
  const checkGoal=()=>{
    const mastered=targetMet();
    if(mastered&&prepareMasteredStage()){reached=true;return true}
    if(mastered&&targetPlan.mode==='target'){reached=true;return true}
    return false
  };
  try{
    // Always reevaluate a newly started target run before taking any steps.
    // All required validation cohorts use the unchanged actor before any PPO step.
    if(!evalBaseline||config.practice>0)evaluateNow();
    if(config.practice===0)evaluateFullNow();
    if(!checkGoal()&&!fullGoalMet()){
      if(compute.backend==='webgpu'){
        $('gpu-status').textContent='Requesting high-performance WebGPU adapter and compiling kernels…';
        gpuEngine=await WebGPUPPO.create(net,Math.max(2*compute.minibatch,compute.parallel+1));
        $('gpu-status').textContent='Active WebGPU: '+gpuEngine.adapterName;
      }else $('gpu-status').textContent='Active CPU backend. WebGPU is not used.';
      runClock=performance.now();
      if(!trainEnvs)trainEnvs=newRolloutPool(config,compute,sampling);
      for(let u=0;u<runGoal&&!pauseRequested;u++){
        const result=await trainBatchUpdate(net,trainEnvs,weights,config,compute,lr,config.demoAssist>0?getAdaptiveDemoBank(config.stage):null,gpuEngine,sampling);
        trainEnvs=result.pool;latestStats=result.stats;const actions=latestStats.normalSteps+latestStats.practiceSteps;updates++;totalActions+=actions;runActions+=actions;run=u+1;
        perf.push({actions,rolloutMs:result.rolloutMs,optimizerMs:result.optimizerMs});if(perf.length>20)perf.shift();
        history.push(latestStats.reward);diagnostics.push(recordDiagnostics(latestStats));if(history.length>MAX_HISTORY){history.shift();diagnostics.shift()}
        if(updates%(allowed()?5:25)===0){evaluateNow();if(config.practice===0){evaluateFullNow();chart();if(fullGoalMet())break;}if(checkGoal())break;if(targetPlan.mode==='target'&&adaptive.patience>0&&plateauChecks>=adaptive.patience){plateau=true;break}}else chart();
        // Yield after every rollout. Pause remains available even with no cap.
        await new Promise(r=>setTimeout(r,0));
      }
    }
    if(evalLatest?.update!==updates)evaluateNow();if(config.practice===0&&fullResult?.update!==updates)evaluateFullNow();
    let restoredStageBest=false;
    if(allowed()&&fullBest&&fullResult&&scoreFull(fullBest.result)>scoreFull(fullResult)+1e-9&&!fullGoalMet()){
      net.load(fullBest.network);trainEnvs=newRolloutPool(config,compute,sampling);fullBank=null;loadedSource='Best empty-board curriculum actor (PPO attempts recorded)';fullResult=null;evaluateNow();evaluateFullNow();restoredStageBest=true;
    }
    // Do not auto-advance or claim a target stop when the user explicitly paused.
    if(!pauseRequested&&!reached)checkGoal();
    if(reached){
      let saved='';try{localStorage.setItem('tetris-ppo-target-v10',JSON.stringify(checkpoint()));saved=' Target checkpoint saved in browser.'}catch(e){saved=' Automatic browser save unavailable — use Save checkpoint.'}
      const totalCleared=verification.batches.reduce((a,b)=>a+b.cleared,0),totalTrials=verification.batches.reduce((a,b)=>a+b.trials,0);
      const msg='Target reached: '+fmt(100*totalCleared/totalTrials,2).replace(/\.00$/,'')+'% across '+verification.passed+'/'+verification.required+' frozen-policy batches at update '+updates+' · '+run+' additional PPO updates.';
      if(preparedNext==='complete')notice(msg+' Final practice stage complete; continue to normal gameplay manually.'+saved,'training');
      else if(preparedNext)notice(msg+' Next stage selected; review and click Start when ready.'+saved,'training');
      else notice(msg+saved,'training');
    }else if(!pauseRequested&&fullGoalMet()){let saved='';try{localStorage.setItem('tetris-ppo-target-v10',JSON.stringify(checkpoint()));saved=' Target checkpoint saved in browser.'}catch{}notice('Full-game benchmark goal met: '+fmt(fullResult.avgLines,2)+' actual rows/game, '+fullResult.successes+'/'+fullResult.games.length+' games clearing a row · '+run+' additional PPO updates.'+saved,'training');
    }else if(plateau){
      let saved='';try{localStorage.setItem('tetris-ppo-plateau-v12',JSON.stringify(checkpoint()));saved=' Plateau checkpoint saved (includes best actor).'}catch(e){saved=' Use Save checkpoint.'}
      notice('Plateau stop: '+plateauChecks+' evaluations without improved '+(config.practice?'worst-piece/overall success':'normal-game score')+'. Target not met. Restore best actor or run targeted correction before restarting.'+saved,'training');
    }else if(pauseRequested)notice('Paused after '+run+' additional PPO updates (total '+updates+'). Start again to continue without resetting the actor.','training');
    else if(targetPlan.mode==='target')notice('Update cap reached after '+run+' additional PPO updates. Target not yet confirmed; Start again to continue.','training');
    else notice('Run recorded '+run+' additional PPO updates (total '+updates+').','training');
    if(restoredStageBest)notice($('training-notice').textContent+' Restored the best measured curriculum weights; update/reward history records attempted PPO.','training');
  }catch(e){notice('Training stopped: '+e.message+(compute.backend==='webgpu'?' · Select CPU to retry if needed.':''),'training');if(compute.backend==='webgpu')$('gpu-status').textContent='WebGPU stopped: '+e.message;console.error(e)}
  finally{if(runClock)runElapsed=performance.now()-runClock;gpuEngine?.destroy();gpuEngine=null;training=false;pauseRequested=false;$('train').disabled=false;syncTarget();lockCompute();syncAdaptive();if(preparedNext&&preparedNext!=='complete')selectNextStage(preparedNext);else resetPreview(true);chart()}
};
$('stop').onclick=()=>{pauseRequested=true;warmStop=true;if(training)chart()};
$('easy-setup').onclick=()=>{if(!idle())return;$('practice').value='100';$('practice-stage').value='center';$('demo-assist').value='0';$('gravity').value='300';$('guidance').value='2';$('entropy').value='.02';resetPreview(true);notice('Easy one-line settings selected. For the benchmark architecture, select 32×32, build it, then Start PPO training.','training')};
$('evaluate').onclick=()=>{if(!idle())return;evaluateNow();notice('Greedy actor evaluated on the applied stage and three fixed empty-board games.','training')};
$('verify-target').onclick=()=>{
  if(!idle())return;
  try{
    if(config.practice===0){
      if(Number($('practice').value)!==0)throw Error('Apply the selected practice stage first.');
      const goal=readFullGoal();const r=evaluateFullNow();chart();notice((meetsGameGoal(r,goal)?'Full-game benchmark goal met':'Full-game benchmark target not met')+' · '+fmt(r.avgLines,2)+' rows/game · '+r.successes+'/'+r.games.length+' games clearing a row. No PPO updates.','training');return;
    }
    if(!sameConfig(readConfig(),config))throw Error('Training settings differ from the applied checkpoint. Restore the applied settings or start the new stage first.');
    applyTarget(readTarget());evaluateNow(true);
    if(targetMet()){
      let saved='';try{localStorage.setItem('tetris-ppo-target-v10',JSON.stringify(checkpoint()));saved=' Target checkpoint saved in browser.'}catch(e){saved=' Use Save checkpoint to download it.'}
      notice('Target reached: '+verification.passed+'/'+verification.required+' independent batches passed. No PPO updates; weights unchanged.'+saved,'training');
    }else notice('Target not met: '+verification.passed+'/'+verification.required+' independent batches passed. No PPO updates; weights unchanged.','training');
  }catch(e){notice('Verification stopped: '+e.message,'training')}
};
$('setup-3a').onclick=()=>{if(!idle())return;selectNextStage('io');notice('Stage 3A settings selected. Keep your trained weights. Click Start PPO training.','training')};
function getDemoBank(stage){
  if(demoBankStage!==stage||!demoBank){demoBank=makeDemonstrations(stage,12000,game.seeded(6373+game.STAGE_ORDER.indexOf(stage)*97));demoBankStage=stage}
  return demoBank;
}
function getAdaptiveDemoBank(stage){
  if(config.practice===0){if(!fullBank)fullBank=game.normalDemonstrations(net,config.gravity,610257,7000,allowed());return fullBank}
  const bank=getDemoBank(stage);
  if(!sampling)return bank;
  if(!weightedBank)weightedBank=weightedDemoBank(bank,sampling,12000);
  return weightedBank;
}
$('adaptive-sampling').onchange=$('plateau-patience').onchange=()=>{
  if(training||warming)return;
  try{adaptive=readAdaptive();refreshSampling();resetPlateau();chart()}catch(e){syncAdaptive();notice(e.message,'training')}
};
$('adaptive-repair').onclick=async()=>{
  if(!idle()||protectedActor())return;
  let next;try{next=readConfig()}catch(e){return notice(e.message,'training')}
  if(!game.newStage(next.stage)||next.practice!==100)return notice('Select Stage 3A–3D and 100% practice first.','training');
  if(proposedHidden().join(',')!==hidden.join(','))return notice('Restore your trained architecture first.','training');
  if(Object.keys(game.defaults).some(k=>Number($('r_'+k).value)!==weights[k]))return notice('Apply edited rewards first.','training');
  if(!confirm('Targeted correction uses supervised shortest-path demonstrations, NOT PPO. It may rescale actor logits and will reset optimizer/curves if an improved candidate is kept. Save checkpoint first. Continue?'))return;
  const original=net.toJSON(),beforeConfig=config,originalOpt=net.optimizerState();
  let epoch=0,changed=false;
  warming=true;warmStop=false;previewRunning=false;$('train').disabled=true;$('warm-start').disabled=true;syncTarget();lockCompute();syncAdaptive();
  try{
    const evaluate=n=>game.evaluatePractice(n,next.stage,weights,next.gravity);
    const before=evaluate(net);let best=original,bestEv=before,bestQ=evaluate(quantizedActor(net));
    const score=(ev,q)=>evaluationScore(ev,next.stage)+.1*evaluationScore(q,next.stage);
    let bestScore=score(bestEv,bestQ);
    temperActor(net);net.resetOptimizer();
    let bank=null;
    for(let i=0;i<25&&!warmStop;i++){
      if(i%10===0)bank=makeRepairBank(net,next.stage,weights,next.gravity,18000,600);
      const probs=pieceSampling(next.stage,evaluate(net));
      const loss=repairEpoch(net,bank,probs,18000,.00035),ev=evaluate(net),q=evaluate(quantizedActor(net));epoch=i+1;
      const rank=score(ev,q);
      if(rank>bestScore){bestScore=rank;best=net.toJSON();bestEv=ev;bestQ=q;changed=true}
      $('warm-status').textContent='Targeted correction '+epoch+'/25 · loss '+fmt(loss,3)+' · greedy '+ev.cleared+'% · best '+bestEv.cleared+'% · Q8.8 '+bestQ.cleared+'%';
      await new Promise(r=>setTimeout(r,0));
      if(game.mastery(bestEv,next.stage,targetPlan.overall,targetPlan.perPiece)&&game.mastery(bestQ,next.stage,targetPlan.overall,targetPlan.perPiece))break;
    }
    net.load(best);
    if(changed){config=next;resetMetrics();trainEnvs=newRolloutPool(config,compute);lastWarmStart={stage:config.stage,epochs:epoch,before:before.cleared/before.trials,after:bestEv.cleared/bestEv.trials,method:'adaptive correction'};evaluateNow()}
    else{net.restoreOptimizer(originalOpt);config=beforeConfig}
    $('warm-status').textContent='Targeted correction finished · '+before.cleared+'% → '+bestEv.cleared+'% fixed greedy · '+bestQ.cleared+'% Q8.8 · '+epoch+' supervised epochs, no PPO updates counted. '+(changed?'Save checkpoint and run fresh evaluation.':'Original actor retained.');
  }catch(e){net.load(original);net.restoreOptimizer(originalOpt);config=beforeConfig;notice('Correction stopped: '+e.message,'training')}
  finally{warming=false;syncTarget();lockCompute();syncAdaptive();$('warm-start').disabled=false;$('train').disabled=false;resetPreview(true);chart()}
};
$('qtest').onclick=()=>{
  if(!idle())return;
  if(!config.practice){const r=fullEval(net),q=fullEval(quantizedActor(net));$('qresult').textContent=pieceSetLabel(allowed())+' · Float '+fmt(r.avgLines,2)+' rows/game ('+r.successes+'/20); Q8.8 '+fmt(q.avgLines,2)+' rows/game ('+q.successes+'/20). Software only; FPGA RTL not tested.';return}
  const q=quantizedActor(net),ev=game.evaluatePractice(net,config.stage,weights,config.gravity,1000,416421),qe=game.evaluatePractice(q,config.stage,weights,config.gravity,1000,416421),fixed=game.evaluatePractice(q,config.stage,weights,config.gravity);
  $('qresult').textContent='Applied '+config.stage+' · update '+updates+' · fresh 1,000 trials: float '+fmt(ev.cleared/10,1)+'%, Q8.8 '+fmt(qe.cleared/10,1)+'%. Fixed Q8.8 '+fixed.cleared+'%. Fresh by piece (float / Q8.8): '+game.STAGES[config.stage].pieces.map(i=>game.PIECE_NAMES[i]+' '+fmt(100*ev.byPiece[i].cleared/ev.byPiece[i].trials,1)+'% / '+fmt(100*qe.byPiece[i].cleared/qe.byPiece[i].trials,1)+'%').join(' · ');
};

$('warm-start').onclick=async()=>{
  if(!idle()||protectedActor())return;
  let next;try{next=readConfig()}catch(e){notice(e.message,'training');return}
  if(!game.newStage(next.stage)||next.practice!==100)return notice('Select Stage 3A–3D and 100% practice first.','training');
  if(proposedHidden().join(',')!==hidden.join(','))return notice('Restore your trained architecture or build the proposed network first.','training');
  if(Object.keys(game.defaults).some(k=>Number($('r_'+k).value)!==weights[k]))return notice('Apply the edited rewards first.','training');
  if(!confirm('Warm-start will update the existing actor using optional supervised demonstrations, not PPO. Save a checkpoint first. Continue?'))return;
  warming=true;warmStop=false;previewRunning=false;syncTarget();lockCompute();syncAdaptive();$('warm-start').disabled=true;$('train').disabled=true;renderPreview();
  let epoch=0,before,best=null,bestEval=null;
  try{
    config=next;net.resetOptimizer();trainEnvs=newRolloutPool(config,compute);resetMetrics();
    const data=getDemoBank(config.stage);
    const evaluate=()=>game.evaluatePractice(net,config.stage,weights,config.gravity);
    before=evaluate();bestEval=before;best=net.toJSON();
    for(let i=0;i<15&&!warmStop;i++){
      const m=imitationEpoch(net,data),ev=evaluate();epoch=i+1;
      if(ev.cleared>bestEval.cleared){bestEval=ev;best=net.toJSON()}
      $('warm-status').textContent='Demonstration epoch '+epoch+'/15 · label accuracy '+fmt(100*m.accuracy,1)+'% · greedy clear '+fmt(100*ev.cleared/ev.trials,0)+'% · best '+fmt(100*bestEval.cleared/bestEval.trials,0)+'%';
      await new Promise(r=>setTimeout(r,0))
    }
    // Keep the best evaluated actor, not simply the last epoch. Reset Adam
    // because the next update uses a different PPO objective.
    net.load(best);net.resetOptimizer();trainEnvs=newRolloutPool(config,compute);resetMetrics();
    lastWarmStart={stage:config.stage,epochs:epoch,before:before.cleared/before.trials,after:bestEval.cleared/bestEval.trials};
    evaluateNow();
    $('warm-status').textContent='Warm-start complete · '+fmt(100*lastWarmStart.before,0)+'% → '+fmt(100*lastWarmStart.after,0)+'% greedy success · '+epoch+' supervised epochs · no PPO updates counted. Save checkpoint, then Start PPO.';
  }catch(e){notice('Warm-start stopped: '+e.message,'training')}
  finally{warming=false;syncTarget();lockCompute();syncAdaptive();$('warm-start').disabled=false;$('train').disabled=false;resetPreview(true);chart()}
};
$('restore-best').onclick=()=>{
  if(!idle()||!bestNetwork||protectedActor())return;
  if(!confirm('Restore the best greedy-evaluated actor for this stage? This retains the total PPO update counter but resets optimizer and comparison charts.'))return;
  net.load(bestNetwork);trainEnvs=newRolloutPool(config,compute);resetMetrics();resetPreview(true);evaluateNow();
  notice('Best evaluated actor restored; optimizer reset. Save checkpoint before proceeding.','training');
};
function checkpoint(){
  return {version:2,hidden,network:net.toJSON(),weights,history,diagnostics,updates,totalActions,compute:{...compute},lr:Number($('lr').value),gravity:config.gravity*100,config:{...config},optimizer:net.optimizerState(),targetPlan:{...targetPlan},fullGoalSettings:{lines:Number($('full-target-lines').value),rate:Number($('full-target-rate').value),stop:!!$('full-stop').checked},adaptivePlan:{...adaptive},masteryStreak,lastMasteryUpdate,targetVerification:verification,lastWarmStart,bestPractice,bestNetwork,latestStats,evalBaseline,evalLatest,practiceBaseline,practiceLatest};
}
function validConfig(c){
  return c&&Number.isInteger(c.gravity)&&c.gravity>=1&&c.gravity<=20&&Number.isFinite(c.entropy)&&c.entropy>=0&&c.entropy<=.2&&Number.isFinite(c.guidance)&&c.guidance>=0&&c.guidance<=5&&Number.isInteger(c.practice)&&c.practice>=0&&c.practice<=100&&Object.hasOwn(game.STAGES,c.stage)&&Number.isFinite(c.demoAssist)&&c.demoAssist>=0&&c.demoAssist<=10&&(!c.demoAssist||c.practice===0||(game.newStage(c.stage)&&c.practice===100));
}
function load(c,source="Imported checkpoint"){
  if(!idle())return;
  if(c.version!==2||!validHidden(c.hidden))throw Error('Incompatible checkpoint');
  const n=new Net(33,c.hidden,5);
  if(JSON.stringify(c.network.architecture)!==JSON.stringify(n.layers)||!['weights','biases'].every(k=>Array.isArray(c.network[k])&&c.network[k].length===n.W.length&&c.network[k].every((a,i)=>Array.isArray(a)&&a.length===(k==='weights'?n.W[i]:n.B[i]).length&&a.every(Number.isFinite))))throw Error('Invalid network');
  if(!Object.keys(game.defaults).every(k=>Number.isFinite(c.weights?.[k])&&c.weights[k]>=0&&c.weights[k]<=100)||!Array.isArray(c.history)||!c.history.every(Number.isFinite)||!Number.isInteger(c.updates)||c.updates<0||c.history.length>c.updates)throw Error('Invalid checkpoint metadata');
  const nc={...(c.config??{gravity:Math.max(1,Math.min(20,Math.round(Number(c.gravity)/100)||5)),entropy:.02,guidance:1,practice:0}),stage:c.config?.stage??"mixed",demoAssist:c.config?.demoAssist??0};
  if(!validConfig(nc)||!Object.values(PIECE_SETS).some(p=>JSON.stringify(p)===JSON.stringify(nc.allowedPieces??null))||(nc.practice>0&&nc.allowedPieces!=null))throw Error('Invalid training settings');
  n.load(c.network);n.restoreOptimizer(c.optimizer);
  fullResult=null;fullBest=null;fullBank=null;net=n;loadedSource=source;referenceLocked=currentReference();hidden=c.hidden;weights=c.weights;history=c.history.slice(-MAX_HISTORY);updates=c.updates;totalActions=Number.isSafeInteger(c.totalActions)&&c.totalActions>=0?c.totalActions:updates*ROLLOUT;compute=validCompute(c.compute)?{...c.compute}:{...DEFAULT_COMPUTE};perf=[];runActions=0;runClock=0;runElapsed=0;config=nc;const savedTarget=validTarget(c.targetPlan);targetPlan=savedTarget?{...c.targetPlan}:{...DEFAULT_TARGET};fullGoal=null;const fg=c.fullGoalSettings;$('full-target-lines').value=String(fg?.lines>0&&fg.lines<=32?fg.lines:1);$('full-target-rate').value=String(fg?.rate>=5&&fg.rate<=100?fg.rate:80);$('full-stop').checked=!!fg?.stop;masteryStreak=0;lastMasteryUpdate=-1;verification=null;preparedNext=null;lastWarmStart=c.lastWarmStart??null;demoBank=null;demoBankStage=null;
  $('warm-status').textContent=lastWarmStart&&Number.isFinite(lastWarmStart.after)?'Loaded checkpoint includes demonstration warm-start. Best greedy success: '+fmt(100*lastWarmStart.after,0)+'%':'';
  latestStats=c.latestStats&&Object.values(c.latestStats).every(Number.isFinite)?c.latestStats:null;
  // V7 and earlier files have real reward history but no diagnostic history.
  const aligned=Array.isArray(c.diagnostics)&&c.diagnostics.length===c.history.length;
  const sanitize=d=>d&&typeof d==='object'?Object.fromEntries(['shaped','success','entropy','greedy'].map(k=>[k,Number.isFinite(d[k])?d[k]:null])):null;
  diagnostics=aligned?c.diagnostics.slice(-MAX_HISTORY).map(sanitize):history.map(()=>null);
  if(!aligned&&diagnostics.length&&latestStats)diagnostics[diagnostics.length-1]=recordDiagnostics(latestStats);

  const validEval=o=>o&&['reward','lines','ticks','finished','games','limit','update'].every(k=>Number.isFinite(o[k]));
  evalBaseline=validEval(c.evalBaseline)?c.evalBaseline:null;evalLatest=validEval(c.evalLatest)?c.evalLatest:null;const validP=o=>o&&["cleared","trials","reward","ticks","update"].every(k=>Number.isFinite(o[k]));const cleanP=o=>{if(!validP(o))return null;const v={...o};if(!Array.isArray(v.byPiece)||v.byPiece.length!==7||!v.byPiece.every(r=>Number.isInteger(r?.cleared)&&Number.isInteger(r?.trials)&&r.cleared>=0&&r.trials>=r.cleared))delete v.byPiece;return v};practiceBaseline=cleanP(c.practiceBaseline);practiceLatest=cleanP(c.practiceLatest);
  bestPractice=cleanP(c.bestPractice);bestNetwork=null;
  const bn=c.bestNetwork;
  if(bestPractice&&bn&&JSON.stringify(bn.architecture)===JSON.stringify(n.layers)&&['weights','biases'].every(k=>Array.isArray(bn[k])&&bn[k].length===n.W.length&&bn[k].every((a,i)=>Array.isArray(a)&&a.length===(k==='weights'?n.W[i]:n.B[i]).length&&a.every(Number.isFinite))))bestNetwork=bn;
  else if(practiceLatest?.update===updates){bestPractice=practiceLatest;bestNetwork=n.toJSON()}
  else bestPractice=null;

  if(!practiceLatest?.byPiece&&targetPlan.perPiece>0){masteryStreak=0;lastMasteryUpdate=-1}
  if(diagnostics.length&&practiceLatest?.update===updates&&practiceLatest.trials>0){diagnostics[diagnostics.length-1]??={shaped:null,success:null,entropy:null,greedy:null};diagnostics.at(-1).greedy=100*practiceLatest.cleared/practiceLatest.trials;}
  adaptive=c.adaptivePlan&&typeof c.adaptivePlan.enabled==='boolean'&&Number.isInteger(c.adaptivePlan.patience)&&c.adaptivePlan.patience>=0&&c.adaptivePlan.patience<=1000?{...c.adaptivePlan}:{enabled:true,patience:20};refreshSampling();resetPlateau();$('qresult').textContent='';$('lr').value=Number.isFinite(c.lr)?c.lr:.0007;trainEnvs=newRolloutPool(config,compute,sampling);syncConfig();syncTarget();syncCompute();syncAdaptive();$('gpu-status').textContent='Checkpoint loaded. Selected backend is used when training starts.';sync();if(config.practice>0&&targetPlan.mode==='target')evaluateNow(true);else if(config.practice===0&&(source==='Normal-game starter actor'||source.startsWith('Curriculum'))){evaluateFullNow();chart()}notice(targetMet()?'Checkpoint loaded and verified: target reached. No PPO updates.':'Checkpoint loaded; ready to verify or continue training','checkpoint');
}
function download(name,data){let url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}$('save').onclick=()=>download('tetris-checkpoint.json',checkpoint());$('load').onchange=async e=>{try{load(JSON.parse(await e.target.files[0].text()),e.target.files[0].name||'Uploaded checkpoint')}catch(err){notice(err.message)}e.target.value=''};$('local').onclick=()=>{try{localStorage.setItem('tetris-ppo-v2',JSON.stringify(checkpoint()));notice('Saved in browser','checkpoint')}catch(e){notice(e.message)}};$('restore').onclick=()=>{try{load(JSON.parse(localStorage.getItem('tetris-ppo-v2')||'null'),'Browser checkpoint')}catch(e){notice('No valid browser checkpoint: '+e.message,'checkpoint')}};$('restore-target').onclick=()=>{try{const saved=localStorage.getItem('tetris-ppo-target-v10');if(!saved)throw Error('No target checkpoint saved yet');load(JSON.parse(saved),'Saved browser checkpoint')}catch(e){notice(e.message,'checkpoint')}};$('export').onclick=()=>{let p=net.toJSON();p.architecture[p.architecture.length-1]=5;p.weights[p.weights.length-1]=p.weights.at(-1).slice(0,5*hidden.at(-1));p.biases[p.biases.length-1]=p.biases.at(-1).slice(0,5);download('tetris-actor.json',p)};$('restore-plateau').onclick=()=>{try{const saved=localStorage.getItem('tetris-ppo-plateau-v12');if(!saved)throw Error('No plateau checkpoint saved yet');load(JSON.parse(saved),'Saved browser checkpoint')}catch(e){notice(e.message,'checkpoint')}};
$('qexport').onclick=()=>{const q=actorQuantizationInfo(net);if(q.clipped&&!confirm(q.clipped+' actor parameters will clip in signed Q8.8. Export anyway?'))return;download('tetris-actor-q8_8.json',exportQ(net))};render();syncConfig();syncTarget();syncCompute();syncAdaptive();trainEnvs=newRolloutPool(config,compute);sync();
$('reference-unlock').onchange=()=>{
  if(!idle()||!currentReference()){chart();return}
  if($('reference-unlock').checked&&!confirm('Unlock the verified actor? Further PPO or correction may reduce its accuracy. The embedded reference remains recoverable.')){$('reference-unlock').checked=false;return}
  referenceLocked=!$('reference-unlock').checked;chart();
};
$('reference-load').onclick=()=>{
  if(!idle()||(!currentReference()&&!confirm('Replace current actor and training history with the embedded 32 × 32 reference? Save your current checkpoint first.')))return;
  load(JSON.parse(JSON.stringify(REFERENCE_CHECKPOINT)),'Embedded verified 32 × 32 reference');
};
$('full-load').onclick=()=>{if(!idle()||!confirm('Replace current network with the normal-game starter? Save your checkpoint first.'))return;load(JSON.parse(JSON.stringify(FULL_CHECKPOINT)),'Normal-game starter actor')};
$('full-evaluate').onclick=()=>{if(!idle())return;evaluateFullNow();chart();notice('Full-game evaluation completed. No weights changed.','training')};
$('full-compare').onclick=()=>{if(!idle())return;const r=fullEval(null,true);$('full-baseline').textContent='Search baseline: '+fmt(r.avgLines,2)+' rows/game · '+r.successes+'/'+r.games.length+' games clearing a row · '+fmt(r.avgPieces,1)+' pieces/game. Hand-coded controller, not RL.'};
$('full-play').onclick=()=>{if(!idle())return;$('mode').value='teacher';updateMode();$('tabs').querySelector('[data-tab=play]').click();$('start').click()};
$('full-restore').onclick=()=>{if(!idle()||!fullBest||protectedActor()||!confirm('Replace current weights with best full-game actor this session?'))return;net.load(fullBest.network);loadedSource='Restored session-best normal actor';trainEnvs=newRolloutPool(config,compute);fullBank=null;resetMetrics();evaluateFullNow();chart();notice('Best normal-game actor restored. Optimizer and comparison history reset.','training')};
$('full-setup').onclick=()=>{if(!idle())return;if(protectedActor())return;$('practice').value='0';$('training-mode').value='fixed';$('training-mode').onchange();$('gravity').value='500';$('entropy').value='.005';$('guidance').value='3';$('demo-assist').value='1';$('lr').value='.0001';$('updates').value='500';$('r_line').value='12';$('r_hole').value='2';$('r_height').value='.25';$('r_over').value='20';$('r_survive').value='0';$('apply').click();resetPreview(true);notice('Normal-game PPO preset ready. 0% practice, full-game demonstration assist and real line-clearing reward. Press Start PPO training to apply.','training')};
$('full-warm').onclick=async()=>{if(!idle()||protectedActor())return;if(config.practice!==0){notice('Load the normal-game starter or apply 0% practice with PPO first.','training');return}if(!confirm('Train with search-controller labels from normal games; this is supervised learning, not PPO. Keep only the best full-game actor measured on the fixed benchmark?'))return;const original=net.toJSON();let best=original,bestScore=scoreFull(fullEval(net));warming=true;warmStop=false;chart();try{const data=game.normalDemonstrations(net,config.gravity,610257+updates,7000,allowed());for(let i=0;i<15&&!warmStop;i++){imitationEpoch(net,data,.0006,128);if(i%3===2){const r=fullEval(net);if(scoreFull(r)>bestScore){bestScore=scoreFull(r);best=net.toJSON()}notice('Normal warm-start epoch '+(i+1)+'/15 · mean lines '+fmt(r.avgLines,2),'training')}await new Promise(r=>setTimeout(r,0))}net.load(best);loadedSource='Normal-game supervised warm-start';resetMetrics();trainEnvs=newRolloutPool(config,compute);evaluateFullNow();notice('Normal-game warm-start finished. Best measured actor retained; no PPO updates counted.','training')}catch(e){net.load(original);notice(e.message,'training')}finally{warming=false;chart()}};
$('planner-reference').onclick=()=>{if(!idle()||!confirm('Replace planner weights with embedded 128 × 128 reference?'))return;loadPlanner(PLANNER_CHECKPOINT)};
$('planner-compact').onclick=()=>{if(!idle()||!confirm('Replace planner weights with embedded 64 × 64 reference?'))return;loadPlanner(PLANNER_COMPACT)};
$('planner-eval').onclick=()=>{if(idle())evaluatePlannerNow()};
$('planner-play').onclick=()=>{if(!idle())return;$('mode').value='planner';$('game-piece-set').value='all';$('game-gravity').value='500';$('game-gravity').oninput();updateMode();$('tabs').querySelector('[data-tab=play]').click();$('start').click();env=game.create(game.seeded(game.FULL_SEEDS[0]));render();fastFactor=30;setGameStatus('Planner demo · 30× · fixed seed')};
$('planner-pause').onclick=()=>{plannerStop=true};
$('planner-save').onclick=()=>download('tetris-placement-planner-checkpoint.json',plannerCheckpoint());
$('planner-export').onclick=()=>{const q=exportQ(plannerNet);download('tetris-placement-planner-q8_8.json',{...q,actionMapping:'40 logits: index=10*rotation+column; valid destination mask + movement FSM required. NOT compatible with 5-action UART firmware.'})};
$('planner-qtest').onclick=()=>{if(!idle())return;const r=game.evaluatePlanner(quantizedPlanner(plannerNet),weights,5);$('planner-qresult').textContent='Software Q8.8: '+fmt(r.avgLines,2)+' rows/game · '+r.successes+'/'+r.games.length+' games clear a row. FPGA RTL not tested.'};
$('planner-load').onchange=async e=>{if(!idle())return;try{loadPlanner(JSON.parse(await e.target.files[0].text()))}catch(err){notice(err.message)}e.target.value=''};
$('planner-train').onclick=async()=>{
 if(!idle())return;
 const mode=$('planner-mode').value,count=Number($('planner-updates').value),cap=Number($('planner-cap').value),lr=Number($('planner-lr').value);
 const status=$('planner-train-status');
 let goal=null;try{if(mode==='target')goal=readPlannerGoal();if(!['fixed','target'].includes(mode)||!(lr>=.000001&&lr<=.01)||(mode==='fixed'&&(!Number.isInteger(count)||count<1||count>2000))||(mode==='target'&&(!Number.isInteger(cap)||cap<0||cap>1000000)))throw Error('Invalid planner update count, cap, or learning rate.')}catch(e){status.textContent=e.message;return}
 if(Object.keys(game.defaults).some(k=>$('r_'+k).value===''||Number($('r_'+k).value)!==weights[k])){status.textContent='Apply edited rewards before starting placement training.';return}
 const limit=mode==='fixed'?count:(cap||Infinity),dev=Array.from({length:10},(_,i)=>9173381+7137*i),startU=plannerUpdates,runStart=plannerAttempted;
 let best=plannerNet.toJSON(),bestOpt=plannerNet.optimizerState(),bestU=startU,bestScore=-Infinity,pool=null,completed=0,error=null,reached=false,stoppedForGoal=false;
 plannerRunning=true;warming=true;plannerStop=false;pauseGame();plannerResult=null;status.textContent='Starting placement PPO · checking baseline…';chart();
 try{
  await new Promise(r=>setTimeout(r,0));
  bestScore=game.evaluatePlanner(plannerNet,weights,5,dev).avgLines;
  const initial=game.evaluatePlanner(plannerNet,weights,5);
  if(mode==='target'&&meetsGameGoal(initial,goal)){reached=true;stoppedForGoal=true;}
  if(!reached&&!plannerStop&&plannerUpdates===0){const l=plannerNet.W.length-1;for(let i=0;i<40*plannerNet.h.at(-1);i++)plannerNet.W[l][i]*=3;for(let i=0;i<40;i++)plannerNet.B[l][i]*=3;plannerNet.resetOptimizer()}
  for(let i=1;i<=limit&&!plannerStop&&!reached;i++){
   const r=game.plannerPPOUpdate(plannerNet,pool,{pieces:128,lanes:8,lr,weights});pool=r.pool;
   completed=i;plannerAttempted=runStart+i;plannerHistory.push({reward:r.reward,lines:r.lines});if(plannerHistory.length>MAX_HISTORY)plannerHistory.shift();
   if(i%5===0||i===limit){
    const score=game.evaluatePlanner(plannerNet,weights,5,dev).avgLines;
    if(score>bestScore){bestScore=score;best=plannerNet.toJSON();bestOpt=plannerNet.optimizerState();bestU=startU+i}
    if(mode==='target'){const q=game.evaluatePlanner(plannerNet,weights,5);if(meetsGameGoal(q,goal)){best=plannerNet.toJSON();bestOpt=plannerNet.optimizerState();bestU=startU+i;reached=true;stoppedForGoal=true}}
   }
   status.textContent='Running placement PPO · '+i+(Number.isFinite(limit)?'/'+limit:' / until target')+' · rollout reward '+fmt(r.reward,2)+' · rollout rows '+r.lines+' · best development rows/game '+fmt(bestScore,2);
   plannerStatus();await new Promise(r=>setTimeout(r,0));
  }
  // A pause may occur between periodic evaluations; consider the last candidate.
  if(completed&&completed%5!==0&&completed!==limit){const score=game.evaluatePlanner(plannerNet,weights,5,dev).avgLines;if(score>bestScore){bestScore=score;best=plannerNet.toJSON();bestOpt=plannerNet.optimizerState();bestU=startU+completed}}
 }catch(e){error=e.message}
 finally{
  plannerNet.load(best);plannerNet.restoreOptimizer(bestOpt);plannerUpdates=bestU;plannerRunning=false;warming=false;plannerControl=game.neuralPlacementController(plannerNet);const result=evaluatePlannerNow();
  const goalMet=mode==='target'&&meetsGameGoal(result,goal);
  const prefix=error?'Training stopped with error: '+error:stoppedForGoal||goalMet?'Target reached':plannerStop?'Paused':mode==='target'?'Update cap reached; target not met':'Fixed run complete';
  status.textContent=prefix+' · '+completed+' new PPO updates executed · '+plannerAttempted+' attempted total · '+plannerUpdates+' retained in model · '+fmt(result.avgLines,2)+' rows/game · '+result.successes+'/'+result.games.length+' games cleared a row.'+(completed&&bestU===startU?' Original model retained because no candidate improved development score.':'');
  chart();
 }
};
$('planner-mode').value='fixed';$('planner-updates').value='25';$('planner-cap').value='100';$('planner-lr').value='0.000025';$('planner-target-lines').value='20';$('planner-target-rate').value='95';
$('planner-mode').onchange=$('planner-target-lines').onchange=$('planner-target-rate').onchange=plannerStatus;
$('full-target-lines').onchange=$('full-target-rate').onchange=()=>chart();
const oldPracticeChange=$('practice').onchange;$('practice').onchange=e=>{oldPracticeChange?.(e);syncGoalFields();};
loadPlanner(PLANNER_COMPACT);
$('engine-results').textContent='Engine self-test: '+game.lineClearTest().map(t=>t.expected+' row'+(t.expected===1?'':'s')+' '+(t.passed?'PASS':'FAIL')).join(' · ')+' (real step/lock, no actor).';
$('reference-verify').onclick=()=>$('verify-target').click();
function loadCurriculum(c,source){if(!idle())return;load(JSON.parse(JSON.stringify(c)),source);$('updates').value='10';$('training-mode').value='fixed';$('training-mode').onchange();$('game-gravity').value=String(config.gravity*100);$('game-gravity').oninput();evaluateFullNow();chart();}
$('student-o').onclick=()=>{if(idle()&&confirm('Replace actor with Stage A starter? Save current checkpoint first.'))loadCurriculum(STUDENT_SQUARE,'Curriculum Stage A · O only')};
$('student-io').onclick=()=>{if(idle()&&confirm('Replace actor with Stage B starter? Save current checkpoint first.'))loadCurriculum(STUDENT_IO,'Curriculum Stage B · I + O')};
$('normal-piece-set').onchange=()=>{if(!idle())return;config={...config,practice:0,allowedPieces:PIECE_SETS[$('normal-piece-set').value]??null};net.resetOptimizer();trainEnvs=newRolloutPool(config,compute);resetMetrics();syncConfig();resetPreview(true);evaluateFullNow();chart();notice('Piece set changed; weights retained and comparison reset.','training')};
$('student-play').onclick=()=>{if(!idle())return;$('mode').value='ai';$('game-piece-set').value=pieceSetKey(allowed());$('game-gravity').value=String(config.gravity*100);$('game-gravity').oninput();updateMode();$('tabs').querySelector('[data-tab=play]').click();$('start').click();env=game.create(game.seeded(game.FULL_SEEDS[0]),allowed());fastFactor=30;render()};
$('student-train').onclick=()=>$('train').click();$('student-pause').onclick=()=>$('stop').click();$('student-eval').onclick=()=>$('full-evaluate').click();$('student-save').onclick=()=>$('save').click();
loadCurriculum(STUDENT_IO,'Curriculum Stage B · I + O');
$('tabs').querySelector('[data-tab=rl]').click();
$('boot-status').hidden=true;

export const OBS=33,ACTIONS=['LEFT','RIGHT','ROTATE LEFT','ROTATE RIGHT','STAY'],STAY=4,TICK=100,TRAIN_STEPS=500;export const keys={ArrowLeft:0,ArrowRight:1,z:2,x:3,ArrowUp:3};const shapes=[[[1,1,1,1]],[[1,1],[1,1]],[[0,1,0],[1,1,1]],[[1,1,0],[0,1,1]],[[0,1,1],[1,1,0]],[[1,0,0],[1,1,1]],[[0,0,1],[1,1,1]]];
export const defaults={line:5,hole:0.5,height:0.15,over:10,survive:0.01};
function piece(e){if(!e.bag.length){e.bag=[0,1,2,3,4,5,6];for(let i=6;i>0;i--){let j=Math.floor(e.rng()*(i+1));[e.bag[i],e.bag[j]]=[e.bag[j],e.bag[i]]}}let type=e.bag.pop();return {type,rot:0,m:shapes[type].map(r=>r.slice()),x:3,y:0}}
export function create(rng=Math.random){let e={rng,board:Array.from({length:20},()=>Array(10).fill(0)),bag:[],lines:0,t:0,done:false};e.p=piece(e);return e}
function valid(b,p){return p.m.every((r,y)=>r.every((v,x)=>!v||(p.x+x>=0&&p.x+x<10&&p.y+y<20&&(p.y+y<0||!b[p.y+y][p.x+x]))))}
function rotate(m,clockwise){let n=m[0].map((_,i)=>m.map(r=>r[i]));return clockwise?n.map(r=>r.reverse()):n.reverse()}
function features(e){let heights=Array(10).fill(0),holes=Array(10).fill(0);for(let x=0;x<10;x++){let seen=false;for(let y=0;y<20;y++){if(e.board[y][x]){if(!seen)heights[x]=20-y;seen=true}else if(seen)holes[x]++}}return {heights,holes}}
// Preserve the V2 observation order and normalization for existing checkpoints.
export const OBS_NAMES=[...['I','O','T','S','Z','J','L'].map(p=>'Piece '+p),'Piece X','Piece Y',...['0°','90°','180°','270°'].map(r=>'Rotation '+r),...Array.from({length:10},(_,i)=>'Column '+i+' height'),...Array.from({length:10},(_,i)=>'Column '+i+' holes')];
export const OBS_MAX=[...Array(7).fill(1),9,19,...Array(4).fill(1),...Array(20).fill(20)];
export function rawObs(e){let {heights,holes}=features(e);return [...Array.from({length:7},(_,i)=>+(e.p.type===i)),e.p.x,e.p.y,...Array.from({length:4},(_,i)=>+(e.p.rot===i)),...heights,...holes]}
export function uartObs(e){return rawObs(e).map((v,i)=>Math.round(255*Math.max(0,Math.min(1,v/OBS_MAX[i]))))}
export function obs(e){return uartObs(e).map(q=>q/255)}
export function step(e,a,w=defaults,gravity=5){if(e.done)return {env:e,reward:0,done:true};e={...e,bag:e.bag.slice(),board:e.board.map(r=>r.slice()),p:{...e.p},t:e.t+1};let old=features(e),p={...e.p};if(a===0)p.x--;if(a===1)p.x++;if(a===2||a===3){p.m=rotate(p.m,a===3);p.rot=(p.rot+(a===3?1:3))%4}if(valid(e.board,p))e.p=p;let reward=w.survive,locked=false;if(e.t%gravity===0){p={...e.p,y:e.p.y+1};if(valid(e.board,p))e.p=p;else{locked=true;e.p.m.forEach((r,y)=>r.forEach((v,x)=>{if(v)e.board[e.p.y+y][e.p.x+x]=1}));let remaining=e.board.filter(r=>r.some(v=>!v)),cleared=20-remaining.length;e.board=[...Array.from({length:cleared},()=>Array(10).fill(0)),...remaining];e.lines+=cleared;reward+=cleared*cleared*w.line;e.p=piece(e);if(!valid(e.board,e.p)){e.done=true;reward-=w.over}let next=features(e),sum=a=>a.reduce((x,y)=>x+y,0);reward-=w.hole*(sum(next.holes)-sum(old.holes))+w.height*(sum(next.heights)-sum(old.heights))}}return {env:e,reward,done:e.done,locked}}
export function draw(c,e,showPiece=true){c.fillStyle='#091321';c.fillRect(0,0,640,480);let s=22,ox=210,oy=20;for(let y=0;y<20;y++)for(let x=0;x<10;x++){c.fillStyle=e.board[y][x]?'#39c6ae':'#1b2b42';c.fillRect(ox+x*s,oy+y*s,s-1,s-1)}c.fillStyle='#f5bb50';if(showPiece)e.p.m.forEach((r,y)=>r.forEach((v,x)=>{if(v&&e.p.y+y>=0)c.fillRect(ox+(e.p.x+x)*s,oy+(e.p.y+y)*s,s-1,s-1)}));c.fillStyle='#fff';c.font='20px system-ui';c.fillText('Lines: '+e.lines,15,40);if(e.done)c.fillText('GAME OVER',440,80)}export function stats(e){return `Lines cleared: ${e.lines}; ticks: ${e.t}; ${e.done?'Game over':'Playing'}`}

// Potential for the projected landing of the current piece. Used only by PPO
// training; it does not change the 33 observations, the five actions or game rewards.
export function landingPotential(e,w=defaults){
  if(e.done)return 0;
  let p={...e.p};while(valid(e.board,{...p,y:p.y+1}))p.y++;
  let board=e.board.map(r=>r.slice());
  p.m.forEach((r,y)=>r.forEach((v,x)=>{if(v&&p.y+y>=0&&p.y+y<20)board[p.y+y][p.x+x]=1}));
  let remaining=board.filter(r=>r.some(v=>!v)),cleared=20-remaining.length;
  board=[...Array.from({length:cleared},()=>Array(10).fill(0)),...remaining];
  const old=features(e),next=features({board}),sum=a=>a.reduce((x,y)=>x+y,0),rough=h=>h.slice(1).reduce((s,n,i)=>s+Math.abs(n-h[i]),0);
  return Math.max(-10,Math.min(10,cleared*cleared*w.line-w.hole*(sum(next.holes)-sum(old.holes))-w.height*(sum(next.heights)-sum(old.heights))-.15*(rough(next.heights)-rough(old.heights))));
}
export function seeded(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
export function evaluate(net,w=defaults,gravity=5,seeds=[1001,2027,9001],limit=1500){
  let reward=0,lines=0,ticks=0,finished=0;
  for(const seed of seeds){
    let e=create(seeded(seed));
    for(let i=0;i<limit&&!e.done;i++){const t=step(e,net.greedy(obs(e)),w,gravity);e=t.env;reward+=t.reward;ticks++}
    lines+=e.lines;finished+=+e.done;
  }
  return {reward:reward/seeds.length,lines:lines/seeds.length,ticks:ticks/seeds.length,finished,games:seeds.length,limit};
}
// Training curriculum. Legacy "mixed" remains available for V8 checkpoint compatibility.
export const PIECE_NAMES=['I','O','T','S','Z','J','L'];
export const STAGES={
  center:{label:'Stage 1 · O, center gap',pieces:[1]},
  square:{label:'Stage 2 · O, random gap',pieces:[1]},
  io:{label:'Stage 3A · O + I',pieces:[1,0]},
  iot:{label:'Stage 3B · O + I + T',pieces:[1,0,2]},
  iotjl:{label:'Stage 3C · O + I + T + J + L',pieces:[1,0,2,5,6]},
  all:{label:'Stage 3D · All seven shapes',pieces:[1,0,2,5,6,3,4]},
  mixed:{label:'Legacy Stage 3 · V8 all shapes',pieces:[0,1,2,3,4,5,6]}
};
export const STAGE_ORDER=['center','square','io','iot','iotjl','all'];
export function newStage(stage){return ['io','iot','iotjl','all'].includes(stage)}
function oriented(type,rot){let m=shapes[type];for(let i=0;i<rot;i++)m=rotate(m,true);return m}
function bottomMask(m,x){let mask=0;m.at(-1).forEach((v,i)=>{if(v)mask|=1<<(x+i)});return mask}
function clearingTargets(type,gapMask){
  const result=[];
  for(let rot=0;rot<4;rot++){
    const m=oriented(type,rot),span=m[0].length;
    for(let x=0;x<=10-span;x++)if(bottomMask(m,x)===gapMask)result.push({x,rot});
  }
  return result;
}
export function trainingStart(practice=0,rng=Math.random,stage="mixed",forceType=null){
  const e=create(rng);
  if(rng()>=practice)return e;
  if(stage==='center'||stage==='square'){
    const targetX=stage==='center'?4:Math.floor(rng()*9);
    e.p={type:1,rot:0,m:[[1,1],[1,1]],x:Math.floor(rng()*9),y:15};
    e.board[19].fill(1);e.board[19][targetX]=e.board[19][targetX+1]=0;
    e.practice=true;e.targetX=targetX;e.targetRot=0;return e;
  }
  if(newStage(stage)||forceType!==null){
    const available=STAGES[stage].pieces;
    const type=forceType??available[Math.floor(rng()*available.length)];
    const m=oriented(type,0);
    // O retains the familiar stage-2 starting height; non-square shapes have
    // extra room for horizontal movement and rotation. Randomize the spawn X.
    e.p={type,rot:0,m,x:Math.floor(rng()*(11-m[0].length)),y:type===1?15:13};
  }
  const rot=Math.floor(rng()*4),target=oriented(e.p.type,rot);
  const span=target[0].length,left=Math.floor(rng()*(10-span+1));
  e.board[19].fill(1);target.at(-1).forEach((v,i)=>{if(v)e.board[19][left+i]=0});
  if(!newStage(stage))e.p.y=13;
  e.practice=true;e.targetX=left;e.targetRot=rot;
  if(newStage(stage))e.clearTargets=clearingTargets(e.p.type,bottomMask(target,left));
  return e;
}

// Old square guidance stays exactly the same for checkpoint comparisons.
export function practicePotential(e){
  if(!e.practice||e.done||!Number.isInteger(e.targetX))return 0;
  if(e.clearTargets?.length){
    // Minimum number of horizontal moves + quarter turns to ANY configuration
    // that fills the entire gap. Equivalent rotations and alternate placements
    // are rewarded equally, not forced toward the generator's random rotation.
    return -Math.min(...e.clearTargets.map(t=>Math.abs(t.x-e.p.x)+Math.min((t.rot-e.p.rot+4)%4,(e.p.rot-t.rot+4)%4)))/11;
  }
  return -Math.abs(e.p.x-e.targetX)/9;
}
export function evaluatePractice(net,stage,w=defaults,gravity=3,trials=100,seedOffset=0,scrambled=false){
  let cleared=0,ticks=0,reward=0;const byPiece=PIECE_NAMES.map(()=>({cleared:0,trials:0}));
  const group=STAGES[stage].pieces;
  for(let i=0;i<trials;i++){
    // New stages use stratified fixed seeds so each eligible type is tested.
    // Preserve the legacy stage 1/2/mixed trials exactly.
    const type=newStage(stage)?group[i%group.length]:null;
    let seed=(91827+i*283+seedOffset)>>>0;
    if(scrambled){seed^=seed>>>16;seed=Math.imul(seed,0x7feb352d);seed^=seed>>>15;seed=Math.imul(seed,0x846ca68b);seed^=seed>>>16;}
    let e=trainingStart(1,seeded(seed),stage,type);
    const row=byPiece[e.p.type];row.trials++;
    for(let j=0;j<300;j++){
      const t=step(e,net.greedy(obs(e)),w,gravity);e=t.env;ticks++;reward+=t.reward;
      if(t.locked||t.done){const ok=+(e.lines>0);cleared+=ok;row.cleared+=ok;break}
    }
  }
  return {cleared,trials,reward:reward/trials,ticks:ticks/trials,byPiece};
}
export function mastery(result,stage,overall=95,perPiece=90){
  if(!result||!result.trials||100*result.cleared/result.trials<overall)return false;
  if(perPiece===0)return true;
  return STAGES[stage].pieces.every(type=>{
    const row=result.byPiece?.[type];return row&&row.trials>0&&100*row.cleared/row.trials>=perPiece;
  });
}

// V13 confirmation batches are deterministic, mutually distinct seed cohorts.
// No changes to the actor/critic or optimizer are made between batches.
// Fixed 100-trial monitoring remains unchanged; it is not a mastery gate.
export function masteryValidation(net,stage,w=defaults,gravity=5,target={overall:95,perPiece:95,confirmations:3},complete=true){
  const count=100*STAGES[stage].pieces.length;
  const offsets=[1827311,3154207,5283791,7411639,9182717,11162831,13374977,15593159,17792849,19933817];
  const batches=[];
  for(let i=0;i<target.confirmations;i++){
    const result=evaluatePractice(net,stage,w,gravity,count,offsets[i],true);
    const passed=mastery(result,stage,target.overall,target.perPiece);
    batches.push({...result,seedOffset:offsets[i],passed});
    if(!passed&&!complete)break;
  }
  return {batches,passed:batches.filter(b=>b.passed).length,required:target.confirmations,mastered:batches.length===target.confirmations&&batches.every(b=>b.passed)};
}

// A legal one-line teacher used ONLY for optional imitation warm-start.
// It searches horizontal / orientation configurations above the stack.
// Training examples are labelled with a valid first move on a shortest path.
export function demonstrationActions(e){
  if(!e.clearTargets?.length)return [];
  const key=(x,r)=>x+10*r;
  const targets=new Set(e.clearTargets.map(t=>key(t.x,t.rot)));
  const source=key(e.p.x,e.p.rot);if(targets.has(source))return [STAY];
  function moved(p,a){
    const q={...p};if(a===0)q.x--;if(a===1)q.x++;
    if(a>=2){q.m=rotate(q.m,a===3);q.rot=(q.rot+(a===3?1:3))%4}
    return valid(e.board,q)?q:null;
  }
  // Run shortest-path BFS from each legal first move (at the current row).
  // More than one action can lead along an equally short clearing route.
  let min=Infinity,result=[];
  for(let first=0;first<4;first++){
    const p=moved(e.p,first);if(!p)continue;
    const seen=new Set([source,key(p.x,p.rot)]),queue=[{p,dist:1}];let found=Infinity;
    for(let i=0;i<queue.length;i++){
      const node=queue[i];if(node.dist>min)break;
      if(targets.has(key(node.p.x,node.p.rot))){found=node.dist;break}
      for(let a=0;a<4;a++){
        const q=moved(node.p,a);if(!q)continue;const k=key(q.x,q.rot);
        if(seen.has(k))continue;seen.add(k);queue.push({p:q,dist:node.dist+1})
      }
    }
    if(found<min){min=found;result=[first]}else if(found===min&&Number.isFinite(found))result.push(first)
  }
  return result;
}
export function demonstrationAction(e){return demonstrationActions(e)[0]??null}
export function sampleDemonstration(stage,rng=Math.random,type=null){
  const e=trainingStart(1,rng,stage,type);
  // Include all legal orientations and positions, including states not visited
  // by the old actor. Gravity is not part of the observation specification.
  const rot=Math.floor(rng()*4),m=oriented(e.p.type,rot);
  const p={type:e.p.type,m,rot,x:Math.floor(rng()*(11-m[0].length)),y:13+Math.floor(rng()*(21-m.length-13))};
  if(!valid(e.board,p))return null;
  e.p=p;const allowed=demonstrationActions(e);return allowed.length?{x:obs(e),a:allowed[0],allowed,type:e.p.type}:null;
}

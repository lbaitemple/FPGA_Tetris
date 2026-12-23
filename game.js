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
// Optional curriculum: ordinary games mixed with reachable one-line placement
// exercises. Only training uses these starts; game play and eval always start empty.
export function trainingStart(practice=0,rng=Math.random,stage="mixed"){
  const e=create(rng);
  if(rng()>=practice)return e;
  if(stage==='center'||stage==='square'){
    const targetX=stage==='center'?4:Math.floor(rng()*9);
    e.p={type:1,rot:0,m:[[1,1],[1,1]],x:Math.floor(rng()*9),y:15};
    e.board[19].fill(1);e.board[19][targetX]=e.board[19][targetX+1]=0;
    e.practice=true;e.targetX=targetX;e.targetRot=0;return e;
  }
  const rot=Math.floor(rng()*4);
  let target=e.p.m;for(let k=0;k<rot;k++)target=rotate(target,true);
  // The last occupied row is a reachable set of adjacent columns. All cells
  // above it are empty; the piece can fall onto the gap from above.
  const span=target[0].length,left=Math.floor(rng()*(10-span+1));
  e.board[19].fill(1);
  target.at(-1).forEach((v,i)=>{if(v)e.board[19][left+i]=0});
  e.p.y=13;
  e.practice=true;e.targetX=left;e.targetRot=rot;
  return e;
}

// Extra shaping for the placement curriculum only. The actor still receives
// exactly the same 33 observations as in normal gameplay.
export function practicePotential(e){
  if(!e.practice||e.done||!Number.isInteger(e.targetX))return 0;
  const dx=Math.abs(e.p.x-e.targetX)/9;
  return -dx;
}
export function evaluatePractice(net,stage,w=defaults,gravity=3,trials=100){
  let cleared=0,ticks=0,reward=0;
  for(let i=0;i<trials;i++){
    let e=trainingStart(1,seeded(91827+i*283),stage);
    for(let j=0;j<300;j++){
      const t=step(e,net.greedy(obs(e)),w,gravity);e=t.env;ticks++;reward+=t.reward;
      if(t.locked||t.done){cleared+=+(e.lines>0);break}
    }
  }
  return {cleared,trials,reward:reward/trials,ticks:ticks/trials};
}

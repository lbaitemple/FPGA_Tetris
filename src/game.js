// Falling-block engine. Five actions, one per 100 ms tick. Rules are identical to V17. The next piece is shown.
export const ACTIONS=['LEFT','RIGHT','ROTATE LEFT','ROTATE RIGHT','STAY'],STAY=4,TICK=100,OBS=40;
export const PIECES=['I','O','T','S','Z','J','L'];
const SHAPES=[[[1,1,1,1]],[[1,1],[1,1]],[[0,1,0],[1,1,1]],[[1,1,0],[0,1,1]],[[0,1,1],[1,1,0]],[[1,0,0],[1,1,1]],[[0,0,1],[1,1,1]]];
export function seeded(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
function draw(e){
  if(!e.bag.length){e.bag=[0,1,2,3,4,5,6];for(let i=6;i>0;i--){const j=Math.floor(e.rng()*(i+1));[e.bag[i],e.bag[j]]=[e.bag[j],e.bag[i]]}}
  return e.bag.pop();
}
function nextPiece(e){const type=e.next;e.next=draw(e);return {type,rot:0,m:SHAPES[type],x:3,y:0}}
export const shape=type=>SHAPES[type];
export function create(rng=Math.random){
  const e={rng,board:Array.from({length:20},()=>Array(10).fill(0)),bag:[],lines:0,placed:0,t:0,done:false,lastClear:0};
  e.next=draw(e);e.p=nextPiece(e);return e;
}
export function valid(b,p){return p.m.every((r,y)=>r.every((v,x)=>!v||(p.x+x>=0&&p.x+x<10&&p.y+y<20&&!b[p.y+y][p.x+x])))}
function rotate(m,clockwise){const n=m[0].map((_,i)=>m.map(r=>r[i]));return clockwise?n.map(r=>r.reverse()):n.reverse()}
// Advances the game by one tick in place. gravity = ticks per row.
export function step(e,a,gravity=5){
  if(e.done)return {locked:false,cleared:0};
  e.t++;const p={...e.p};
  if(a===0)p.x--;else if(a===1)p.x++;else if(a===2||a===3){p.m=rotate(p.m,a===3);p.rot=(p.rot+(a===3?1:3))%4}
  if(valid(e.board,p))e.p=p;
  if(e.t%gravity)return {locked:false,cleared:0};
  const down={...e.p,y:e.p.y+1};
  if(valid(e.board,down)){e.p=down;return {locked:false,cleared:0}}
  e.p.m.forEach((r,y)=>r.forEach((v,x)=>{if(v)e.board[e.p.y+y][e.p.x+x]=e.p.type+1}));
  const rest=e.board.filter(r=>r.some(v=>!v)),cleared=20-rest.length;
  e.board=[...Array.from({length:cleared},()=>Array(10).fill(0)),...rest];
  e.lines+=cleared;e.lastClear=cleared;e.placed++;e.p=nextPiece(e);
  if(!valid(e.board,e.p))e.done=true;
  return {locked:true,cleared};
}
export function heights(board){return Array.from({length:10},(_,x)=>{const y=board.findIndex(r=>r[x]);return y<0?0:20-y})}
// The 40 bytes sent to the actor, in the browser or over UART. Current state only, no lookahead.
export const OBS_NAMES=[...PIECES.map(p=>'Piece '+p),...['0°','90°','180°','270°'].map(r=>'Rotation '+r),...Array.from({length:10},(_,i)=>'Piece at column '+i),
  ...Array.from({length:10},(_,i)=>'Skyline step, piece column +'+i),'Tallest column','Piece row',...PIECES.map(p=>'Next piece '+p)];
export function rawObs(e){
  const h=heights(e.board),hot=(n,k)=>Array.from({length:n},(_,i)=>+(i===k));
  const steps=Array.from({length:10},(_,i)=>{const k=(e.p.x+i)%10;return k===9?4:Math.max(-4,Math.min(4,h[k+1]-h[k]))});
  return [...hot(7,e.p.type),...hot(4,e.p.rot),...hot(10,e.p.x),...steps,Math.max(...h),e.p.y,...hot(7,e.next)];
}
export function uartObs(e){
  return rawObs(e).map((v,i)=>i<21||i>32?255*v:i<31?128+31*v:Math.floor(255*v/(i===31?20:19)+.5));
}
// The published test seeds (same list as V17). Never used for training or model selection.
export const TEST_SEEDS=[68103,83629,95531,105037,128983,169783,221251,311123,430039,560099,680117,790211,890321,910447,1010501,1250841,1389011,1500163,1650301,1788239];
export function playGame(greedy,seed,maxPieces=80,gravity=5){
  const e=create(seeded(seed));while(!e.done&&e.placed<maxPieces)step(e,greedy(uartObs(e)),gravity);return e;
}
export function summarize(games){
  const n=games.length,sum=f=>games.reduce((s,g)=>s+f(g),0);
  return {games:n,rows:sum(g=>g.lines)/n,pieces:sum(g=>g.placed)/n,survived:sum(g=>+!g.done),cleared:sum(g=>+(g.lines>0)),min:Math.min(...games.map(g=>g.lines))};
}
export const evaluate=(greedy,seeds=TEST_SEEDS,maxPieces=80)=>summarize(seeds.map(s=>playGame(greedy,s,maxPieces)));

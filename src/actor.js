// The five-output actor: float inference and a bit-exact software model of the Q8.8 FPGA datapath.
import {uartObs,create,seeded,step,OBS} from './game.js';
// V18/V19 networks have 33 inputs. Adding zero weights for the 7 next-piece inputs keeps their play unchanged.
export function upgradeNet(n){
  const a=n?.architecture;if(a?.[0]!==33||!Array.isArray(n.weights?.[0]))return n;
  const w=[];for(let j=0;j<a[1];j++)w.push(...n.weights[0].slice(j*33,j*33+33),0,0,0,0,0,0,0);
  return {...n,architecture:[OBS,...a.slice(1)],weights:[w,...n.weights.slice(1)]};
}
export function checkNet(n,out){
  const a=n?.architecture;
  if(!Array.isArray(a)||a.length<3||a[0]!==OBS||a.at(-1)!==out||!a.every(v=>Number.isInteger(v)&&v>0&&v<=256))throw Error('This file does not hold a 40-input, '+out+'-output network');
  if(n.weights?.length!==a.length-1||n.biases?.length!==a.length-1)throw Error('Network layers are missing');
  for(let l=0;l<a.length-1;l++)if(n.weights[l].length!==a[l]*a[l+1]||n.biases[l].length!==a[l+1]||![...n.weights[l],...n.biases[l]].every(Number.isFinite))throw Error('Network layer '+(l+1)+' has the wrong size or non-numeric values');
  return n;
}
export const parameterCount=a=>a.slice(1).reduce((s,n,i)=>s+n*(a[i]+1),0);
const argmax=v=>{let b=0;for(let i=1;i<v.length;i++)if(v[i]>v[b])b=i;return b};
export class Actor{
  constructor(net){checkNet(net,5);this.a=net.architecture;this.W=net.weights.map(w=>Float32Array.from(w));this.B=net.biases.map(b=>Float32Array.from(b))}
  logits(bytes){
    let x=Float32Array.from(bytes,v=>v/255);
    for(let l=0;l<this.W.length;l++){const ni=this.a[l],no=this.a[l+1],W=this.W[l],y=new Float32Array(no);
      for(let j=0;j<no;j++){let s=this.B[l][j];for(let i=0,k=j*ni;i<ni;i++,k++)s+=W[k]*x[i];y[j]=l<this.W.length-1&&s<0?0:s}x=y}
    return x;
  }
  greedy(bytes){return argmax(this.logits(bytes))}
  probabilities(bytes){const z=this.logits(bytes),m=Math.max(...z),e=Array.from(z,v=>Math.exp(v-m)),s=e.reduce((a,b)=>a+b);return e.map(v=>v/s)}
}
const sat=v=>v>32767?32767:v<-32768?-32768:v;
// Signed Q8.8 export: 16-bit words, value = word / 256. weights[layer][output*inputs + input].
export function quantize(net){
  const q=v=>sat(Math.round(v*256));
  return {format:'signed Q8.8',architecture:net.architecture.slice(),weights:net.weights.map(w=>Array.from(w,q)),biases:net.biases.map(b=>Array.from(b,q))};
}
// Hardware arithmetic: input word = round(byte*256/255); 48-bit accumulate; arithmetic >>8; ReLU; saturate to 16 bits.
export class QActor{
  constructor(net){const q=quantize(net);this.a=q.architecture;this.W=q.weights.map(w=>Int16Array.from(w));this.B=q.biases.map(b=>Int16Array.from(b));this.saturations=0}
  logits(bytes){
    let x=Array.from(bytes,v=>Math.round(v*256/255));
    for(let l=0;l<this.W.length;l++){const ni=this.a[l],no=this.a[l+1],W=this.W[l],y=Array(no);
      for(let j=0;j<no;j++){let s=this.B[l][j]*256;for(let i=0,k=j*ni;i<ni;i++,k++)s+=W[k]*x[i];
        s=Math.floor(s/256);if(l<this.W.length-1&&s<0)s=0;const c=sat(s);if(c!==s)this.saturations++;y[j]=c}x=y}
    return x;
  }
  greedy(bytes){return argmax(this.logits(bytes))}
}
// Export for the FPGA, with test vectors to check an RTL simulation against.
export function fpgaExport(net,vectors=64){
  const actor=new QActor(net),e=create(seeded(424242)),tests=[];
  while(tests.length<vectors&&!e.done){const input=uartObs(e),logits=Array.from(actor.logits(input)),action=argmax(logits);if(e.t%7===0)tests.push({input,logits,action});step(e,action)}
  return {...quantize(net),actions:{0:'LEFT',1:'RIGHT',2:'ROTATE LEFT',3:'ROTATE RIGHT',4:'STAY'},
    arithmetic:'x=round(byte*256/255); acc=bias*256+sum(weight*x) in 48 bits; y=acc>>>8 (arithmetic); ReLU on hidden layers; saturate to signed 16 bits; output index of first maximum',
    testVectors:tests};
}

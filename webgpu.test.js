// Host-side WebGPU packing / command sequencing test. The fake device runs a
// CPU reference in place of the shader; it explicitly does NOT compile WGSL
// or measure real GPU throughput. The browser parity button tests real GPUs.
import assert from 'node:assert/strict';
import {Net} from './ppo.js';
import * as game from './game.js';
import {networkLayout,packNetwork,unpackNetwork,makeWGSL,WebGPUPPO} from './webgpu.js';
import {DEFAULT_COMPUTE,newRolloutPool,collectParallelRollout,trainBatchUpdate} from './trainer.js';
const maxDiff=(a,b)=>Math.max(...a.map((v,i)=>Math.abs(v-b[i])));
const flat=n=>[...n.W.flat(),...n.B.flat()];
for(const h of [[4],[8,8],[16,32],[4,8,16,32],[128,128,128,128]]){
 const n=new Net(33,h,5),l=networkLayout(n),p=packNetwork(n,l),m=new Net(33,h,5);
 assert.equal(l.P,flat(n).length);unpackNetwork(m,l,p,0);assert(maxDiff(flat(n),flat(m))<1e-6);
 const shader=makeWGSL(l,512);assert(shader.includes('fn backprop(')&&shader.includes('fn adam(')&&shader.includes('fn predict('));
}
for(const parallel of [1,8,16,32,64])for(const practice of [0,25,50,100]){
 const cfg={stage:'io',gravity:5,practice,guidance:2,entropy:.02,demoAssist:0},c={...DEFAULT_COMPUTE,parallel,rollout:257};
 const pool=newRolloutPool(cfg,c),n=new Net(33,[4,4],5);
 const snap=JSON.stringify(pool),r=await collectParallelRollout(n,pool,game.defaults,cfg);
 assert.equal(r.batch.length,257);assert.equal(r.stats.practiceSteps,Math.round(257*practice/100));
 assert.equal(r.stats.normalSteps+r.stats.practiceSteps,257);assert.equal(JSON.stringify(pool),snap);
 assert(r.batch.every(t=>Number.isFinite(t.adv)&&Number.isFinite(t.ret)));
}
console.log('Parallel rollout action totals and isolated GAE lanes verified (all 5 parallel counts and practice mixes).');

globalThis.GPUBufferUsage={STORAGE:1,COPY_DST:2,COPY_SRC:4,UNIFORM:8,MAP_READ:16};
globalThis.GPUShaderStage={COMPUTE:1};globalThis.GPUMapMode={READ:1};
class BufferMock{
 constructor(size){this.data=new ArrayBuffer(size)}
 async mapAsync(){}getMappedRange(off=0,size=this.data.byteLength-off){return this.data.slice(off,off+size)}
 unmap(){}destroy(){}
}
function fakeDevice(n,maxRows){
 const l=networkLayout(n),reference=new Net(n.d,n.h,n.a),meta=maxRows*(n.a+1),stride=n.d+5;let step=n.opt?.t??0,grad,metrics,options;
 const calls=[];
 function execute(entry,bind){
   calls.push(entry);const fs=bind.entries.map(r=>new Float32Array(r.resource.buffer.data));const [state,samples,acts,deltas,grads,stats,opt]=fs;
   const ui=new Uint32Array(bind.entries[6].resource.buffer.data),rows=ui[0],ppoRows=ui[1];
   const entropy=opt[2],demoCoef=opt[3],lr=opt[4],heightGain=opt[7];
   if(entry==='predict'||entry==='backprop'){
     unpackNetwork(reference,l,state,step);grad=reference.zeroGrad();metrics=[0,0,0];
     for(let row=0;row<rows;row++){
       const off=row*stride,x=Array.from(samples.subarray(off,off+n.d)),z=reference.forward(x);
       if(entry==='predict'){// Recover logits from forward pass, not probabilities.
         stats.set(z.acts.at(-1),row*(n.a+1));continue;
       }
       const action=samples[off+n.d],demo=samples[off+n.d+4]>.5;
       if(demo){const d=z.p.map((p,j)=>demoCoef*(p-+(j===action)));d.push(0);reference.accumulate(z,d,grad);continue}
       const logs=z.p.map(p=>Math.log(Math.max(1e-12,p))),meanLog=z.p.reduce((s,p,j)=>s+p*logs[j],0),logRatio=Math.max(-20,Math.min(20,logs[action]-samples[off+n.d+1])),ratio=Math.exp(logRatio),A=samples[off+n.d+2],coef=(A>=0?ratio<=1.2:ratio>=.8)?-A*ratio:0;
       const d=z.p.map((p,j)=>coef*(+(j===action)-p)+entropy*p*(logs[j]-meanLog));d.push(.5*Math.max(-5,Math.min(5,z.v-samples[off+n.d+3])));
       reference.accumulate(z,d,grad);metrics[0]-=meanLog;metrics[1]+=ratio-1-logRatio;metrics[2]+=+(Math.abs(ratio-1)>.2);
     }
   }else if(entry==='reduce'){
     for(let i=0;i<3;i++)stats[meta+i+1]+=metrics[i];stats[meta+4]+=ppoRows;
   }else if(entry==='adam'){
     reference.adam(grad,ppoRows,lr,heightGain);step++;state.set(packNetwork(reference,l));
   }
 }
 const device={
   createBuffer({size}){return new BufferMock(size)},
   createBindGroupLayout(x){return x},createPipelineLayout(x){return x},
   createShaderModule({code}){assert(code.includes('@compute'));return {getCompilationInfo:async()=>({messages:[]})}},
   async createComputePipelineAsync({compute}){return compute.entryPoint},
   createBindGroup(x){return x},
   lost:new Promise(()=>{}),addEventListener(){},destroy(){},pushErrorScope(){},async popErrorScope(){return null},
   createCommandEncoder(){
     const ops=[];return {beginComputePass(){let pipe,bind;return {setPipeline(v){pipe=v},setBindGroup(i,v){bind=v},dispatchWorkgroups(){const p=pipe,b=bind;ops.push(()=>execute(p,b))},end(){}}},copyBufferToBuffer(src,so,dst,dof,n){ops.push(()=>new Uint8Array(dst.data,dof,n).set(new Uint8Array(src.data,so,n)))},finish(){return ops}}
   },
   queue:{writeBuffer(buffer,off,src){const bytes=ArrayBuffer.isView(src)?new Uint8Array(src.buffer,src.byteOffset,src.byteLength):new Uint8Array(src);new Uint8Array(buffer.data).set(bytes,off)},submit(encs){for(const ops of encs)for(const op of ops)op()}}
 };
 return {device,calls};
}
const original=new Net(33,[8,8],5),cpu=new Net(33,[8,8],5),gpu=new Net(33,[8,8],5);
cpu.load(original.toJSON());gpu.load(original.toJSON());
const c={...DEFAULT_COMPUTE,parallel:8,rollout:73},cfg={stage:'io',gravity:5,practice:100,guidance:2,entropy:.01,demoAssist:2};
const batch=(await collectParallelRollout(original,newRolloutPool(cfg,c),game.defaults,cfg)).batch;
const demos=batch.slice(0,5).map(t=>({x:t.x,a:t.a}));
const {device,calls}=fakeDevice(gpu,64),engine=new WebGPUPPO(device,gpu,64,'CPU reference mock');
await engine.init();engine.begin(gpu);
const pred=await engine.predictBatch(batch.slice(0,5).map(t=>t.x));
assert(pred.every((r,i)=>maxDiff(r.p,cpu.forward(batch[i].x).p)<1e-6));
const previousRandom=Math.random;try{
 Math.random=game.seeded(42);const m1=cpu.update(batch,2,.0005,.01,32,demos,2,8);
 Math.random=game.seeded(42);const m2=await engine.update(gpu,batch,2,.0005,.01,32,demos,2,8);
 assert.equal(cpu.opt.t,gpu.opt.t);assert(maxDiff(flat(cpu),flat(gpu))<2e-5);
 for(const k of ['entropy','kl','clipFraction'])assert(Math.abs(m1[k]-m2[k])<.0001,k+' parity');
}finally{Math.random=previousRandom}
assert(calls.includes('predict')&&calls.includes('gradient')&&calls.includes('reduce')&&calls.includes('adam'));
engine.destroy();
console.log('WebGPU HOST orchestration and float32 checkpoint parity passed against CPU-reference fake device; real WGSL execution not tested here.');

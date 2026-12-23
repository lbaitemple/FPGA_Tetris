// Native WebGPU PPO kernels. No CDN / TF.js dependency. The game stays on CPU;
// each sample gets a GPU workgroup for forward/backprop, and each parameter
// gets a parallel reduction across the minibatch. All network state round-trips
// to the CPU checkpoint only after a successful PPO update.
export function networkLayout(net){
  const widths=net.layers.slice(),ao=[0],po=[0];
  for(let i=1;i<widths.length;i++)ao.push(ao[i-1]+widths[i-1]);
  for(let i=0;i<widths.length-1;i++)po.push(po[i]+widths[i]*widths[i+1]+widths[i+1]);
  return {widths,ao,po,A:ao.at(-1)+widths.at(-1),P:po.at(-1),L:widths.length-1,d:net.d,a:net.a};
}
export function packNetwork(net,layout=networkLayout(net)){
  const {P,po}=layout,out=new Float32Array(P*3);
  for(let l=0;l<net.W.length;l++){
    const off=po[l],b=off+net.W[l].length;
    out.set(net.W[l],off);out.set(net.B[l],b);
    if(net.opt){out.set(net.opt.m.dw[l],P+off);out.set(net.opt.m.db[l],P+b);out.set(net.opt.v.dw[l],2*P+off);out.set(net.opt.v.db[l],2*P+b)}
  }
  return out;
}
export function unpackNetwork(net,layout,packed,step){
  if(packed.length!==layout.P*3||!packed.every(Number.isFinite)||packed.slice(2*layout.P).some(v=>v<0))throw Error('WebGPU returned invalid weights or optimizer state; original actor retained.');
  const {P,po}=layout,opt={t:step,m:net.zeroGrad(),v:net.zeroGrad()},W=[],B=[];
  for(let l=0;l<net.W.length;l++){
    const p=po[l],n=net.W[l].length,b=net.B[l].length;
    const read=(off,len)=>Array.from(packed.subarray(off,off+len));
    W.push(read(p,n));B.push(read(p+n,b));
    opt.m.dw[l]=read(P+p,n);opt.m.db[l]=read(P+p+n,b);
    opt.v.dw[l]=read(2*P+p,n);opt.v.db[l]=read(2*P+p+n,b);
  }
  net.W=W;net.B=B;net.opt=opt;
}
export function makeWGSL(layout,maxRows){
 const {widths,ao,po,A,P,L,d,a}=layout;
 const literal=(name,arr)=>`const ${name}: array<u32,${arr.length}> = array<u32,${arr.length}>(${arr.map(n=>n+'u').join(',')});`;
 return `
${literal('WIDTHS',widths)}
${literal('AO',ao)}
${literal('PO',po)}
const A:u32=${A}u; const P:u32=${P}u; const L:u32=${L}u; const INPUT:u32=${d}u; const ACTIONS:u32=${a}u;
const STRIDE:u32=INPUT+5u; const OUT:u32=AO[L]; const META:u32=${maxRows* (a+1)}u;
struct Options { rows:u32, ppoRows:u32, entropy:f32, demoCoef:f32, lr:f32, c1:f32, c2:f32, heightGain:f32, }
@group(0) @binding(0) var<storage,read_write> state:array<f32>;
@group(0) @binding(1) var<storage,read> samples:array<f32>;
@group(0) @binding(2) var<storage,read_write> acts:array<f32>;
@group(0) @binding(3) var<storage,read_write> deltas:array<f32>;
@group(0) @binding(4) var<storage,read_write> grads:array<f32>;
@group(0) @binding(5) var<storage,read_write> stats:array<f32>;
@group(0) @binding(6) var<uniform> options:Options;
var<workgroup> av:array<f32,${A}>;
var<workgroup> dv:array<f32,${A}>;
var<workgroup> sums:array<f32,64>;
fn forwardSample(row:u32,lane:u32) {
 for(var chunkIndex=0u;chunkIndex<INPUT;chunkIndex+=64u){let i=chunkIndex+lane;if(i<INPUT){av[i]=samples[row*STRIDE+i];}}
 workgroupBarrier();
 for(var layer=0u;layer<L;layer++){
   let ni=WIDTHS[layer];let no=WIDTHS[layer+1u];let off=PO[layer];
   for(var chunkIndex=0u;chunkIndex<no;chunkIndex+=64u){let j=chunkIndex+lane;if(j<no){
     var value=state[off+ni*no+j];
     for(var i=0u;i<ni;i++){value+=av[AO[layer]+i]*state[off+j*ni+i];}
     if(layer+1u<L){value=max(0.0,value);}
     av[AO[layer+1u]+j]=value;
   }}
   workgroupBarrier();
 }
}
@compute @workgroup_size(64)
fn predict(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 // One dispatched workgroup per sample. No conditional barriers.
 let row=gid.x;forwardSample(row,lane);
 if(lane<WIDTHS[L]){stats[row*WIDTHS[L]+lane]=av[OUT+lane];}
}
@compute @workgroup_size(64)
fn backprop(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let row=gid.x;forwardSample(row,lane);
 if(lane==0u){
   var largest=av[OUT];
   for(var j=1u;j<ACTIONS;j++){largest=max(largest,av[OUT+j]);}
   var denom=0.0;for(var j=0u;j<ACTIONS;j++){denom+=exp(av[OUT+j]-largest);}
   var prob:array<f32,${a}>;var logs:array<f32,${a}>;var meanLog=0.0;
   for(var j=0u;j<ACTIONS;j++){prob[j]=exp(av[OUT+j]-largest)/denom;logs[j]=log(max(0.000000000001,prob[j]));meanLog+=prob[j]*logs[j];}
   let off=row*STRIDE+INPUT;let action=u32(samples[off]);let demo=samples[off+4u]>0.5;
   if(demo){
     for(var j=0u;j<ACTIONS;j++){dv[OUT+j]=options.demoCoef*(prob[j]-select(0.0,1.0,j==action));}
     dv[OUT+ACTIONS]=0.0;
   }else{
     let lr=clamp(logs[action]-samples[off+1u],-20.0,20.0);
     let ratio=exp(lr);let adv=samples[off+2u];
     let clipActive=select(ratio>=0.8,ratio<=1.2,adv>=0.0);
     let coef=select(0.0,-adv*ratio,clipActive);
     for(var j=0u;j<ACTIONS;j++){
       dv[OUT+j]=coef*(select(0.0,1.0,j==action)-prob[j])+options.entropy*prob[j]*(logs[j]-meanLog);
     }
     dv[OUT+ACTIONS]=0.5*clamp(av[OUT+ACTIONS]-samples[off+3u],-5.0,5.0);
     stats[3u*row]=-meanLog;
     stats[3u*row+1u]=ratio-1.0-lr;
     stats[3u*row+2u]=select(0.0,1.0,abs(ratio-1.0)>0.2);
   }
 }
 workgroupBarrier();
 for(var layer=L-1u;layer>0u;layer--){
   let ni=WIDTHS[layer];let no=WIDTHS[layer+1u];let off=PO[layer];
   for(var chunkIndex=0u;chunkIndex<ni;chunkIndex+=64u){let i=chunkIndex+lane;if(i<ni){
     var value=0.0;
     for(var j=0u;j<no;j++){value+=dv[AO[layer+1u]+j]*state[off+j*ni+i];}
     dv[AO[layer]+i]=select(0.0,value,av[AO[layer]+i]>0.0);
   }}
   workgroupBarrier();
 }
 for(var i=lane;i<A;i+=64u){acts[row*A+i]=av[i];deltas[row*A+i]=dv[i];}
}
@compute @workgroup_size(64)
fn gradient(@builtin(global_invocation_id) id:vec3<u32>){
 let p=id.x;if(p>=P){return;}
 var layer=0u;for(var l=0u;l<L;l++){if(p>=PO[l]&&p<PO[l+1u]){layer=l;break;}}
 let ni=WIDTHS[layer];let no=WIDTHS[layer+1u];let k=p-PO[layer];
 let bias=k>=ni*no;let j=select(k/ni,k-ni*no,bias);let i=k%ni;
 var v=0.0;
 for(var row=0u;row<options.rows;row++){
   let x=select(acts[row*A+AO[layer]+i],1.0,bias);
   v+=deltas[row*A+AO[layer+1u]+j]*x;
 }
 grads[p]=v/f32(options.ppoRows);
}
@compute @workgroup_size(64)
fn reduce(@builtin(local_invocation_index) lane:u32){
 var v=0.0;for(var chunkIndex=0u;chunkIndex<P;chunkIndex+=64u){let i=chunkIndex+lane;if(i<P){v+=grads[i]*grads[i];}}
 sums[lane]=v;workgroupBarrier();
 for(var stride=32u;stride>0u;stride/=2u){if(lane<stride){sums[lane]+=sums[lane+stride];}workgroupBarrier();}
 if(lane==0u){
   stats[META]=min(1.0,1.0/(sqrt(sums[0])+0.000000000001));
   for(var row=0u;row<options.ppoRows;row++){
     stats[META+1u]+=stats[3u*row];stats[META+2u]+=stats[3u*row+1u];stats[META+3u]+=stats[3u*row+2u];
   }
   stats[META+4u]+=f32(options.ppoRows);
 }
}
@compute @workgroup_size(64)
fn adam(@builtin(global_invocation_id) id:vec3<u32>){
 let p=id.x;if(p>=P){return;}
 let g=grads[p]*stats[META];
 let m=0.9*state[P+p]+0.1*g;let v=0.999*state[2u*P+p]+0.001*g*g;
 state[P+p]=m;state[2u*P+p]=v;
 let feature=p%INPUT;
 let gain=select(1.0,options.heightGain,INPUT==33u&&p<WIDTHS[0]*WIDTHS[1]&&feature>=13u&&feature<23u);
 state[p]-=gain*options.lr*(m/options.c1)/(sqrt(v/options.c2)+0.00000001);
}
`;
}
const WORKGROUP=64;
export class WebGPUPPO {
 static async create(net,maxRows){
   if(!globalThis.isSecureContext)throw Error('WebGPU needs a secure context: open GitHub Pages (HTTPS) or localhost.');
   const gpu=globalThis.navigator?.gpu;if(!gpu)throw Error('WebGPU is unavailable in this browser. Enable hardware acceleration or use CPU mode.');
   const adapter=await gpu.requestAdapter({powerPreference:'high-performance'});if(!adapter)throw Error('No WebGPU adapter found. Check Chrome graphics acceleration.');
   const device=await adapter.requestDevice();
   const info=adapter.info??{};
   const engine=new WebGPUPPO(device,net,maxRows,[info.vendor,info.architecture,info.description].filter(Boolean).join(' · ')||'WebGPU adapter (identity not reported)');
   try{await engine.init();return engine}catch(e){engine.destroy();throw e}
 }
 constructor(device,net,maxRows,adapterName='WebGPU adapter'){
   this.device=device;this.layout=networkLayout(net);this.maxRows=maxRows;this.adapterName=adapterName;this.error=null;this.buffers=[];
   this.meta=this.maxRows*(this.layout.a+1);this.destroyed=false;
   device.lost?.then?.(info=>{if(!this.destroyed)this.error='WebGPU device lost: '+(info.message||info.reason)}).catch(()=>{});
   device.addEventListener?.('uncapturederror',e=>{this.error=e.error?.message||'Uncaptured WebGPU error'});
 }
 async init(){
   const d=this.device,{A,P,a}=this.layout,R=this.maxRows,U=GPUBufferUsage;
   const storage=U.STORAGE|U.COPY_DST|U.COPY_SRC;
   const buffer=(size,usage=storage)=>{const b=d.createBuffer({size,usage});this.buffers.push(b);return b};
   this.state=buffer(P*3*4);this.samples=buffer(R*(this.layout.d+5)*4);this.acts=buffer(R*A*4);this.deltas=buffer(R*A*4);this.grads=buffer(P*4);this.stats=buffer((this.meta+5)*4);this.options=buffer(32,U.UNIFORM|U.COPY_DST);
   this.readback=buffer((P*3+5)*4,U.MAP_READ|U.COPY_DST);this.predback=buffer(R*(a+1)*4,U.MAP_READ|U.COPY_DST);
   const layout=d.createBindGroupLayout({entries:Array.from({length:7},(_,i)=>({binding:i,visibility:GPUShaderStage.COMPUTE,buffer:{type:i===6?'uniform':i===1?'read-only-storage':'storage'}}))});
   const pipelineLayout=d.createPipelineLayout({bindGroupLayouts:[layout]});
   const module=d.createShaderModule({code:makeWGSL(this.layout,R)});
   if(module.getCompilationInfo){const info=await module.getCompilationInfo();const errors=info.messages.filter(m=>m.type==='error');if(errors.length)throw Error('WebGPU shader compilation: '+errors.map(m=>m.lineNum+': '+m.message).join('; '))}
   this.pipelines={};for(const entryPoint of ['predict','backprop','gradient','reduce','adam']){
     const desc={layout:pipelineLayout,compute:{module,entryPoint}};
     this.pipelines[entryPoint]=d.createComputePipelineAsync?await d.createComputePipelineAsync(desc):d.createComputePipeline(desc);
   }
   this.bind=d.createBindGroup({layout,entries:[this.state,this.samples,this.acts,this.deltas,this.grads,this.stats,this.options].map((buffer,binding)=>({binding,resource:{buffer}}))});
   this.check();
 }
 check(){if(this.error)throw Error(this.error)}
 destroy(){this.destroyed=true;for(const b of this.buffers)b.destroy?.();this.device.destroy?.()}
 begin(net){this.check();const packed=packNetwork(net,this.layout);this.device.queue.writeBuffer(this.state,0,packed);this.step=net.opt?.t??0}
 writeOptions(rows,ppoRows,entropy=0,demoCoef=0,lr=0,heightGain=1){
   const b=new ArrayBuffer(32),u=new Uint32Array(b),f=new Float32Array(b);
   u[0]=rows;u[1]=ppoRows;f[2]=entropy;f[3]=demoCoef;f[4]=lr;f[5]=1-.9**this.step;f[6]=1-.999**this.step;f[7]=heightGain;
   this.device.queue.writeBuffer(this.options,0,b)
 }
 dispatch(pass,entry,n){pass.setPipeline(this.pipelines[entry]);pass.setBindGroup(0,this.bind);pass.dispatchWorkgroups(n)}
 async read(buffer,count){await buffer.mapAsync(GPUMapMode.READ);try{return new Float32Array(buffer.getMappedRange(0,count*4).slice(0))}finally{buffer.unmap()}}
 async predictBatch(inputs){
   this.check();if(!inputs.length)return [];if(inputs.length>this.maxRows)throw Error('WebGPU inference batch exceeds buffer capacity.');
   const stride=this.layout.d+5,packed=new Float32Array(inputs.length*stride);
   inputs.forEach((x,i)=>packed.set(x,i*stride));this.device.queue.writeBuffer(this.samples,0,packed);
   this.writeOptions(inputs.length,inputs.length);
   const enc=this.device.createCommandEncoder(),pass=enc.beginComputePass();this.dispatch(pass,'predict',inputs.length);pass.end();
   const n=inputs.length*(this.layout.a+1);enc.copyBufferToBuffer(this.stats,0,this.predback,0,n*4);this.device.queue.submit([enc.finish()]);
   const result=await this.read(this.predback,n);this.check();if(!result.every(Number.isFinite))throw Error('Non-finite GPU inference');
   const out=[];for(let i=0;i<inputs.length;i++){const o=i*(this.layout.a+1),logits=Array.from(result.subarray(o,o+this.layout.a)),m=Math.max(...logits),es=logits.map(v=>Math.exp(v-m)),sum=es.reduce((a,b)=>a+b,0);out.push({p:es.map(v=>v/sum),v:result[o+this.layout.a]})}return out;
 }
 async update(net,batch,epochs,lr,entropy,minibatch,demonstrations=null,demoCoef=0,heightGain=1){
   if(!batch.length)throw Error('Empty GPU PPO rollout.');this.begin(net);
   const queue=this.device.queue,stride=this.layout.d+5,adv=batch.map(t=>t.adv),mean=adv.reduce((a,b)=>a+b,0)/adv.length,sd=Math.sqrt(adv.reduce((a,b)=>a+(b-mean)**2,0)/adv.length+1e-8);
   const index=Array.from({length:batch.length},(_,i)=>i);
   queue.writeBuffer(this.stats,this.meta*4,new Float32Array(5));
   this.device.pushErrorScope?.('validation');let failure;
   try{
     for(let ep=0;ep<epochs;ep++){
       for(let i=index.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[index[i],index[j]]=[index[j],index[i]]}
       for(let off=0;off<index.length;off+=minibatch){
         const n=Math.min(minibatch,index.length-off),useDemo=demoCoef>0&&demonstrations?.length,rows=useDemo?2*n:n;
         if(rows>this.maxRows)throw Error('GPU minibatch exceeds buffer capacity');
         const packed=new Float32Array(rows*stride);
         for(let i=0;i<n;i++){
           const t=batch[index[off+i]],p=i*stride;packed.set(t.x,p);packed.set([t.a,t.logp,(t.adv-mean)/sd,t.ret,0],p+this.layout.d);
           if(useDemo){const d=demonstrations[Math.floor(Math.random()*demonstrations.length)],q=(n+i)*stride;packed.set(d.x,q);packed.set([d.a,0,0,0,1],q+this.layout.d)}
         }
         queue.writeBuffer(this.samples,0,packed);this.step++;this.writeOptions(rows,n,entropy,demoCoef,lr,heightGain);
         const enc=this.device.createCommandEncoder(),pass=enc.beginComputePass();
         this.dispatch(pass,'backprop',rows);this.dispatch(pass,'gradient',Math.ceil(this.layout.P/WORKGROUP));this.dispatch(pass,'reduce',1);this.dispatch(pass,'adam',Math.ceil(this.layout.P/WORKGROUP));pass.end();
         queue.submit([enc.finish()]);
       }
     }
     const enc=this.device.createCommandEncoder();enc.copyBufferToBuffer(this.state,0,this.readback,0,this.layout.P*3*4);enc.copyBufferToBuffer(this.stats,this.meta*4,this.readback,this.layout.P*3*4,20);queue.submit([enc.finish()]);
     const result=await this.read(this.readback,this.layout.P*3+5);this.check();
     const meta=result.subarray(this.layout.P*3);if(!meta.every(Number.isFinite)||meta[4]!==batch.length*epochs)throw Error('GPU optimizer returned invalid metrics.');
     const err=await this.device.popErrorScope?.();failure=true;if(err)throw Error(err.message);
     unpackNetwork(net,this.layout,result.subarray(0,this.layout.P*3),this.step);
     return {entropy:meta[1]/meta[4],kl:meta[2]/meta[4],clipFraction:meta[3]/meta[4]};
   }finally{if(!failure){try{await this.device.popErrorScope?.()}catch{}}}
 }
}

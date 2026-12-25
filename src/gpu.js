// PPO on the GPU (WebGPU). Thousands of games run in parallel in WebAssembly; every network
// evaluation, gradient and Adam step runs here. Same math as ppo_update() in trainer/core.c.
export const GPU_GAMES=2048,GPU_TICKS=32,GPU_BATCH=4096,GPU_EPOCHS=4;
const OBS=33,CLIP=.2;
// Buffer layout: params = actor layers, then critic layers, each [output][input] weights then biases.
// act/del hold one row per neuron and one column per sample; both networks share the input rows.
function layout(actor,critic){
  const layers=[];let p=0,f=OBS;
  for(const [net,a] of [[0,actor],[1,critic]]){let from=0;for(let l=0;l<a.length-1;l++){const ni=a[l],no=a[l+1];layers.push({net,ni,no,w:p,b:p+ni*no,from,to:f,last:l===a.length-2,first:l===0});p+=ni*no+no;from=f;f+=no}}
  return {layers,params:p,actorParams:layers.find(l=>l.net===1).w,rows:f};
}
const HEADER=`struct U{count:u32,offset:u32,ent:f32,lrA:f32,lrC:f32,c1:f32,c2:f32,pad:f32}
@group(0) @binding(0) var<uniform> u:U;`;
function networkShader(L,M){
  const forward=L.layers.map(l=>`for(var j=0u;j<${l.no}u;j++){var y=P[${l.b}u+j];for(var i=0u;i<${l.ni}u;i++){y+=P[${l.w}u+j*${l.ni}u+i]*act[(${l.from}u+i)*M+s];}act[(${l.to}u+j)*M+s]=${l.last?'y':'max(y,0.0)'};}`).join('\n');
  const backward=L.layers.slice().reverse().filter(l=>!l.first).map(l=>`for(var i=0u;i<${l.ni}u;i++){var d=0.0;if(act[(${l.from}u+i)*M+s]>0.0){for(var j=0u;j<${l.no}u;j++){d+=P[${l.w}u+j*${l.ni}u+i]*del[(${l.to}u+j)*M+s];}}del[(${l.from}u+i)*M+s]=d;}`).join('\n');
  const z=L.layers.find(l=>l.last&&!l.net).to,v=L.layers.find(l=>l.last&&l.net).to;
  return HEADER+`
@group(0) @binding(1) var<storage,read> P:array<f32>;
@group(0) @binding(2) var<storage,read> obs:array<f32>;
@group(0) @binding(3) var<storage,read> perm:array<u32>;
@group(0) @binding(4) var<storage,read> info:array<vec4f>; // action, old log-probability, advantage, return
@group(0) @binding(5) var<storage,read_write> act:array<f32>;
@group(0) @binding(6) var<storage,read_write> del:array<f32>;
@group(0) @binding(7) var<storage,read_write> result:array<f32>;
const M=${M}u;
fn forward(s:u32,row:u32){for(var i=0u;i<${OBS}u;i++){act[i*M+s]=obs[row*${OBS}u+i];}
${forward}}
@compute @workgroup_size(32) fn infer(@builtin(global_invocation_id) id:vec3u){let s=id.x;if(s>=u.count){return;}
  forward(s,u.offset+s);for(var j=0u;j<5u;j++){result[s*6u+j]=act[(${z}u+j)*M+s];}result[s*6u+5u]=act[${v}u*M+s];}
@compute @workgroup_size(32) fn learn(@builtin(global_invocation_id) id:vec3u){let s=id.x;if(s>=u.count){return;}
  let row=perm[u.offset+s];forward(s,row);let m=info[row];let a=u32(m.x);
  var top=act[${z}u*M+s];for(var j=1u;j<5u;j++){top=max(top,act[(${z}u+j)*M+s]);}
  var p:array<f32,5>;var lp:array<f32,5>;var sum=0.0;for(var j=0u;j<5u;j++){p[j]=exp(act[(${z}u+j)*M+s]-top);sum+=p[j];}
  var H=0.0;for(var j=0u;j<5u;j++){p[j]/=sum;lp[j]=log(p[j]+1e-10);H-=p[j]*lp[j];}
  let lr=lp[a]-m.y;let ratio=exp(lr);let on=select(ratio>=${1-CLIP},ratio<=${1+CLIP},m.z>=0.0);let g=select(0.0,-m.z*ratio,on);
  for(var j=0u;j<5u;j++){del[(${z}u+j)*M+s]=g*(f32(j==a)-p[j])+u.ent*p[j]*(lp[j]+H);}
  let dv=act[${v}u*M+s]-m.w;del[${v}u*M+s]=clamp(dv,-5.0,5.0);
${backward}
  result[s*6u]=H;result[s*6u+1u]=ratio-1.0-lr;result[s*6u+2u]=f32(!on);result[s*6u+3u]=dv*dv;}`;
}
const gradientShader=(L,M)=>HEADER+`
@group(0) @binding(1) var<storage,read> act:array<f32>;
@group(0) @binding(2) var<storage,read> del:array<f32>;
@group(0) @binding(3) var<storage,read_write> grad:array<f32>;
const M=${M}u;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){let q=id.x;if(q>=${L.params}u){return;}
  var src=0u;var dst=0u;var bias=false;
${L.layers.map((l,i)=>`${i?'else ':''}if(q<${l.b+l.no}u){bias=q>=${l.b}u;if(bias){dst=${l.to}u+q-${l.b}u;}else{dst=${l.to}u+(q-${l.w}u)/${l.ni}u;src=${l.from}u+(q-${l.w}u)%${l.ni}u;}}`).join('\n')}
  var g=0.0;let n=u.count;
  if(bias){for(var s=0u;s<n;s++){g+=del[dst*M+s];}}else{for(var s=0u;s<n;s++){g+=act[src*M+s]*del[dst*M+s];}}
  grad[q]=g/f32(n);}`;
const adamShader=L=>HEADER+`
@group(0) @binding(1) var<storage,read_write> P:array<f32>;
@group(0) @binding(2) var<storage,read_write> grad:array<f32>;
@group(0) @binding(3) var<storage,read_write> m1:array<f32>;
@group(0) @binding(4) var<storage,read_write> m2:array<f32>;
@group(0) @binding(5) var<storage,read_write> clipScale:array<f32>;
@compute @workgroup_size(1) fn norm(){var a=0.0;var c=0.0;for(var i=0u;i<${L.actorParams}u;i++){a+=grad[i]*grad[i];}for(var i=${L.actorParams}u;i<${L.params}u;i++){c+=grad[i]*grad[i];}
  clipScale[0]=min(1.0,0.5/max(sqrt(a),1e-12));clipScale[1]=min(1.0,0.5/max(sqrt(c),1e-12));}
@compute @workgroup_size(64) fn adam(@builtin(global_invocation_id) id:vec3u){let i=id.x;if(i>=${L.params}u){return;}
  let critic=i>=${L.actorParams}u;let g=grad[i]*clipScale[u32(critic)];
  m1[i]=0.9*m1[i]+0.1*g;m2[i]=0.999*m2[i]+0.001*g*g;
  P[i]-=select(u.lrA,u.lrC,critic)*(m1[i]/u.c1)/(sqrt(m2[i]/u.c2)+1e-5);}`;

export class GpuPPO{
  static async create(session){
    if(!globalThis.navigator?.gpu)throw Error('This browser does not offer WebGPU here. Use desktop Chrome or Edge with graphics acceleration on, or choose CPU.');
    const adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});if(!adapter)throw Error('The browser found no usable GPU. Choose CPU, or turn on graphics acceleration in the browser settings.');
    const g=new GpuPPO(),d=g.device=await adapter.requestDevice(),i=adapter.info??{};
    g.name=[i.vendor,i.architecture,i.description].filter(Boolean).join(' ')||'GPU';g.session=session;g.t=0;
    d.lost.then(e=>{if(!g.closed)g.error='The GPU was lost: '+(e.message||e.reason)});d.addEventListener('uncapturederror',e=>{g.error??=e.error.message});
    const N=g.N=session.games,T=g.T=session.ticks,B=g.B=N*T,M=g.M=Math.min(GPU_BATCH,B),L=g.L=layout(session.architecture,[OBS,64,64,1]);
    const S=GPUBufferUsage,buf=(size,usage=0)=>d.createBuffer({size:Math.max(16,size),usage:S.STORAGE|S.COPY_DST|S.COPY_SRC|usage});
    g.params=buf(4*L.params);g.obs=buf(4*OBS*(B+N));g.perm=buf(4*B);g.info=buf(16*B);g.act=buf(4*L.rows*M);g.del=buf(4*L.rows*M);g.result=buf(24*Math.max(M,N));
    g.grad=buf(4*L.params);g.m1=buf(4*L.params);g.m2=buf(4*L.params);g.clip=buf(16);
    g.steps=Math.ceil(B/M)*GPU_EPOCHS;g.uniform=d.createBuffer({size:256*Math.max(g.steps,T+1),usage:S.UNIFORM|S.COPY_DST});
    g.staging=d.createBuffer({size:Math.max(4*L.params,24*Math.max(M,N)),usage:S.MAP_READ|S.COPY_DST});
    const make=async(code,entries,buffers)=>{
      const module=d.createShaderModule({code}),errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error');if(errors.length)throw Error('GPU shader error: '+errors[0].message+' (line '+errors[0].lineNum+')');
      const group=d.createBindGroupLayout({entries:[{binding:0,visibility:4,buffer:{type:'uniform',hasDynamicOffset:true,minBindingSize:32}},...buffers.map(([,type],k)=>({binding:k+1,visibility:4,buffer:{type}}))]}),
        bind=d.createBindGroup({layout:group,entries:[{binding:0,resource:{buffer:g.uniform,size:32}},...buffers.map(([buffer],k)=>({binding:k+1,resource:{buffer}}))]});
      const pl=d.createPipelineLayout({bindGroupLayouts:[group]});
      return Promise.all(entries.map(async entryPoint=>({bind,pipeline:await d.createComputePipelineAsync({layout:pl,compute:{module,entryPoint}})})));
    };
    const ro='read-only-storage',rw='storage';
    [g.infer,g.learn]=await make(networkShader(L,M),['infer','learn'],[[g.params,ro],[g.obs,ro],[g.perm,ro],[g.info,ro],[g.act,rw],[g.del,rw],[g.result,rw]]);
    [g.gradient]=await make(gradientShader(L,M),['main'],[[g.act,ro],[g.del,ro],[g.grad,rw]]);
    [g.norm,g.adam]=await make(adamShader(L),['norm','adam'],[[g.params,rw],[g.grad,rw],[g.m1,rw],[g.m2,rw],[g.clip,rw]]);
    g.upload();return g;
  }
  check(){if(this.error)throw Error(this.error)}
  close(){this.closed=true;this.device.destroy()}
  pass(enc,p,slot,groups){const c=enc.beginComputePass();c.setPipeline(p.pipeline);c.setBindGroup(0,p.bind,[slot*256]);c.dispatchWorkgroups(groups);c.end()}
  slot(view,k,count,offset,values=[]){view.setUint32(k*256,count,true);view.setUint32(k*256+4,offset,true);values.forEach((v,i)=>view.setFloat32(k*256+8+4*i,v,true))}
  async read(source,bytes){
    const enc=this.pending??this.device.createCommandEncoder();this.pending=null;enc.copyBufferToBuffer(source,0,this.staging,0,bytes);this.device.queue.submit([enc.finish()]);
    await this.staging.mapAsync(GPUMapMode.READ,0,bytes);const r=new Float32Array(this.staging.getMappedRange(0,bytes).slice(0));this.staging.unmap();this.check();return r;
  }
  // WebAssembly keeps the weights used for evaluation and checkpoints. Exported weights include the input gains.
  scaled(net,which,up){const gain=this.session.gain();return net.weights.flatMap((w,l)=>[...w.map((v,k)=>l?v:up?v/gain[k%OBS]:v*gain[k%OBS]),...net.biases[l]])}
  upload(){this.device.queue.writeBuffer(this.params,0,Float32Array.from([...this.scaled(this.session.read(0),0,true),...this.scaled(this.session.read(1),1,true)]))}
  async sync(){
    const p=await this.read(this.params,4*this.L.params),gain=this.session.gain();if(!p.every(Number.isFinite))throw Error('The GPU returned invalid weights');
    for(const which of [0,1]){const ls=this.L.layers.filter(l=>l.net===which);this.session.write(which,{architecture:[OBS,...ls.map(l=>l.no)],
      weights:ls.map(l=>Array.from(p.subarray(l.w,l.b),(v,k)=>l.first?v*gain[k%OBS]:v)),biases:ls.map(l=>Array.from(p.subarray(l.b,l.b+l.no)))})}
  }
  async ppo(actorScale=1){
    const {device:d,session:s,N,T,B,M}=this,q=d.queue,x=s.x,cfg=s.config,mem=(ptr,n)=>new Float32Array(x.memory.buffer,ptr,n);
    // 1. Play: every game takes one action per tick; the GPU evaluates all games together.
    x.vec_begin();let view=new DataView(new ArrayBuffer(256*(T+1)));for(let t=0;t<=T;t++)this.slot(view,t,N,t*N);q.writeBuffer(this.uniform,0,view.buffer);
    let stats;
    for(let t=0;t<=T;t++){
      q.writeBuffer(this.obs,4*OBS*N*t,mem(x.vec_obs(t),OBS*N));this.pending=d.createCommandEncoder();this.pass(this.pending,this.infer,t,Math.ceil(N/32));
      const r=await this.read(this.result,24*N);mem(x.tmp(),6*N).set(r);
      if(t<T)x.vec_act(t);else{const info=x.vec_finish();q.writeBuffer(this.info,0,mem(info,4*B));stats=s.out(6)}
    }
    // 2. Learn: PPO minibatches, entirely on the GPU.
    const lr=cfg.lr*actorScale,critic=lr<1e-4?3e-4:lr,perEpoch=Math.ceil(B/M),order=Uint32Array.from({length:B},(_,i)=>i);
    view=new DataView(new ArrayBuffer(256*this.steps));
    for(let k=0;k<this.steps;k++){const o=(k%perEpoch)*M;this.t++;this.slot(view,k,Math.min(M,B-o),o,[cfg.entropy,lr,critic,1-.9**this.t,1-.999**this.t])}
    q.writeBuffer(this.uniform,0,view.buffer);
    for(let e=0,k=0;e<GPU_EPOCHS;e++){
      for(let i=B-1;i>0;i--){const j=Math.floor(Math.random()*(i+1)),z=order[i];order[i]=order[j];order[j]=z}
      q.writeBuffer(this.perm,0,order);const enc=d.createCommandEncoder();
      for(let b=0;b<perEpoch;b++,k++){this.pass(enc,this.learn,k,Math.ceil(M/32));this.pass(enc,this.gradient,k,Math.ceil(this.L.params/64));this.pass(enc,this.norm,k,1);this.pass(enc,this.adam,k,Math.ceil(this.L.params/64))}
      q.submit([enc.finish()]);
    }
    const n=B-(perEpoch-1)*M,r=await this.read(this.result,24*n),mean=c=>{let v=0;for(let i=0;i<n;i++)v+=r[i*6+c];return v/n};
    const [reward,rows,gameOvers,steps,pieces,shaping]=stats;
    return {reward,rows,gameOvers,steps,pieces,shaping,entropy:mean(0),kl:mean(1),clipFraction:mean(2),valueLoss:mean(3)};
  }
}

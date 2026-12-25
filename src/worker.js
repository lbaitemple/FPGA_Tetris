import {Session,runTraining} from './trainer.js';
import {CpuPool,poolMember} from './parallel.js';
import {GpuPPO,GPU_GAMES,GPU_TICKS} from './gpu.js';
let stop=false,member=null;
const channel=new MessageChannel();let wake=null;channel.port1.onmessage=()=>wake?.();
const pause=()=>new Promise(r=>{wake=r;channel.port2.postMessage(0)});
self.onmessage=async({data})=>{
  if(data.type==='stop'){stop=true;return}
  try{
    if(data.type==='member'){member=await poolMember(data.wasm,data.options);self.postMessage({type:'ready'});return}
    if(data.type==='run'){const {message,transfer}=member(data);self.postMessage(message,transfer);return}
    const useGpu=data.device==='gpu',s=await Session.create(data.wasm,{...data.options,...(useGpu?{games:GPU_GAMES,ticks:GPU_TICKS}:{})});
    const engine=useGpu?await GpuPPO.create(s):data.cores>1?await CpuPool.create(s,data.cores,data.wasm,data.options,data.source):null;
    self.postMessage({type:'device',name:engine?.name??'1 CPU core',games:(useGpu?GPU_GAMES:128*Math.max(1,data.cores))});
    await runTraining(s,data.plan,m=>self.postMessage(m),()=>stop,pause,engine);engine?.close();
  }catch(e){self.postMessage({type:'error',message:e.message})}
};

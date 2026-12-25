import {Session,runTraining} from './trainer.js';
let stop=false;
const channel=new MessageChannel();let wake=null;channel.port1.onmessage=()=>wake?.();
const pause=()=>new Promise(r=>{wake=r;channel.port2.postMessage(0)});
self.onmessage=async({data})=>{
  if(data.type==='stop'){stop=true;return}
  try{const s=await Session.create(data.wasm,data.options);await runTraining(s,data.plan,m=>self.postMessage(m),()=>stop,pause)}
  catch(e){self.postMessage({type:'error',message:e.message})}
};

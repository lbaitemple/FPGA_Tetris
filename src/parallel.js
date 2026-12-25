import {Session} from './trainer.js';
// All-cores CPU training: one worker per core, each with its own WebAssembly trainer and games.
// Each update, every worker runs PPO on its own games. Then weights and Adam moments are averaged
// and sent back, so all workers continue from the same network. Works from file://.
// Short rollouts keep the cores in step; small batches make up for the averaging. Tuned with 10 cores.
export const POOL={games:128,ticks:32,batch:128,epochs:4};
export class CpuPool{
  static async create(session,count,wasm,options,source){
    const p=new CpuPool();p.session=session;p.name=count+' CPU cores';p.members=[];
    const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
    try{
      await Promise.all(Array.from({length:count},(_,i)=>new Promise((ok,no)=>{
        const w=new Worker(url),m={w,wait:null};p.members.push(m);
        w.onerror=e=>{const f=Error('A training worker failed: '+e.message);no(f);m.wait?.[1](f)};
        w.onmessage=({data})=>{if(data.type==='ready')ok();else if(data.type==='error'){no(Error(data.message));m.wait?.[1](Error(data.message))}else m.wait[0](data)};
        w.postMessage({type:'member',wasm,options:{...options,...POOL,net:null,critic:null,seed:(options.seed+Math.imul(i+1,0x9E3779B9))>>>0}});
      })));
    }catch(e){p.close();throw e}finally{URL.revokeObjectURL(url)}
    p.state=session.state();return p;
  }
  close(){for(const m of this.members)m.w.terminate()}
  upload(){this.state=this.session.state()}
  async sync(){this.session.setState(this.state)}
  async run(kind,value){
    const all=await Promise.all(this.members.map(m=>new Promise((ok,no)=>{m.wait=[ok,no];m.w.postMessage({type:'run',kind,value,state:this.state})})));
    const n=all.length,mean=all[0].state;for(let k=1;k<n;k++){const s=all[k].state;for(let i=0;i<mean.length;i++)mean[i]+=s[i]}
    for(let i=0;i<mean.length;i++)mean[i]/=n;if(!Number.isFinite(mean.reduce((a,b)=>a+b)))throw Error('Training became unstable. Lower the learning rate.');
    this.state=mean;const total={};
    for(const {stats} of all)for(const k in stats)total[k]=(total[k]??0)+stats[k]/(['reward','rows','gameOvers','steps','pieces','shaping'].includes(k)?1:n);
    return total;
  }
  ppo(scale=1){return this.run('ppo',scale)}
  guided(lr){return this.run('guided',lr)}
}
// Runs inside each member worker.
export async function poolMember(wasm,options){
  const s=await Session.create(wasm,options);
  return ({kind,value,state})=>{s.setState(state);const stats=s[kind](value);const out=s.state();return {message:{state:out,stats},transfer:[out.buffer]}};
}

import {readFileSync,writeFileSync} from 'node:fs';import {Script} from 'node:vm';
const read=f=>readFileSync(new URL(f,import.meta.url),'utf8');
const modules=[
 ['engine','engine.js','', ['W','H','PH','BR','STEP','PERIOD','ACTIONS','RANGES','clamp','quant','encode','Game','ReplyParser']],
 ['ppo','ppo.js','', ['Net','gae','exportQ']],
 ['trainer','pong-trainer.js','const {Game,W,H,PH,RANGES,quant}=engine;const {Net,gae,exportQ}=ppo;', ['defaults','STEPS','seeded','inputs','actorParams','floatActor','fixedActor','flatten','fixedChoose','makeEpisode','predictedY','potential','eventStep','newEnvs','trainUpdate','evaluate']],
 ['ui','rl-ui.js','const {Game,W,H,PH,BR,ACTIONS}=engine;const {Net}=ppo;const T=trainer;', ['initRL']]
];
const strip=s=>s.replace(/^import[^\n]*;\s*$/gm,'').replace(/\bexport\s+(?=(?:const|class|function)\s)/g,'');
const bodies=modules.map(([name,file,aliases,keys])=>'const '+name+'=(()=>{\n'+aliases+'\n'+strip(read(file))+'\nreturn {'+keys.join(',')+'};\n})();').join('\n');
const body=strip(read('app.js'));
const boot=`(function(){window.__pongError=function(m){var el=document.getElementById('boot-status');if(el){el.hidden=false;el.textContent='Pong startup error: '+m}};window.addEventListener('error',function(e){if(!window.__pongReady)window.__pongError(e.message||'JavaScript could not execute')})})();`;
const script=`(function(){"use strict";try{
${bodies}
const {initRL}=ui;
const {Game,W,H,PH,BR,PERIOD,ACTIONS,ReplyParser}=engine;
${body}
window.__pongReady=true;
}catch(e){window.__pongError(e.message||String(e));console.error(e)}})();`;
new Script(boot);new Script(script);
const safe=(s,tag)=>{if(new RegExp('</'+tag,'i').test(s))throw Error('Unexpected '+tag+' tag');return s};
writeFileSync(new URL('index.html',import.meta.url),read('template.html').replace('<!-- INLINE_STYLES -->',()=>'<style>'+safe(read('style.css'),'style')+'</style>').replace('<!-- INLINE_SCRIPTS -->',()=>'<script>'+safe(boot,'script')+'</script><script>'+safe(script,'script')+'</script>'));
console.log('Built standalone PPO Pong HTML');

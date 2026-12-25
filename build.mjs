// node build.mjs  ->  one self-contained index.html (works from file://).
import fs from 'node:fs';import {Script} from 'node:vm';
const at=p=>new URL(p,import.meta.url),read=p=>fs.readFileSync(at(p),'utf8');
const strip=p=>read('src/'+p).replace(/^import .*;$/gm,'').replace(/^export (?=const|class|function|async)/gm,'');
const models=[['large','Trained actor','actor-128.json'],['small','Small trained actor','actor-64.json']].map(([id,label,f])=>({...JSON.parse(read('models/'+f)),id,label}));
const worker='"use strict";\n'+['trainer.js','gpu.js','parallel.js','worker.js'].map(strip).join('\n');new Script(worker);
const embed=v=>JSON.stringify(v).replaceAll('<','\\u003c');
const app=`(()=>{"use strict";
const MODELS=${embed(models)};
const WASM_BASE64="${fs.readFileSync(at('trainer/core.wasm')).toString('base64')}";
const WORKER_SOURCE=${embed(worker)};
${['game.js','actor.js','serial.js','trainer.js','app.js'].map(strip).join('\n')}
})();`;
new Script(app);if(/<\/script/i.test(app))throw Error('Unexpected closing script tag');
const guard=`addEventListener('error',e=>{if(!globalThis.__ready){const f=document.getElementById('fault');f.hidden=false;f.textContent='Startup failed: '+e.message}});`;
fs.writeFileSync(at('index.html'),read('src/template.html').replace('<!-- STYLES -->',()=>'<style>\n'+read('src/style.css')+'</style>').replace('<!-- SCRIPTS -->',()=>'<script>'+guard+'</script>\n<script>\n'+app+'\n</script>'));
console.log('Built index.html, '+Math.round(fs.statSync(at('index.html')).size/1024)+' KB');

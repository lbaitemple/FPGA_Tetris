// Reproducible, dependency-free packaging of these project's four known modules.
// The final HTML contains both styling and classic JavaScript, so file:// opens
// without ES module CORS checks or stale independent JS/CSS files.
import {readFileSync,writeFileSync} from 'node:fs';
import {Script} from 'node:vm';
const read=name=>readFileSync(new URL(name,import.meta.url),'utf8');
const modules=[
  ['game','game.js',['OBS','ACTIONS','STAY','TICK','TRAIN_STEPS','keys','defaults','OBS_NAMES','OBS_MAX','rawObs','uartObs','obs','create','step','draw','stats','landingPotential','seeded','evaluate','trainingStart','practicePotential','evaluatePractice','PIECE_NAMES','STAGES','STAGE_ORDER','newStage','mastery','masteryValidation','demonstrationAction','demonstrationActions','sampleDemonstration','lineClearFixture','lineClearTest','placementPlan','placementController','FULL_SEEDS','evaluateFull','normalDemonstrations','placementCandidates','neuralPlacementController','evaluatePlanner','plannerPPOUpdate']],
  ['ppo','ppo.js',['Net','gae','exportQ','quantizedActor','actorQuantizationInfo','temperActor']],
  ['uart','serial.js',['SERIAL','TIMEOUT_MS','encodeObservations','SerialController']],
  ['trainer','trainer.js',['ROLLOUT','trainUpdate','newTrainingEnvs','makeDemonstrations','imitationEpoch','DEFAULT_COMPUTE','validCompute','newRolloutPool','collectParallelRollout','trainBatchUpdate','pieceSampling','evaluationScore','weightedDemoBank','repairEpoch','makeRepairBank']],
  ['webgpu','webgpu.js',['networkLayout','packNetwork','unpackNetwork','makeWGSL','WebGPUPPO']]
];
const bodies=modules.map(([name,file,keys])=>{
  const source=read(file).replace(/^import \{gae\} from '\.\/ppo\.js';\s*\nimport \* as game from '\.\/game\.js';\s*/,'const {gae}=ppo;\n').replace(/\bexport\s+(?=(?:const|class|(?:async\s+)?function)\s)/g,'');
  if(/\b(?:import|export)\s+(?:\{|\*|const|class|function)/.test(source))throw Error('Unexpected module declaration: '+file);
  return 'const '+name+'=(()=>{\n'+source+'\nreturn {'+keys.join(',')+'};\n})();';
});
const imports="import {Net,gae,exportQ,quantizedActor,actorQuantizationInfo,temperActor} from './ppo.js';import * as game from './game.js';\nimport {SerialController} from './serial.js';\nimport {ROLLOUT,trainUpdate,newTrainingEnvs,makeDemonstrations,imitationEpoch,DEFAULT_COMPUTE,validCompute,newRolloutPool,trainBatchUpdate,pieceSampling,evaluationScore,weightedDemoBank,repairEpoch,makeRepairBank} from './trainer.js';\nimport {WebGPUPPO} from './webgpu.js';";
const source=read('app.js');
if(!source.startsWith(imports))throw Error('Unexpected app imports. Update the build script.');
const app=source.slice(imports.length);
const boot=`(function(){
  function showError(message) {
    var el=document.getElementById("boot-status");
    if(!el)return;
    el.hidden=false;
    el.textContent="Lab startup error: "+message+". Reopen with current desktop Chrome/Edge, or share this exact error.";
  }
  window.addEventListener("error",function(e){
    if(!window.__tetrisReady)showError(e.message||"JavaScript could not execute");
  });
  window.__tetrisBootError=showError;
})();`;
const script=`(function(){
"use strict";
try{
${bodies.join('\n')}
const {Net,gae,exportQ,quantizedActor,actorQuantizationInfo,temperActor}=ppo;
const {SerialController}=uart;
const {ROLLOUT,trainUpdate,newTrainingEnvs,makeDemonstrations,imitationEpoch,DEFAULT_COMPUTE,validCompute,newRolloutPool,trainBatchUpdate,pieceSampling,evaluationScore,weightedDemoBank,repairEpoch,makeRepairBank}=trainer;
const {WebGPUPPO}=webgpu;
const PLANNER_CHECKPOINT=${JSON.stringify(JSON.parse(read("planner-checkpoint.json")))};\nconst PLANNER_COMPACT=${JSON.stringify(JSON.parse(read("planner-compact.json")))};\nconst STUDENT_SQUARE=${JSON.stringify(JSON.parse(read("student-square.json")))};\nconst STUDENT_IO=${JSON.stringify(JSON.parse(read("student-io.json")))};\nconst FULL_CHECKPOINT=${JSON.stringify(JSON.parse(read("full-checkpoint.json")))};\nconst REFERENCE_CHECKPOINT=${JSON.stringify(JSON.parse(read("reference-checkpoint.json")))};\n${app}
window.__tetrisReady=true;
}catch(error){
  window.__tetrisBootError(error && error.message ? error.message : String(error));
  console.error("FPGA Tetris startup failed",error);
}
})();`;
new Script(boot);new Script(script); // Check the exact classic scripts before writing HTML.
const css=read('style.css');
const safe=(s,tag)=>{if(new RegExp('</'+tag,'i').test(s))throw Error('Unexpected closing '+tag+' tag');return s};
const html=read('template.html').replace('<!-- INLINE_STYLES -->',()=>'<style>\n'+safe(css,'style')+'\n</style>').replace('<!-- INLINE_SCRIPTS -->',()=>'<script id="boot-script">\n'+safe(boot,'script')+'\n</script>\n<script id="lab-script">\n'+safe(script,'script')+'\n</script>');
writeFileSync(new URL('index.html',import.meta.url),html);
console.log('Built and syntax-checked self-contained index.html');

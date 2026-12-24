const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
(async()=>{
 const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',args:['--no-sandbox']});
 try{
  const p=await b.newPage({viewport:{width:1400,height:1000}}),errs=[];
  p.on('pageerror',e=>errs.push(e.message));p.on('dialog',d=>d.accept());
  await p.goto('file://'+path.resolve('index.html'));
  await p.waitForFunction(()=>window.__tetrisReady===true);
  const text=id=>p.locator('#'+id).innerText();
  assert.equal(await text('planner-success'),'20/20');
  assert.equal(Number(await text('planner-mean')),18.95);
  await p.locator('#reference-load').click();
  assert.match(await text('reference-identity'),/MATCH.*LOCKED/);
  assert.match(await text('reference-result'),/3\/3 PASSED/);
  assert.match(await text('reference-details'),/695\/700.*97.0%/);
  const start=await text('progress');
  await p.locator('#train').click();
  assert.equal(await text('progress'),start);
  assert.match(await text('training-notice'),/protected/);
  await p.locator('#reference-verify').click();
  assert.match(await text('reference-result'),/3\/3 PASSED/);
  assert.equal(await text('progress'),start);
  console.log('BOOT',await text('reference-source'),await text('reference-details'),await text('reference-identity'));
  if(process.env.FAIL_CHECKPOINT){
    await p.locator('#load').setInputFiles(process.env.FAIL_CHECKPOINT);
    await p.waitForFunction(()=>document.getElementById('reference-result').textContent.includes('0/3'));
    assert.match(await text('reference-source'),/16 → 16/);
    assert.match(await text('reference-identity'),/DIFFER/);
    assert.match(await text('reference-details'),/581\/700.*J 52.0%/);
    console.log('UPLOADED',await text('reference-source'),await text('reference-details'));
    await p.locator('#reference-load').click();
    assert.match(await text('reference-result'),/3\/3 PASSED/);
    assert.match(await text('reference-identity'),/MATCH.*LOCKED/);
  }
  await p.locator('#reference-unlock').check();
  assert.match(await text('reference-identity'),/MATCH.*unlocked/);
  await p.locator('#reference-load').click();
  assert.match(await text('reference-identity'),/MATCH.*LOCKED/);
  await p.screenshot({path:'/tmp/tetris-v15-browser.png'});
  assert.deepEqual(errs,[]);
  console.log('Chromium standalone reference, upload, verification, protection and restore OK');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exit(1)});

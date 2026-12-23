// Optional integration test: npm install --no-save playwright, then run
// python3 -m http.server 8000 and node browser.test.cjs
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
  const browser=await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{}),args:['--no-sandbox']});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000}});
    const errors=[];page.on('pageerror',err=>errors.push(err.message));
    await page.addInitScript(()=>{
      window.uartTest={packets:[],reply:'3',respond:true};
      let controller;
      const serial={requestPort:async()=>({
        readable:new ReadableStream({start(c){controller=c}}),
        writable:new WritableStream({write(data){
          const text=new TextDecoder().decode(data);
          window.uartTest.packets.push(text);
          if(window.uartTest.respond){controller.enqueue(new TextEncoder().encode(window.uartTest.reply+'\n'))}
        }}),
        open:async(options)=>{window.uartTest.options=options},
        close:async()=>{}
      }),addEventListener:()=>{}};
      Object.defineProperty(navigator,'serial',{value:serial,configurable:true})
    });
    await page.goto(process.env.TEST_URL||require('node:url').pathToFileURL(require('node:path').join(__dirname,'index.html')).href);
    assert.equal(await page.evaluate(()=>window.__tetrisReady),true);
    assert.equal(await page.locator('#observations tr').count(),33);
    await page.locator('#start').click();await page.locator('#pause').click();
    await page.locator('#connect').click();
    await page.waitForFunction(()=>document.querySelector('#serial-status').dataset.state==='connected');
    assert.equal(await page.locator('#mode').inputValue(),'fpga');
    await page.locator('#start').click();
    await page.waitForFunction(()=>Number(document.querySelector('#serial-rx').textContent)>=3);
    assert.equal(await page.locator('#action-display').textContent(),'ROTATE RIGHT');
    const packet=await page.evaluate(()=>window.uartTest.packets[0]);assert.equal(packet.trim().split(',').length,33);assert(packet.endsWith('\n'));
    await page.locator('#pause').click();const n=await page.evaluate(()=>window.uartTest.packets.length);await page.waitForTimeout(250);assert.equal(await page.evaluate(()=>window.uartTest.packets.length),n);
    await page.evaluate(()=>window.uartTest.respond=false);
    await page.locator('#pause').click();await page.waitForFunction(()=>document.querySelector('#serial-status').dataset.state==='fault');
    assert.equal(await page.locator('#status').textContent(),'Serial error');
    await page.locator('#disconnect').click();await page.waitForFunction(()=>document.querySelector('#serial-status').dataset.state==='disconnected');
    await page.locator('#connect').click();await page.waitForFunction(()=>document.querySelector('#serial-status').dataset.state==='connected');
    await page.locator('#disconnect').click();await page.waitForFunction(()=>document.querySelector('#serial-status').dataset.state==='disconnected');
    await page.locator('#mode').selectOption('manual');
    if(process.env.SCREENSHOT)await page.screenshot({path:process.env.SCREENSHOT,fullPage:true});
    await page.locator('[data-tab=rl]').click();assert.equal(await page.locator('#rewards input').count(),5);
    await page.locator('#preset').selectOption('4,4');page.once('dialog',dialog=>dialog.accept());await page.locator('#build').click();assert.match(await page.locator('#arch').textContent(),/33 → 4 → 4 → 5/);
    await page.locator('#r_line').fill('7');await page.locator('#apply').click();assert.match(await page.locator('#reward-status').textContent(),/weights retained/);
    await page.locator('#updates').fill('1');await page.locator('#train').click();
    await page.waitForFunction(()=>document.querySelector('#progress').textContent.startsWith('1 PPO'));
    await page.locator('#train').click();await page.waitForFunction(()=>document.querySelector('#progress').textContent.startsWith('2 PPO'));assert.match(await page.locator('#chart-range').textContent(),/Updates 1–2/);
    await page.locator('#local').click();await page.locator('#restore').click();assert.match(await page.locator('#notice').textContent(),/Checkpoint loaded/);
    assert.deepEqual(errors,[]);
    console.log('Chromium integration passed: manual game, serial connection, 33-value request, action reply, pause, timeout, reconnect, architecture, PPO update, checkpoint.');
  }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});

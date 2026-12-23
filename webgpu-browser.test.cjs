// Optional real WebGPU test on a machine that exposes a WebGPU adapter.
// npm install --no-save playwright
// CHROMIUM_PATH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" HEADLESS=0 node webgpu-browser.test.cjs
const {chromium}=require('playwright'),assert=require('node:assert/strict'),{pathToFileURL}=require('node:url'),path=require('node:path');
(async()=>{
  const browser=await chromium.launch({headless:process.env.HEADLESS!=='0',...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
  try{
    const page=await browser.newPage();
    await page.goto(process.env.TEST_URL||pathToFileURL(path.join(__dirname,'index.html')).href);
    await page.waitForFunction(()=>window.__tetrisReady);
    await page.locator('[data-tab=rl]').click();
    await page.locator('#test-webgpu').click();
    await page.waitForFunction(()=>/WebGPU test (passed|failed)/.test(document.querySelector('#gpu-status').textContent));
    const status=await page.locator('#gpu-status').textContent();console.log(status);assert.match(status,/WebGPU test passed/);
    await page.locator('#compute-backend').selectOption('webgpu');
    await page.locator('#parallel-envs').selectOption('8');
    await page.locator('#rollout-size').fill('64');
    await page.locator('#minibatch-size').selectOption('32');
    await page.locator('#updates').fill('1');
    await page.locator('#train').click();
    await page.waitForFunction(()=>!document.querySelector('#train').disabled);
    assert.match(await page.locator('#progress').textContent(),/1 PPO updates · 64 simulated training actions/);
    assert.match(await page.locator('#gpu-status').textContent(),/Active WebGPU/);
    console.log('Real WebGPU optimizer update completed and action counter verified.');
    // Optional batched GPU inference as well.
    await page.locator('#gpu-rollout').check();
    await page.locator('#train').click();
    await page.waitForFunction(()=>!document.querySelector('#train').disabled);
    assert.match(await page.locator('#progress').textContent(),/2 PPO updates · 128 simulated training actions/);
    console.log('Real WebGPU rollout inference + optimizer update completed.');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

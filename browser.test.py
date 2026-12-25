# Optional UI check: pip install playwright && python browser.test.py
import pathlib,sys,json
from playwright.sync_api import sync_playwright
page_url=pathlib.Path(__file__).with_name('index.html').resolve().as_uri();shots=sys.argv[1] if len(sys.argv)>1 else None
with sync_playwright() as p:
    b=p.chromium.launch(args=['--enable-unsafe-webgpu','--use-webgpu-adapter=swiftshader','--ignore-gpu-blocklist']);pg=b.new_page(viewport={'width':1180,'height':900});errors=[]
    pg.on('pageerror',lambda e:errors.append(str(e)));pg.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
    shot=lambda n:shots and pg.screenshot(path=f'{shots}/{n}.png',full_page=True)
    pg.goto(page_url);pg.wait_for_function('globalThis.__ready')
    pg.select_option('#speed','60');pg.click('#start');pg.wait_for_function("+document.getElementById('rows').textContent>=10",timeout=60000);shot('game');pg.click('#pause')
    assert pg.inner_text('#state')=='Paused'
    pg.select_option('#actor','small');pg.select_option('#speed','1000');pg.click('#start');pg.wait_for_function("parseInt(document.getElementById('record').textContent)>=2",timeout=120000);print(pg.inner_text('#record'));assert pg.inner_text('#state')=='Playing'
    pg.select_option('#mode','manual');pg.click('#start');pg.click('#board');pg.keyboard.press('ArrowLeft');pg.keyboard.press('z');pg.wait_for_timeout(400);assert pg.inner_text('#state')=='Playing'
    pg.click('[data-tab=train]');assert pg.is_visible('#reward') and pg.input_value('#c-row')=='1';shot('train-start')
    pg.fill('#hidden','16,16');pg.select_option('#device','cpu');pg.fill('#cores','3');pg.fill('#ppo','3');pg.click('#train')
    pg.wait_for_function("document.getElementById('train-note').textContent.startsWith('Finished')",timeout=180000);shot('train');print(pg.inner_text('#train-note'),pg.inner_text('#device-note'),pg.inner_text('#s-speed'),pg.inner_text('#reward').replace('\n',' '))
    with pg.expect_download() as d:pg.click('#save')
    ck=json.load(open(d.value.path()));assert ck['actor']['architecture']==[40,16,16,5]
    pg.set_input_files('#file',d.value.path());pg.wait_for_function("document.getElementById('train-note').textContent.startsWith('Loaded')")
    pg.fill('#ppo','5');pg.click('#train');pg.wait_for_timeout(2500);pg.click('#stop');pg.wait_for_function("document.getElementById('train-note').textContent.startsWith('Stopped')",timeout=60000)
    if pg.evaluate('navigator.gpu?navigator.gpu.requestAdapter().then(a=>!!a):false'):
        pg.select_option('#from','new');pg.select_option('#device','gpu');pg.fill('#hidden','8');pg.fill('#ppo','0.2');pg.click('#train')
        pg.wait_for_function("document.getElementById('train-note').textContent.startsWith('Finished')||!document.getElementById('fault').hidden",timeout=300000);print('GPU:',pg.inner_text('#device-note'),pg.inner_text('#train-note'),pg.inner_text('#fault') if pg.is_visible('#fault') else '');assert not pg.is_visible('#fault');shot('train-gpu')
    else:print('SKIPPED GPU check: no WebGPU adapter')
    pg.set_input_files('#file',files=[{'name':'old.json','mimeType':'application/json','buffer':b'{"network":{}}'}]);pg.wait_for_function("document.getElementById('fault').textContent.includes('V17')")
    pg.click('[data-tab=fpga]');pg.select_option('#x-actor','large')
    with pg.expect_download() as d:pg.click('#export')
    q=json.load(open(d.value.path()));assert q['architecture'][-1]==5 and len(q['testVectors'])==64
    pg.click('#test');pg.wait_for_function("document.getElementById('x-result').textContent.startsWith('Float')",timeout=180000);print(pg.inner_text('#x-result'));shot('fpga')
    pg.set_viewport_size({'width':390,'height':800});assert pg.evaluate('document.documentElement.scrollWidth')<=390
    pg.click('[data-tab=game]');assert pg.evaluate('document.documentElement.scrollWidth')<=390;shot('mobile')
    assert not errors,errors;b.close();print('Browser checks passed')

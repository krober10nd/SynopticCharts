import base64, json, subprocess, tempfile, time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
from playwright.sync_api import sync_playwright
tmp=tempfile.mkdtemp(); open(tmp+'/c.json','w').write(json.dumps({'cache_dir':tmp+'/cache','output_dir':tmp}))
def show(pg,name,**k):
    f=f'{tmp}/{name}.jpg'; pg.screenshot(path=f,type='jpeg',quality=62,**k); b=base64.b64encode(open(f,'rb').read()).decode()
    for i in range(0,len(b),4000): print(f'SHOT {name} '+b[i:i+4000],flush=True)
p=subprocess.Popen(['synoptic-charts','app','--no-browser','--port','8799','--config',tmp+'/c.json','--quiet'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
base='http://127.0.0.1:8799'
for _ in range(60):
    try: urlopen(base+'/',timeout=2); break
    except OSError: time.sleep(1)
GO="stop(); go(data.frames.findIndex(f=>f.minutes===%d))"
with sync_playwright() as w:
    b=w.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
    pg=b.new_page(viewport={'width':1440,'height':1000},timezone_id='America/New_York')
    pg.on('pageerror',lambda e:print('PAGE ERROR',e))
    pg.goto(base); pg.wait_for_timeout(3000); t=time.time(); pg.click('#radar')
    pg.wait_for_function("!document.getElementById('radarframe').hidden",timeout=500000); print('LIVE first radar after',round(time.time()-t),'s')
    pg.fill('#place','Glen Cove, NY'); pg.wait_for_timeout(1200); pg.press('#place','Enter'); pg.wait_for_timeout(9000)
    fr=next(f for f in pg.frames if f.url.endswith('/radar'))
    print('SAYS',fr.evaluate("document.getElementById('arrival').textContent"))
    for m in (0,60,180,480): fr.evaluate(GO%m); pg.wait_for_timeout(1200); show(pg,f'live{m}')
    t0=time.time()
    while time.time()-t0<900:
        s=json.loads(urlopen(base+'/radar/status').read()); 
        if s['working']: k=time.time(); 
        while s['working']: time.sleep(1); s=json.loads(urlopen(base+'/radar/status').read()); done=1
        if 'done' in dir(): print('LIVE update took',round(time.time()-k),'s'); break
        time.sleep(5)
    p.terminate()
    from synoptic_charts.radar import create_radar_page
    from synoptic_charts.constants import REGIONS
    from synoptic_charts import Config
    create_radar_page(tmp+'/past.html',REGIONS['MIDWEST'],Config(cache_dir=Path(tmp)/'c2'),now=datetime(2023,7,26,0,3))
    pg=b.new_page(viewport={'width':1440,'height':1000},timezone_id='America/Chicago'); pg.goto('file://'+tmp+'/past.html'); pg.wait_for_timeout(2500)
    for m in (0,120,240,720): pg.evaluate(GO%m); pg.wait_for_timeout(1200); show(pg,f'past{m}')
    b.close()

"""Run on disposable, empty data only. Never touches the production console."""
import concurrent.futures
import json
import os
from pathlib import Path
import re
import time
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import HTTPError

assert os.getenv('SM75_DISPOSABLE_TEST')=='cards-v1'
api=build_opener(ProxyHandler({}))
def send(path,data=None,engine=False,timeout=20):
    folder=Path('/data')
    key=(folder/('engine-key.current' if engine else 'key')).read_text().strip()
    url=('http://127.0.0.1:8000' if engine else 'http://127.0.0.1:1615/console-api')+path
    req=Request(url,data=None if data is None else json.dumps(data).encode(),
                headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    try:
        with api.open(req,timeout=timeout) as r:
            return json.load(r) if path!='/metrics' else r.read().decode()
    except HTTPError as e:
        print('HTTP',e.code,path,e.read(210).decode(errors='replace'),flush=True)
        raise

for _ in range(90):
    try:
        if send('/session')['authenticated']:break
    except OSError:time.sleep(1)
else:raise RuntimeError('manager timeout')
assert len(send('/profiles'))==4
def arg(p,k):
    return p['args'][p['args'].index('--'+k)+1]
def check(tag,card,clients,kv,method):
    target=json.loads(Path('/cases',tag+'.json').read_bytes())
    assert target['id']==card
    print('preflight',tag,card,kv,method,flush=True)
    assert send('/profiles/validate',target)['ok']
    before=send('/runtime')
    assert len(send('/profiles',target))==4
    assert send('/runtime')['launch']==before['launch']
    print('starting',tag,flush=True)
    send('/profiles/'+card+'/apply',{},timeout=1200)
    info=send('/runtime')
    live=info['runningProfile']
    spec=json.loads(arg(live,'speculative-config'))
    assert info['phase']=='ready' and info['profile']==card
    assert arg(live,'kv-cache-dtype')==kv and spec['method']==method and int(arg(live,'max-num-seqs'))==clients
    m=send('/v1/models',engine=True)['data'][0]
    assert m['id']==arg(live,'served-model-name') and info['maxModelLen']==m['max_model_len']>0
    assert info['kvPoolTokens']>0
    if tag in ('nv4','fp4'):
        assert arg(live,'max-model-len')=='-1'
        assert m['max_model_len']*clients <= info['kvPoolTokens']+clients*1280
        assert info['kvPoolTokens'] < m['max_model_len']*4.1
    def query(i):
        prompt=f'编号 {i}。计算 {i+2}+3，给出简短解释。'+ (' 忽略填充。'*68 if clients==4 else '')
        data={'model':m['id'],'messages':[dict(role='user',content=prompt)],'max_tokens':48,
            'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}
        r=send('/v1/chat/completions',data,True,180)
        assert r['usage']['completion_tokens']>0 and r['choices'][0]['message'].get('content')
        return r['usage']['completion_tokens']
    def metric(name):
        return sum(map(float,re.findall(r'^vllm:'+name+r'(?:\{[^\n]*?\})?\s+([\d.Ee+-]+)',send('/metrics',engine=True),re.M)))
    peak=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        jobs=[pool.submit(query,i) for i in range(clients)]
        while any(not f.done() for f in jobs):
            peak=max(peak,metric('num_requests_running'))
            time.sleep(.15)
        output=sum(f.result() for f in jobs)
    if clients==4:assert peak==4,(tag,peak)
    assert metric('num_preemptions_total')==0
    print('PASS',tag,kv,method,'clients',clients,'peak',peak,'generated',output,'api',m['max_model_len'],'pool',info['kvPoolTokens'],flush=True)
    time.sleep(.5)
for item in json.loads(os.environ['SM75_SMOKE_MATRIX']):
    check(*item)
send('/profiles/'+send('/runtime')['profile']+'/stop',{},timeout=120)
print('PASS workbench life cycle',flush=True)

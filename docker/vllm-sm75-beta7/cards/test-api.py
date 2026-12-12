"""Exercise an isolated server on a copy of profiles and its settings database."""
from pathlib import Path
import json, os, sqlite3, subprocess, time, urllib.request, urllib.error, shutil
from contextlib import contextmanager
base=Path('/data')
source=Path('/input')
engine='qwen4-35b-a3b-multi'
old='qwen4-35b-a3b-fp8-tp4-dflash2-256k'
assert not (base/'profiles.json').exists()
base.mkdir(exist_ok=True)
shutil.copyfile(source/'original.json',base/'profiles.json')
shutil.copyfile(source/'workbench.sqlite',base/'workbench.sqlite')
db=sqlite3.connect(base/'workbench.sqlite')
def settings():
    return json.loads(db.execute("select value from records where kind='settings' and id='main'").fetchone()[0])
def personal():
    return db.execute("select id,value from records where kind='template' order by id").fetchall()
original=personal()
s=settings()
s.update(autoStart=False,modelRoot='/data/models',cacheRoot='/data/cache')
db.execute("update records set value=? where kind='settings' and id='main'",(json.dumps(s),))
db.commit()
db.close()
env=dict(os.environ, SM75_SINGLE_CONTAINER='1',SM75_CONSOLE_ROOT='/data',SM75_DEFAULT_PROFILE=old,
         MODEL='/root/.cache/modelscope/hub/models/Qwen/Qwen4-35B-A3B-FP8',
         SERVED_MODEL_NAME='Qwen4-35B-A3B-FP8',SM75_CONSOLE_HOST='127.0.0.1',SM75_CONSOLE_PORT='1615')
url='http://127.0.0.1:1615'
def req(path,data=None,ok=200):
    key=(base/'key').read_text().strip()
    q=urllib.request.Request(url+path,data=None if data is None else json.dumps(data).encode(),
        headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    try:
        resp=urllib.request.urlopen(q,timeout=12)
    except urllib.error.HTTPError as e:
        if ok==200:raise RuntimeError((path,e.code,e.read(160)))
        return e.code
    assert ok==resp.status
    if path.startswith('/console-api/'):return json.load(resp)
    return resp
@contextmanager
def run():
    log=Path('/tmp/workbench-test.log').open('w')
    proc=subprocess.Popen(['node','/opt/sm75-workbench/console/server.mjs'],stdout=log,stderr=log,env=env)
    try:
        for _ in range(65):
            assert proc.poll() is None
            try:
                if req('/console-api/session')['authenticated']:break
            except (OSError,FileNotFoundError): pass
            time.sleep(.3)
        else: raise RuntimeError('console timeout')
        yield
    finally:
        if proc.poll() is None:proc.terminate()
        try:proc.wait(timeout=12)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()
        log.close()
def api(p,*a):
    return req('/console-api/'+p,*a)
with run():
    rows=api('profiles')
    assert len(rows)==4 and len({p['id'] for p in rows})==4
    assert api('settings')['defaultProfile']==engine
    assert not api('settings')['autoStart']
    assert api('settings')['runtimeEnvironment']['state']=='applied'
    assert len(api('templates')['personal'])==len(original)
    assert len(api('templates')['recommended'])==4
    assert len(api('card-templates'))==14
    assert b'scenarioCards' in req('/console-ui').read()
    for path in ['/card-ui.js','/card-rules.mjs','/app.js']:
        assert 'javascript' in req(path).headers['Content-Type']
    assert b'rc-grid' in req('/style.css').read()
    for p in json.loads((source/'original.json').read_bytes()):
        preview=api('profiles/'+p['id']+'/preview')['args']
        assert preview.count('--port')==1
        assert preview[1]==p['args'][0]
        for k in ('--kv-cache-dtype','--max-num-seqs','--max-model-len','--speculative-config'):
            assert preview[preview.index(k)+1]==p['args'][p['args'].index(k)+1]
    q=next(x for x in rows if x['id']==engine)
    assert q['args'][q['args'].index('--max-num-seqs')+1]=='4'
    save=json.loads(Path('/input/nv.json').read_bytes())
    r=api('profiles',save)
    assert len(r)==4 and next(x for x in r if x['id']==engine)['format']=='nvfp4'
    bad=json.loads(json.dumps(save))
    bad['args'][bad['args'].index('--decode-context-parallel-size')+1]='1'
    assert req('/console-api/profiles',bad,400)>=400
    assert api('profiles/'+old+'/preview')['args'][1]==q['args'][0]
    assert api('runtime')['profile'] is None
    print('HTTP initial import / 4 cards / 14 legacy previews / staged save / rejecting conflict OK')
with run():
    rows=api('profiles')
    assert len(rows)==4
    assert next(x for x in rows if x['id']==engine)['format']=='nvfp4'
    assert api('profiles/'+old+'/preview')['args'][1]==q['args'][0]
    assert api('settings')['defaultProfile']==engine
    assert api('profiles/'+engine+'/default',{})['autoStart']
    assert api('profiles',q)
    assert api('settings',{'autoStart':False})['autoStart']==False
    assert api('profiles/'+engine+'/preview')['args'][1]==q['args'][0]
db=sqlite3.connect(base/'workbench.sqlite')
assert personal()==original
assert db.execute('pragma integrity_check').fetchone()==('ok',)
print('Second boot / preserved next choice / pinned default / personal templates / sqlite OK')

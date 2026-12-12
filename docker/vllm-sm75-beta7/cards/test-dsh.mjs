// Run only against a disposable loopback DSH console with a new test data volume.
// node test-dsh.mjs <chromium> <path-to-disposable-token> [screenshot]
import fs from 'node:fs';
import path from 'node:path';
import {tmpdir} from 'node:os';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import assert from 'node:assert/strict';

const origin='http://127.0.0.1:19615';
const credential=fs.readFileSync(process.argv[3],'utf8').trim();
const profile=fs.mkdtempSync(path.join(tmpdir(),'sm75-sidebar-'));
const browser=spawn(process.argv[2],[
  '--headless','--no-first-run','--no-default-browser-check','--disable-background-networking',
  '--disable-sync','--disable-extensions','--disable-gpu','--user-data-dir='+profile,
  '--remote-debugging-port=0','--remote-debugging-address=127.0.0.1','about:blank',
], {windowsHide:true,stdio:'ignore'});
let ws, seq=0, navigations=0, created=0;
const pending=new Map(), errors=[];
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
function call(method,params={}) {
  return new Promise((resolve,reject)=>{
    const id=++seq;
    const timeout=setTimeout(()=>{pending.delete(id);reject(Error('Browser timeout: '+method));},10000);
    pending.set(id,m=>{
      clearTimeout(timeout);
      if(m.error)reject(Error('Browser error: '+method));
      else resolve(m.result);
    });
    ws.send(JSON.stringify({id,method,params}));
  });
}
async function evaluate(expression) {
  const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
  return r.result?.value;
}
async function waitFor(expression, label, seconds=30) {
  const end=Date.now()+seconds*1000;
  while(Date.now()<end){
    if(errors.length)throw Error(errors[0]);
    if(await evaluate(expression))return;
    await delay(180);
  }
  throw Error('Page timeout: '+label);
}
async function click(selector) {
  const query='document.querySelector('+JSON.stringify(selector)+')';
  await waitFor(query+'?.getClientRects().length',selector,5);
  await evaluate(query+'.click()');
}
const ready=`window.__SM75_WORKBENCH__?.ready &&
  document.querySelector('#harnessState')?.hidden &&
  document.querySelector('#authPending')?.hidden &&
  document.querySelector('[data-sidebar-list-area]') &&
  document.querySelector('.sm75-new-session')?.getClientRects().length>0`;
try {
  const file=path.join(profile,'DevToolsActivePort');
  for(let i=0;i<100 && !fs.existsSync(file);i++)await delay(100);
  const port=Number(fs.readFileSync(file,'utf8').split('\n')[0]);
  const tabs=await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
  ws=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);
  await once(ws,'open');
  ws.onmessage=e=>{
    const m=JSON.parse(e.data), p=m.params||{};
    if(m.id){pending.get(m.id)?.(m);pending.delete(m.id);return;}
    if(m.method==='Runtime.exceptionThrown')errors.push(p.exceptionDetails.exception?.description?.split('\n')[0]||'browser error');
    if(m.method==='Network.responseReceived' && p.response.url.startsWith(origin+'/')){
      const u=new URL(p.response.url);
      if(p.type==='Document' && u.pathname==='/')++navigations;
      if(u.pathname==='/api/session/create' && p.response.status===200)++created;
      if(p.response.status>=400)errors.push(p.response.status+' '+u.pathname);
    }
  };
  for(const domain of ['Runtime','Page','Network'])await call(domain+'.enable');
  await call('Emulation.setDeviceMetricsOverride',{width:1440,height:1000,deviceScaleFactor:1,mobile:false});
  await call('Page.navigate',{url:origin+'/?page=harness'});
  await waitFor("!!document.querySelector('#signin') && !document.querySelector('#signin').disabled && document.querySelector('#token').getClientRects().length", 'test login');
  assert.equal(await evaluate('location.origin'),origin);
  await evaluate("document.querySelector('#token').value="+JSON.stringify(credential)+";document.querySelector('#signin').click();void 0");
  await waitFor(ready,'native workbench');
  await evaluate("Array.from(document.querySelectorAll('button')).find(el=>el.textContent.trim()==='继续')?.click()");
  await delay(800);
  const count=created;
  await click('.sm75-new-session');
  await waitFor("Array.from(document.querySelectorAll('textarea,[contenteditable=true]')).some(el=>el.getClientRects().length>0)",'chat input');
  for(let i=0;i<40 && created===count;i++)await delay(150);
  assert.ok(created>count,'New session must complete');
  await click('[data-page=profiles]');
  await waitFor("document.querySelectorAll('#scenarioCards [data-card]').length===4 && !document.querySelector('#profiles').hidden",'4 cards');
  await click('[data-page=harness]');
  await waitFor(ready,'return to workbench');
  await delay(650);
  assert.equal(await evaluate("Array.from(document.querySelectorAll('[role=alert]')).filter(el=>el.getClientRects().length && el.innerText.trim()).length"),0);
  if(process.argv[4]){
    const screen=await call('Page.captureScreenshot',{format:'png'});
    fs.writeFileSync(process.argv[4],Buffer.from(screen.data,'base64'));
  }
  await call('Page.reload',{ignoreCache:false});
  await delay(1100);
  await waitFor(ready,'refresh');
  assert.equal(navigations,2);
  assert.deepEqual(errors,[]);
  console.log('PASS real sign-in, workspace sidebar, new session, input, four cards, return and refresh');
  if(process.env.SM75_TEST_TOOLBAR==='1') {
    const {checkToolbar}=await import('../../v0.1.7/metrics/test-workbench.mjs');
    await checkToolbar({call,evaluate,delay,waitFor,click});
  }
}finally{
  if(ws?.readyState===1){ws.send(JSON.stringify({id:9999,method:'Browser.close'}));ws.close();}
  await delay(500);
  if(browser.exitCode===null)browser.kill();
  await delay(550);
  fs.rmSync(profile,{recursive:true,force:true,maxRetries:5,retryDelay:500});
}

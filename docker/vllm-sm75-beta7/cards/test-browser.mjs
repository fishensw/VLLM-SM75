// Chromium smoke test of the installed custom editor with an in-memory API.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {spawn} from 'node:child_process';
import assert from 'node:assert/strict';
import {once} from 'node:events';
const folder=path.resolve(process.argv[2]);
const {readTemplates,readyTemplates}=await import(pathToFileURL(path.join(folder,'card-store.mjs')));
const state=JSON.stringify({base:readTemplates(),cards:readyTemplates()});
const page=`<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="/style.css">
<style>body{display:block;overflow:auto;height:auto;padding:20px;box-sizing:border-box} #profiles{display:block;max-width:1300px;margin:0 auto}</style>
<section id="profiles"><div id="scenarioCards"></div></section>
<div id="result"></div>
<script type="module">
import {mountCards} from './card-ui.js';
const {cards,base}=await (await fetch('/api')).json();
const doc=document;
const output=document.getElementById('result');
window.confirm=()=>true;
const api=async (url,p)=>{
  if(url.endsWith('card-templates'))return base;
  if(url.endsWith('/profiles')){cards[cards.findIndex(c=>c.id===p.id)]=structuredClone(p);return cards;}
  throw Error(url);
};
const settings={defaultProfile:cards[1].id,autoStart:true};
const reload=()=>ui.sync(cards,[],settings);
const ui=mountCards(document,{api,reload,notify:t=>output.textContent=t,guard:async()=>true,canRestart:()=>true});
const tick=()=>new Promise(resolve=>setTimeout(resolve,35));
function check(ok,detail){if(!ok)throw Error(detail);}
const $=s=>document.querySelector(s);
const set=(field,v)=>{const el=$('[data-field="'+field+'"]');el.value=v;el.dispatchEvent(new Event('change',{bubbles:true}));};
const button=k=>$('[data-do="'+k+'"]');
try{
  await reload();
  ui.runtime({profile:cards[1].id,runningProfile:cards[1],phase:'ready',kvPoolTokens:385902,maxModelLen:262144});
  check(document.querySelectorAll('[data-card]').length===4,'card count');
  const press=n=>$('[data-do="seq"][data-seqs="'+n+'"]').click();
  const seq=()=>$('[data-field="seqs"]');
  const type=n=>{
    const el=seq();
    el.focus();el.value=String(n);
    el.dispatchEvent(new Event('input',{bubbles:true}));
    check(document.activeElement===el,'numeric focus');
  };
  for(const card of cards.filter(p=>p.id.endsWith('-long'))){
    $('[data-card="'+card.id+'"]').click();await tick();
    check(seq().value==='1'&&seq().getBoundingClientRect().width>35,'editable long default');
    press(2);check(seq().value==='2','quick pick');
    if(card.id.startsWith('qwen4-'))check($('.rc-compare').innerText.includes('942,080'),'two-way context');
    type(4);check(seq().value==='4','manual four');
    if(card.id.startsWith('qwen4-'))check($('[data-field="contextMode"] option[value="streaming"]'),'streaming mode');
    type(0);check(button('save').disabled&&button('apply').disabled,'zero rejected');
    type(2.5);check(button('save').disabled,'fraction rejected');
    type(3);check(!button('save').disabled&&!$('.rc-compare').innerText.includes('436,480'),'custom three');
    button('save').click();await tick();
    const p=cards.find(x=>x.id===card.id);
    check(p.args[p.args.indexOf('--max-num-seqs')+1]==='3'&&seq().value==='3','persist custom');
    $('[data-do="restore"][data-key="seqs"]').click();
    check(seq().value==='1','restore single');
    button('save').click();await tick();
  }
  $('[data-card="qwen4-35b-a3b-multi"]').click();await tick();
  check($('[data-live]').innerText.includes('385,902'),'FP8 running pool');
  set('weight','nvfp4');check(!button('save').disabled,'weight');
  check(!$('.rc-compare').innerText.includes('385,902'),'stale pool');
  check($('.rc-compare').innerText.includes('436,480'),'capacity preview');
  set('contextMode','streaming');
  check($('.rc-compare').innerText.includes('5376'),'batch preview');
  button('save').click(); await tick();
  check(cards[1].format==='nvfp4','save');
  set('method','mtp');check($('.rc-compare').innerText.includes('MTP'),'mtp');
  button('cancel').click();
  $('[data-card="qwen38-27b-multi"]').click();await tick();
  set('method','dspark');check($('.rc-compare').innerText.includes('196,608'),'dspark');
  button('cancel').click();$('[data-card="qwen4-35b-a3b-multi"]').click();await tick();
  $('.rc-adv').open=true;
  check($('[data-field="powerMode"]').value==='pstate'&&$('[data-field="powerIdle"]').value==='1','pstate controls');
  const pIdle=$('[data-field="powerIdle"]');pIdle.focus();pIdle.value='15';pIdle.dispatchEvent(new Event('input',{bubbles:true}));
  button('save').click();await tick();
  check(cards[1].power.idleSeconds===15,'save pstate idle');
  $('[data-do="restore"][data-key="powerIdle"]').click();await tick();
  button('save').click();await tick();
  check(cards[1].power.idleSeconds===1,'restore pstate idle');
  set('cache','lmcache');
  check($('[data-field="method"]').value==='none','lmcache');
  set('cache','native');check($('[data-field="method"]').value==='dflash','restore');
  button('cancel').click();$('.rc-adv').open=false;
  check($('#scenarioCards').scrollWidth <= $('#scenarioCards').clientWidth+2,'overflow');
  output.textContent='';document.body.dataset.smoke='passed';
}catch(e){document.body.dataset.smoke='failed';output.textContent=e.message;}
</script>`;
const app=http.createServer((req,res)=>{
    const name=req.url.split('?')[0];
    if(name==='/'){const width=Number(new URL(req.url,'http://localhost').searchParams.get('w'));res.setHeader('Content-Type','text/html; charset=UTF-8');res.end(page.replace('body{display:', 'body{width:'+width+'px;min-width:0;display:'));return;}
    if(name==='/api'){res.setHeader('Content-Type','application/json');res.end(state);return;}
    if(!/^\/[a-z0-9-]+\.(m?js|css)$/.test(name)){res.writeHead(404);res.end();return;}
    res.setHeader('Content-Type',name.endsWith('css')?'text/css':'text/javascript');
    res.end(fs.readFileSync(path.join(folder,'public',name.slice(1))));
});
app.listen(0,'127.0.0.1');await once(app,'listening');
try{
  for(const width of [1340,430]){
    const dest=fs.mkdtempSync(path.join(path.dirname(folder),'check-chrome-'));
    const args=['--headless','--disable-background-networking','--no-first-run','--no-default-browser-check',
      '--disable-sync','--disable-extensions','--disable-dev-shm-usage','--disable-gpu','--user-data-dir='+dest,
      '--window-size='+width+',1080','--virtual-time-budget=3500','--dump-dom',
      '--screenshot='+path.resolve(path.dirname(folder),'ui-'+width+'.png'),'http://127.0.0.1:'+app.address().port+'/?w='+width];
    const tool=spawn(process.argv[3],args,{windowsHide:true,stdio:['ignore','pipe','pipe']});
    let html='',log='';tool.stdout.on('data',x=>html+=x);tool.stderr.on('data',x=>log+=x);
    const [status]=await once(tool,'close');
    const scratch=fs.realpathSync(dest);
    assert.equal(path.dirname(scratch),fs.realpathSync(path.dirname(folder)));
    assert.match(path.basename(scratch),/^check-chrome-[A-Za-z0-9]+$/);
    fs.rmSync(scratch,{recursive:true,force:true,maxRetries:3,retryDelay:500});
    if(status!==0 || !html.includes('data-smoke="passed"')) console.error(status,html.match(/<div id="result">(.*?)<\/div>/)?.[1],log.slice(-350));
    assert.match(html.slice(0,600), /data-smoke="passed"/);
    console.log(width,'px browser controls and layout OK');
  }
}finally{app.close();}

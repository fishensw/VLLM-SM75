// Optional integration suite for the disposable, GPU-free test-dsh.mjs instance.
// A non-empty DSH session is needed before the native view tabs are mounted.
import assert from 'node:assert/strict';
import fs from 'node:fs';

export async function checkToolbar({call, evaluate, delay, waitFor, click}) {
  for(let j=0;j<6;j++){
    await delay(400);
    const closed=await evaluate(`(()=>{const b=Array.from(document.querySelectorAll('[role=dialog] button,dialog button')).find(el=>el.textContent.trim()==='继续'&&el.getClientRects().length);if(b)b.click();return !!b})()`);
    if(closed){await delay(600);break;}
  }

  await evaluate(`Array.from(document.querySelectorAll('textarea,[contenteditable=true]')).find(el=>el.getClientRects().length).focus()`);
  await call('Input.insertText',{text:'工作台界面检查'});
  await delay(240);
  for(const type of ['keyDown','keyUp'])await call('Input.dispatchKeyEvent',{type,key:'Enter',code:'Enter',windowsVirtualKeyCode:13,nativeVirtualKeyCode:13});
  await delay(1800);
  await waitFor("document.querySelectorAll('#workspaceToolbar [role=tab]').length>=2","两个原生标签");
  for(const [width,scale] of [[1920,1],[1440,1],[1331,1],[1280,1.18],[1100,1],[900,1]]){
    await call('Emulation.setDeviceMetricsOverride',{width,height:900,deviceScaleFactor:1,mobile:false});
    await evaluate("document.documentElement.style.setProperty('--ui-fs','"+scale+"')");
    await delay(520);
    const result=await evaluate(`(()=>{
      const all=Array.from(document.querySelectorAll('#workspaceToolbar [data-conversation-tabs] [role=tab]'));
      const [a,b]=all.map(el=>el.getBoundingClientRect()), toolbar=document.getElementById('workspaceToolbar').getBoundingClientRect();
      const header=document.getElementById('appHeader');
      const corner=document.querySelector('[data-conversation-header-corner]').getBoundingClientRect();
      return {tabs:all.map(el=>el.innerText),gap:b.left-a.right,titleGap:a.left-corner.right, fits:b.right<=toolbar.right && header.clientWidth>=header.scrollWidth-1, stacked:header.dataset.stacked};
    })()`);
    assert(result.tabs.includes('对话') && result.tabs.includes('轨迹'));
    console.log('layout',width,'scale',scale,'gap',result.gap);
    assert(result.gap>0 && result.titleGap>=0 && result.fits);
    if(width===1331 && process.argv[4]){
      const screen=await call('Page.captureScreenshot',{format:'png',clip:{x:0,y:0,width:1331,height:88,scale:1}});
      fs.writeFileSync(process.argv[4],Buffer.from(screen.data,'base64'));
    }
  }
  await call('Emulation.setDeviceMetricsOverride',{width:1440,height:900,deviceScaleFactor:1,mobile:false});
  for(const index of [1,0]){
    await evaluate("document.querySelectorAll('#workspaceToolbar [role=tab]')["+index+"].click()");
    await waitFor("document.querySelectorAll('#workspaceToolbar [role=tab]')["+index+"].getAttribute('aria-selected')==='true'","switch tab");
  }

  // The disposable console has no model. Replay streaming counters, never model text.
  await evaluate(`(()=>{
    const fetchOld=window.fetch.bind(window);
    const asJSON=x=>new Response(JSON.stringify(x),{headers:{'Content-Type':'application/json'}});
    let req=0;
    window.fetch=(url,opts)=>{
      const p=new URL(url,location.href).pathname;
      if(p==='/console-api/live-summary')return Promise.resolve(asJSON({running:true,fresh:true,
        sampledAt:Date.now(),rateVersion:2,prefill:1357,decode:186,cacheHit:34.4,kv:6.3}));
      if(p.endsWith('/models') && p.includes('/profiles/'))
        return Promise.resolve(asJSON({data:[{id:"test-model"}]}));
      if(p.endsWith('/chat') && p.includes('/profiles/')){
        const i=++req;
        const prompt=i===1?3521:3526;
        const details=i>2?{}:{prompt_tokens_details:{cached_tokens:i===1?0:3200}};
        return Promise.resolve(new Response(new ReadableStream({
          start(controller){
            const send=obj=>controller.enqueue(new TextEncoder().encode("data: "+JSON.stringify(obj)+"\\n\\n"));
            const usage=(n)=>({prompt_tokens:prompt,completion_tokens:n,...details});
            setTimeout(()=>send({choices:[{delta:{content:'校验'}}],usage:usage(1)}),170);
            setTimeout(()=>send({choices:[{delta:{content:'完成'}}],usage:usage(38)}),430);
            setTimeout(()=>{send({choices:[],usage:{prompt_tokens:prompt,completion_tokens:72}});controller.close()},900);
          }}),{headers:{"Content-Type":"text/event-stream"}}));
      }
      return fetchOld(url,opts);
    };
    document.dispatchEvent(new Event('visibilitychange'));
  })()`);
  await click('#nav [data-page=chat]');
  await waitFor("document.querySelector('#model')?.value==='test-model' && !document.querySelector('#sendChat').disabled", 'test chat');
  const readings=async()=>evaluate(`(()=>{
    const shadow=document.getElementById('liveSummary').shadowRoot;
    return {header:['prefill','decode','cacheHit'].map(key=>{
      const el=shadow.querySelector('[data-metric="'+key+'"]');
      return [el.querySelector('b').textContent,el.title];
    }),foot:document.getElementById('chatStats').innerText};
  })()`);
  for(const [idx,hit] of ['0','90.8','—'].entries()){
    await evaluate("document.getElementById('prompt').value='统计验证';document.getElementById('chatForm').requestSubmit();void 0");
    await delay(620);
    const during=await readings();
    if(idx<2)assert(during.header.slice(0,2).every(([n])=>n!=='—' && n!=='0' && !/[kKmM]/.test(n)),JSON.stringify(during));
    await waitFor("document.getElementById('chatStats').dataset.phase==='已完成'","SSE completion");
    const result=await readings();
    console.log('cache',idx,result.header[2][0]);
    assert.equal(result.header[2][0],hit);
    assert(!/llm[ _-]*test|口径/i.test(JSON.stringify(result.header)));
    assert(result.foot.includes('缓存命中 '+hit));
    if(idx===1)assert(result.foot.includes('3200 / 3526'));
  }
  await click('#nav [data-page=profiles]');
  const select=async (key,val)=>evaluate(`(()=>{const el=document.querySelector('#scenarioCards [data-field="${key}"]');el.value='${val}';el.dispatchEvent(new Event('change',{bubbles:true}))})()`);
  await click('[data-card="qwen4-35b-a3b-long"]');
  const preview=async()=>evaluate("document.querySelector('.rc-compare').innerText");
  assert((await preview()).includes('1,048,576'),await preview());
  await click('[data-do="seq"][data-seqs="2"]');
  assert((await preview()).includes('942,080'),await preview());
  await click('[data-do="seq"][data-seqs="4"]');
  assert((await preview()).includes('436,480'),await preview());
  await click('[data-do="cancel"]');
  await click('[data-card="qwen4-35b-a3b-multi"]');
  await select('weight','nvfp4');
  assert((await preview()).includes('436,480'),await preview());
  await select('contextMode','streaming');
  assert((await preview()).includes('418,560'),await preview());
  await select('seqs','2');
  assert((await preview()).includes('942,080'),await preview());
  await click('[data-do=cancel]');
  console.log('KV UI 1/2/4 OK');

  console.log('PASS tab clicks, SSE fixture and per-scene capacity previews');
}

// Test the installed UI module, with its actual browser import graph.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import vm from 'node:vm';
import {pathToFileURL, fileURLToPath} from 'node:url';
const consoleRoot=path.resolve(process.argv[2]);
const src=path.resolve(consoleRoot,'public');
const {mountCards, choose, makeDraft, materialize, referenceWindow, nativeLimit}=await import(pathToFileURL(path.join(src,'card-ui.js')));
const {CARDS,resolveCard,identify,selectionOf,formatSm75RtPreview,ensureSm75Optimizations}=await import(pathToFileURL(path.join(src,'card-rules.mjs')));
const {Store}=await import(pathToFileURL(path.join(consoleRoot,'store.mjs')));
const {migrateCards, getRuntime, chooseDefault, syncBootPin, getPin, TEMPLATE_VERSION}=await import(pathToFileURL(path.join(consoleRoot,'card-store.mjs')));
const {buildSm75RtLaunchPlan, validateDualEngineProfile, apiKeyHashHeader, startSm75RtEngine, tagBenchmarkMetadata}=await import(pathToFileURL(path.join(consoleRoot,'dual_engine_adapter.mjs')));
const {mountApiAccess}=await import(pathToFileURL(path.join(src,'api-access-ui.js')));
const {inferenceProfile}=await import(pathToFileURL(path.join(consoleRoot,'inference-profiles.mjs')));
const {Attachments}=await import(pathToFileURL(path.join(consoleRoot,'attachments.mjs')));
const {readHardware}=await import(pathToFileURL(path.join(consoleRoot,'hardware.mjs')));
const FORBIDDEN_UI_COPY=['Pure-Rust','纯 Rust','Pure-RT','Rust + AOT CUDA','SM75 全栈性能优化已默认开启','C-107','v0.2.2.0','v0.2.0.0','v0.2.1-beta3','v0.2.1-beta4'];
const isPanelCollapsed=(html)=>/class="[^"]*\brc-panel\b[^"]*"[^>]*\bhidden\b/.test(html);
const isPanelOpen=(html)=>{const m=html.match(/<div\b[^>]*class="[^"]*\brc-panel\b[^"]*"[^>]*>/);return !!m && !/\bhidden\b/.test(m[0]);};
const dir=process.argv[3] ?? fileURLToPath(new URL('../profiles/',import.meta.url));
const templates=fs.readdirSync(dir).filter(f=>f.endsWith('.json')).map(f=>{
  const p=JSON.parse(fs.readFileSync(path.join(dir,f)));
  p.args=p.args.map(a=>a.replaceAll('${MODEL}',p.defaultModel).replaceAll('${DRAFT_MODEL}',p.defaultDraftModel||''));
  return p;
});
const base=CARDS.map(c=>resolveCard(templates,c.id));
assert.equal(templates.length,16);
for(const p of templates){
  const card=CARDS.find(c=>c.id===identify(p)),s=makeDraft(templates,card,p);
  const x=materialize(templates,card,p,s);
  assert.deepEqual(selectionOf(x),selectionOf(p), p.id);
}
const c=CARDS[1], f=base[1];
for (const [count,ref] of [[1,'1,048,576'],[2,'942,080'],[4,'436,480']]) {
  const data=resolveCard(templates,CARDS[count===1?0:1].id,{weight:'nvfp4',kv:'nvfp4',seqs:count});
  assert.equal(nativeLimit(data),1048576);
  assert(referenceWindow(data,templates).includes(ref));
  assert.equal(referenceWindow(data,templates,[{path:data.args[0],context:{maxModelLen:65536}}]),'');
  data.args[data.args.indexOf('--gpu-memory-utilization')+1]='0.80';
  assert.equal(referenceWindow(data,templates),'');
}
const defaultQ4MultiNv=resolveCard(templates,CARDS[1].id,{weight:'nvfp4',seqs:4});
assert.equal(selectionOf(defaultQ4MultiNv).kv,'fp8');
assert(referenceWindow(defaultQ4MultiNv,templates).includes('240,640'));
for (const card of CARDS) {
  const orig=base.find(p=>p.id===card.id);
  let edit=makeDraft(templates,card,orig);
  const next=()=>materialize(templates,card,orig,edit);
  edit=choose(edit,'context','65536');
  edit=choose(edit,'seqs','3');
  assert.equal(edit.manual.context,undefined);
  const custom=next();
  assert.equal(selectionOf(custom).seqs,3);
  assert.equal(referenceWindow(custom,templates),'');
  edit=makeDraft(templates,card,JSON.parse(JSON.stringify(custom)));
  assert.equal(selectionOf(next()).seqs,3);
  edit=choose(edit,'seqs',card.defaults.seqs);
  assert.equal(selectionOf(next()).context,65536);
}
const manual=choose(makeDraft(templates,c,f),'context','262144');
const changed=choose(manual,'weight','nvfp4');
assert.equal(selectionOf(materialize(templates,c,f,changed)).context,-1);
assert.equal(choose(changed,'weight','fp8').manual.context,'262144');
let state=makeDraft(templates,c,f);
const build=()=>materialize(templates,c,f,state);
const pick=(k,v)=>state=choose(state,k,v);
pick('weight','nvfp4');
assert.deepEqual([selectionOf(build()).batch,selectionOf(build()).threshold],[5120,1920]);
pick('batch','4832');pick('seqs','2');pick('kv','fp8');
assert.equal(selectionOf(build()).batch,4832);
pick('method','mtp');
assert.equal(selectionOf(build()).draftModel,undefined);
assert.equal(selectionOf(build()).draftTokens,4);
pick('method','dflash');pick('draftTokens','6');pick('method','none');assert(!build().args.includes('--speculative-config'));
pick('method','dflash');assert.equal(selectionOf(build()).draftTokens,6);
pick('kv','nvfp4');assert.equal(selectionOf(build()).kv,'nvfp4');assert.equal(selectionOf(build()).draftTokens,6);
pick('draftTokens',undefined);
assert.equal(selectionOf(build()).draftTokens,7);
pick('cache','lmcache');assert.throws(()=>build(),/LMCache/);
pick('cache','native');assert.equal(selectionOf(build()).kv,'nvfp4');
pick('extra','["--seed","42"]');assert.equal(build().args.at(-1),'42');
// MoE top-k & strictly coupled read-only token_alpha norm calibration (k=4 speed / k=16 quality)
pick('expertsPerTok','4');
const k4p = build();
assert.equal(JSON.parse(k4p.args[k4p.args.indexOf('--hf-overrides')+1]).text_config.num_experts_per_tok, 4);
assert.equal(JSON.parse(k4p.env.VLLM_SM75_OVERRIDES).moe_topk_calibration, 'token_alpha');
assert.equal(JSON.parse(k4p.env.VLLM_SM75_OVERRIDES).moe_alpha_max, undefined);
pick('expertsPerTok','16');
const k16p = build();
assert.equal(JSON.parse(k16p.args[k16p.args.indexOf('--hf-overrides')+1]).text_config.num_experts_per_tok, 16);
assert.equal(JSON.parse(k16p.env.VLLM_SM75_OVERRIDES).moe_topk_calibration, 'token_alpha');
assert.equal(JSON.parse(k16p.env.VLLM_SM75_OVERRIDES).moe_alpha_max, 2);
pick('expertsPerTok','33');
assert.throws(()=>build(),/1–32/);
pick('expertsPerTok',undefined);
assert(!build().args.includes('--hf-overrides'));
assert(!build().env.VLLM_SM75_OVERRIDES);
// pstated power controls: persist, validate and restore recommended values.
pick('powerIdle','5');pick('powerConfirm','30');pick('powerUtil','10');pick('powerPoll','3');pick('powerGpus','0,1,2,3');
assert.deepEqual([build().power.idleSeconds,build().power.confirm,build().power.util,build().power.poll],[5,30,10,3]);
const again=makeDraft(templates,c,build());
assert.deepEqual(JSON.parse(JSON.stringify(again)),JSON.parse(JSON.stringify(state)));
assert.equal(selectionOf(materialize(templates,c,build(),again)).batch,4832);
assert.equal(materialize(templates,c,build(),again).power.idleSeconds,5);
const badPower=choose(choose(again,'powerLow','0'),'powerHigh','0');
assert.throws(()=>materialize(templates,c,build(),badPower));
const restoredPower=choose(again,'powerIdle',undefined);
assert.equal(materialize(templates,c,build(),restoredPower).power.idleSeconds,1);
const sleepDraft=choose(choose(makeDraft(templates,c,f),'powerMode','sleep'),'sleepIdle','45');
const sleepProfile=materialize(templates,c,f,sleepDraft);
assert.equal(sleepProfile.power.mode,'sleep');
assert.equal(sleepProfile.args[sleepProfile.args.indexOf('--auto-sleep-idle-timeout')+1],'2700');
const h=CARDS[3],orig=base[3];
let draft=makeDraft(templates,h,orig);
const other=()=>selectionOf(materialize(templates,h,orig,draft));
draft=choose(draft,'method','dspark');assert.equal(other().context,-1);assert.equal(other().draftTokens,7);
draft=choose(draft,'method','mtp');assert.equal(other().draftTokens,3);
assert.equal(other().context,-1);
assert.equal(JSON.parse(materialize(templates,h,orig,draft).args[materialize(templates,h,orig,draft).args.indexOf('--speculative-config')+1]).method,'qwen3_5_mtp');
const handlers={}, live={}, calls=[];
const root={addEventListener(event,handler){handlers[event]=handler;},querySelectorAll(){return [];},
  querySelector(selector){return selector==='[data-live]'?live:{open:false};}};
const api=async(url,data)=>{
  if(!data)return templates;
  calls.push(url);
  if(url==='/console-api/profiles')base[base.findIndex(p=>p.id===data.id)]=data;
};
const doc={getElementById(){return root;}};
const settings={defaultProfile:f.id,autoStart:true};
const ui=mountCards(doc,{api,notify(){},guard:async()=>true,canRestart:()=>true,reload:async()=>ui.sync(base,[],settings)});
const action=async(doIt,extra={})=>handlers.click({target:{closest:()=>({dataset:{do:doIt,...extra}})}});
const change=(field,value)=>handlers.change({target:{dataset:{field},value}});
globalThis.confirm=()=>true;
await ui.sync(base,[],settings);
assert(!root.innerHTML.includes('data-field="moeCalib"'));
for (const banned of FORBIDDEN_UI_COPY) {
  assert(!root.innerHTML.includes(banned), 'collapsed card UI must not contain forbidden copy: ' + banned);
}
// C-303: 6 <article class="rc-card..." data-card="..."> cards with card-apply + card-edit, zero inputs/selects on face, and .rc-panel default collapsed!
assert.equal((root.innerHTML.match(/<article\b[^>]*class="[^"]*\brc-card\b[^"]*"[^>]*\bdata-card=/g)||[]).length,6,'expected 6 <article class="rc-card"> scenario cards');
const collapsedPanelIdx=root.innerHTML.indexOf('<div class="rc-panel');
assert(collapsedPanelIdx>0,'expected .rc-panel container');
assert(isPanelCollapsed(root.innerHTML),'.rc-panel must be collapsed (hidden) on initial ui.sync');
const initialCardFace=root.innerHTML.slice(0,collapsedPanelIdx);
assert.equal((initialCardFace.match(/data-do="card-apply"/g)||[]).length,6,'each scenario card must contain data-do="card-apply"');
assert.equal((initialCardFace.match(/data-do="card-edit"/g)||[]).length,6,'each scenario card must contain data-do="card-edit"');
assert(!initialCardFace.includes('<input'),'card face must contain zero <input>');
assert(!initialCardFace.includes('<select'),'card face must contain zero <select>');
// Clicking card-apply directly triggers /console-api/profiles/:id/apply without opening the editor.
await action('card-apply',{cardId:CARDS[0].id});
assert.equal(calls.at(-1),'/console-api/profiles/'+encodeURIComponent(CARDS[0].id)+'/apply','card-apply must call /console-api/profiles/:id/apply directly');
assert(isPanelCollapsed(root.innerHTML),'card-apply must not open .rc-panel editor');
calls.length=0;
// Clicking card-edit opens .rc-panel (removes hidden) and reveals parameter editors; panel-close collapses it again; background sync keeps open editor open!
await action('card-edit',{cardId:CARDS[1].id});
assert(isPanelOpen(root.innerHTML),'card-edit must open .rc-panel (remove hidden)');
assert(root.innerHTML.includes('data-do="panel-close"'),'opened .rc-panel must expose data-do="panel-close"');
for (const mmField of ['maxImagesMode','maxImagesPerPrompt','maxVideosMode','videoFps','videoMaxFrames']) {
  assert(root.innerHTML.includes('data-field="'+mmField+'"'),'opened .rc-panel must reveal multimodal editor field '+mmField);
}
await ui.sync(base,[],settings);
assert(isPanelOpen(root.innerHTML),'background ui.sync must NOT collapse an open editor');
await action('panel-close');
assert(isPanelCollapsed(root.innerHTML),'panel-close must collapse .rc-panel');
await action('card-edit',{cardId:CARDS[1].id});
assert(isPanelOpen(root.innerHTML),'card-edit must reopen .rc-panel');
for (const banned of FORBIDDEN_UI_COPY) {
  assert(!root.innerHTML.includes(banned), 'opened card editor must not contain forbidden copy: ' + banned);
}
assert(root.innerHTML.includes('原生 8 专家（默认，无需范数校准）'));
assert(root.innerHTML.includes('rc-badge-ok">EP4<'));
ui.runtime({profile:f.id,phase:'ready',runningProfile:f,maxModelLen:262144,kvPoolTokens:393000});
assert.equal(root.innerHTML.match(/ data-card=/g).length,6);
const old=live.innerHTML;
assert(old.includes('393,000'));
change('weight','nvfp4');
assert(!live.innerHTML.includes('393,000'));
assert(root.innerHTML.includes('240,640'));
change('kv','nvfp4');
assert(root.innerHTML.includes('436,480'));
change('kv','fp8');
assert(root.innerHTML.includes('240,640'));
assert(!root.innerHTML.includes('value="streaming"'));
assert(root.innerHTML.includes('单步最大处理 token 数'));
await action('save');
assert.deepEqual(calls,['/console-api/profiles']);
assert.equal(base[1].format,'nvfp4');assert(!live.innerHTML.includes('393,000'));
ui.runtime({profile:f.id,phase:'ready',runningProfile:base[1],maxModelLen:401920,kvPoolTokens:1609024});
assert(live.innerHTML.includes('401,920') && live.innerHTML.includes('1,609,024'));
await action('pin');assert(calls.at(-1).endsWith('/default'));
await action('apply');assert(calls.at(-1).endsWith('/apply'));
await action('card-edit',{cardId:CARDS[0].id});
assert(isPanelOpen(root.innerHTML));
assert(root.innerHTML.includes('data-field="seqs"'));
assert(root.innerHTML.includes('data-seqs="4"'));
assert.equal(selectionOf(base[0]).seqs,1);
await action('seq',{seqs:'2'});
await action('save');
assert.equal(selectionOf(base[0]).seqs,2);
assert.equal(selectionOf(base[0]).kv,'fp8');
assert.equal(selectionOf(base[0]).threshold,2560);
await action('seq',{seqs:'4'});
assert(root.innerHTML.includes('240,640'));
await action('save');
assert.equal(selectionOf(base[0]).seqs,4);
assert.equal(selectionOf(base[0]).threshold,1920);
await action('restore',{key:'seqs'});
await action('save');
assert.equal(selectionOf(base[0]).seqs,1);
assert.equal(selectionOf(base[0]).threshold,0);
assert(!base[0].env.SM75_FOUR_WAY_PREFILL);
globalThis.confirm=()=>false;
change('cache','lmcache');
assert.equal(ui.dirty(),false);
// TP4 + EP4 default ON, opt-out toggle & switching TP4 -> TP8 keeps valid unified EP state
let epState = makeDraft(templates, c, f);
assert.equal(selectionOf(materialize(templates, c, f, epState)).ep, 4);
epState = choose(epState, 'ep', false);
const epOffOut = materialize(templates, c, f, epState);
assert.equal(selectionOf(epOffOut).ep, 1);
assert.ok(!epOffOut.args.includes('--enable-expert-parallel'));
const epOffRound = makeDraft(templates, c, epOffOut);
assert.equal(selectionOf(materialize(templates, c, epOffOut, epOffRound)).ep, 1);
let epOnState = choose(epOffRound, 'ep', true);
const epOut = materialize(templates, c, epOffOut, epOnState);
assert.equal(selectionOf(epOut).ep, 4);
assert.ok(epOut.args.includes('--enable-expert-parallel'));
const epRound = makeDraft(templates, c, epOut);
assert.equal(selectionOf(materialize(templates, c, epOut, epRound)).ep, 4);
const epToTp8 = choose(epRound, 'tp', '8');
const epToTp8Out = materialize(templates, c, epOut, epToTp8);
assert.equal(selectionOf(epToTp8Out).tp, 8);
assert.ok([4, 8].includes(selectionOf(epToTp8Out).ep));

// Personal template Store CRUD + UI edit / rename / apply / delete + SQLite speedtest history
const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'sm75-store-test-'));
try {
  const st = new Store(tmpRoot);
  try {
  const savedTpl = st.saveTemplate('我的 Qwen4 极速档', {...base[0], sourceCardId: CARDS[0].id});
  assert.equal(savedTpl.name, '我的 Qwen4 极速档');
  assert.equal(savedTpl.revision, 1);
  assert.equal(savedTpl.profile.personal, true);
  assert.ok(savedTpl.profile.id.startsWith('tpl-'));
  assert.notEqual(savedTpl.profile.id, CARDS[0].id);
  const renamedTpl = st.updateTemplate(savedTpl.id, {name: 'Qwen4 改名后'});
  assert.equal(renamedTpl.name, 'Qwen4 改名后');
  assert.equal(renamedTpl.revision, 2);
  assert.equal(st.list('template').length, 1);
  // Test UI actions on personal template
  let tplList = [renamedTpl];
  const tplCalls = [];
  const tplApi = async (url, data) => {
    if (!data) return templates;
    tplCalls.push([url, data]);
    if (url.endsWith('/update')) {
      const updated = st.updateTemplate(renamedTpl.id, data);
      tplList = st.list('template');
      return updated;
    }
    if (url.endsWith('/delete')) {
      st.deleteTemplate(renamedTpl.id);
      tplList = st.list('template');
      return {ok: true};
    }
    return {ok: true};
  };
  const tplHandlers = {}, tplRoot = {addEventListener(ev, fn){tplHandlers[ev]=fn;}, querySelectorAll(){return [];}, querySelector(){return {open:false};}};
  const tplUi = mountCards({getElementById(){return tplRoot;}}, {
    api: tplApi, notify(){}, guard: async()=>true, canRestart: ()=>true,
    reload: async()=>tplUi.sync(base, tplList, settings),
  });
  await tplUi.sync(base, tplList, settings);
  assert(isPanelCollapsed(tplRoot.innerHTML), 'template view .rc-panel must start collapsed');
  assert(tplRoot.innerHTML.includes('data-do="tpl-edit"'));
  assert(tplRoot.innerHTML.includes('data-do="tpl-rename"'));
  assert(tplRoot.innerHTML.includes('data-do="tpl-apply"'));
  assert(tplRoot.innerHTML.includes('data-do="tpl-delete"'));
  globalThis.prompt = () => 'Qwen4-新名称';
  globalThis.confirm = () => true;
  await tplHandlers.click({target:{closest:()=>({dataset:{do:'tpl-rename', tplId: renamedTpl.id}})}});
  assert(tplCalls.at(-1)[0].endsWith('/update') && tplCalls.at(-1)[1].name === 'Qwen4-新名称');
  assert(tplRoot.innerHTML.includes('Qwen4-新名称'));
  await tplHandlers.click({target:{closest:()=>({dataset:{do:'tpl-edit', tplId: renamedTpl.id}})}});
  assert(isPanelOpen(tplRoot.innerHTML), 'tpl-edit must open .rc-panel');
  assert(tplRoot.innerHTML.includes('个人模板'));
  assert(tplRoot.innerHTML.includes('data-do="tpl-save"'));
  await tplUi.sync(base, tplList, settings);
  assert(isPanelOpen(tplRoot.innerHTML), 'background ui.sync must NOT collapse an open template editor');
  await tplHandlers.click({target:{closest:()=>({dataset:{do:'tpl-close'}})}});
  assert(isPanelCollapsed(tplRoot.innerHTML), 'tpl-close must collapse .rc-panel');
  await tplHandlers.click({target:{closest:()=>({dataset:{do:'tpl-edit', tplId: renamedTpl.id}})}});
  await tplHandlers.click({target:{closest:()=>({dataset:{do:'tpl-apply', tplId: renamedTpl.id}})}});
  assert(tplCalls.at(-1)[0].endsWith('/apply'));
  await tplHandlers.click({target:{closest:()=>({dataset:{do:'tpl-delete', tplId: renamedTpl.id}})}});
  assert(tplCalls.at(-1)[0].endsWith('/delete'));
  assert.equal(st.list('template').length, 0);

  // Verify migration upgrades legacy v0.1.8-beta9 -> v0.2.1-rt-ultra-r1: resets stale 5376/1280, 4096 & static 262144 while keeping user seqs, custom k and switching to sm75-rt
  assert.equal(TEMPLATE_VERSION, 'v0.2.1-rt-ultra-r1');
  const staleProfile = resolveCard(templates, CARDS[0].id, {weight: 'nvfp4', method: 'none', kv: 'fp8', seqs: 4, context: 262144, batch: 5376, threshold: 1280});
  staleProfile.engineRuntime = 'vllm';
  staleProfile.args.push('--hf-overrides', JSON.stringify({text_config: {num_experts_per_tok: 4}}));
  staleProfile.env.VLLM_SM75_OVERRIDES = JSON.stringify({moe_topk_calibration: 'token_alpha'});
  const staleMulti = resolveCard(templates, CARDS[1].id, {weight: 'fp8', seqs: 4, context: 262144, batch: 4096, threshold: 1920});
  const migFile = path.join(tmpRoot, 'profiles.json');
  const migRows = [staleProfile, staleMulti, base[2], base[3]];
  fs.writeFileSync(migFile, JSON.stringify(migRows));
  st.put('cards-v1', 'migration', {version: 2, templateVersion: 'v0.1.8-beta9', delta: {}, retained: [], legacyIds: [], createdAt: Date.now()});
  const migrated = migrateCards({file: migFile, store: st, base: templates, rows: migRows});
  const mLong = migrated.profiles.find(p => p.id === CARDS[0].id);
  const mMulti = migrated.profiles.find(p => p.id === CARDS[1].id);
  assert.deepEqual([selectionOf(mLong).method, selectionOf(mLong).seqs, selectionOf(mLong).context, selectionOf(mLong).batch, selectionOf(mLong).threshold], ['none', 4, -1, 5120, 1920]);
  assert.equal(mLong.env.SM75_FIT_FP8_PER_SEQ, '1');
  assert.equal(JSON.parse(mLong.args[mLong.args.indexOf('--hf-overrides') + 1]).text_config.num_experts_per_tok, 4);
  assert.deepEqual([selectionOf(mMulti).seqs, selectionOf(mMulti).context, selectionOf(mMulti).batch, selectionOf(mMulti).threshold], [4, -1, 5120, 1920]);
  const freshDraft = makeDraft(templates, CARDS[0], mLong);
  assert.equal(freshDraft.manual.batch, undefined);
  assert.equal(freshDraft.manual.threshold, undefined);
  assert.equal(freshDraft.manual.context, undefined);
  assert.equal(mLong.engineRuntime, 'sm75-rt');

  // Verify migration upgrades stale vllm cards and boot pin snapshots to sm75-rt, and beta4 nvfp4 KV -> fp8 default
  const rtMigRow = resolveCard(templates, CARDS[0].id, {weight: 'nvfp4', kv: 'nvfp4', engineRuntime: 'sm75-rt'});
  const staleVllmPin = {...resolveCard(templates, CARDS[0].id, {method: 'none', kv: 'fp8'}), engineRuntime: 'vllm'};
  const rtMigFile = path.join(tmpRoot, 'profiles-rt.json');
  const rtMigRows = [rtMigRow, base[1], base[2], base[3]];
  fs.writeFileSync(rtMigFile, JSON.stringify(rtMigRows));
  st.saveSettings({defaultProfile: CARDS[0].id, autoStart: true}, rtMigRows);
  st.put('cards-v1', 'boot', {id: CARDS[0].id, snapshot: staleVllmPin, envId: ''});
  st.put('cards-v1', 'migration', {version: 2, templateVersion: 'v0.2.1-beta4-rt-ultra', delta: {}, retained: [], legacyIds: [], createdAt: Date.now()});
  const rtMigrated = migrateCards({file: rtMigFile, store: st, base: templates, rows: rtMigRows});
  assert.equal(rtMigrated.profiles.find(p => p.id === CARDS[0].id).engineRuntime, 'sm75-rt');
  assert.equal(selectionOf(rtMigrated.profiles.find(p => p.id === CARDS[0].id)).kv, 'fp8', 'beta4 -> v0.2.1 upgrade must reset built-in default KV to fp8');
  assert.equal(rtMigrated.profiles.find(p => p.id === CARDS[1].id).engineRuntime, 'sm75-rt');
  const refreshedPin = getPin(st, rtMigrated.profiles, {}, rtMigrated.alias);
  assert.equal(refreshedPin?.engineRuntime, 'sm75-rt', 'legacy -> v0.2.1-rt-ultra upgrade must refresh stale vllm boot pin snapshot');
  assert.equal(selectionOf(refreshedPin).kv, 'fp8', 'refreshed boot pin must use fp8 KV');

  // Verify syncBootPin keeps cards-v1/boot synchronized on Apply/Start while preserving unapplied-draft & fresh-env invariants
  const pinStoreDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sm75-pin-test-'));
  try {
    const pinStore = new Store(pinStoreDir);
    const baseDefault = resolveCard(templates, CARDS[0].id, {method: 'none', kv: 'fp8'});
    const pinProfiles = [baseDefault, base[1], base[2], base[3]];
    pinStore.saveSettings({defaultProfile: CARDS[0].id, autoStart: true}, pinProfiles);
    // Without an existing pin and create=false (fresh Docker env startup), syncBootPin must NOT create a pin
    assert.equal(syncBootPin(pinStore, baseDefault, {}, {create: false}), false);
    assert.equal(getPin(pinStore, pinProfiles, {}, () => null), null);
    // Applying default card (create=true) creates/updates pin to the applied runtime & spec config
    const appliedRt = resolveCard(templates, CARDS[0].id, {weight: 'nvfp4', kv: 'nvfp4', method: 'dflash', engineRuntime: 'sm75-rt'});
    assert.equal(syncBootPin(pinStore, appliedRt, {}, {create: true}), true);
    const pinned1 = getPin(pinStore, [appliedRt, base[1], base[2], base[3]], {}, () => null);
    assert.equal(pinned1?.engineRuntime, 'sm75-rt');
    assert.equal(selectionOf(pinned1).method, 'dflash');
    assert.equal(selectionOf(pinned1).kv, 'nvfp4');
    // Applying a non-default card must NOT overwrite default card's boot pin
    assert.equal(syncBootPin(pinStore, base[1], {}, {create: true}), false);
    assert.equal(getPin(pinStore, [appliedRt, base[1], base[2], base[3]], {}, () => null)?.id, CARDS[0].id);
    // Starting an already-pinned default card with updated config (create=false) refreshes existing pin
    const appliedMtp = resolveCard(templates, CARDS[0].id, {weight: 'nvfp4', kv: 'nvfp4', method: 'mtp', engineRuntime: 'sm75-rt'});
    assert.equal(syncBootPin(pinStore, appliedMtp, {}, {create: false}), true);
    assert.equal(selectionOf(getPin(pinStore, [appliedMtp, base[1], base[2], base[3]], {}, () => null)).method, 'mtp');
    // Explicit SM75_LAUNCH_PROFILE must never mutate boot pin
    assert.equal(syncBootPin(pinStore, baseDefault, {SM75_LAUNCH_PROFILE: '{}'}, {create: true}), false);
    assert.equal(selectionOf(getPin(pinStore, [appliedMtp, base[1], base[2], base[3]], {}, () => null)).method, 'mtp');
    // chooseDefault still pins cleanly
    chooseDefault(pinStore, pinProfiles, base[1], {});
    assert.equal(getPin(pinStore, pinProfiles, {}, () => null)?.id, base[1].id);
    pinStore.close();
  } finally {
    fs.rmSync(pinStoreDir, {recursive: true, force: true});
  }

  // Verify P0 regression guards in server.mjs: profile(id) lookup order + syncBootPin on non-fallback start
  const serverSrc = fs.readFileSync(path.join(consoleRoot, 'server.mjs'), 'utf8');
  const profFn = serverSrc.match(/function profile\(id\)\s*\{[\s\S]*?\n\}/)?.[0] || '';
  assert.ok(profFn.includes('profiles.find'), 'profile(id) must look up saved profiles');
  assert.ok(profFn.indexOf('profiles.find') < profFn.indexOf('standalone?.engine?.id'), 'saved profiles[] must take precedence over stale standalone.engine.profile');
  assert.ok(serverSrc.includes('syncBootPin(store, target, process.env, {create: apply});'), 'server.mjs must sync boot pin after ready launch');
  assert.ok(!serverSrc.includes('forceVllm'), 'SM75-RT Ultra server.mjs must not contain vLLM fallback');
  assert.ok(serverSrc.includes('benchmark-runner.mjs'), 'SM75-RT Ultra must use pure Node benchmark-runner.mjs');
  assert.ok(serverSrc.includes('hardware.mjs'), 'SM75-RT Ultra must use pure Node hardware.mjs');
  assert.ok(serverSrc.includes('"/api/diagnostics/doctor"'), 'server.mjs must expose /api/diagnostics/doctor');
  assert.ok(serverSrc.includes('"/api/diagnostics/plan"'), 'server.mjs must expose /api/diagnostics/plan');
  assert.ok(serverSrc.includes('"/api/monitor/summary"'), 'server.mjs must expose /api/monitor/summary');
  assert.ok(serverSrc.includes('"/console-api/healthz"'), 'server.mjs must expose /console-api/healthz');
  assert.ok(
    serverSrc.indexOf('"/console-api/healthz"') < serverSrc.indexOf('bridge.emit("request"'),
    '/console-api/healthz must bypass harness bridge',
  );
  assert.ok(serverSrc.includes('shell: false'), 'diagnostics execFile must disable shell');
  assert.ok(serverSrc.includes('timeout: 15000'), 'diagnostics execFile must enforce timeout');
  assert.ok(serverSrc.includes('doctor: Object.freeze(["doctor", "--json"])'), 'doctor args must be fixed whitelist');
  assert.ok(serverSrc.includes('plan: Object.freeze(["plan", "--json"])'), 'plan args must be fixed whitelist');
  assert.ok(serverSrc.includes('diagnosticInFlight'), 'diagnostics must enforce per-kind single-flight');
  assert.ok(serverSrc.includes('if (engineRunning) base.push("--skip-p2p")'), 'doctor must pass --skip-p2p when inference is running');
  assert.ok(serverSrc.includes('base.push("--model", rawModel)'), 'plan must safely forward active profile --model');
  assert.ok(serverSrc.includes('base.push("--tensor-parallel-size", rawTp)'), 'plan must safely forward whitelisted --tensor-parallel-size');
  assert.ok(serverSrc.includes('base.push("--vision", "off")'), 'plan must forward --vision off when vision disabled');
  assert.ok(serverSrc.includes('"/api/diagnostics/doctor"') && serverSrc.indexOf('"/api/diagnostics/doctor"') < serverSrc.indexOf('bridge.emit("request"'), 'diagnostics routes must be excluded from harness bridge');
  // Regression guards: Muse dot-IDs (muse-glimmer-1.5-30b-*) accepted by profile/chat routes & telemetry, and runtime synced before refreshProfileCards
  assert.ok(serverSrc.includes('[a-z0-9][a-z0-9.-]{0,47}') && !serverSrc.includes('([a-z0-9-]+)\\/(.+)$'), 'server.mjs /api/profiles/:id/:action must accept dot-containing IDs such as muse-glimmer-1.5-30b-long');
  const appSrc = fs.readFileSync(path.join(src, 'app.js'), 'utf8');
  const refreshFn = appSrc.match(/async function refresh\(\)[\s\S]*?const sys =/)?.[0] || '';
  assert.ok(refreshFn.indexOf("api('/console-api/runtime')") > 0 && refreshFn.indexOf("api('/console-api/runtime')") < refreshFn.indexOf('refreshProfileCards()'), 'app.js refresh() must sync /console-api/runtime before refreshProfileCards()');

  // Verify quick-chat composer HTML aligns with DSH workbench structure
  const htmlSrc = fs.readFileSync(path.join(src, 'index.html'), 'utf8');
  for (const marker of ['chat-composer', 'chat-attachment-rail', 'chat-circle-btn', 'chat-inline-select', 'chat-primary-btn', 'chatHero', 'chatImagePreviewDialog']) {
    assert.ok(htmlSrc.includes(marker), 'index.html missing DSH-unified chat marker: ' + marker);
  }
  assert.ok(!htmlSrc.includes('class="chat-controls"'), 'legacy detached .chat-controls bar must be removed');
  assert.ok(!htmlSrc.includes('class="composer-actions"'), 'legacy .composer-actions footer must be removed');

  // Verify speedtest-history-bridge.js has ZERO infinite recursion on syncFromServer / setItem / saveTestToHistory
  const bridgeSrc = fs.readFileSync(path.join(src, 'speedtest-history-bridge.js'), 'utf8');
  let rawSetCalls = 0;
  const memStore = new Map();
  class MockStorage {
    getItem(k) { return memStore.has(k) ? memStore.get(k) : null; }
    setItem(k, v) { rawSetCalls++; memStore.set(k, String(v)); }
    removeItem(k) { memStore.delete(k); }
  }
  const mockLocalStorage = new MockStorage();
  const sandbox = {
    Storage: MockStorage,
    localStorage: mockLocalStorage,
    document: {readyState: 'complete', getElementById: () => null, querySelector: () => null, addEventListener: () => {}},
    fetch: async () => ({ok: true, json: async () => ({records: [{id: 1001, notes: 'ok', results: []}]})}),
    console, setTimeout, clearTimeout,
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(bridgeSrc, sandbox);
  await new Promise(r => setTimeout(r, 30));
  assert.ok(rawSetCalls > 0 && rawSetCalls < 10, 'Expected bounded setItem calls, got ' + rawSetCalls);
  const beforeCalls = rawSetCalls;
  mockLocalStorage.setItem('llmPerfTestHistory', JSON.stringify([{id: 1001, notes: 'edited', results: []}]));
  assert.equal(rawSetCalls - beforeCalls, 1, 'Intercepted setItem must invoke underlying setItem exactly once (no recursion)');
  const savedOk = sandbox.window.saveTestToHistory({modelName: 'Qwen4'}, [], {});
  assert.equal(savedOk, true);
  await new Promise(r => setTimeout(r, 30));
  assert.ok(rawSetCalls < 20, 'saveTestToHistory must not recurse, total calls=' + rawSetCalls);

  // Speedtest SQLite history persistence + giant text stripping + legacy import
  const giant = 'X'.repeat(200000);
  const rec1 = st.saveSpeedtestHistory({
    id: 1797500000001,
    timestamp: '2026/12/18 14:20:00',
    notes: 'beta9 test',
    config: {modelName: 'Qwen4-35B-A3B-NVFP4', concurrency: 1},
    results: [{promptLength: 131072, prefillSpeed: '4400.00', outputSpeed: '112.00', promptText: giant, outputText: giant, reasoningText: giant, concurrentDetails: [{prefill_speed: 4400, prompt_text: giant, reasoning_content: giant}]}],
    stats: {prefill: {p50: '4400.00'}, decode: {p50: '112.00'}},
  });
  assert.equal(rec1.results[0].promptText, undefined);
  assert.equal(rec1.results[0].reasoningText, undefined);
  assert.equal(rec1.results[0].concurrentDetails[0].prompt_text, undefined);
  const imp = st.importSpeedtestHistory([{id: 1797100000000, timestamp: '2026/12/13 10:00:00', notes: 'old', config: {modelName: 'Qwen4'}, results: [], stats: {}}, {id: 1797500000001, notes: 'dup'}]);
  assert.equal(imp.added, 1);
  assert.equal(imp.records.length, 2);
  assert.equal(imp.records[0].id, 1797500000001);
  st.updateSpeedtestHistoryNotes(1797500000001, 'updated-note');
  assert.equal(st.listSpeedtestHistory()[0].notes, 'updated-note');
  st.deleteSpeedtestHistory([1797100000000]);
  assert.equal(st.listSpeedtestHistory().length, 1);
  } finally {
    st.close();
  }
} finally {
  try { fs.rmSync(tmpRoot, {recursive: true, force: true}); } catch {}
}

// TP8 UI switch auto-adaptation (clears stale manual batch/dcp/gpus and syncs optimal TP8 defaults)
let tpState = makeDraft(templates, c, f);
tpState = choose(tpState, 'tp', '8');
const tp8Out = materialize(templates, c, f, tpState);
assert.equal(selectionOf(tp8Out).tp, 8);
assert.equal(selectionOf(tp8Out).seqs, 8);
assert.equal(selectionOf(tp8Out).batch, 9216);
assert.equal(tp8Out.args[tp8Out.args.indexOf('--decode-context-parallel-size')+1], '4');
assert.equal(tp8Out.env.CUDA_VISIBLE_DEVICES, '0,1,2,3,4,5,6,7');
assert.equal(tp8Out.power.gpus, '0,1,2,3,4,5,6,7');
const tp8Round = makeDraft(templates, c, tp8Out);
assert.equal(selectionOf(materialize(templates, c, tp8Out, tp8Round)).tp, 8);
tpState = choose(tpState, 'tp', '4');
assert.equal(selectionOf(materialize(templates, c, f, tpState)).tp, 4);
assert.equal(selectionOf(materialize(templates, c, f, tpState)).seqs, 4);

// SM75-RT UI checks: always sm75-rt, no vLLM fallback selector/banner, editable denseQuant/lmHeadQuant, direct CLI preview
let rtDraft = makeDraft(templates, c, f);
rtDraft = choose(rtDraft, 'denseQuant', 'w8a16');
rtDraft = choose(rtDraft, 'lmHeadQuant', 'fp16');
const rtOut = materialize(templates, c, f, rtDraft);
assert.equal(rtOut.engineRuntime, 'sm75-rt');
assert.equal(selectionOf(rtOut).engineRuntime, 'sm75-rt');
assert.equal(selectionOf(rtOut).denseQuant, 'w8a16');
assert.equal(selectionOf(rtOut).lmHeadQuant, 'fp16');
const rtRound = makeDraft(templates, c, rtOut);
assert.equal(rtRound.manual.denseQuant, 'w8a16');
assert.equal(rtRound.manual.lmHeadQuant, 'fp16');
assert.throws(() => choose(rtRound, 'engineRuntime', 'vllm'), /仅支持 sm75-rt/);

// Verify SM75-RT badge, quant controls, CLI preview, and absence of vLLM fallback text
globalThis.confirm = () => true;
assert(root.innerHTML.includes('推理引擎　SM75-RT'));
assert(!root.innerHTML.includes('Rust + AOT CUDA'));
assert(root.innerHTML.includes('rc-badge-info">SM75-RT<'));
assert(root.innerHTML.includes('data-field="denseQuant"'));
assert(root.innerHTML.includes('data-field="lmHeadQuant"'));
assert(!root.innerHTML.includes('已自动回退至 vLLM'));
assert(!root.innerHTML.includes('vLLM 0.35.0'));
const rtSnap = getRuntime({
  id: base[0].id,
  phase: 'ready',
  profile: base[0],
  engineRuntime: 'sm75-rt',
  requestedRuntime: 'sm75-rt',
  fallbackUsed: false,
  launch: { command: ['/usr/local/bin/sm75-rt', '--model', base[0].args[0]], capacity: 'GPU KV cache size: 524,288 tokens, Maximum concurrency for 262,144 tokens per request: 2.00x' },
}, () => 262144);
assert.equal(rtSnap.engineRuntime, 'sm75-rt');
assert.equal(rtSnap.requestedRuntime, 'sm75-rt');
assert.equal(rtSnap.fallbackUsed, false);
ui.runtime({ profile: base[0].id, phase: 'ready', ...rtSnap });
assert(!live.innerHTML.includes('已自动回退至 vLLM'));

// Verify formatSm75RtPreview and buildSm75RtLaunchPlan for all 4 scene models & required flags
const flagOf = (argv, flag) => { const idx = argv.indexOf(flag); return idx >= 0 ? argv[idx + 1] : null; };
for (const [cardIdx, weight, specMethod, expectedArch] of [
  [0, 'nvfp4', 'dflash', 'qwen4'],
  [1, 'fp8', 'dflash', 'qwen4'],
  [2, 'nvfp4', 'dflash', 'qwen38'],
  [3, 'fp8', 'mtp', 'qwen38'],
]) {
  const prof = resolveCard(templates, CARDS[cardIdx].id, { weight, method: specMethod });
  const plan = buildSm75RtLaunchPlan(prof, { bin: '/usr/local/bin/sm75-rt', port: 8000, apiKey: 'secret-token-xyz' });
  const preview = formatSm75RtPreview(prof);
  assert.equal(plan.engineRuntime, 'sm75-rt');
  assert.equal(plan.bin, '/usr/local/bin/sm75-rt');
  assert.equal(flagOf(plan.args, '--arch'), expectedArch);
  assert.equal(flagOf(plan.args, '--quant'), weight);
  assert.equal(flagOf(plan.args, '--dense-quant'), 'int8-group128');
  assert.equal(flagOf(plan.args, '--lm-head-quant'), 'w8a16');
  assert.equal(flagOf(plan.args, '--max-model-len'), '-1');
  for (const key of ['--served-model-name', '--dense-quant', '--lm-head-quant', '--max-images-per-prompt', '--max-videos-per-prompt', '--video-fps', '--video-max-frames', '--parser', '--host', '--port', '--ep', '--cpu-kv-offload-gib']) {
    assert.equal(flagOf(preview, key), flagOf(plan.args, key), `preview mismatch for ${key}`);
  }
  assert.equal(plan.env.VLLM_API_KEY, 'secret-token-xyz');
  assert(!plan.args.join(' ').includes('secret-token-xyz'));
  assert(!plan.displayCommand.join(' ').includes('secret-token-xyz'));
}

const q4RtProf = resolveCard(templates, CARDS[1].id, { weight: 'nvfp4', kv: 'nvfp4', method: 'dflash', tp: 4, ep: true, denseQuant: 'w8a16', lmHeadQuant: 'fp16' });
q4RtProf.args.push('--hf-overrides', JSON.stringify({ text_config: { num_experts_per_tok: 4 } }));
const planQ4 = buildSm75RtLaunchPlan(q4RtProf, { bin: '/usr/local/bin/sm75-rt', port: 8000, apiKey: 'secret-token-xyz' });
assert.equal(flagOf(planQ4.args, '--arch'), 'qwen4');
assert.equal(flagOf(planQ4.args, '--quant'), 'nvfp4');
assert.equal(flagOf(planQ4.args, '--dense-quant'), 'w8a16');
assert.equal(flagOf(planQ4.args, '--lm-head-quant'), 'fp16');
assert.equal(flagOf(planQ4.args, '--kv-cache-dtype'), 'nvfp4');
assert.equal(flagOf(planQ4.args, '--tp'), '4');
assert.equal(flagOf(planQ4.args, '--ep'), '4');
assert.equal(flagOf(planQ4.args, '--dcp'), '2');
assert.equal(flagOf(planQ4.args, '--spec-method'), 'dflash2');
assert.notEqual(flagOf(planQ4.args, '--max-num-batched-tokens'), '5120', 'Qwen4 TP4 auto Chunk-12K default must omit --max-num-batched-tokens 5120');
assert.equal(flagOf(planQ4.args, '--moe-top-k'), '4');
assert.equal(planQ4.metadata.watchYourNorms, true);
assert.equal(planQ4.env.CUDA_VISIBLE_DEVICES, '0,1,2,3');

const q4EpOff = resolveCard(templates, CARDS[1].id, { weight: 'nvfp4', tp: 4, ep: false });
const planQ4EpOff = buildSm75RtLaunchPlan(q4EpOff, { bin: '/usr/local/bin/sm75-rt' });
assert.equal(flagOf(planQ4EpOff.args, '--ep'), '1');

const q38Dspark = resolveCard(templates, CARDS[2].id, { weight: 'nvfp4', method: 'dspark' });
const planQ38Dspark = buildSm75RtLaunchPlan(q38Dspark, { bin: '/usr/local/bin/sm75-rt' });
assert.equal(flagOf(planQ38Dspark.args, '--arch'), 'qwen38');
assert.equal(flagOf(planQ38Dspark.args, '--spec-method'), 'dspark');
assert.equal(flagOf(planQ38Dspark.args, '--max-model-len'), '-1');

const q38Mtp = resolveCard(templates, CARDS[3].id, { weight: 'fp8', method: 'mtp' });
const planQ38Mtp = buildSm75RtLaunchPlan(q38Mtp, { bin: '/usr/local/bin/sm75-rt' });
assert.equal(flagOf(planQ38Mtp.args, '--arch'), 'qwen38');
assert.equal(flagOf(planQ38Mtp.args, '--quant'), 'fp8');
assert.equal(flagOf(planQ38Mtp.args, '--spec-method'), 'mtp');
assert.equal(flagOf(planQ38Mtp.args, '--num-spec-tokens'), '3');

assert.match(apiKeyHashHeader('secret-token-xyz')['x-api-key-hash'], /^[0-9a-f]{64}$/);
const taggedRec = tagBenchmarkMetadata({ snapshot: { engine: 'SM75-RT' } }, { activeRuntime: 'sm75-rt', requestedRuntime: 'sm75-rt', fallbackUsed: false });
assert.equal(taggedRec.engineRuntime, 'sm75-rt');
assert.equal(taggedRec.snapshot.runtimeMeta.engineRuntime, 'sm75-rt');
assert.equal(taggedRec.snapshot.runtimeMeta.fallbackUsed, false);

// Verify startSm75RtEngine: success AND clean failure (zero Python fallback)
const okRtStart = await startSm75RtEngine(q4RtProf, {
  sm75RtBin: '/usr/local/bin/sm75-rt',
  checkBinaryExists: () => true,
  startSm75Rt: async (plan) => ({ child: { pid: 101 }, plan }),
  fetchImpl: async (url) => ({
    ok: true,
    json: async () => url.endsWith('/health')
      ? { status: 'ok', engine_runtime: 'sm75-rt', ready: true }
      : { data: [{ id: flagOf(planQ4.args, '--served-model-name'), max_model_len: 262144, engine_runtime: 'sm75-rt' }] },
  }),
  sleep: async () => {},
});
assert.equal(okRtStart.activeRuntime, 'sm75-rt');
assert.equal(okRtStart.fallbackUsed, false);
assert.equal(okRtStart.probe.maxModelLen, 262144);

let stoppedChild = null;
await assert.rejects(
  () => startSm75RtEngine(q4RtProf, {
    sm75RtBin: '/usr/local/bin/sm75-rt',
    checkBinaryExists: () => true,
    startSm75Rt: async () => ({ child: { pid: 202 } }),
    isAlive: () => false,
    stopChild: async (child) => { stoppedChild = child; },
    sleep: async () => {},
  }),
  /异常退出/,
);
assert.equal(stoppedChild?.pid, 202);

// Verify the 6 built-in scenario preset card faces have ZERO new elements (no vision toggle/badge/button/input/select).
const cardFaceHtml = root.innerHTML.slice(0, root.innerHTML.indexOf('<div class="rc-panel'));
assert.equal((cardFaceHtml.match(/<article\b[^>]*class="[^"]*\brc-card\b[^"]*"[^>]*\bdata-card=/g) || []).length, 6);
assert.equal((cardFaceHtml.match(/data-do="card-apply"/g) || []).length, 6);
assert.equal((cardFaceHtml.match(/data-do="card-edit"/g) || []).length, 6);
assert(!cardFaceHtml.includes('disableVision'));
assert(!cardFaceHtml.includes('SM75_VISION'));
assert(!cardFaceHtml.includes('视觉塔'));
assert(!cardFaceHtml.includes('doctor'));
assert(!cardFaceHtml.includes('plan'));
assert(!cardFaceHtml.includes('<input'));
assert(!cardFaceHtml.includes('<select'));

// Verify SM75_VISION=0 switch exists ONLY inside the collapsed advanced drawer (.rc-adv).
const advStart = root.innerHTML.indexOf('<details class="rc-adv"');
const advEnd = root.innerHTML.indexOf('</details>', advStart);
const advHtml = root.innerHTML.slice(advStart, advEnd);
assert(advStart > 0 && advHtml.includes('data-field="disableVision"'));
assert(advHtml.includes('禁用视觉塔 (SM75_VISION=0)'));
assert.equal(root.innerHTML.indexOf('data-field="disableVision"'), root.innerHTML.lastIndexOf('data-field="disableVision"'));
assert(root.innerHTML.includes('id="v030MonitorCard"') || fs.readFileSync(path.join(src, 'index.html'), 'utf8').includes('id="v030MonitorCard"'));

// Verify disableVision round-trip in makeDraft / choose / materialize + checkbox handler.
let visDraft = makeDraft(templates, c, f);
assert.equal(visDraft.manual.disableVision, undefined);
visDraft = choose(visDraft, 'disableVision', true);
const visOffProfile = materialize(templates, c, f, visDraft);
assert.equal(visOffProfile.env.SM75_VISION, '0');
const visRound = makeDraft(templates, c, visOffProfile);
assert.equal(visRound.manual.disableVision, true);
const visBackOn = materialize(templates, c, visOffProfile, choose(visRound, 'disableVision', false));
assert.ok(visBackOn.env.SM75_VISION === 'ephemeral' || visBackOn.env.SM75_VISION === undefined);
const visBackOnPlan = buildSm75RtLaunchPlan(visBackOn, { bin: '/usr/local/bin/sm75-rt' });
assert.equal(visBackOnPlan.env.SM75_VISION, 'ephemeral');
const visPlanOff = buildSm75RtLaunchPlan(visOffProfile, { bin: '/usr/local/bin/sm75-rt' });
assert.equal(flagOf(visPlanOff.args, '--vision'), 'off');
assert.equal(visPlanOff.env.SM75_VISION, '0');
assert.equal(visPlanOff.metadata.visionEnabled, false);
const visPlanDefault = buildSm75RtLaunchPlan(f, { bin: '/usr/local/bin/sm75-rt' });
assert.equal(flagOf(visPlanDefault.args, '--vision'), null);
assert.equal(visPlanDefault.env.SM75_VISION, 'ephemeral');
assert.equal(visPlanDefault.metadata.visionEnabled, true);
// Checkbox DOM toggle emits SM75_VISION=0 hint text and flips back cleanly.
handlers.change({ target: { tagName: 'INPUT', type: 'checkbox', dataset: { field: 'disableVision' }, checked: true } });
assert(root.innerHTML.includes('纯文本模式可释放 GPU 0 约 +0.96 GiB 显存'));
assert(root.innerHTML.includes('已禁用（纯文本模式）'));
handlers.change({ target: { tagName: 'INPUT', type: 'checkbox', dataset: { field: 'disableVision' }, checked: false } });

// Verify both dual_engine_adapter.mjs copies stay byte-for-byte identical.
const rootAdapter = fs.readFileSync(path.resolve(consoleRoot, '../../dual_engine_adapter.mjs'), 'utf8');
const consoleAdapter = fs.readFileSync(path.join(consoleRoot, 'dual_engine_adapter.mjs'), 'utf8');
assert.equal(rootAdapter, consoleAdapter, 'both dual_engine_adapter.mjs copies must stay identical');
assert.equal(typeof inferenceProfile, 'function');

// v0.2.2 C-V022-MT1: Allowlisted NCCL_* / CUDA_DEVICE_ORDER forwarding in buildSm75RtLaunchPlan
const ncclProf = structuredClone(q4RtProf);
ncclProf.env = {
  ...ncclProf.env,
  CUDA_DEVICE_ORDER: 'PCI_BUS_ID',
  NCCL_P2P_LEVEL: 'SYS',
  NCCL_P2P_DISABLE: '1',
  NCCL_IB_DISABLE: '1',
  NCCL_SOCKET_IFNAME: 'lo',
  NCCL_SHM_DISABLE: '0',
  NCCL_BUFFSIZE: '4194304',
  LD_PRELOAD: '/tmp/should-not-forward.so',
  UNRELATED_PRIVATE_VAR: 'secret-value',
};
const ncclPlan = buildSm75RtLaunchPlan(ncclProf, { bin: '/usr/local/bin/sm75-rt' });
for (const [k, v] of [
  ['CUDA_DEVICE_ORDER', 'PCI_BUS_ID'],
  ['NCCL_P2P_LEVEL', 'SYS'],
  ['NCCL_P2P_DISABLE', '1'],
  ['NCCL_IB_DISABLE', '1'],
  ['NCCL_SOCKET_IFNAME', 'lo'],
  ['NCCL_SHM_DISABLE', '0'],
  ['NCCL_BUFFSIZE', '4194304'],
]) {
  assert.equal(ncclPlan.env[k], v, `buildSm75RtLaunchPlan must forward allowlisted env ${k}`);
}
assert.equal(ncclPlan.env.LD_PRELOAD, undefined, 'LD_PRELOAD must never be forwarded');
assert.equal(ncclPlan.env.UNRELATED_PRIVATE_VAR, undefined, 'non-allowlisted env must not be forwarded');

// v0.2.2 C-V022-MT1: Explicit threshold=0, dcp=1, cpuGiB=0 preserved WITHOUT cardEditor
const noEdProf = structuredClone(q4RtProf);
delete noEdProf.cardEditor;
const setFlag = (args, flag, value) => {
  const idx = args.indexOf(flag);
  if (idx >= 0) args[idx + 1] = String(value);
  else args.push(flag, String(value));
};
setFlag(noEdProf.args, '--long-prefill-token-threshold', '0');
setFlag(noEdProf.args, '--decode-context-parallel-size', '1');
setFlag(noEdProf.args, '--kv-offloading-size', '0');
const noEdPlan = buildSm75RtLaunchPlan(noEdProf, { bin: '/usr/local/bin/sm75-rt' });
assert.equal(flagOf(noEdPlan.args, '--long-prefill-token-threshold'), '0', 'explicit threshold=0 must not revert to 1920');
assert.equal(flagOf(noEdPlan.args, '--dcp'), '1', 'explicit dcp=1 must not revert to 2');
assert.equal(flagOf(noEdPlan.args, '--cpu-kv-offload-gib'), '0', 'explicit cpuGiB=0 must not revert to 16');

// v0.2.2 C-V022-MT1: TP/DP validation & launch plan for DP=2xTP=2, DP=2xTP=4, Qwen4 TP8+EP4/8, Qwen3.8 TP8+DCP4
for (const [tp, dp, expectValid] of [[1,1,true],[2,2,true],[4,2,true],[2,4,true],[8,1,true],[3,1,false],[2,3,false],[4,4,false],[8,2,false]]) {
  const msg = validateDualEngineProfile(q4RtProf, { tp, dp });
  if (expectValid) assert.equal(msg, null, `expected valid tp=${tp}, dp=${dp}, got ${msg}`);
  else assert.ok(msg, `expected rejection for tp=${tp}, dp=${dp}`);
}
for (const [tp, dp, gpus] of [[2,2,'0,1,2,3'],[4,2,'0,1,2,3,4,5,6,7']]) {
  const dpProf = structuredClone(q4RtProf);
  setFlag(dpProf.args, '--tensor-parallel-size', tp);
  setFlag(dpProf.args, '--data-parallel-size', dp);
  dpProf.env = { ...dpProf.env, CUDA_VISIBLE_DEVICES: gpus };
  const dpPlan = buildSm75RtLaunchPlan(dpProf, { bin: '/usr/local/bin/sm75-rt' });
  assert.equal(flagOf(dpPlan.args, '--tp'), String(tp));
  assert.equal(flagOf(dpPlan.args, '--dp'), String(dp));
  assert.equal(dpPlan.env.CUDA_VISIBLE_DEVICES, gpus);
}
const q4Tp8Ep4Prof = resolveCard(templates, CARDS[1].id, { weight: 'fp8', tp: 8, ep: 4 });
assert.equal(flagOf(buildSm75RtLaunchPlan(q4Tp8Ep4Prof, { bin: '/usr/local/bin/sm75-rt' }).args, '--ep'), '4');
const q38Tp8Dcp4Prof = resolveCard(templates, CARDS[3].id, { weight: 'fp8', tp: 8, dcp: 4 });
assert.equal(flagOf(buildSm75RtLaunchPlan(q38Tp8Dcp4Prof, { bin: '/usr/local/bin/sm75-rt' }).args, '--dcp'), '4');

// Default Qwen4 ep in buildSm75RtLaunchPlan when --expert-parallel-size is omitted (tp>=8 ? 4 : tp)
for (const [tp, expectedEp] of [[2, '2'], [4, '4'], [8, '4']]) {
  const bareEp = structuredClone(q4RtProf);
  bareEp.args = bareEp.args.filter((tok, idx, arr) => {
    if (tok === '--expert-parallel-size' || tok === '--enable-expert-parallel' || tok === '--no-enable-expert-parallel') return false;
    if (idx > 0 && arr[idx - 1] === '--expert-parallel-size') return false;
    return true;
  });
  setFlag(bareEp.args, '--tensor-parallel-size', tp);
  assert.equal(flagOf(buildSm75RtLaunchPlan(bareEp, { bin: '/usr/local/bin/sm75-rt' }).args, '--ep'), expectedEp);
}

// Verify API Access UI: Anthropic /v1/messages, x-api-key note, and one-click Claude Code CLI snippet.
let copiedText = '';
const apiClasses = new Set();
const makeEl = (tag) => {
  const el = {
    tagName: tag.toUpperCase(),
    children: [],
    dataset: {},
    style: {cssText: ''},
    textContent: '',
    value: '',
    type: '',
    hidden: false,
    disabled: false,
    readOnly: false,
    open: false,
    className: '',
    classList: { add(name) { apiClasses.add(name); } },
    attributes: {},
    ownerDocument: null,
    append(...nodes) { this.children.push(...nodes); },
    remove() {},
    focus() {},
    select() {},
    setAttribute(k, v) { this.attributes[k] = String(v); },
  };
  return el;
};
const apiDoc = {
  activeElement: null,
  defaultView: {
    location: { href: 'http://192.168.1.10:1616/' },
    navigator: { clipboard: { writeText: async (v) => { copiedText = v; } } },
  },
  createElement(tag) { const n = makeEl(tag); n.ownerDocument = apiDoc; return n; },
  execCommand() { return false; },
};
const apiHost = apiDoc.createElement('div');
const findApiNodes = (node, acc = []) => {
  acc.push(node);
  for (const ch of node.children || []) findApiNodes(ch, acc);
  return acc;
};
const apiUi = mountApiAccess(apiHost, {
  api: async (url, payload) => {
    if (url === '/console-api/api-access' && !payload) {
      return { configured: true, running: true, pending: false, port: 8000, model: 'Qwen4-35B-A3B-NVFP4' };
    }
    if (url === '/console-api/api-access/reveal') {
      return { key: "sk-test-'key" };
    }
    return { ok: true };
  },
});
await apiUi.load();
const apiNodes = findApiNodes(apiHost);
const byApiValue = (k) => apiNodes.find(n => n.dataset?.apiValue === k);
const byApiAction = (k) => apiNodes.find(n => n.dataset?.apiAction === k);
assert.equal(byApiValue('url').value, 'http://192.168.1.10:8000/v1');
assert.equal(byApiValue('anthropic-url').value, 'http://192.168.1.10:8000/v1/messages');
assert(byApiValue('claude-code-env').value.includes("ANTHROPIC_BASE_URL='http://192.168.1.10:8000'"));
assert(byApiValue('claude-code-env').value.includes('ANTHROPIC_AUTH_TOKEN="<API_KEY>"'));
assert(byApiValue('claude-code-env').value.includes("ANTHROPIC_MODEL='Qwen4-35B-A3B-NVFP4'"));
assert(!byApiValue('claude-code-env').value.includes('sk-test'), 'real API key must not leak into DOM before copy');
assert(apiNodes.some(n => n.textContent.includes('x-api-key')));
await byApiAction('copy-anthropic-url').onclick();
assert.equal(copiedText, 'http://192.168.1.10:8000/v1/messages');
await byApiAction('copy-claude-code').onclick();
assert(copiedText.includes("ANTHROPIC_BASE_URL='http://192.168.1.10:8000'"));
assert(copiedText.includes("ANTHROPIC_AUTH_TOKEN='sk-test-'\\''key'"));
assert(copiedText.includes("ANTHROPIC_MODEL='Qwen4-35B-A3B-NVFP4'"));
apiUi.clear();
assert.equal(byApiValue('anthropic-url').value, '');
assert.equal(byApiValue('claude-code-env').value, '');

// Storage, prefill chunk & vision UI controls round-trip, adapter parity & no-clutter guard
const storageVisionControls = ['ssdCacheDir', 'ssdCacheMaxGb', 'pleRamMode', 'prefillChunkMode', 'visionResidencyMode', 'imageEmbedCacheMb'];
for (const ctrl of storageVisionControls) {
  assert(!cardFaceHtml.includes(ctrl), `card face must stay clean without ${ctrl}`);
  assert(advHtml.includes(`data-field="${ctrl}"`), `advanced drawer .rc-adv must expose ${ctrl}`);
}
for (const clutter of ['PAIR_SPLIT_KV', 'zstd', 'pinned_slots', 'read_threads']) {
  const re = new RegExp(clutter, 'i');
  assert(!re.test(cardFaceHtml), `card face must not expose ${clutter}`);
  assert(!re.test(advHtml), `advanced drawer must not expose ${clutter}`);
}

let c107Draft = makeDraft(templates, c, f);
c107Draft = choose(c107Draft, 'ssdCacheDir', '/var/cache/sm75-ssd');
c107Draft = choose(c107Draft, 'ssdCacheMaxGb', '256');
c107Draft = choose(c107Draft, 'pleRamMode', 'disk');
c107Draft = choose(c107Draft, 'prefillChunkMode', '12288');
c107Draft = choose(c107Draft, 'visionResidencyMode', 'resident');
c107Draft = choose(c107Draft, 'imageEmbedCacheMb', '4096');
const c107Profile = materialize(templates, c, f, c107Draft);
const c107Plan = buildSm75RtLaunchPlan(c107Profile, { bin: '/usr/local/bin/sm75-rt' });
const c107Preview = formatSm75RtPreview(c107Profile);
assert.equal(flagOf(c107Plan.args, '--ssd-cache-dir'), '/var/cache/sm75-ssd');
assert.equal(flagOf(c107Plan.args, '--ssd-cache-max-gb'), '256');
assert.equal(c107Plan.env.SM75_SSD_CACHE_DIR, '/var/cache/sm75-ssd');
assert.equal(c107Plan.env.SM75_PLE_RAM_MODE, 'mmap');
assert.ok(c107Plan.args.includes('--prefill-chunk-12k') || c107Plan.args.some(t => String(t).startsWith('--prefill-chunk-12k=')));
assert.equal(flagOf(c107Plan.args, '--max-num-batched-tokens'), '12288');
assert.equal(c107Plan.env.SM75_VISION, 'resident');
assert.equal(flagOf(c107Plan.args, '--image-embed-cache-mb'), '4096');
assert.equal(flagOf(c107Preview, '--ssd-cache-dir'), flagOf(c107Plan.args, '--ssd-cache-dir'));
assert.equal(flagOf(c107Preview, '--ssd-cache-max-gb'), flagOf(c107Plan.args, '--ssd-cache-max-gb'));
assert.equal(flagOf(c107Preview, '--image-embed-cache-mb'), flagOf(c107Plan.args, '--image-embed-cache-mb'));

const c107Round = makeDraft(templates, c, c107Profile);
assert.equal(selectionOf(materialize(templates, c, c107Profile, c107Round)).ssdCacheDir, '/var/cache/sm75-ssd');
assert.equal(selectionOf(materialize(templates, c, c107Profile, c107Round)).pleRamMode, 'disk');
assert.equal(selectionOf(materialize(templates, c, c107Profile, c107Round)).visionResidencyMode, 'resident');
assert.equal(selectionOf(materialize(templates, c, c107Profile, c107Round)).imageEmbedCacheMb, 4096);

const c107Off = materialize(templates, c, c107Profile, choose(c107Round, 'ssdCacheDir', ''));
const c107OffPlan = buildSm75RtLaunchPlan(c107Off, { bin: '/usr/local/bin/sm75-rt' });
assert.equal(flagOf(c107OffPlan.args, '--ssd-cache-dir'), null);
assert.equal(c107OffPlan.env.SM75_SSD_CACHE_DIR, undefined);

const museCard = CARDS.find(x => x.id === 'muse-glimmer-1.5-30b-long');
const museBase = base.find(x => x.id === museCard.id);
const musePlan = buildSm75RtLaunchPlan(museBase, { bin: '/usr/local/bin/sm75-rt' });
assert.equal(flagOf(musePlan.args, '--max-num-batched-tokens'), '2048');
assert.ok(!musePlan.args.includes('--prefill-chunk-12k'));
assert.equal(musePlan.env.SM75_VISION, 'ephemeral');
assert.equal(flagOf(musePlan.args, '--image-embed-cache-mb'), '2048');

const indexHtml = fs.readFileSync(path.join(src, 'index.html'), 'utf8');
assert.ok(indexHtml.includes('id="sm75VersionBadge"'), 'header must display prominent version badge');
assert.ok(indexHtml.includes('class="brand-version"'), 'header version badge must have brand-version class');
assert.ok(indexHtml.includes('RT v0.2.1'), 'header version badge must display RT v0.2.1');
assert.ok(indexHtml.includes('v0.2.1-ultra'), 'header version badge title must display v0.2.1-ultra');
for (const banned of FORBIDDEN_UI_COPY) {
  assert.ok(!indexHtml.includes(banned), `index.html must not contain stale copy: ${banned}`);
}
const liveSummarySrc = fs.readFileSync(path.join(src, 'live-summary.js'), 'utf8');
for (const banned of FORBIDDEN_UI_COPY) {
  assert.ok(!liveSummarySrc.includes(banned), `live-summary.js must not contain stale copy: ${banned}`);
}
const styleCss = fs.readFileSync(path.join(src, 'style.css'), 'utf8');
assert.ok(styleCss.includes('.brand-version'), 'style.css must define .brand-version badge style');

// hardware.mjs PCIe RX/TX unit tests via injectable execImpl
const makeGpuCsv = (pstate = 'P8') => [
  `0, GPU-0, Tesla T10, 1200, 16384, 0, 32, 10.5, ${pstate}, 0000:01:00.0, 300, 405, 3, 3, 16, 16`,
  `1, GPU-1, Tesla T10, 1200, 16384, 0, 33, 11.2, ${pstate}, 0000:02:00.0, 300, 405, 3, 3, 16, 16`,
  `2, GPU-2, Tesla T10, 1200, 16384, 0, 31, 10.1, ${pstate}, 0000:03:00.0, 300, 405, 3, 3, 16, 16`,
  `3, GPU-3, Tesla T10, 1200, 16384, 0, 34, 12.0, ${pstate}, 0000:04:00.0, 300, 405, 3, 3, 16, 16`,
].join('\n');

// 1. Primary sm75-rt pcie-throughput --json (P8 idle)
const p8Calls = [];
const hwP8 = await readHardware({
  execImpl: async (cmd, args) => {
    p8Calls.push([cmd, ...args]);
    if (cmd === 'nvidia-smi' && args[0]?.startsWith('--query-gpu=')) return { stdout: makeGpuCsv('P8') };
    if (args[0] === 'pcie-throughput' && args[1] === '--json') {
      return {
        stdout: JSON.stringify([
          { index: 0, rxKBps: 488, txKBps: 2734 },
          { index: 1, rxKBps: 0, txKBps: 12 },
          { index: 2, rxKBps: 341, txKBps: 512 },
          { index: 3, rxKBps: 1024, txKBps: 2048 },
        ]),
      };
    }
    throw new Error('unexpected command: ' + cmd + ' ' + args.join(' '));
  },
});
assert.equal(hwP8.available, true);
assert.equal(hwP8.gpus.length, 4);
assert.ok(hwP8.pcieSampling.includes('NVML'), `expected NVML sampling label, got ${hwP8.pcieSampling}`);
assert.deepEqual(hwP8.gpus.map(g => [g.pstate, g.rxKBps, g.txKBps]), [
  ['P8', 488, 2734],
  ['P8', 0, 12],
  ['P8', 341, 512],
  ['P8', 1024, 2048],
]);
assert.ok(!p8Calls.some(c => c[0] === 'nvidia-smi' && c[1] === 'dmon'), 'must not call dmon when NVML succeeds');

// 2. Primary sm75-rt pcie-throughput --json (P0 active)
const hwP0 = await readHardware({
  execImpl: async (cmd, args) => {
    if (cmd === 'nvidia-smi' && args[0]?.startsWith('--query-gpu=')) return { stdout: makeGpuCsv('P0') };
    if (args[0] === 'pcie-throughput' && args[1] === '--json') {
      return {
        stdout: JSON.stringify([
          { index: 0, rxKBps: 5242880, txKBps: 3145728 },
          { index: 1, rxKBps: 4194304, txKBps: 2097152 },
          { index: 2, rxKBps: 6291456, txKBps: 1048576 },
          { index: 3, rxKBps: 2097152, txKBps: 4194304 },
        ]),
      };
    }
    throw new Error('unexpected command: ' + cmd);
  },
});
assert.ok(hwP0.pcieSampling.includes('NVML'));
assert.deepEqual(hwP0.gpus.map(g => [g.pstate, g.rxKBps, g.txKBps]), [
  ['P0', 5242880, 3145728],
  ['P0', 4194304, 2097152],
  ['P0', 6291456, 1048576],
  ['P0', 2097152, 4194304],
]);

// 3. Fallback nvidia-smi dmon -s t -c 1: MB/s (*1024), KB/s (*1), GB/s (*1048576), and '-' / 'N/A' -> null
for (const [dmonText, expected] of [
  [
    '# gpu  rxpci  txpci\n# Idx  MB/s   MB/s\n0  5  10\n1  -  N/A\n2  0  3\n3  2  4\n',
    [[5120, 10240], [null, null], [0, 3072], [2048, 4096]],
  ],
  [
    '# gpu  rxpci  txpci\n# Idx  KB/s   KB/s\n0  488  2734\n1  16  -\n2  N/A  32\n3  0  0\n',
    [[488, 2734], [16, null], [null, 32], [0, 0]],
  ],
  [
    '# gpu  rxpci  txpci\n# Idx  GB/s   GB/s\n0  2  3\n1  -  1\n2  0.5  N/A\n3  4  2\n',
    [[2097152, 3145728], [null, 1048576], [524288, null], [4194304, 2097152]],
  ],
  [
    '# gpu  rxpci  txpci\n# Idx  KB/s   GB/s\n0  256  1\n1  512  2\n2  -  -\n3  0  0\n',
    [[256, 1048576], [512, 2097152], [null, null], [0, 0]],
  ],
]) {
  const hwDmon = await readHardware({
    execImpl: async (cmd, args) => {
      if (cmd === 'nvidia-smi' && args[0]?.startsWith('--query-gpu=')) return { stdout: makeGpuCsv('P8') };
      if (args[0] === 'pcie-throughput') throw new Error('ENOENT');
      if (cmd === 'nvidia-smi' && args[0] === 'dmon') return { stdout: dmonText };
      throw new Error('unexpected command: ' + cmd);
    },
  });
  assert.ok(hwDmon.pcieSampling.includes('dmon'), `expected dmon sampling label, got ${hwDmon.pcieSampling}`);
  assert.deepEqual(hwDmon.gpus.map(g => [g.rxKBps, g.txKBps]), expected);
}

// 4. Both failing -> fail-soft null without throwing
const hwFailSoft = await readHardware({
  execImpl: async (cmd, args) => {
    if (cmd === 'nvidia-smi' && args[0]?.startsWith('--query-gpu=')) return { stdout: makeGpuCsv('P8') };
    throw new Error('sampling unavailable');
  },
});
assert.equal(hwFailSoft.available, true);
assert.deepEqual(hwFailSoft.gpus.map(g => [g.rxKBps, g.txKBps]), [
  [null, null],
  [null, null],
  [null, null],
  [null, null],
]);
assert.ok(hwFailSoft.pcieSampling.includes('unavailable'));

// Dynamic multimodal attachments (images + maxImages enforcement + video_frames + raw mp4 video + allowVideo=false rejection)
const attRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'sm75-att-64-'));
try {
  const att = new Attachments(attRoot);
  const png1x1 = Buffer.from(
    '89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082',
    'hex',
  );
  const meta = await att.upload((async function* () { yield png1x1; })(), 'qwen4-mm-test');
  const ok65Parts = [
    { type: 'text', text: 'compare 64 images' },
    ...Array.from({ length: 64 }, () => ({ type: 'image', attachmentId: meta.id })),
  ];
  assert.doesNotThrow(
    () => att.validate([{ role: 'user', content: ok65Parts }], 'qwen4-mm-test'),
    'attachments.mjs must allow 64 images (65 content parts)',
  );
  const bad66Parts = [...ok65Parts, { type: 'image', attachmentId: meta.id }];
  assert.throws(
    () => att.validate([{ role: 'user', content: bad66Parts }], 'qwen4-mm-test'),
    'attachments.mjs must reject >64 images by default',
  );

  // Dynamic maxImages: 16 enforcement
  const ok16Parts = [
    { type: 'text', text: 'compare 16 images' },
    ...Array.from({ length: 16 }, () => ({ type: 'image', attachmentId: meta.id })),
  ];
  assert.doesNotThrow(
    () => att.validate([{ role: 'user', content: ok16Parts }], 'qwen4-mm-test', { maxImages: 16 }),
    'attachments.mjs must allow 16 images when maxImages=16',
  );
  assert.throws(
    () => att.validate([{ role: 'user', content: [...ok16Parts, { type: 'image', attachmentId: meta.id }] }], 'qwen4-mm-test', { maxImages: 16 }),
    'attachments.mjs must reject 17 images when maxImages=16',
  );

  // video_frames expansion when allowVideo=true, rejection when allowVideo=false or > videoMaxFrames or maxVideos=0
  const vfMsg = [{
    role: 'user',
    content: [
      { type: 'text', text: 'describe motion' },
      { type: 'video_frames', frames: [meta.id, meta.id], fps: 2 },
    ],
  }];
  const vfExpanded = att.expand(vfMsg, 'qwen4-mm-test', true, true, { maxVideos: 2, videoMaxFrames: 32 });
  assert.equal(vfExpanded[0].content[1].type, 'video');
  assert.equal(vfExpanded[0].content[1].video.length, 2);
  assert.ok(vfExpanded[0].content[1].video.every(u => u.startsWith('data:image/png;base64,')));
  assert.equal(vfExpanded[0].content[1].fps, 2);
  assert.throws(
    () => att.expand(vfMsg, 'qwen4-mm-test', true, false, { maxVideos: 2, videoMaxFrames: 32 }),
    'video_frames must be rejected when allowVideo=false',
  );
  assert.throws(
    () => att.validate(vfMsg, 'qwen4-mm-test', { maxVideos: 0 }),
    'video_frames must be rejected when maxVideos=0',
  );
  assert.throws(
    () => att.validate([{
      role: 'user',
      content: [{ type: 'video_frames', frames: [meta.id, meta.id, meta.id], fps: 2 }],
    }], 'qwen4-mm-test', { maxVideos: 2, videoMaxFrames: 2 }),
    'video_frames exceeding videoMaxFrames must be rejected',
  );

  // Raw MP4 video upload & expand to video_url when allowVideo=true, rejection when allowVideo=false
  const miniMp4 = Buffer.from([
    0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70, // size=24, 'ftyp'
    0x69, 0x73, 0x6f, 0x6d, 0x00, 0x00, 0x02, 0x00, // 'isom', minor
    0x69, 0x73, 0x6f, 0x6d, 0x6d, 0x70, 0x34, 0x31, // compatible brands
  ]);
  const vidMeta = att.save(miniMp4, { profile: 'qwen4-mm-test', kind: 'video' });
  assert.equal(vidMeta.mime, 'video/mp4');
  const rawVidMsg = [{ role: 'user', content: [{ type: 'video', attachmentId: vidMeta.id }] }];
  const rawVidExpanded = att.expand(rawVidMsg, 'qwen4-mm-test', true, true, { maxVideos: 1 });
  assert.equal(rawVidExpanded[0].content[0].type, 'video_url');
  assert.ok(rawVidExpanded[0].content[0].video_url.url.startsWith('data:video/mp4;base64,'));
  assert.throws(
    () => att.expand(rawVidMsg, 'qwen4-mm-test', true, false, { maxVideos: 1 }),
    'raw mp4 video must be rejected when allowVideo=false',
  );
  assert.throws(
    () => att.validate(rawVidMsg, 'qwen4-mm-test', { maxVideos: 0 }),
    'raw mp4 video must be rejected when maxVideos=0',
  );
} finally {
  fs.rmSync(attRoot, { recursive: true, force: true });
}
const hasFlagPair = (argv, flag, val) => argv.some((tok, i) => tok === flag && String(argv[i + 1]) === String(val));
const q4AutoDef = resolveCard(templates, CARDS[1].id, { weight: 'nvfp4', tp: 4 });
const q4AutoPreview = formatSm75RtPreview(q4AutoDef);
const q4AutoPlan = buildSm75RtLaunchPlan(q4AutoDef, { bin: '/usr/local/bin/sm75-rt' });
assert.equal(flagOf(q4AutoPreview, '--max-images-per-prompt'), '32', 'card-rules.mjs preview must emit --max-images-per-prompt 32 for Qwen4 TP4 seqs=4');
assert.equal(flagOf(q4AutoPlan.args, '--max-images-per-prompt'), '32', 'dual_engine_adapter.mjs must emit --max-images-per-prompt 32 for Qwen4 TP4 seqs=4');
assert.equal(flagOf(q4AutoPreview, '--max-videos-per-prompt'), '2');
assert.equal(flagOf(q4AutoPlan.args, '--max-videos-per-prompt'), '2');
assert.equal(flagOf(q4AutoPreview, '--video-fps'), '2');
assert.equal(flagOf(q4AutoPlan.args, '--video-fps'), '2');
assert.equal(flagOf(q4AutoPreview, '--video-max-frames'), '16');
assert.equal(flagOf(q4AutoPlan.args, '--video-max-frames'), '16');
const q4LongDef = resolveCard(templates, CARDS[0].id, { weight: 'nvfp4', tp: 4 });
assert.equal(flagOf(formatSm75RtPreview(q4LongDef), '--max-images-per-prompt'), '64');
assert.equal(flagOf(buildSm75RtLaunchPlan(q4LongDef, { bin: '/usr/local/bin/sm75-rt' }).args, '--max-images-per-prompt'), '64');
assert.equal(flagOf(buildSm75RtLaunchPlan(q4LongDef, { bin: '/usr/local/bin/sm75-rt' }).args, '--video-max-frames'), '32');
assert.ok(!hasFlagPair(q4AutoPreview, '--max-num-batched-tokens', '5120'), 'card-rules.mjs preview must omit --max-num-batched-tokens 5120 on Qwen4 TP4 auto default');
assert.ok(!hasFlagPair(q4AutoPlan.args, '--max-num-batched-tokens', '5120'), 'dual_engine_adapter.mjs must omit --max-num-batched-tokens 5120 on Qwen4 TP4 auto default');

// Gate 1.5 QA-N regressions (4 P1 fixes):
// 1. Qwen4 TP8 (9216/10240) & 24G (6400/11520) default batches omitted under auto, upgraded to 12288 under '12288'.
for (const [cardIdx, sel, label] of [
  [1, { weight: 'fp8', method: 'dflash', tp: 8 }, 'TP8 FP8 9216'],
  [0, { weight: 'nvfp4', method: 'none', kv: 'nvfp4', tp: 8 }, 'TP8 NVFP4 10240'],
  [1, { weight: 'fp8', method: 'dflash', tp: 4, totalMiB: 24576 }, '24G TP4 FP8 6400'],
  [0, { weight: 'nvfp4', method: 'none', kv: 'nvfp4', tp: 8, totalMiB: 24576 }, '24G TP8 NVFP4 11520'],
]) {
  const autoProf = resolveCard(templates, CARDS[cardIdx].id, sel);
  assert.equal(flagOf(formatSm75RtPreview(autoProf), '--max-num-batched-tokens'), null, `${label} preview must omit default batch under auto`);
  assert.equal(flagOf(buildSm75RtLaunchPlan(autoProf, { bin: '/usr/local/bin/sm75-rt' }).args, '--max-num-batched-tokens'), null, `${label} adapter must omit default batch under auto`);
  const chunk12kProf = structuredClone(autoProf);
  delete chunk12kProf.cardEditor;
  chunk12kProf.prefillChunkMode = '12288';
  assert.equal(flagOf(formatSm75RtPreview(chunk12kProf), '--max-num-batched-tokens'), '12288', `${label} preview must upgrade to 12288 under prefillChunkMode=12288`);
  assert.equal(flagOf(buildSm75RtLaunchPlan(chunk12kProf, { bin: '/usr/local/bin/sm75-rt' }).args, '--max-num-batched-tokens'), '12288', `${label} adapter must upgrade to 12288 under prefillChunkMode=12288`);
}

// 2. Switching prefillChunkMode (12288 -> auto | 5120) clears manual.batch & cardEditor strip does not auto-pin manual.batch=12288.
let swDraft = choose(makeDraft(templates, c, f), 'prefillChunkMode', '12288');
swDraft = choose(swDraft, 'batch', '12288');
const swToAuto = choose(swDraft, 'prefillChunkMode', 'auto');
const swTo5k = choose(swDraft, 'prefillChunkMode', '5120');
assert.equal(swToAuto.manual.batch, undefined, 'switching prefillChunkMode 12288 -> auto must clear manual.batch');
assert.equal(swTo5k.manual.batch, undefined, 'switching prefillChunkMode 12288 -> 5120 must clear manual.batch');
const swToAutoMat = materialize(templates, c, f, swToAuto);
assert.equal(flagOf(buildSm75RtLaunchPlan(swToAutoMat, { bin: '/usr/local/bin/sm75-rt' }).args, '--max-num-batched-tokens'), null);
const chunk12kNoEd = structuredClone(materialize(templates, c, f, choose(makeDraft(templates, c, f), 'prefillChunkMode', '12288')));
delete chunk12kNoEd.cardEditor;
const chunk12kRound = makeDraft(templates, c, chunk12kNoEd);
assert.equal(chunk12kRound.manual.prefillChunkMode, '12288');
assert.equal(chunk12kRound.manual.batch, undefined, 'makeDraft after cardEditor strip must not auto-pin manual.batch=12288');

// 3. --limit-mm-per-prompt '{"image":0}' enables --vision off with Option A recommended --max-images-per-prompt (32 for seqs=4); values > 128 clamp to 128.
const makeMmProf = (imageCount) => {
  const p = structuredClone(q4AutoDef);
  delete p.disableVision;
  delete p.visionResidencyMode;
  delete p.maxImagesPerPrompt;
  if (p.env) delete p.env.SM75_VISION;
  p.args = p.args.filter((tok, idx, arr) => {
    if (tok === '--max-images-per-prompt' || tok === '--max-videos-per-prompt' || tok === '--video-fps' || tok === '--video-max-frames' || tok === '--vision' || tok === '--limit-mm-per-prompt') return false;
    if (idx > 0 && (arr[idx - 1] === '--max-images-per-prompt' || arr[idx - 1] === '--max-videos-per-prompt' || arr[idx - 1] === '--video-fps' || arr[idx - 1] === '--video-max-frames' || arr[idx - 1] === '--vision' || arr[idx - 1] === '--limit-mm-per-prompt')) return false;
    return true;
  });
  p.args.push('--limit-mm-per-prompt', JSON.stringify({ image: imageCount }));
  return p;
};
const mmZero = makeMmProf(0);
const mmZeroPrev = formatSm75RtPreview(mmZero);
const mmZeroPlan = buildSm75RtLaunchPlan(mmZero, { bin: '/usr/local/bin/sm75-rt' });
assert.equal(flagOf(mmZeroPrev, '--vision'), 'off', 'preview must enable --vision off for image:0');
assert.equal(flagOf(mmZeroPlan.args, '--vision'), 'off', 'adapter must enable --vision off for image:0');
assert.equal(flagOf(mmZeroPrev, '--max-images-per-prompt'), '32', 'preview must keep --max-images-per-prompt 32 for seqs=4 image:0');
assert.equal(flagOf(mmZeroPlan.args, '--max-images-per-prompt'), '32', 'adapter must keep --max-images-per-prompt 32 for seqs=4 image:0');
assert.equal(flagOf(mmZeroPrev, '--max-videos-per-prompt'), '0', 'preview must emit --max-videos-per-prompt 0 for image:0');
assert.equal(flagOf(mmZeroPlan.args, '--max-videos-per-prompt'), '0', 'adapter must emit --max-videos-per-prompt 0 for image:0');
assert.equal(flagOf(mmZeroPrev, '--video-fps'), null, 'preview must omit --video-fps for image:0');
assert.equal(flagOf(mmZeroPlan.args, '--video-fps'), null, 'adapter must omit --video-fps for image:0');
assert.equal(flagOf(mmZeroPrev, '--video-max-frames'), null, 'preview must omit --video-max-frames for image:0');
assert.equal(flagOf(mmZeroPlan.args, '--video-max-frames'), null, 'adapter must omit --video-max-frames for image:0');
const mmClamp = makeMmProf(256);
assert.equal(flagOf(formatSm75RtPreview(mmClamp), '--max-images-per-prompt'), '128', 'preview must clamp image > 128 to 128');
assert.equal(flagOf(buildSm75RtLaunchPlan(mmClamp, { bin: '/usr/local/bin/sm75-rt' }).args, '--max-images-per-prompt'), '128', 'adapter must clamp image > 128 to 128');

// 4. ensureSm75Optimizations(..., {upgradeDefaults: true}) upgrades legacy --limit-mm-per-prompt image: 8 / 16 to Option A default (64 for seqs=1, 32 for seqs=4).
for (const legacyImg of [8, 16]) {
  const up = ensureSm75Optimizations({
    id: `personal-mm-${legacyImg}`,
    personal: true,
    format: 'nvfp4',
    args: ['/models/Qwen4-35B-A3B-NVFP4', '--dtype', 'half', '--tensor-parallel-size', '4', '--limit-mm-per-prompt', JSON.stringify({ image: legacyImg })],
    env: {},
  }, { upgradeDefaults: true });
  assert.equal(JSON.parse(flagOf(up.args, '--limit-mm-per-prompt')).image, 64, `upgradeDefaults must raise legacy image:${legacyImg} (seqs=1) to 64`);
}

// Contract C-405: Qwen4 auto Chunk-12K omits --max-num-batched-tokens and passes --kv-cache-dtype fp8 by default,
// while --ssd-cache-dir /var/cache/sm75-ssd maps cleanly with zero forbidden clutter or LAN IP leaks.
const c405LanIpRe = new RegExp('\\b10\\.76\\.6\\.\\d+\\b');
const c405ClutterRe = new RegExp([
  'PAIR_SPLIT_KV', 'zstd', 'pinned_slots', 'read_threads',
  '/mnt/' + 'cache', 'vllm-' + '7200', 't10-' + 'oc',
  'Pure-' + 'Rust', '纯 ' + 'Rust',
].join('|'), 'i');
for (const [cardIdx, cardLabel] of [[0, 'qwen4-long'], [1, 'qwen4-multi']]) {
  const qCard = CARDS[cardIdx];
  const qBase = base[cardIdx];
  for (const weight of ['fp8', 'nvfp4']) {
    let qDraft = makeDraft(templates, qCard, qBase);
    qDraft = choose(qDraft, 'weight', weight);
    qDraft = choose(qDraft, 'prefillChunkMode', 'auto');
    const qAutoProf = materialize(templates, qCard, qBase, qDraft);
    const qAutoPrev = formatSm75RtPreview(qAutoProf);
    const qAutoPlan = buildSm75RtLaunchPlan(qAutoProf, { bin: '/usr/local/bin/sm75-rt' });
    assert.equal(selectionOf(qAutoProf).kv, 'fp8', `${cardLabel}/${weight} must default to FP8 KV`);
    assert.equal(flagOf(qAutoPrev, '--max-num-batched-tokens'), null, `${cardLabel}/${weight} preview auto Chunk-12K must omit --max-num-batched-tokens`);
    assert.equal(flagOf(qAutoPlan.args, '--max-num-batched-tokens'), null, `${cardLabel}/${weight} plan auto Chunk-12K must omit --max-num-batched-tokens`);
    assert.equal(flagOf(qAutoPrev, '--kv-cache-dtype'), 'fp8', `${cardLabel}/${weight} preview must pass --kv-cache-dtype fp8`);
    assert.equal(flagOf(qAutoPlan.args, '--kv-cache-dtype'), 'fp8', `${cardLabel}/${weight} plan must pass --kv-cache-dtype fp8`);

    const qNvOptProf = materialize(templates, qCard, qBase, choose(qDraft, 'kv', 'nvfp4'));
    assert.equal(flagOf(buildSm75RtLaunchPlan(qNvOptProf, { bin: '/usr/local/bin/sm75-rt' }).args, '--kv-cache-dtype'), 'nvfp4');
    assert.equal(flagOf(buildSm75RtLaunchPlan(qNvOptProf, { bin: '/usr/local/bin/sm75-rt' }).args, '--max-num-batched-tokens'), null);

    let qSsdDraft = choose(qDraft, 'ssdCacheDir', '/var/cache/sm75-ssd');
    qSsdDraft = choose(qSsdDraft, 'ssdCacheMaxGb', '256');
    const qSsdProf = materialize(templates, qCard, qBase, qSsdDraft);
    const qSsdPrev = formatSm75RtPreview(qSsdProf);
    const qSsdPlan = buildSm75RtLaunchPlan(qSsdProf, { bin: '/usr/local/bin/sm75-rt' });
    assert.equal(flagOf(qSsdPrev, '--max-num-batched-tokens'), null, `${cardLabel}/${weight}+SSD preview must omit --max-num-batched-tokens`);
    assert.equal(flagOf(qSsdPlan.args, '--max-num-batched-tokens'), null, `${cardLabel}/${weight}+SSD plan must omit --max-num-batched-tokens`);
    assert.equal(flagOf(qSsdPrev, '--kv-cache-dtype'), 'fp8');
    assert.equal(flagOf(qSsdPlan.args, '--kv-cache-dtype'), 'fp8');
    assert.equal(flagOf(qSsdPrev, '--ssd-cache-dir'), '/var/cache/sm75-ssd');
    assert.equal(flagOf(qSsdPlan.args, '--ssd-cache-dir'), '/var/cache/sm75-ssd');
    assert.equal(qSsdPlan.env.SM75_SSD_CACHE_DIR, '/var/cache/sm75-ssd');
    for (const blob of [qSsdPrev.join(' '), qSsdPlan.args.join(' '), JSON.stringify(qSsdPlan.env), JSON.stringify(qSsdPlan.displayCommand)]) {
      assert.ok(!c405ClutterRe.test(blob), `${cardLabel}/${weight}+SSD leaked forbidden clutter: ${blob}`);
      assert.ok(!c405LanIpRe.test(blob), `${cardLabel}/${weight}+SSD leaked LAN IP: ${blob}`);
    }
  }
}
for (const [uiName, uiBlob] of [['cardFaceHtml', cardFaceHtml], ['advHtml', advHtml], ['indexHtml', indexHtml], ['liveSummarySrc', liveSummarySrc]]) {
  assert.ok(!c405LanIpRe.test(uiBlob), `${uiName} must not leak LAN IP`);
  assert.ok(!c405ClutterRe.test(uiBlob), `${uiName} must not contain forbidden clutter`);
}

console.log('PASS SM75-RT Ultra v0.2.1: collapsed cards & quick-switch (card-apply/card-edit/panel-close/tpl-edit/tpl-close), hardware.mjs PCIe RX/TX (NVML + dmon fallback + fail-soft), attachments dynamic limits & video_frames/mp4, Option A image/video defaults & custom controls, UI copy hygiene, Qwen4 TP4/TP8/24G auto Chunk-12K default & QA-N regressions, C-405 auto Chunk-12K/FP8 KV/SSD hygiene, SM75_VISION ephemeral/resident/off & adapter parity, header version badge, diagnostics guards, TP8 auto-adapt, sm75-rt only launch & no Python fallback, save/default/apply');

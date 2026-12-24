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
const {CARDS,resolveCard,identify,selectionOf}=await import(pathToFileURL(path.join(src,'card-rules.mjs')));
const {Store}=await import(pathToFileURL(path.join(consoleRoot,'store.mjs')));
const {migrateCards, getRuntime, chooseDefault, syncBootPin, getPin, TEMPLATE_VERSION}=await import(pathToFileURL(path.join(consoleRoot,'card-store.mjs')));
const dir=process.argv[3] ?? fileURLToPath(new URL('../profiles/',import.meta.url));
const templates=fs.readdirSync(dir).filter(f=>f.endsWith('.json')).map(f=>{
  const p=JSON.parse(fs.readFileSync(path.join(dir,f)));
  p.args=p.args.map(a=>a.replaceAll('${MODEL}',p.defaultModel).replaceAll('${DRAFT_MODEL}',p.defaultDraftModel||''));
  return p;
});
const base=CARDS.map(c=>resolveCard(templates,c.id));
assert.equal(templates.length,14);
for(const p of templates){
  const card=CARDS.find(c=>c.id===identify(p)),s=makeDraft(templates,card,p);
  const x=materialize(templates,card,p,s);
  assert.deepEqual(selectionOf(x),selectionOf(p), p.id);
}
const c=CARDS[1], f=base[1];
for (const [count,ref] of [[1,'1,048,576'],[2,'942,080'],[4,'436,480']]) {
  const data=resolveCard(templates,CARDS[count===1?0:1].id,{weight:'nvfp4',seqs:count});
  assert.equal(nativeLimit(data),1048576);
  assert(referenceWindow(data,templates).includes(ref));
  assert.equal(referenceWindow(data,templates,[{path:data.args[0],context:{maxModelLen:65536}}]),'');
  data.args[data.args.indexOf('--gpu-memory-utilization')+1]='0.80';
  assert.equal(referenceWindow(data,templates),'');
}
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
pick('cache','lmcache');assert.equal(selectionOf(build()).cache,'lmcache');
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
const action=async(doIt)=>handlers.click({target:{closest:()=>({dataset:{do:doIt}})}});
const change=(field,value)=>handlers.change({target:{dataset:{field},value}});
globalThis.confirm=()=>true;
await ui.sync(base,[],settings);
assert(!root.innerHTML.includes('data-field="moeCalib"'));
assert(root.innerHTML.includes('SM75 全栈性能优化已默认开启'));
assert(root.innerHTML.includes('原生 8 专家（默认，无需范数校准）'));
assert(root.innerHTML.includes('rc-badge-ok">EP4<'));
ui.runtime({profile:f.id,phase:'ready',runningProfile:f,maxModelLen:262144,kvPoolTokens:393000});
assert.equal(root.innerHTML.match(/ data-card=/g).length,4);
const old=live.innerHTML;
assert(old.includes('393,000'));
change('weight','nvfp4');
assert(!live.innerHTML.includes('393,000'));
assert(root.innerHTML.includes('436,480'));
assert(!root.innerHTML.includes('value="streaming"'));
assert(root.innerHTML.includes('单步最大处理 token 数'));
await action('save');
assert.deepEqual(calls,['/console-api/profiles']);
assert.equal(base[1].format,'nvfp4');assert(!live.innerHTML.includes('393,000'));
ui.runtime({profile:f.id,phase:'ready',runningProfile:base[1],maxModelLen:401920,kvPoolTokens:1609024});
assert(live.innerHTML.includes('401,920') && live.innerHTML.includes('1,609,024'));
await action('pin');assert(calls.at(-1).endsWith('/default'));
await action('apply');assert(calls.at(-1).endsWith('/apply'));
await handlers.click({target:{closest:()=>({dataset:{card:CARDS[0].id}})}});
assert(root.innerHTML.includes('data-field="seqs"'));
assert(root.innerHTML.includes('data-seqs="4"'));
assert.equal(selectionOf(base[0]).seqs,1);
await handlers.click({target:{closest:()=>({dataset:{do:'seq',seqs:'2'}})}});
assert(root.innerHTML.includes('942,080'));
await action('save');
assert.equal(selectionOf(base[0]).seqs,2);
assert.equal(selectionOf(base[0]).threshold,2560);
await handlers.click({target:{closest:()=>({dataset:{do:'seq',seqs:'4'}})}});
assert(root.innerHTML.includes('436,480'));
await action('save');
assert.equal(selectionOf(base[0]).seqs,4);
assert.equal(selectionOf(base[0]).threshold,1920);
await handlers.click({target:{closest:()=>({dataset:{do:'restore',key:'seqs'}})}});
await action('save');
assert.equal(selectionOf(base[0]).seqs,1);
assert.equal(selectionOf(base[0]).threshold,0);
assert(!base[0].env.SM75_FOUR_WAY_PREFILL);
globalThis.confirm=()=>false;
change('cache','lmcache');
assert.equal(ui.dirty(),false);
// TP4 + EP4 default ON, opt-out toggle & auto-clear when switching TP4 EP4 -> TP8
let epState = makeDraft(templates, c, f);
assert.equal(selectionOf(materialize(templates, c, f, epState)).ep, true);
epState = choose(epState, 'ep', false);
const epOffOut = materialize(templates, c, f, epState);
assert.equal(selectionOf(epOffOut).ep, false);
assert.ok(!epOffOut.args.includes('--enable-expert-parallel'));
const epOffRound = makeDraft(templates, c, epOffOut);
assert.equal(selectionOf(materialize(templates, c, epOffOut, epOffRound)).ep, false);
let epOnState = choose(epOffRound, 'ep', true);
const epOut = materialize(templates, c, epOffOut, epOnState);
assert.equal(selectionOf(epOut).ep, true);
assert.ok(epOut.args.includes('--enable-expert-parallel'));
const epRound = makeDraft(templates, c, epOut);
assert.equal(selectionOf(materialize(templates, c, epOut, epRound)).ep, true);
const epToTp8 = choose(epRound, 'tp', '8');
const epToTp8Out = materialize(templates, c, epOut, epToTp8);
assert.equal(selectionOf(epToTp8Out).tp, 8);
assert.equal(selectionOf(epToTp8Out).ep, false);
assert.ok(!epToTp8Out.args.includes('--enable-expert-parallel'));

// Personal template Store CRUD + UI edit / rename / apply / delete + SQLite speedtest history
const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'sm75-store-test-'));
try {
  const st = new Store(tmpRoot);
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
  assert(tplRoot.innerHTML.includes('个人模板'));
  assert(tplRoot.innerHTML.includes('data-do="tpl-save"'));
  await tplHandlers.click({target:{closest:()=>({dataset:{do:'tpl-apply', tplId: renamedTpl.id}})}});
  assert(tplCalls.at(-1)[0].endsWith('/apply'));
  await tplHandlers.click({target:{closest:()=>({dataset:{do:'tpl-delete', tplId: renamedTpl.id}})}});
  assert(tplCalls.at(-1)[0].endsWith('/delete'));
  assert.equal(st.list('template').length, 0);

  // Verify beta9 -> v0.1.8 migration resets stale 5376/1280, 4096 & static 262144 while keeping user seqs & custom k
  assert.equal(TEMPLATE_VERSION, 'v0.1.8');
  const staleProfile = resolveCard(templates, CARDS[0].id, {weight: 'nvfp4', method: 'none', kv: 'fp8', seqs: 4, context: 262144, batch: 5376, threshold: 1280});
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

  // Verify beta10 -> beta11 upgrade refreshes stale cards-v1/boot pin snapshot
  const upgradedRow = resolveCard(templates, CARDS[0].id, {weight: 'nvfp4', kv: 'nvfp4', method: 'dflash'});
  const staleVllmPin = resolveCard(templates, CARDS[0].id, {method: 'none', kv: 'fp8'});
  const pinMigFile = path.join(tmpRoot, 'profiles-pin.json');
  const pinMigRows = [upgradedRow, base[1], base[2], base[3]];
  fs.writeFileSync(pinMigFile, JSON.stringify(pinMigRows));
  st.saveSettings({defaultProfile: CARDS[0].id, autoStart: true}, pinMigRows);
  st.put('cards-v1', 'boot', {id: CARDS[0].id, snapshot: staleVllmPin, envId: ''});
  st.put('cards-v1', 'migration', {version: 2, templateVersion: 'v0.1.8-beta10', delta: {}, retained: [], legacyIds: [], createdAt: Date.now()});
  const pinMigrated = migrateCards({file: pinMigFile, store: st, base: templates, rows: pinMigRows});
  const refreshedPin = getPin(st, pinMigrated.profiles, {}, pinMigrated.alias);
  assert.equal(selectionOf(refreshedPin).method, 'dflash', 'beta10 -> beta11 upgrade must refresh stale boot pin snapshot');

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
    // Applying default card (create=true) creates/updates pin to the applied spec config
    const appliedDflash = resolveCard(templates, CARDS[0].id, {weight: 'nvfp4', kv: 'nvfp4', method: 'dflash'});
    assert.equal(syncBootPin(pinStore, appliedDflash, {}, {create: true}), true);
    const pinned1 = getPin(pinStore, [appliedDflash, base[1], base[2], base[3]], {}, () => null);
    assert.equal(selectionOf(pinned1).method, 'dflash');
    assert.equal(selectionOf(pinned1).kv, 'nvfp4');
    // Applying a non-default card must NOT overwrite default card's boot pin
    assert.equal(syncBootPin(pinStore, base[1], {}, {create: true}), false);
    assert.equal(getPin(pinStore, [appliedDflash, base[1], base[2], base[3]], {}, () => null)?.id, CARDS[0].id);
    // Starting an already-pinned default card with updated config (create=false) refreshes existing pin
    const appliedMtp = resolveCard(templates, CARDS[0].id, {weight: 'nvfp4', kv: 'nvfp4', method: 'mtp'});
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

  // Verify P0 regression guards in server.mjs: profile(id) lookup order + syncBootPin on ready start
  const serverSrc = fs.readFileSync(path.join(consoleRoot, 'server.mjs'), 'utf8');
  const profFn = serverSrc.match(/function profile\(id\)\s*\{[\s\S]*?\n\}/)?.[0] || '';
  assert.ok(profFn.includes('profiles.find'), 'profile(id) must look up saved profiles');
  assert.ok(profFn.indexOf('profiles.find') < profFn.indexOf('standalone?.engine?.id'), 'saved profiles[] must take precedence over stale standalone.engine.profile');
  assert.ok(serverSrc.includes('syncBootPin(store, target, process.env, {create: apply});'), 'server.mjs must sync boot pin after ready launch');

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
  st.close();
} finally {
  fs.rmSync(tmpRoot, {recursive: true, force: true});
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

// Pure-Python vLLM getRuntime snapshot check
const rtSnap = getRuntime({
  id: base[0].id,
  phase: 'ready',
  profile: base[0],
  launch: { command: ['vllm', 'serve', ...base[0].args], capacity: 'GPU KV cache size: 524,288 tokens, Maximum concurrency for 262,144 tokens per request: 2.00x' },
}, () => 262144);
assert.equal(rtSnap.maxModelLen, 262144);
assert.equal(rtSnap.kvPoolTokens, 524288);
assert.equal(rtSnap.runningProfile.id, base[0].id);

console.log('PASS 14 inputs, selection, conflict, LMCache restore, metadata, four cards, TP8 auto-adapt, runtime isolation, save/default/apply');

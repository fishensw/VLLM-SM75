// Card persistence is deliberately separate from immutable template discovery.
import fs from 'node:fs';
import path from 'node:path';
import {isDeepStrictEqual as same} from 'node:util';
import {fileURLToPath} from 'node:url';
import {CARDS, LEGACY_IDS, identify, resolveCard, selectionOf, validateCard, ensureSm75Optimizations} from './public/card-rules.mjs';
import {argValue} from './public/context-config.js';
import {persistProfiles} from './profile-delete.mjs';

export const isCard = id => CARDS.some(card => card.id === id);
export const isOld = id => LEGACY_IDS.includes(id);
export const cardId = id => identify(id) || id;
const directory = fileURLToPath(new URL('../legacy-profiles/', import.meta.url));
const copy = structuredClone;
const key = 'cards-v1';
export const TEMPLATE_VERSION = 'v0.2.0.0-rt-ultra';

const LEGACY_BATCH_DEFAULTS = new Set([4096, 5120, 5376, 8192, 9216, 10240]);
const LEGACY_THRESHOLD_DEFAULTS = new Set([0, 1280, 1920, 2048, 2560]);
const LEGACY_CONTEXT_DEFAULTS = new Set([131072, 196608, 262144]);

function betaRank(version = '') {
  const m = /^v(\d+)\.(\d+)\.(\d+)(?:\.\d+)?(?:-beta(\d*))?/.exec(String(version || ''));
  if (!m) return 0;
  const [, maj, min, pat, beta] = m;
  const suffix = beta === undefined ? 999 : (beta === '' ? 1 : Number(beta));
  return (Number(maj) * 1e6 + Number(min) * 1e4 + Number(pat) * 100) * 1000 + suffix;
}

function refreshBuiltinCard(base, current, normalize, fromVersion = '') {
  try {
    const sel = selectionOf({...current, engineRuntime: 'sm75-rt'});
    const rank = betaRank(fromVersion);
    const isPreBeta9 = rank < betaRank('v0.1.8-beta9');
    const isPreBeta10 = rank < betaRank('v0.1.8-beta10');
    const isPreBeta11 = rank < betaRank('v0.1.8-beta11');
    if (isPreBeta9 && current.id.startsWith('qwen4-') && sel.tp === 4) {
      sel.ep = 4;
    }
    if (isPreBeta10) {
      if (LEGACY_BATCH_DEFAULTS.has(sel.batch)) delete sel.batch;
      if (LEGACY_THRESHOLD_DEFAULTS.has(sel.threshold)) delete sel.threshold;
    }
    if (isPreBeta11 && LEGACY_CONTEXT_DEFAULTS.has(sel.context)) {
      delete sel.context;
    }
    if (sel.cache === 'lmcache') {
      sel.cache = 'native';
      delete sel.lmcache;
    }
    sel.engineRuntime = 'sm75-rt';
    if (current.env?.CUDA_VISIBLE_DEVICES) {
      sel.cudaVisibleDevices = current.env.CUDA_VISIBLE_DEVICES;
    }
    const rebuilt = resolveCard(base, current.id, sel);
    if (current.power) rebuilt.power = copy(current.power);
    if (current.denseQuant) rebuilt.denseQuant = current.denseQuant;
    if (current.lmHeadQuant) rebuilt.lmHeadQuant = current.lmHeadQuant;
    if (current.disableVision === true) rebuilt.disableVision = true;
    rebuilt.engineRuntime = 'sm75-rt';
    if (current.args?.[0] && current.args[0] !== '${MODEL}') rebuilt.args[0] = current.args[0];
    const hfOv = argValue(current.args || [], '--hf-overrides');
    if (hfOv) {
      const idx = rebuilt.args.indexOf('--hf-overrides');
      if (idx >= 0) rebuilt.args[idx + 1] = hfOv;
      else rebuilt.args.push('--hf-overrides', hfOv);
    }
    const visionArg = argValue(current.args || [], '--vision');
    if (visionArg) {
      const idx = rebuilt.args.indexOf('--vision');
      if (idx >= 0) rebuilt.args[idx + 1] = visionArg;
      else rebuilt.args.push('--vision', visionArg);
    }
    rebuilt.env = {...rebuilt.env};
    if (current.env && typeof current.env === 'object') {
      for (const [k, v] of Object.entries(current.env)) {
        if (k === 'VLLM_SM75_OVERRIDES' || k === 'SM75_VISION' || k.startsWith('NCCL_')) {
          rebuilt.env[k] = v;
        }
      }
      if (current.env.CUDA_VISIBLE_DEVICES) {
        const parts = String(current.env.CUDA_VISIBLE_DEVICES).split(',').map(s => s.trim()).filter(Boolean);
        const worldSize = (Number(sel.tp) || 4) * (Number(sel.dp) || 1);
        if (parts.length === worldSize && parts.every(p => /^\d+$/.test(p)) && new Set(parts).size === worldSize) {
          rebuilt.env.CUDA_VISIBLE_DEVICES = parts.join(',');
        }
      }
    }
    if (typeof current.cardEditor?.manual?.extra === 'string' && current.cardEditor.manual.extra.trim()) {
      try {
        const extraArgs = JSON.parse(current.cardEditor.manual.extra);
        if (Array.isArray(extraArgs) && extraArgs.length && extraArgs.every(x => typeof x === 'string')) {
          const existingFlags = new Set(rebuilt.args.slice(1).filter(t => /^--?[A-Za-z]/.test(t)).map(t => t.split('=')[0]));
          if (!existingFlags.has(extraArgs[0].split('=')[0])) {
            rebuilt.args.push(...extraArgs);
          }
        }
      } catch {}
    }
    return normalize(validateCard(rebuilt));
  } catch {
    return current;
  }
}

function upgradeStoredTemplates(store, settings) {
  const rows = store.list('template');
  for (const row of rows) {
    if (!row?.id || !row?.profile) continue;
    const p = copy(row.profile);
    const origCardId = p.sourceCardId || identify(p);
    if (origCardId) p.sourceCardId = origCardId;
    p.personal = true;
    if (!p.id || isCard(p.id) || isOld(p.id)) {
      p.id = 'tpl-' + String(row.id).replace(/[^a-z0-9]/gi, '').slice(0, 12).toLowerCase();
    }
    if (process.env.SM75_SINGLE_CONTAINER === '1') {
      p.backend = 'native';
      p.port = 8000;
      if (settings?.cacheRoot) p.cacheRoot = settings.cacheRoot;
      delete p.image;
    }
    const upgraded = ensureSm75Optimizations({...p, engineRuntime: 'sm75-rt'}, {upgradeDefaults: true});
    upgraded.engineRuntime = 'sm75-rt';
    delete upgraded.cardEditor;
    store.put('template', row.id, {...row, profile: upgraded});
  }
}

export function readTemplates(dir=directory) {
  return LEGACY_IDS.map(id => {
    const row = JSON.parse(fs.readFileSync(path.join(dir, id+'.json'),'utf8'));
    if (row.id !== id || !row.defaultModel || !row.args?.length) throw Error('模板缺失或无效 '+id);
    row.args = row.args.map(arg => arg.replaceAll('${MODEL}',row.defaultModel)
      .replaceAll('${DRAFT_MODEL}',row.defaultDraftModel || ''));
    return row;
  });
}

function difference(base, actual) {
  const set = Object.fromEntries(Object.entries(actual).filter(([k,v]) => !same(base[k],v)));
  const remove = Object.keys(base).filter(k=>!Object.hasOwn(actual,k));
  return Object.keys(set).length || remove.length ? {set,remove} : null;
}
function restore(base, delta) {
  const p = copy({...base,...delta?.set});
  for (const k of delta?.remove || []) delete p[k];
  return p;
}

export function canonical(p) {
  if (!isOld(p?.id)) return copy(p);
  const id=cardId(p.id);
  return {...copy(p), id, name:CARDS.find(c=>c.id===id).name};
}

export function readyTemplates(dir=directory) {
  const base = readTemplates(dir);
  return CARDS.map(card=>validateCard(resolveCard(base,card.id)));
}

export function migrateCards({file,store,base=readTemplates(),rows,normalize=p=>p,requested=''}) {
  const state=store.get(key,'migration');
  const settings=store.settings();
  const snapshot=file+'.pre-cards-v1';
  if(!state && fs.existsSync(snapshot) && rows.some(p=>isCard(p.id)) && !rows.some(p=>isOld(p.id))) rows=JSON.parse(fs.readFileSync(snapshot,'utf8'));
  const preferred=requested || settings.defaultProfile;
  const removed=id=>!!store.get('profile-deletion',id);
  const byId=new Map();
  for(const p of rows){
    if (byId.has(p.id)) throw Error('配置 ID 重复，请先核对 '+p.id);
    byId.set(p.id,p);
  }
  const delta={...state?.delta};
  const extras=[];
  const retained=[];
  for(const source of base){
    const candidate=byId.get(source.id);
    if(!candidate)continue;
    const change=difference(source,candidate);
    if(change)delta[source.id]=change;
    // A user's customized version that cannot become an editable card must
    // remain reachable independently. Preserve variable-arity / unknown flags.
    const unchanged=normalize(copy(source));
    const saved=normalize(copy(candidate));
    const clean=p=>{
      const a=copy(p);
      // The manager moves the served name to the end and may append disabled sleep.
      const who=argValue(a.args,'--served-model-name');
      for(const [flag,value] of [['--served-model-name',who],['--auto-sleep-idle-timeout','0']]){
        const i=a.args.indexOf(flag);
        if(i>=0 && a.args[i+1]===value && i===a.args.lastIndexOf(flag))a.args.splice(i,2);
      }
      return [a,who];
    };
    if(!same(clean(unchanged),clean(saved))){
      retained.push(candidate.id);
      const id='kept-'+candidate.id.slice(0,43);
      if(byId.has(id)||extras.some(p=>p.id===id))throw Error('已有同名自定义配置 '+id);
      extras.push({...copy(candidate),id,name:'已保留 · '+candidate.name});
    }
  }
  const legacy=base.map(row=>restore(row,delta[row.id]));
  const alias=id=>legacy.find(row=>row.id===id && !removed(id) && !removed(cardId(id)));
  const needsTemplateUpgrade = state?.templateVersion !== TEMPLATE_VERSION;
  const upgraded=[];
  for(const card of CARDS){
    const current=byId.get(card.id);
    if(current) {upgraded.push(needsTemplateUpgrade ? refreshBuiltinCard(base, current, normalize, state?.templateVersion || '') : current);continue;}
    if (removed(card.id))continue;
    const preferredRow=alias(preferred);
    const selected=preferredRow && cardId(preferred)===card.id?preferredRow:null;
    const candidate=selected?canonical(selected):resolveCard(base,card.id);
    upgraded.push(normalize(validateCard(candidate)));
  }
  const personal=rows.filter(p=>!isOld(p.id)&&!isCard(p.id)).map(p =>
    needsTemplateUpgrade ? normalize(ensureSm75Optimizations({...p, engineRuntime: 'sm75-rt'}, {upgradeDefaults: true})) : p
  );
  const profiles=[...upgraded,...personal,...extras];
  const legacyIds=rows.filter(p=>isOld(p.id)).map(p=>p.id);
  if(!state||needsTemplateUpgrade||legacyIds.length||!same(profiles,rows)){
    const adjusted={...settings};
    for(const field of ['defaultProfile','defaultChatProfile']){
      if(isOld(adjusted[field])) {
        adjusted[field]=alias(adjusted[field])?cardId(adjusted[field]):'';
        if(!adjusted[field] && field==='defaultProfile')adjusted.autoStart=false;
      }
    }
    const original=fs.existsSync(file)?fs.readFileSync(file):null;
    if(original && !fs.existsSync(snapshot))fs.writeFileSync(snapshot,original,{flag:'wx',mode:0o600});
    // An atomic JSON rename and SQL commit cannot be a single filesystem
    // transaction. Replay from the original on an interrupted first migration.
    store.db.exec('BEGIN IMMEDIATE');
    try {
      store.put(key,'migration',{version:2,templateVersion:TEMPLATE_VERSION,delta,retained,legacyIds,createdAt:Date.now()});
      store.put('settings','main',adjusted);
      if(!state && isOld(preferred) && alias(preferred))store.put(key,'boot',{legacy:preferred,id:cardId(preferred)});
      else if(needsTemplateUpgrade) {
        upgradeStoredTemplates(store, adjusted);
        const pin=store.get(key,'boot');
        if(pin?.snapshot && isCard(pin.id)) {
          const fresh=profiles.find(p=>p.id===pin.id);
          if(fresh) store.put(key,'boot',{...pin,snapshot:copy(fresh)});
        }
      }
      persistProfiles(file,profiles);
      store.db.exec('COMMIT');
    } catch(e) {
      try {store.db.exec('ROLLBACK');} catch {}
      if(original)persistProfiles(file,rows);
      throw e;
    }
  }
  return {profiles,legacy:legacy.filter(x=>alias(x.id)),alias,base};
}

export function chooseDefault(store,profiles,p,environment,updates={autoStart:true}){
  store.db.exec('BEGIN IMMEDIATE');
  try {
    const settings=store.saveSettings({...updates,defaultProfile:p.id},profiles);
    store.put(key,'boot',{id:p.id,snapshot:copy(p),envId:environment.SM75_DEFAULT_PROFILE || ''});
    store.db.exec('COMMIT');
    return settings;
  } catch(e) {store.db.exec('ROLLBACK'); throw e;}
}

// Keep the default boot pin synchronized once a modified default card is
// actually launched & ready (unsaved/unapplied drafts still never mutate boot).
export function syncBootPin(store,p,environment=process.env,{create=false}={}){
  if(!p?.id || environment.SM75_LAUNCH_PROFILE)return false;
  if(store.settings().defaultProfile!==p.id)return false;
  const existing=store.get(key,'boot');
  if(!existing && !create)return false;
  store.put(key,'boot',{id:p.id,snapshot:copy(p),envId:environment.SM75_DEFAULT_PROFILE || ''});
  return true;
}

// A saved draft must not change the exact previous launch on a manager restart.
export function getPin(store,profiles,env,alias){
  const pin=store.get(key,'boot');
  if(!pin || env.SM75_LAUNCH_PROFILE || !profiles.some(p=>p.id===pin.id))return null;
  if(store.settings().defaultProfile!==pin.id)return null;
  if(pin.snapshot && pin.envId===(env.SM75_DEFAULT_PROFILE||''))return copy(pin.snapshot);
  if(pin.legacy && !env.SM75_DEFAULT_PROFILE && alias(pin.legacy))return canonical(alias(pin.legacy));
  return null;
}

export function getRuntime(engine,resolved){
  const ready=engine?.phase==='ready';
  const match=ready && engine.launch?.capacity?.match(/GPU KV cache size: ([\d,]+) tokens/);
  const p=engine?.profile;
  let active=null;
  if(p){
    const {id,name,format,modelFamily,port,power,env,args,denseQuant,lmHeadQuant}=p;
    active={id,name,format,modelFamily,port,power,
      engineRuntime:'sm75-rt',
      ...(denseQuant ? {denseQuant} : {}),
      ...(lmHeadQuant ? {lmHeadQuant} : {}),
      args,
      env:Object.fromEntries(Object.entries(env||{}).filter(([k])=>
        /^(SM75_FP8_WINDOWS|SM75_FOUR_WAY_PREFILL|SM75_FIT_FP8_PER_SEQ|SM75_DENSE_QUANT|SM75_LM_HEAD_QUANT|VLLM_KV_CACHE_LAYOUT|VLLM_SM75_PROFILE|VLLM_SM75_OVERRIDES)$/.test(k)))};
  }
  const activeRuntime='sm75-rt';
  const requestedRuntime='sm75-rt';
  return {runningProfile:active, maxModelLen:ready?(resolved(p)??(Number(argValue(p.args,'--max-model-len'))>0?Number(argValue(p.args,'--max-model-len')):null)):null,
    kvPoolTokens:match?Number(match[1].replaceAll(',','')):null,
    engineRuntime:activeRuntime,
    requestedRuntime,
    fallbackUsed:false,
    fallbackReason:null};
}

export function editSettings(store,profiles,b,env,lookup){
  const next={...b};
  for(const k of ['defaultProfile','defaultChatProfile'])if(next[k])next[k]=cardId(next[k]);
  if(next.defaultProfile && next.defaultProfile!==store.settings().defaultProfile)
    return chooseDefault(store,profiles,lookup(b.defaultProfile),env,next);
  return store.saveSettings(next,profiles);
}

// When a saved selection replaces the historical Docker default, the original
// checkpoint pair belongs to the previous card. Explicit custom paths still win.
export function bootEnv(templates, selected, env){
  const result={...env};
  if(!isCard(cardId(selected.id)))return result;
  const prior=templates.find(t=>t.id===env.SM75_DEFAULT_PROFILE) ||
    templates.find(t=>t.args[0]===env.MODEL);
  if(prior && selected.args[0]!==prior.args[0] && env.MODEL===prior.args[0]){
    delete result.MODEL;
    if(env.SERVED_MODEL_NAME===argValue(prior.args,'--served-model-name'))delete result.SERVED_MODEL_NAME;
  }
  return result;
}

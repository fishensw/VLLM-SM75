// SPDX-License-Identifier: Apache-2.0
// Four durable card identities. The editor owns a private draft; only a POST commits it.
import {CARDS, identify, selectionOf, resolveCard, validateCard, recommend, conflict} from './card-rules.mjs';
import {argValue, setArg, validateContextArgs} from './context-config.js';
import {validateLMCacheProfile} from './lmcache-config.js';

const copy = value => structuredClone(value);
const eq = (a,b) => JSON.stringify(a) === JSON.stringify(b);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = n => Number(n)>0 ? Number(n).toLocaleString('en-US') : '启动后拟合';
const methods = {dflash:'DFlash2',mtp:'MTP',dspark:'DSpark',none:'关闭'};
const cacheNames = {native:'原生 CPU KV',none:'关闭',lmcache:'LMCache · 实验',custom:'自定义连接器'};
const flags = {tp:'--tensor-parallel-size',pcp:'--prefill-context-parallel-size',
  dcp:'--decode-context-parallel-size',util:'--gpu-memory-utilization',
  batch:'--max-num-batched-tokens',threshold:'--long-prefill-token-threshold',
  context:'--max-model-len',cpuGiB:'--kv-offloading-size'};
const switches = {prefix:'--enable-prefix-caching',checkpoint:'--enable-mamba-shared-prefix-checkpoint',
  leaf:'--prefix-cache-leaf-last'};
const captions = {weight:'权重',kv:'主 KV',method:'推测解码',seqs:'并发数（seq）',context:'上下文',
  tp:'TP',pcp:'PCP',dcp:'DCP',util:'显存比例',batch:'批预算',threshold:'长预填充阈值',
  draftTokens:'草稿数',draftModel:'草稿路径',graph:'CUDA Graph',prefix:'前缀缓存',
  checkpoint:'共享检查点',gds:'GDS',leaf:'Leaf-Last',cpuGiB:'CPU KV (GiB)',cache:'缓存后端',
  expertsPerTok:'激活专家数 (top-k)',moeCalib:'MoE 范数校准',
  extra:'扩展参数',cpu:'LMCache 内存 (GiB)',chunk:'块大小 (tokens)',disk:'磁盘目录',
  free:'最少磁盘余量 (GiB)',rpc:'RPC 端口',http:'HTTP 端口',
  powerMode:'电源模式',powerIdle:'空闲进 P8（秒）',powerUtil:'负载阈值（%）',powerConfirm:'确认时长（秒）',
  powerLow:'P8 值',powerHigh:'高态值',powerPoll:'轮询间隔（秒）',powerGpus:'管理 GPU',sleepIdle:'空闲休眠（分钟）'};
const powerFields={powerMode:'mode',powerIdle:'idleSeconds',powerUtil:'util',powerConfirm:'confirm',
  powerLow:'low',powerHigh:'high',powerPoll:'poll',powerGpus:'gpus'};
const powerDefaults={mode:'pstate',idleSeconds:1,util:5,confirm:0,low:8,high:16,poll:5,gpus:'0,1,2,3'};
const lmFields={cpu:'cpuGiB',chunk:'chunkSize',disk:'diskPath',free:'minFreeDiskGiB',rpc:'port',http:'httpPort'};
const lmDefaults={cpuGiB:8,chunkSize:640,diskPath:'',minFreeDiskGiB:4,port:5555,httpPort:5556};
const primary=['weight','method','kv','tp','seqs'];
const branchKey=s=>s.weight+'-'+s.method;
const visibleCard = p=>CARDS.find(c=>c.id===p?.id && identify(p)===c.id);
const jsonArg=(args,key)=>JSON.parse(argValue(args,key,'{}') || '{}');
const has=(args,key)=>args.some(a=>a===key || a.startsWith(key+'='));
const option = (id,label,value,disabled=false) => '<option value="'+esc(id)+'"'+
  (String(id)===String(value)?' selected':'')+(disabled?' disabled':'')+'>'+esc(label)+'</option>';
const list = (key, choices, value, attrs='')=>'<select data-field="'+key+'" aria-label="'+esc(captions[key]||key)+'" '+attrs+'>'+
  choices.map(([id,label,disabled])=>option(id,label,value,disabled)).join('')+'</select>';
const btn=(action,title,extra='')=>'<button type="button" data-do="'+action+'" '+extra+'>'+esc(title)+'</button>';

// Keep entire unknown option groups, including repeated flags and multi-value args.
function groups(args) {
  const all=[];
  for (const token of args.slice(1)) {
    if (/^--?[A-Za-z]/.test(token) || !all.length) all.push([]);
    all.at(-1).push(token);
  }
  return all;
}
const groupKey = a=>a[0].split('=')[0];
const reserved=new Set([...Object.values(flags), ...Object.values(switches), '--kv-cache-dtype',
  '--max-num-seqs','--compilation-config','--speculative-config','--kv-transfer-config',
  '--kv-offloading-backend','--prefix-cache-eviction','--prefix-cache-leaf-idle-seconds',
  '--prefill-cost-coefficients','--auto-sleep-idle-timeout','--hf-overrides','--api-key','--model','--host','--port']);
const layoutKeys=['CUDA_VISIBLE_DEVICES','NCCL_P2P_LEVEL','NCCL_SOCKET_IFNAME','VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC','VLLM_KV_CACHE_LAYOUT','VLLM_SM75_PROFILE','VLLM_SM75_OVERRIDES','VLLM_SM75_QSA_FLASHINFER_PREFILL','SM75_FP8_WINDOWS','SM75_FOUR_WAY_PREFILL','SM75_FIT_FP8_PER_SEQ','VLLM_GPU_SYNC_CHECK'];
function normPower(p) {
  const q=p?.power||{};
  const idle=q.idleSeconds??(q.idleMinutes!=null?q.idleMinutes*60:powerDefaults.idleSeconds);
  return {
    mode:q.mode||powerDefaults.mode,
    idleSeconds:Number(idle),
    util:Number(q.util??powerDefaults.util),
    confirm:Number(q.confirm??powerDefaults.confirm),
    low:Number(q.low??powerDefaults.low),
    high:Number(q.high??powerDefaults.high),
    poll:Number(q.poll??powerDefaults.poll),
    gpus:typeof q.gpus==='string'&&q.gpus.trim()?q.gpus.trim():powerDefaults.gpus,
  };
}
function fieldValues(p) {
  const sel=selectionOf(p), args=p.args, pw=normPower(p);
  const sleepSec=Number(argValue(args,'--auto-sleep-idle-timeout',0));
  const hfOv=jsonArg(args,'--hf-overrides');
  const kOv=hfOv?.text_config?.num_experts_per_tok ?? hfOv?.num_experts_per_tok;
  const vals={...sel, graph:jsonArg(args,'--compilation-config').cudagraph_mode||'NONE',
    gds:argValue(args,'--prefix-cache-eviction')==='gds',
    expertsPerTok:kOv!=null?String(kOv):'8',
    powerMode:pw.mode,powerIdle:pw.idleSeconds,powerUtil:pw.util,powerConfirm:pw.confirm,
    powerLow:pw.low,powerHigh:pw.high,powerPoll:pw.poll,powerGpus:pw.gpus,
    sleepIdle:sleepSec>0?Math.max(1,Math.round(sleepSec/60)):30};
  for (const [name,flag] of Object.entries(flags)) {
    const v=argValue(args,flag);
    if (name==='context') continue;
    if (v!==null) vals[name]=Number(v);
    else if(name==='pcp'||name==='dcp') vals[name]=1;
    else if(name==='threshold') vals[name]=0;
  }
  for (const [name,flag] of Object.entries(switches)) vals[name]=has(args,flag);
  return vals;
}
function baseChoice(card, profile) {
  const vals=fieldValues(profile);
  const c={weight:vals.weight,method:vals.method,kv:'auto',tp:vals.tp||4,seqs:vals.seqs};
  if (recommend(card.id,c).resolvedKV!==vals.kv) c.kv=vals.kv;
  return c;
}
function withCache(profile, choice, state) {
  const backend = state.manual.cache ?? choice.cache ?? 'native';
  let args=profile.args;
  if(backend==='custom'){
    if (!state.custom?.length) throw Error('无自定义连接器可供恢复');
    args=[...args,...state.custom];
  }
  if(backend==='lmcache'){
    const obj={...lmDefaults,...state.lm};
    for (const [key,label] of Object.entries(lmFields)) {
      if (Object.hasOwn(state.manual,key)) obj[label]=key==='disk'?state.manual[key]:Number(state.manual[key]);
    }
    profile.lmcache={...obj,enabled:true};
  }else if(state.lm) profile.lmcache={...state.lm,enabled:false};
  profile.args=args;
  return profile;
}
function current(state) {
  return {...state.manual,...state.branches[branchKey(state.choice)]};
}
function baseline(templates, id, choice, backend) {
  return resolveCard(templates,id,{...choice,cache:backend==='native'?'native':'none'});
}

export function makeDraft(templates, card, p) {
  if(p.cardEditor?.version===1 && p.cardEditor?.id===card.id) {
    const draft=copy(p.cardEditor), stored=selectionOf(p);
    if(draft.choice && draft.choice.tp==null) draft.choice.tp=stored.tp||4;
    // Keep the prior streaming budget when editing a saved four-lane card.
    if(stored.kv==='nvfp4' && stored.seqs===4 && stored.batch===5376 && stored.threshold===1280 &&
       draft.manual.batch==null && draft.manual.threshold==null) draft.streaming=true;
    // Backfill power overrides from saved profiles created before power controls existed.
    if(!draft.powerSynced) {
      let ref;
      try {ref=baseline(templates,card.id,draft.choice,draft.manual.cache||'native');}
      catch {ref=p;}
      const now=fieldValues(p), def=fieldValues(ref);
      for(const key of [...Object.keys(powerFields),'sleepIdle']) {
        if(!Object.hasOwn(draft.manual,key) && !eq(def[key],now[key])) draft.manual[key]=now[key];
      }
      draft.powerSynced=true;
    }
    return draft;
  }
  const now=fieldValues(p);
  const choice=baseChoice(card,p);
  const manual={},branches={},branch={};
  const state={version:1,id:card.id,choice,manual,branches,explicitSeq:false,powerSynced:true};
  const cache=p.lmcache?.enabled?'lmcache':has(p.args,'--kv-transfer-config')?'custom':now.cache||'native';
  if(cache!=='native') manual.cache=cache;
  if(p.lmcache) state.lm=copy(p.lmcache);
  if(cache==='custom') state.custom=groups(p.args).filter(g=>['--kv-transfer-config','--kv-offloading-size','--kv-offloading-backend'].includes(groupKey(g))).flat();
  let ref;
  try {ref=baseline(templates,card.id,choice,cache);}
  catch {ref=p;}
  const def=fieldValues(ref);
  for(const key of [...Object.keys(flags).filter(k=>k!=='tp'),...Object.keys(switches),'gds','graph','expertsPerTok','draftTokens','draftModel',...Object.keys(powerFields),'sleepIdle']){
    if(now[key]!=null && now[key]!=='' && !eq(def[key],now[key])) {
      (key.startsWith('draft')?branch:manual)[key]=now[key];
    }
  }
  if (now.method!=='none') {
    const spec=jsonArg(p.args,'--speculative-config'), old=jsonArg(ref.args,'--speculative-config');
    const extra=Object.fromEntries(Object.entries(spec).filter(([key,v])=>
      !['method','model','num_speculative_tokens'].includes(key) && !eq(old[key],v)));
    if(Object.keys(extra).length) branch.specExtra=extra;
  }
  if (Object.keys(branch).length) branches[branchKey(choice)]=branch;
  const refGroups=groups(ref.args), actual=groups(p.args);
  const altered=[...new Set([...refGroups,...actual].map(groupKey))].filter(key=>
    !reserved.has(key) && !eq(refGroups.filter(g=>groupKey(g)===key),actual.filter(g=>groupKey(g)===key)));
  if(altered.length){
    state.replaceKeys=altered;
    manual.extra=JSON.stringify(actual.filter(g=>altered.includes(groupKey(g))).flat(),null,2);
  }
  if(p.args[0]!==ref.args[0]) state.modelOverride={weight:now.weight,path:p.args[0]};
  return state;
}

function number(value,key) {
  const n=Number(value);
  if (key==='context' && n===-1) return -1;
  if(value==='' || !Number.isFinite(n) || (key==='util'? n<=0||n>1 :
    !Number.isSafeInteger(n) || n<(key==='threshold'?0:1))) throw Error(captions[key]+' 数值无效');
  return n;
}

export function materialize(templates,card,saved,state) {
  const c=state.choice, params=current(state), cache=params.cache||'native';
  const reason=conflict(card.id,c);
  if(reason) throw Error(String(reason));
  const next=resolveCard(templates,card.id,{...c,
    cache:cache==='native'?'native':'none',
    ...(state.streaming && c.seqs===4 && recommend(card.id,c).resolvedKV==='nvfp4' ? {batch:5376,threshold:1280} : {}),
    ...Object.fromEntries(['context','batch','threshold','cpuGiB'].filter(key=>Object.hasOwn(params,key)).map(key=>[key,number(params[key],key)]))});
  const out={...copy(saved),...copy(next),id:card.id,name:card.name,
    binds:copy(saved.binds||[]),power:normPower(next),cacheRoot:saved.cacheRoot||next.cacheRoot};
  for(const [key,prop] of Object.entries(powerFields)){
    if(Object.hasOwn(params,key)) out.power[prop]=params[key];
  }
  const pNum=(v,lo,hi,label,intOnly=false)=>{
    const x=Number(v);
    if(v===''||!Number.isFinite(x)||x<lo||x>hi||(intOnly&&!Number.isSafeInteger(x))) throw Error(label+' 超出范围（'+lo+'–'+hi+'）');
    return x;
  };
  if(!['pstate','sleep'].includes(out.power.mode)) throw Error('电源模式无效');
  out.power={
    mode:out.power.mode,
    idleSeconds:pNum(out.power.idleSeconds,1,86400,captions.powerIdle,true),
    util:pNum(out.power.util,0,100,captions.powerUtil),
    confirm:pNum(out.power.confirm,0,600,captions.powerConfirm),
    low:pNum(out.power.low,0,16,captions.powerLow,true),
    high:pNum(out.power.high,0,16,captions.powerHigh,true),
    poll:pNum(out.power.poll,1,60,captions.powerPoll),
    gpus:String(out.power.gpus??'').trim(),
  };
  if(!/^[0-9]+(,[0-9]+)*$/.test(out.power.gpus)) throw Error('管理 GPU 格式无效，例如 0,1,2,3');
  if(out.power.low===0 && out.power.high===0) throw Error('P8/高态不能同时为 0（会钉在 645MHz）');
  if(out.power.mode==='sleep'){
    if(cache==='lmcache') throw Error('请先将电源模式改为常驻 P-State；LMCache 暂不支持释放显存的休眠。');
    const mins=pNum(Object.hasOwn(params,'sleepIdle')?params.sleepIdle:fieldValues(saved).sleepIdle,1,1440,captions.sleepIdle,true);
    out.args=setArg(out.args,'--auto-sleep-idle-timeout',mins*60);
  }else if(has(out.args,'--auto-sleep-idle-timeout')){
    out.args=setArg(out.args,'--auto-sleep-idle-timeout',0);
  }
  if(!next.defaultDraftModel) delete out.defaultDraftModel;
  const extraEnv={...saved.env};
  for(const key of layoutKeys) delete extraEnv[key];
  out.env={...next.env,...extraEnv};
  if(state.modelOverride?.weight===c.weight) out.args[0]=out.defaultModel=state.modelOverride.path;
  for(const [key,flag] of Object.entries(flags)){
    if(!Object.hasOwn(params,key) || ['tp','context','batch','threshold','cpuGiB'].includes(key)) continue;
    const value=number(params[key],key);
    out.args=setArg(out.args,flag,value);
  }
  for(const [key,flag] of Object.entries(switches)){
    if(!Object.hasOwn(params,key)) continue;
    const neg=flag.replace(/^--/,'--no-');
    out.args=setArg(setArg(out.args,neg,null),flag,params[key]?true:null);
    if(!params[key] && key==='prefix') out.args=setArg(out.args,neg,true);
  }
  if(params.gds===false){
    if(has(out.args,switches.leaf)) throw Error('关闭 GDS 前请先关闭 Leaf-Last。');
    out.args=setArg(out.args,'--prefix-cache-eviction','lru');
    out.args=[out.args[0],...groups(out.args).filter(g=>!['--prefill-cost-coefficients','--prefix-cache-leaf-idle-seconds'].includes(groupKey(g))).flat()];
  }
  if(!has(out.args,switches.prefix) && (has(out.args,switches.checkpoint)||argValue(out.args,'--prefix-cache-eviction')==='gds'))
    throw Error('启用 GDS 或共享检查点时需要前缀缓存。');
  if (params.graph) out.args=setArg(out.args,'--compilation-config',
      JSON.stringify({...jsonArg(out.args,'--compilation-config'),cudagraph_mode:params.graph}));
  if (card.model==='qwen4') {
    const kVal = params.expertsPerTok!=null ? Number(params.expertsPerTok) : 8;
    if (!Number.isSafeInteger(kVal) || kVal < 1 || kVal > 64) throw Error('激活专家数 (top-k) 须在 1–64 之间');
    const hfOv = jsonArg(out.args,'--hf-overrides');
    if (kVal !== 8) {
      hfOv.text_config = {...(hfOv.text_config||{}), num_experts_per_tok: kVal};
      out.args = setArg(out.args,'--hf-overrides', JSON.stringify(hfOv));
    } else if (hfOv.text_config && Object.hasOwn(hfOv.text_config,'num_experts_per_tok')) {
      delete hfOv.text_config.num_experts_per_tok;
      if (!Object.keys(hfOv.text_config).length) delete hfOv.text_config;
      out.args = setArg(out.args,'--hf-overrides', Object.keys(hfOv).length ? JSON.stringify(hfOv) : null);
    }
    let smOv = {};
    try { smOv = JSON.parse(out.env.VLLM_SM75_OVERRIDES || '{}'); } catch {}
    if (kVal !== 8) {
      smOv.moe_topk_calibration = 'token_alpha';
      if (kVal > 8) smOv.moe_alpha_max = 2.0;
      else delete smOv.moe_alpha_max;
    } else {
      delete smOv.moe_topk_calibration;
      delete smOv.moe_alpha_max;
    }
    if (Object.keys(smOv).length) out.env.VLLM_SM75_OVERRIDES = JSON.stringify(smOv);
    else delete out.env.VLLM_SM75_OVERRIDES;
  }
  if (c.method!=='none' && (params.draftTokens!=null || params.draftModel!=null || params.specExtra)) {
    const spec={...jsonArg(out.args,'--speculative-config'), ...params.specExtra};
    if(params.draftTokens!=null) spec.num_speculative_tokens=number(params.draftTokens,'draftTokens');
    if(params.draftModel!=null && c.method!=='mtp'){
      if(!String(params.draftModel).trim()) throw Error('草稿路径不能为空。');
      spec.model=out.defaultDraftModel=String(params.draftModel).trim();
    }
    out.args=setArg(out.args,'--speculative-config',JSON.stringify(spec));
  }
  if(params.extra!==undefined){
    const raw=JSON.parse(params.extra||'[]');
    if(!Array.isArray(raw)||raw.some(x=>typeof x!=='string')||(raw.length&&!raw[0].startsWith('--')))
      throw Error('扩展参数须为 JSON 字符串数组，首项为参数名。');
    const base=groups(out.args).filter(g=>!state.replaceKeys?.includes(groupKey(g)));
    const taken=new Set([...reserved,...base.map(groupKey)]);
    for(const g of groups(['',...raw])) if(taken.has(groupKey(g))) throw Error('参数已由模板或专用设置管理：'+groupKey(g));
    out.args=[out.args[0],...base.flat(),...raw];
  }
  withCache(out,c,state);
  out.cardEditor=copy(state);
  validateContextArgs(out.args);
  validateLMCacheProfile(out);
  validateCard(out);
  return out;
}

export function choose(state,key,value) {
  const s=copy(state);
  const c=s.choice;
  if(c.tp==null) c.tp=4;
  const contextKey=()=>[c.weight,c.method,c.kv,c.tp,c.seqs].join('/');
  const original=contextKey();
  if(primary.includes(key)) {
    const prevTp=c.tp;
    c[key]=(key==='seqs'||key==='tp')?Number(value):value;
    if(key==='seqs') s.explicitSeq=true;
    if(key==='tp' && c.tp!==prevTp) {
      delete s.manual.dcp;
      delete s.manual.batch;
      delete s.manual.threshold;
      delete s.manual.powerGpus;
      s.streaming=false;
      if(!s.explicitSeq) {
        const rec=recommend(s.id,{weight:c.weight,method:c.method,kv:c.kv,tp:c.tp});
        c.seqs=rec.seqs;
      }
    }
  } else if (key==='cache'){
    if(value==='lmcache' && s.manual.cache!=='lmcache'){
      s.beforeLM={method:c.method,kv:c.kv};
      Object.assign(c,{method:'none',kv:'fp8'});
    }else if(s.manual.cache==='lmcache' && s.beforeLM){
      Object.assign(c,s.beforeLM,{seqs:c.seqs}); delete s.beforeLM;
    }
    s.manual.cache=value;
  } else {
    const target=key.startsWith('draft')?(s.branches[branchKey(c)]??={}):s.manual;
    if(value===undefined) delete target[key];
    else target[key]=value;
  }
  // A manual cap belongs to its own combination. In particular, never carry
  // the shared FP8 card's 256K limit into independent NVFP4 KV planning.
  if(contextKey()!==original) {
    if(Object.hasOwn(s.manual,'context')) (s.lengths??={})[original]=s.manual.context;
    else if(s.lengths) delete s.lengths[original];
    delete s.manual.context;
    if(Object.hasOwn(s.lengths||{},contextKey())) s.manual.context=s.lengths[contextKey()];
  }
  return s;
}

export function nativeLimit(profile,models=[]) {
  const dir=profile?.args?.[0];
  const reported=models.find(m=>m.path===dir)?.context?.maxModelLen;
  if(Number.isSafeInteger(reported)&&reported>0)return reported;
  return /(?:^|\/)Qwen4-35B-A3B-(?:NVFP4|FP8)\/?$/i.test(dir) ? 1048576 : null;
}
export function referenceWindow(profile,templates,models=[]) {
  if(!profile || profile.format!=='nvfp4' || !profile.id.startsWith('qwen4-'))return '';
  const s=selectionOf(profile);
  if(s.tp!==4 || s.context!==-1||s.method!=='dflash'||nativeLimit(profile,models)!==1048576)return '';
  const tested={1:{4096:{nvfp4:1048576},5120:{nvfp4:1048576}},2:{4096:{nvfp4:942080},5120:{nvfp4:942080}},
    4:{4096:{fp8:240640,nvfp4:436480},5120:{fp8:240640,nvfp4:436480},5376:{fp8:230400,nvfp4:418560}}};
  const tokens=tested[s.seqs]?.[s.batch]?.[s.kv];
  if(!tokens || s.threshold!==(s.seqs===4?(s.batch===5376?1280:1920):0))return '';
  const reference=resolveCard(templates,profile.id,{weight:s.weight,kv:s.kv,method:s.method,seqs:s.seqs,batch:s.batch,threshold:s.threshold});
  const normalized=p=>groups(p.args).filter(g=>!['--served-model-name','--auto-sleep-idle-timeout','--host','--port'].includes(groupKey(g)));
  if(profile.args[0]!==reference.args[0]||!eq(normalized(profile),normalized(reference))||profile.lmcache?.enabled||
     !eq(Object.entries(profile.env).sort(),Object.entries(reference.env).sort()))return '';
  return '<span class="rc-muted">4 × T10 历史参考　'+(s.seqs===1?'单路 ':'每路 ')+fmt(tokens)+' tokens</span>';
}
function facts(profile, runtime=null, models=[]) {
  if(!profile) return '<span class="rc-muted">引擎未运行</span>';
  let s;
  try { s=fieldValues(profile); } catch {return esc(profile.name||profile.id);}
  const independent = s.seqs>1 && s.context===-1 &&
    (s.kv==='nvfp4' || profile.env?.SM75_FIT_FP8_PER_SEQ==='1');
  const limit = runtime ? runtime.maxModelLen : s.context;
  const native=nativeLimit(profile,models);
  return '<b>'+esc(s.weight.toUpperCase())+' 权重 · '+esc(s.kv.toUpperCase())+' KV</b>'+
    '<span>'+esc(methods[s.method]||s.method)+(s.draftTokens?' · '+s.draftTokens:'')+'　'+s.seqs+' 路</span>'+
    (native?'<span>模型原生上限　'+fmt(native)+' tokens</span>':'')+
    '<span>'+(s.seqs===1?'单路独占':independent?'每路独立':'共享池 · 单请求上限')+'　'+
      (limit>0?fmt(limit)+' tokens':runtime?'等待引擎就绪':'按可用显存自动取最大值')+'</span>'+
    '<span>TP '+s.tp+' / DCP '+s.dcp+'　批预算 '+s.batch+(s.threshold?' / '+s.threshold:'')+'</span>'+
    (runtime?.kvPoolTokens?'<span>运行中 KV 总池　'+fmt(runtime.kvPoolTokens)+' tokens</span>':'');
}
function input(key,value,type='number') {
  return '<input type="'+type+'" '+(type==='number'?'step="'+(key==='util'?'0.01':'1')+'" min="0"':'')+
    ' data-field="'+key+'" aria-label="'+esc(captions[key])+'" value="'+esc(value)+'">';
}
function sequenceControl(count) {
  return '<div class="rc-seqs"><input type="number" inputmode="numeric" min="1" step="1" '+
    'data-field="seqs" aria-label="'+captions.seqs+'" value="'+esc(count)+'">'+
    [1,2,4].map(n=>btn('seq',n,'data-seqs="'+n+'" aria-label="设置为 '+n+' 路" aria-pressed="'+(count===n)+'"')).join('')+
    '</div>';
}
function viewDiff(saved,next) {
  const a=fieldValues(saved), b=fieldValues(next);
  const lines=Object.keys(captions).filter(k=>!eq(a[k],b[k]) && (a[k]!=null || b[k]!=null))
    .map(k=>captions[k]+'　'+(a[k]??'—')+' → '+(b[k]??'—'));
  if(!lines.length && !eq(saved.args,next.args)) lines.push('启动参数已修改，详见下方预览。');
  if(!eq(saved.lmcache,next.lmcache)) lines.push('LMCache 设置已更改');
  return lines;
}

export function mountCards(document,{api,reload,openPersonal,guard,notify,canRestart,share}) {
  const root=document.getElementById('scenarioCards');
  let templates=[], personal=[], profiles=[], defaults={}, runtime={}, selected, state, saved, before, models=[];
  let busy=false, error='', advanced=false, dirty=false, preview=false;
  function reset(p) {
    selected=visibleCard(p);
    saved=copy(p);
    before=makeDraft(templates,selected,saved);
    state=copy(before); dirty=false; error=''; preview=false;
  }
  function discard() {
    if(busy) return false;
    if(!dirty) return true;
    if(!confirm('这张卡有未保存的修改，放弃修改并继续？')) return false;
    reset(saved); render(); return true;
  }
  function snapshot() {
    // A plain save of an imported profile must be lossless.
    if(!dirty) {validateCard(saved);return copy(saved);}
    return materialize(templates,selected,saved,state);
  }
  function showRuntime(){
    const node=root.querySelector('[data-live]');
    if(node){
      const p=runtime.runningProfile;
      const same=p && p.id===selected?.id && !dirty && eq(fieldValues(p),fieldValues(saved)) && p.args[0]===saved.args[0];
      const rSel=p?selectionOf(p):null;
      const runBrief=rSel?esc((p.format||rSel.weight).toUpperCase())+' 权重 · '+esc(rSel.kv.toUpperCase())+' KV · '+esc(methods[rSel.method]||rSel.method)+' · 并发 '+rSel.seqs+' 路':'';
      const rolledBack=p && p.id===selected?.id && !dirty && !same;
      node.innerHTML='<strong>当前运行</strong><div class="rc-facts">'+
        (p?'<span>'+esc(p.name||p.id)+' · '+(runtime.phase==='ready'?'就绪':'加载中')+'</span>'+
          (same?facts(p,runtime,models):'<span>'+runBrief+'</span>'+(rolledBack?'<span class="rc-err">⚠ 实际运行参数与已保存配置不一致（若刚执行重启，可能启动失败已自动回滚）</span>':'<span>所选参数尚未生效，应用后重新计算容量</span>')):
        runtime.profile?'<span>读取运行快照中…</span>':facts(null))+'</div>';
    }
    root.querySelectorAll('[data-card]').forEach(el=>{
      const live=el.dataset.card===runtime.profile;
      el.querySelector('.rc-live').textContent=live?(runtime.phase==='ready'?'运行中':'加载中'):'';
      el.classList.toggle('rc-running',live);
    });
    const stop=root.querySelector('[data-do="stop"]');
    if(stop) stop.hidden=runtime.profile!==selected?.id;
    const apply=root.querySelector('[data-do="apply"]');
    if(apply) apply.textContent=runtime.profile?'应用并重启':'应用并启动';
  }
  function render(editing){
    if(!selected){root.replaceChildren();return;}
    const c=state.choice, q4=selected.model==='qwen4', manual=current(state);
    const rec=recommend(selected.id,c);
    const hostGpus=Number(defaults.hostGpuCount)||4;
    const tpNow=Number(c.tp||4);
    const nvFour=tpNow===4 && rec.resolvedKV==='nvfp4' && c.seqs===4;
    const budgets=nvFour && state.streaming?{batch:5376,threshold:1280}:{};
    const cache=manual.cache||'native';
    let next,reason='',ref;
    try{ref=fieldValues(baseline(templates,selected.id,{...c,...budgets},'native'));}catch{ref={...rec};}
    try{
      next=snapshot();
      const limit=nativeLimit(next,models);
      if(limit && selectionOf(next).context>limit)throw Error('超出模型原生上限 '+fmt(limit));
    }catch(e){next=null;reason=e.message;}
    const val=k=>manual[k]??ref[k]??'';
    const field=(k,control,override=Object.hasOwn(manual,k))=>
      '<div class="rc-field"><div class="rc-label">'+esc(captions[k])+
      (override?btn('restore','恢复推荐','data-key="'+k+'"'):'')+'</div>'+control+'</div>';
    const num=k=>field(k,input(k,val(k)));
    const toggle=k=>field(k,list(k,[['yes','开启'],['no','关闭']],val(k)?'yes':'no'));
    let ui='<div class="rc-grid">'+CARDS.map(card=>{
      const p=profiles.find(p=>p.id===card.id);
      if(!p)return '';
      const isDefault=defaults.autoStart&&defaults.defaultProfile===card.id;
      return '<button type="button" data-card="'+card.id+'" aria-pressed="'+(card.id===selected.id)+'">'+
        '<span class="rc-tag">'+(card.scene==='long'?'长上下文':'多并发')+
        '<span class="rc-live"></span></span><strong>'+esc(card.name.split(' · ')[0])+'</strong>'+
        '<span>已保存 · '+esc(p.format.toUpperCase())+'　TP'+selectionOf(p).tp+' · '+esc(methods[selectionOf(p).method]||'自定义')+' · '+selectionOf(p).seqs+' 路</span>'+
        (isDefault?'<span class="rc-pin">开机默认卡</span>':'')+'</button>';
    }).join('')+'</div><div class="rc-panel"><div class="rc-title"><h3>'+esc(selected.name)+'</h3>'+
      '<span>'+ (dirty?'有未保存的修改':'已保存')+'</span>'+btn('reset','整卡恢复推荐')+'</div>';
    ui+='<div class="rc-compare"><div data-live></div><div><strong>下次启动'+(dirty?' · 草稿':'')+'</strong><div class="rc-facts">'+
      (next?facts(next,null,models)+referenceWindow(next,templates,models):'<span class="rc-err">'+esc(reason)+'</span>')+'</div></div></div>';
    ui+='<div class="rc-fields rc-primary">'+field('weight',list('weight',[['fp8','FP8'],['nvfp4','NVFP4']],c.weight))+
      field('method',list('method',Object.entries(methods).map(([id,v])=>[id,id==='dspark'&&q4?'DSpark · 暂无匹配草稿':v,(id==='dspark'&&q4)||(cache==='lmcache'&&id!=='none')]),c.method))+
      field('kv',list('kv',[['auto','自动 · '+rec.resolvedKV.toUpperCase()],['fp8','FP8'],['nvfp4',q4?'NVFP4':'NVFP4 · 待验证',!q4||cache==='lmcache']],c.kv),c.kv!=='auto')+
      field('tp',list('tp',[[4,'4 卡 · TP4'],[8,hostGpus>=8?'8 卡 · TP8（自动 DCP'+(q4?4:1)+'/大批）':'8 卡 · TP8（需 8 卡环境）']],tpNow),tpNow!==4)+
      field('seqs',sequenceControl(c.seqs),c.seqs!==selected.defaults.seqs)+
      field('context',list('contextMode',[['auto',nvFour?'自动最大 · 容量优先':rec.context===-1?'自动最大 · 按可用显存':'推荐 · '+fmt(rec.context)],
        ...(nvFour?[['streaming','自动拟合 · 流式优先']]:[]),['manual','手动输入 tokens']],
        manual.context!=null?'manual':nvFour&&state.streaming?'streaming':'auto')+
        (manual.context!=null?input('context',manual.context):''))+'</div>';
    ui+='<details class="rc-adv" '+(advanced?'open':'')+'><summary>高级设置 · '+Object.keys(manual).length+' 项手动值</summary>'+
      '<div class="rc-fields">'+['pcp','dcp','util','batch','threshold'].map(num).join('')+
      field('graph',list('graph',[['FULL_DECODE_ONLY','FULL_DECODE_ONLY'],['NONE','NONE'],['PIECEWISE','PIECEWISE']],val('graph')))+
      (c.method!=='none'?num('draftTokens'):'')+
      (q4?(()=>{const kNum=Number(val('expertsPerTok')||8);
        const calibText=kNum===8?'自动关闭（原生 8 专家无需校准）':kNum>8?'自动开启 · token_alpha (上限 2.0)':'自动开启 · token_alpha';
        return field('expertsPerTok',list('expertsPerTok',[['8','默认 · 8（训练原生）'],['4','4（提速 · 减半专家）'],['6','6（均衡提速）'],['12','12（轻度提质）'],['16','16（提质 · 2×专家）']],String(kNum)))+
          field('moeCalib','<input type="text" readonly disabled aria-label="'+esc(captions.moeCalib)+'" value="'+esc(calibText)+'">',false);
      })():'')+
      ['prefix','checkpoint','gds','leaf'].map(toggle).join('')+
      (['dflash','dspark'].includes(c.method)?field('draftModel',input('draftModel',val('draftModel'),'text')):'')+
      '</div><h4>缓存后端</h4><div class="rc-fields">'+field('cache',list('cache',Object.entries(cacheNames).filter(([k])=>k!=='custom'||state.custom),cache))+
      (cache==='native'?num('cpuGiB'):cache==='lmcache'?Object.entries(lmFields).map(([k,l])=>field(k,input(k,manual[k]??state.lm?.[l]??lmDefaults[l],k==='disk'?'text':'number'))).join(''):'')+'</div>';
    if(cache==='custom') ui+='<p>已保留原自定义连接器。如需切换，请先确认停用原配置。</p>';
    if(cache==='lmcache') ui+='<p>LMCache · 实验性配置。磁盘留空时不落盘，应用时检查端口与容量。</p>';
    const pMode=val('powerMode')||'pstate';
    ui+='<h4>电源与省电（pstated）</h4><div class="rc-fields">'+
      field('powerMode',list('powerMode',[['pstate','常驻 P-State（空闲 P8 / 负载回 16）'],['sleep','自动休眠（exit，可选）']],pMode))+
      (pMode==='pstate'
        ? ['powerIdle','powerUtil','powerConfirm','powerLow','powerHigh','powerPoll'].map(num).join('')+
          field('powerGpus',input('powerGpus',val('powerGpus'),'text'))
        : num('sleepIdle'))+'</div>';
    ui+=field('extra','<textarea rows="3" spellcheck="false" aria-label="扩展参数" data-field="extra">'+esc(manual.extra??'[]')+'</textarea>')+
      '<small>按 JSON 数组填写额外启动参数，例如 ["--seed","42"]。专用字段请在上方调整。</small>'+
      '<div class="rc-row">'+list('source',[['','载入旧档参数…'],...templates.filter(t=>identify(t)===selected.id).map(t=>[t.id,t.name])],'')+btn('export','导出当前草稿')+'</div></details>';
    const changes=next?viewDiff(saved,next):[];
    ui+='<p class="rc-err" role="alert">'+esc(error||reason)+'</p>';
    ui+='<div class="rc-preview-wrap">';
    if(next){
      ui+='<details class="rc-preview" '+(preview?'open':'')+'><summary>启动预览'+(changes.length?' · '+changes.length+' 项变更':'')+'</summary>'+
        changes.map(x=>'<div>'+esc(x)+'</div>').join('')+
        '<pre>'+esc(JSON.stringify(next.args,null,2))+'</pre></details>';
    }
    ui+='</div>';
    const off=next?'':'disabled';
    ui+='<div class="rc-row rc-actions">'+btn('pin','设为开机默认',dirty||!next?'disabled':'')+
      btn('template','另存为个人模板',off)+btn('stop','停止', 'hidden')+
      btn('cancel','撤销',dirty?'':'disabled')+btn('save','保存下次启动',!dirty||!next?'disabled':'')+
      btn('apply','应用并重启','class="primary" '+off)+'</div>'+
      '<small>保存不会重启引擎。开机默认单独锁定，修改后需重新指定。</small></div>';
    if(personal.length) ui+='<h3>我的模板</h3><div class="rc-row">'+personal.map((t,i)=>btn('personal',t.name+' · v'+t.revision,'data-index="'+i+'"')).join('')+'</div>';
    if(editing && root.ownerDocument){
      // Preserve the live input, its caret and IME composition while updating
      // the preview and conflicts. Replacing it on blur drops a pending click.
      const tmp=root.ownerDocument.createElement('template');
      tmp.innerHTML=ui;
      for(const selector of ['.rc-compare','.rc-err','.rc-actions','.rc-title','.rc-preview-wrap','.rc-adv summary']){
        root.querySelector(selector).replaceWith(tmp.content.querySelector(selector));
      }
      const selector='[data-field="'+editing.dataset.field+'"]';
      editing.closest('.rc-field').querySelector('.rc-label').replaceWith(
        tmp.content.querySelector(selector).closest('.rc-field').querySelector('.rc-label'));
      if(editing.dataset.field==='seqs'){
        // Keep focus in the number input. Context choices, auto-fit and the
        // recommended budget can all change while the user edits the count.
        for(const key of ['contextMode','batch','threshold']){
          const field='[data-field="'+key+'"]';
          root.querySelector(field).closest('.rc-field').replaceWith(tmp.content.querySelector(field).closest('.rc-field'));
        }
        root.querySelectorAll('[data-seqs]').forEach(b=>
          b.setAttribute('aria-pressed',String(Number(b.dataset.seqs)===c.seqs)));
      }
    } else root.innerHTML=ui;
    root.inert=busy;
    showRuntime();
  }

  function change(target,editing=false) {
    const key=target.dataset.field;
    if(!key || busy) return;
    advanced=root.querySelector('.rc-adv').open;
    preview=root.querySelector('.rc-preview')?.open;
    let v=target.value;
    if(key==='source'){
      if(!v)return;
      const p=templates.find(t=>t.id===v);
      if(!p||!confirm('将用旧档参数替换当前草稿，保存前可撤销。')){target.value='';return;}
      state=makeDraft(templates,selected,p);
    }else if(key==='contextMode'){
      const preferred=recommend(selected.id,state.choice).context;
      state=choose(state,'context',v==='manual'?(preferred>0?preferred:''):undefined);
      if(v!=='manual' && preferred===-1 && state.choice.seqs===4 && recommend(selected.id,state.choice).resolvedKV==='nvfp4'){
        state.streaming=v==='streaming';
        delete state.manual.batch;
        delete state.manual.threshold;
      }
    }else{
      if(key==='cache'){
        const msg=v==='lmcache'?'启用 LMCache 将关闭推测解码、关闭原生 CPU KV，使用 FP8 主 KV。切回后可恢复上一组选择。':
          state.manual.cache==='custom'?'切换后下次启动不使用自定义连接器，原参数仍保留在此卡。':'';
        if(msg&&!confirm(msg)){render();return;}
      }
      if(key in switches || key==='gds') v=v==='yes';
      state=choose(state,key,v);
    }
    dirty=!eq(before,state);error='';render(editing?target:null);
  }
  root.addEventListener('input',e=>{
    if(['INPUT','TEXTAREA'].includes(e.target.tagName)) change(e.target,true);
  });
  root.addEventListener('change',e=>{
    if(e.target.dataset.field==='seqs'){
      if(Number(e.target.value)!==state.choice.seqs) change(e.target,true);
    }else if(!['INPUT','TEXTAREA'].includes(e.target.tagName)) change(e.target);
  });
  root.addEventListener('click',async e=>{
    const button=e.target.closest('button');
    if(!button||busy||button.disabled)return;
    const action=button.dataset.do;
    try{
      if(button.dataset.card){
        if(!discard() || !(await guard()))return;
        reset(profiles.find(p=>p.id===button.dataset.card));
        advanced=false;render();return;
      }
      if(action==='seq'){
        change({dataset:{field:'seqs'},value:button.dataset.seqs});return;
      }
      if(action==='cancel'){reset(saved);render();return;}
      if(action==='personal'){
        if(!discard())return;
        const t=personal[Number(button.dataset.index)];
        if(t?.profile) await openPersonal({...copy(t.profile),name:t.name});
        return;
      }
      if(action==='reset'||action==='restore'){
        advanced=root.querySelector('.rc-adv').open;
        const key=button.dataset.key;
        if(action==='reset'){
          if(!confirm('将清除本卡手动值并恢复推荐组合，保存前可撤销。'))return;
          state=makeDraft(templates,selected,resolveCard(templates,selected.id,selected.defaults));
          state.reset=true;
        }else if(key==='kv')state=choose(state,'kv','auto');
        else if(key==='tp')state=choose(state,'tp',4);
        else if(key==='seqs'){
          state=choose(state,'seqs',selected.defaults.seqs);
          state.explicitSeq=false;
        }else if(key==='cache'){
          state=choose(state,'cache','native'); delete state.manual.cache;
        }else state=choose(state,key,undefined);
        dirty=!eq(before,state);error='';render();return;
      }
      const id=selected.id;
      const route='/console-api/profiles/'+encodeURIComponent(id);
      if(action==='stop'){
        if(!confirm('确定停止当前运行的模型？'))return;
        busy=true;root.inert=true;
        await api(route+'/stop',{}); await reload();return;
      }
      const p=snapshot();
      if(action==='export'){
        const clean=copy(p);
        delete clean.cardEditor;
        await share(clean);return;
      }
      if(action==='template'){
        const name=prompt('个人模板名称',p.name);
        if(!name?.trim())return;
        busy=true;root.inert=true;
        await api('/console-api/templates',{name:name.trim(),profile:p});
        await reload();notify('个人模板已保存');return;
      }
      if(action==='pin'){
        if(dirty||!confirm('将此卡已保存的参数设为开机默认？'))return;
        busy=true;root.inert=true;
        await api(route+'/default',{}); await reload();notify('已锁定开机默认参数');return;
      }
      if(!['save','apply'].includes(action))return;
      const applying=action==='apply';
      if(applying&&!canRestart())throw Error('请先结束当前快速会话。');
      const changes=viewDiff(saved,p);
      if(!confirm([applying?(runtime.profile?'将保存并重启引擎，请确认。':'将保存并启动引擎，请确认。'):'仅保存下次启动参数，当前服务保持不变。',p.name,...changes].join('\n')))return;
      busy=true;root.inert=true;
      if(applying)await api('/console-api/profiles/validate',p);
      if(dirty){
        await api('/console-api/profiles',p);
        reset(p);
      }
      if(applying){
        notify('正在切换模型，请等待引擎就绪…');
        await api(route+'/apply',{});
      }
      await reload();notify(applying?'已提交模型启动请求':'已保存，当前运行参数未改变');
    }catch(e){error=e.message||String(e);notify(error);}
    finally{busy=false;root.inert=false;render();}
  });
  return {
    discard,
    dirty:()=>dirty,
    async sync(all,items,settings,catalog=[]){
      models=catalog;
      templates=await api('/console-api/card-templates');
      profiles=all;personal=items||[];defaults=settings;
      const p=profiles.find(x=>visibleCard(x)&&x.id===selected?.id)||
        profiles.find(x=>visibleCard(x)&&x.id===settings.defaultProfile)||profiles.find(visibleCard);
      if(!p){selected=undefined;state=undefined;dirty=false;render();return;}
      if(!dirty||selected?.id!==p.id)reset(p);
      render();
    },
    runtime(value){runtime=value||{};showRuntime();},
    isCard:p=>!!visibleCard(p),
  };
}

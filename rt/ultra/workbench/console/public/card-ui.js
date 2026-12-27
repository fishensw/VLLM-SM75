// SPDX-License-Identifier: Apache-2.0
// Four durable card identities + full personal template management in one clean editor.
import {CARDS, DEFAULT_SSD_CACHE_MAX_GB, DEFAULT_IMAGE_EMBED_CACHE_MB, identify, selectionOf, resolveCard, validateCard, recommend, conflict, normalizeEngineRuntime, normalizeDenseQuant, normalizeLmHeadQuant, normalizeSsdCacheDir, normalizeSsdCacheMaxGb, normalizePleRamMode, normalizePrefillChunkMode, normalizeVisionResidencyMode, normalizeImageEmbedCacheMb, recommendedMaxImagesPerPrompt, recommendedVideoConfig, normalizeMaxImagesPerPrompt, normalizeMaxVideosPerPrompt, normalizeVideoFps, normalizeVideoMaxFrames, formatSm75RtPreview} from './card-rules.mjs';
import {argValue, setArg, validateContextArgs} from './context-config.js';
import {validateLMCacheProfile} from './lmcache-config.js';

const copy = value => structuredClone(value);
const eq = (a,b) => JSON.stringify(a) === JSON.stringify(b);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = n => Number(n)>0 ? Number(n).toLocaleString('en-US') : '启动后拟合';
const shortCtx = n => !Number(n) || Number(n)<0 ? '自动最大' : Number(n)>=1048576 ? Math.round(Number(n)/1048576)+'M' : Math.round(Number(n)/1024)+'K';
const methods = {dflash:'DFlash2',mtp:'MTP',dspark:'DSpark',none:'关闭'};
const cacheNames = {native:'原生 CPU KV',none:'关闭',lmcache:'LMCache · 实验',custom:'自定义连接器'};
const flags = {tp:'--tensor-parallel-size',dp:'--data-parallel-size',pcp:'--prefill-context-parallel-size',
  dcp:'--decode-context-parallel-size',util:'--gpu-memory-utilization',
  batch:'--max-num-batched-tokens',threshold:'--long-prefill-token-threshold',
  context:'--max-model-len',cpuGiB:'--kv-offloading-size'};
const switches = {prefix:'--enable-prefix-caching',checkpoint:'--enable-mamba-shared-prefix-checkpoint',
  leaf:'--prefix-cache-leaf-last'};
const captions = {weight:'权重格式',kv:'主 KV 精度',method:'推测解码',seqs:'并发数 (seq)',context:'上下文长度',
  tp:'并行卡数 (TP)',dp:'数据并行 (DP)',pcp:'PCP',dcp:'DCP',ep:'专家并行 (EP)',util:'显存比例',batch:'批预算',threshold:'长预填充阈值',
  draftTokens:'草稿数',draftModel:'草稿路径',graph:'CUDA Graph',prefix:'前缀缓存',
  checkpoint:'共享检查点',gds:'GDS 淘汰',leaf:'Leaf-Last',cpuGiB:'CPU KV 卸载 (GiB)',cache:'缓存后端',
  engineRuntime:'推理引擎',denseQuant:'Dense 量化',lmHeadQuant:'LM Head 量化',disableVision:'禁用视觉塔 (SM75_VISION=0)',
  ssdCacheDir:'L3 SSD 缓存目录',ssdCacheMaxGb:'SSD 配额上限 (GiB)',
  pleRamMode:'PLE 驻留策略',prefillChunkMode:'预填充块大小',
  visionResidencyMode:'视觉驻留模式',imageEmbedCacheMb:'图像特征缓存 (MiB)',
  maxImagesMode:'每请求最大图片数',maxImagesPerPrompt:'每请求最大图片数',
  maxVideosMode:'每请求最大视频数',maxVideosPerPrompt:'每请求最大视频数',
  videoFps:'视频采样帧率 (fps)',videoMaxFramesMode:'单个视频最大帧数',videoMaxFrames:'单个视频最大帧数',
  expertsPerTok:'激活专家数 (top-k)',moeCalib:'MoE 范数校准',
  extra:'扩展参数',cpu:'LMCache 内存 (GiB)',chunk:'块大小 (tokens)',disk:'磁盘目录',
  free:'最少磁盘余量 (GiB)',rpc:'RPC 端口',http:'HTTP 端口',
  powerMode:'电源模式',powerIdle:'空闲进 P8（秒）',powerUtil:'负载阈值（%）',powerConfirm:'确认时长（秒）',
  powerLow:'P8 值',powerHigh:'高态值',powerPoll:'轮询间隔（秒）',powerGpus:'管理 GPU',sleepIdle:'空闲休眠（分钟）'};
const expertHints = {
  engineRuntime:'固定使用 SM75-RT 推理引擎',
  denseQuant:'稠密层量化精度（SM75 推荐 int8-group128）',
  lmHeadQuant:'输出头量化精度（SM75 严格默认 w8a16）',
  disableVision:'纯文本模式可释放 GPU 0 约 +0.96 GiB 显存',
  ssdCacheDir:'留空=关闭；设置目录（如 /var/cache/sm75-ssd）后启用 L3 V5 SSD 前缀缓存',
  ssdCacheMaxGb:'SSD 缓存配额上限（默认 256 GiB，留空目录时自动关闭）',
  pleRamMode:'auto 自动判断 / ram 常驻内存 / disk 磁盘 mmap 映射（仅 Qwen4 生效）',
  prefillChunkMode:'auto 自动调优 / 12288 大块吞吐 / 5120 标准块；Muse 锁定 2048 保证 SWA 环形安全',
  visionResidencyMode:'ephemeral 按需释放（默认，空闲 0 GiB 显存）/ resident 常驻 / off 禁用视觉塔',
  imageEmbedCacheMb:'图像编码特征缓存上限（默认 2048 MiB，设 0 关闭）',
  maxImagesPerPrompt:'单条消息图片上限（1–128 张）',
  maxVideosPerPrompt:'单条消息视频上限（0–8 段，设 0 关闭）',
  videoFps:'视频默认采样帧率（0.25–8 fps）',
  videoMaxFrames:'单个视频最大抽取帧数（4–128 帧）',
  util:'显存分配上限（16G 卡推荐 0.91，留余量防多图/大批次 OOM）',
  batch:'单步最大处理 token 数（Qwen4 按 640 页对齐；TP4 最优 5120，TP8 最优 9216/10240）',
  threshold:'多并发单步预填充上限，0=不限（Qwen4 TP4：单路 0 / 2 路 2560 / ≥3 路 1920）',
  dcp:'Decode 上下文并行切分（Qwen4：TP1/2→1、TP4→2、TP8→4；Qwen3.8：TP1→1、TP2/4 可选 1/2、TP8 可选 1/2/4）',
  dp:'多副本数据并行（总卡数 = TP × DP，不超过宿主 GPU 数且 ≤ 8）',
  pcp:'Prefill 上下文并行切分（SM75 固定 1）',
  graph:'CUDA Graph 捕获模式（SM75 推荐 FULL_DECODE_ONLY）',
  prefix:'跨请求复用相同提示词前缀 KV（默认开启）',
  checkpoint:'GDN/Mamba 共享前缀检查点（默认开启）',
  gds:'按重算代价智能淘汰前缀块（默认开启）',
  leaf:'保护活跃会话叶子前缀 60 秒（默认开启）',
};
const powerFields={powerMode:'mode',powerIdle:'idleSeconds',powerUtil:'util',powerConfirm:'confirm',
  powerLow:'low',powerHigh:'high',powerPoll:'poll',powerGpus:'gpus'};
const powerDefaults={mode:'pstate',idleSeconds:1,util:5,confirm:0,low:8,high:16,poll:5,gpus:'0,1,2,3'};
const lmFields={cpu:'cpuGiB',chunk:'chunkSize',disk:'diskPath',free:'minFreeDiskGiB',rpc:'port',http:'httpPort'};
const lmDefaults={cpuGiB:8,chunkSize:640,diskPath:'',minFreeDiskGiB:4,port:5555,httpPort:5556};
const primary=['weight','method','kv','tp','dp','seqs'];
const advKeys=new Set(['denseQuant','lmHeadQuant','disableVision','ssdCacheDir','ssdCacheMaxGb','pleRamMode','prefillChunkMode','visionResidencyMode','imageEmbedCacheMb','maxImagesPerPrompt','maxVideosPerPrompt','videoFps','videoMaxFrames','pcp','dcp','util','batch','threshold','graph','prefix','checkpoint','gds','leaf','draftModel','extra','cpu','chunk','disk','free','rpc','http']);
const branchKey=s=>s.weight+'-'+s.method;
const visibleCard = p=>CARDS.find(c=>c.id===p?.id && identify(p)===c.id);
const jsonArg=(args,key)=>JSON.parse(argValue(args,key,'{}') || '{}');
const has=(args,key)=>args.some(a=>a===key || a.startsWith(key+'='));
const option = (id,label,value,disabled=false) => '<option value="'+esc(id)+'"'+
  (String(id)===String(value)?' selected':'')+(disabled?' disabled':'')+'>'+esc(label)+'</option>';
const list = (key, choices, value, attrs='')=>'<select data-field="'+key+'" aria-label="'+esc(captions[key]||key)+'" '+attrs+'>'+
  choices.map(([id,label,disabled])=>option(id,label,value,disabled)).join('')+'</select>';
const btn=(action,title,extra='')=>'<button type="button" data-do="'+action+'" '+extra+'>'+esc(title)+'</button>';

function cardForProfile(p) {
  if (!p) return null;
  const direct = CARDS.find(c => c.id === p.sourceCardId) || visibleCard(p);
  if (direct) return direct;
  const modelPath = String(p.args?.[0] || '');
  const isMuse = p.modelFamily === 'muse_glimmer' || /muse|glimmer/i.test(modelPath);
  const isQ4 = p.modelFamily === 'qwen4_exp' || /qwen4/i.test(modelPath);
  const isQ38 = p.modelFamily === 'qwen3_5' || /qwen3[._]?[58]/i.test(modelPath);
  if (!isMuse && !isQ4 && !isQ38) return null;
  const seqs = Number(argValue(p.args || [], '--max-num-seqs', '1')) || 1;
  const prefix = isMuse ? 'muse-glimmer-1.5-30b' : isQ4 ? 'qwen4-35b-a3b' : 'qwen38-27b';
  return CARDS.find(c => c.id === `${prefix}-${seqs === 1 ? 'long' : 'multi'}`) || null;
}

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
  '--data-parallel-size','--expert-parallel-size','--enable-expert-parallel',
  '--max-num-seqs','--compilation-config','--speculative-config','--kv-transfer-config',
  '--kv-offloading-backend','--prefix-cache-eviction','--prefix-cache-leaf-idle-seconds',
  '--prefill-cost-coefficients','--auto-sleep-idle-timeout','--hf-overrides','--no-enable-expert-parallel',
  '--ssd-cache-dir','--ssd-cache-max-gb','--prefill-chunk-12k','--image-embed-cache-mb',
  '--max-images-per-prompt','--max-videos-per-prompt','--video-fps','--video-max-frames','--limit-mm-per-prompt',
  '--vision','--api-key','--model','--host','--port']);
const layoutKeys=['VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC','VLLM_KV_CACHE_LAYOUT','VLLM_SM75_PROFILE','VLLM_SM75_OVERRIDES','VLLM_SM75_QSA_FLASHINFER_PREFILL','SM75_FP8_WINDOWS','SM75_FOUR_WAY_PREFILL','SM75_FIT_FP8_PER_SEQ','SM75_VISION','SM75_SSD_CACHE_DIR','SM75_PLE_RAM_MODE','SM75_PREFILL_CHUNK_12K','SM75_IMAGE_EMBED_CACHE_MB','VLLM_GPU_SYNC_CHECK'];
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
  const envVision=String(p?.env?.SM75_VISION??'').trim().toLowerCase();
  const argVision=String(argValue(args,'--vision','')??'').trim().toLowerCase();
  const disableVision=p?.disableVision===true||sel.visionResidencyMode==='off'||['0','off','false','no'].includes(envVision)||['0','off','false','no'].includes(argVision);
  const vals={...sel, engineRuntime:'sm75-rt', denseQuant:normalizeDenseQuant(p?.denseQuant ?? p?.env?.SM75_DENSE_QUANT), lmHeadQuant:normalizeLmHeadQuant(p?.lmHeadQuant ?? p?.env?.SM75_LM_HEAD_QUANT), disableVision, graph:jsonArg(args,'--compilation-config').cudagraph_mode||'NONE',
    gds:argValue(args,'--prefix-cache-eviction')==='gds',
    expertsPerTok:kOv!=null?String(kOv):'8',
    powerMode:pw.mode,powerIdle:pw.idleSeconds,powerUtil:pw.util,powerConfirm:pw.confirm,
    powerLow:pw.low,powerHigh:pw.high,powerPoll:pw.poll,powerGpus:pw.gpus,
    sleepIdle:sleepSec>0?Math.max(1,Math.round(sleepSec/60)):30};
  for (const [name,flag] of Object.entries(flags)) {
    const v=argValue(args,flag);
    if (name==='context') continue;
    if (v!==null) vals[name]=Number(v);
    else if(name==='pcp'||name==='dcp'||name==='dp') vals[name]=1;
    else if(name==='threshold') vals[name]=0;
  }
  for (const [name,flag] of Object.entries(switches)) vals[name]=has(args,flag);
  return vals;
}
function baseChoice(card, profile) {
  const vals=fieldValues(profile);
  const c={weight:vals.weight,method:vals.method,kv:'fp8',tp:vals.tp||4,dp:vals.dp||1,seqs:vals.seqs};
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
function totalMiBOpt(opts) {
  const n = Number(opts?.totalMiB);
  return opts?.totalMiB != null && Number.isFinite(n) && n > 0 ? { totalMiB: n } : {};
}
function baseline(templates, id, choice, backend, opts = {}) {
  return resolveCard(templates,id,{...choice,...totalMiBOpt(opts),cache:backend==='native'?'native':'none'});
}

export function makeDraft(templates, card, p, opts = {}) {
  const hw = totalMiBOpt(opts);
  if(p.cardEditor?.version===1 && p.cardEditor?.id===card.id) {
    const draft=copy(p.cardEditor), stored=selectionOf(p);
    if(draft.choice && draft.choice.tp==null) draft.choice.tp=stored.tp||4;
    if(draft.choice && draft.choice.dp==null) draft.choice.dp=stored.dp||1;
    if(!Object.hasOwn(draft.manual,'engineRuntime')) draft.manual.engineRuntime='sm75-rt';
    if(draft.manual.engineRuntime==='sm75-rt') delete draft.manual.engineRuntime;
    delete draft.streaming;
    if(!draft.powerSynced) {
      let ref;
      try {ref=baseline(templates,card.id,draft.choice,draft.manual.cache||'native',hw);}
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
  if(now.denseQuant!=='int8-group128') manual.denseQuant=now.denseQuant;
  if(now.lmHeadQuant!=='w8a16') manual.lmHeadQuant=now.lmHeadQuant;
  if(now.ssdCacheDir) manual.ssdCacheDir=now.ssdCacheDir;
  if(now.ssdCacheMaxGb!==DEFAULT_SSD_CACHE_MAX_GB) manual.ssdCacheMaxGb=now.ssdCacheMaxGb;
  if(now.pleRamMode!=='auto') manual.pleRamMode=now.pleRamMode;
  if(card.model!=='muse_glimmer' && now.prefillChunkMode!=='auto') manual.prefillChunkMode=now.prefillChunkMode;
  if(now.visionResidencyMode==='off') {
    manual.disableVision=true;
  } else if(now.visionResidencyMode==='resident') {
    manual.visionResidencyMode='resident';
  }
  if(now.imageEmbedCacheMb!==DEFAULT_IMAGE_EMBED_CACHE_MB) manual.imageEmbedCacheMb=now.imageEmbedCacheMb;
  if(now.disableVision) manual.disableVision=true;
  const recMm=recommend(card.id,{...choice,...hw});
  const recMaxImg=recMm.maxImagesPerPrompt;
  const recVid={maxVideos:recMm.maxVideosPerPrompt,videoFps:recMm.videoFps,videoMaxFrames:recMm.videoMaxFrames};
  const argMaxImg=argValue(p.args,'--max-images-per-prompt');
  if(p.maxImagesPerPrompt!=null) manual.maxImagesPerPrompt=Number(p.maxImagesPerPrompt);
  else if(argMaxImg!=null && argMaxImg!=='' && Number(argMaxImg)>0 && Number(argMaxImg)!==recMaxImg) manual.maxImagesPerPrompt=Number(argMaxImg);
  const argMaxVid=argValue(p.args,'--max-videos-per-prompt');
  if(p.maxVideosPerPrompt!=null) manual.maxVideosPerPrompt=Number(p.maxVideosPerPrompt);
  else if(argMaxVid!=null && argMaxVid!=='' && Number(argMaxVid)!==recVid.maxVideos) manual.maxVideosPerPrompt=Number(argMaxVid);
  const argVidFps=argValue(p.args,'--video-fps');
  if(p.videoFps!=null) manual.videoFps=Number(p.videoFps);
  else if(argVidFps!=null && argVidFps!=='' && Number(argVidFps)!==recVid.videoFps) manual.videoFps=Number(argVidFps);
  const argVidFrames=argValue(p.args,'--video-max-frames');
  if(p.videoMaxFrames!=null) manual.videoMaxFrames=Number(p.videoMaxFrames);
  else if(argVidFrames!=null && argVidFrames!=='' && Number(argVidFrames)!==recVid.videoMaxFrames) manual.videoMaxFrames=Number(argVidFrames);
  if(p.lmcache) state.lm=copy(p.lmcache);
  if(cache==='custom') state.custom=groups(p.args).filter(g=>['--kv-transfer-config','--kv-offloading-size','--kv-offloading-backend'].includes(groupKey(g))).flat();
  let ref;
  try {ref=baseline(templates,card.id,choice,cache,hw);}
  catch {ref=p;}
  const def=fieldValues(ref);
  for(const key of [...Object.keys(flags).filter(k=>k!=='tp'&&k!=='dp'),...Object.keys(switches),'ep','gds','graph','expertsPerTok','draftTokens','draftModel',...Object.keys(powerFields),'sleepIdle']){
    if(key==='batch' && now.prefillChunkMode==='12288' && Number(now.batch)===12288) continue;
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

export function materialize(templates,card,saved,state,opts = {}) {
  const hw = totalMiBOpt(opts);
  const c=state.choice, params=current(state), cache=params.cache||'native';
  const tpVal=Number(c.tp||4), dpVal=Number(c.dp||1);
  const worldSize=tpVal*dpVal;
  const epChoice = Object.hasOwn(params,'ep') ? params.ep : undefined;
  const engineRuntime = normalizeEngineRuntime(params.engineRuntime);
  const denseQuant = Object.hasOwn(params,'denseQuant') ? normalizeDenseQuant(params.denseQuant) : undefined;
  const lmHeadQuant = Object.hasOwn(params,'lmHeadQuant') ? normalizeLmHeadQuant(params.lmHeadQuant) : undefined;
  const ssdCacheDir = Object.hasOwn(params,'ssdCacheDir') ? normalizeSsdCacheDir(params.ssdCacheDir) : undefined;
  const ssdCacheMaxGb = Object.hasOwn(params,'ssdCacheMaxGb') ? normalizeSsdCacheMaxGb(params.ssdCacheMaxGb) : undefined;
  const pleRamMode = Object.hasOwn(params,'pleRamMode') ? normalizePleRamMode(params.pleRamMode) : undefined;
  const prefillChunkMode = card.model === 'muse_glimmer'
    ? 'locked_2048'
    : (Object.hasOwn(params,'prefillChunkMode') ? normalizePrefillChunkMode(params.prefillChunkMode, card.model) : undefined);
  const visionResidencyMode = params.disableVision === true
    ? 'off'
    : (Object.hasOwn(params,'visionResidencyMode') ? normalizeVisionResidencyMode(params.visionResidencyMode) : undefined);
  const imageEmbedCacheMb = Object.hasOwn(params,'imageEmbedCacheMb') ? normalizeImageEmbedCacheMb(params.imageEmbedCacheMb) : undefined;
  const reqMmInt = (raw, key, fn) => {
    if (raw === undefined || raw === null || String(raw).trim() === '') throw Error(captions[key] + ' 数值无效');
    return fn(raw);
  };
  const maxImagesPerPrompt = Object.hasOwn(params,'maxImagesPerPrompt') ? reqMmInt(params.maxImagesPerPrompt,'maxImagesPerPrompt',normalizeMaxImagesPerPrompt) : undefined;
  const maxVideosPerPrompt = Object.hasOwn(params,'maxVideosPerPrompt') ? reqMmInt(params.maxVideosPerPrompt,'maxVideosPerPrompt',normalizeMaxVideosPerPrompt) : undefined;
  const videoFps = Object.hasOwn(params,'videoFps') ? reqMmInt(params.videoFps,'videoFps',normalizeVideoFps) : undefined;
  const videoMaxFrames = Object.hasOwn(params,'videoMaxFrames') ? reqMmInt(params.videoMaxFrames,'videoMaxFrames',normalizeVideoMaxFrames) : undefined;
  const reason=conflict(card.id,{...c, ...hw, dp:dpVal, cache, engineRuntime,
    ...(denseQuant?{denseQuant}:{}),
    ...(lmHeadQuant?{lmHeadQuant}:{}),
    ...(ssdCacheDir!==undefined?{ssdCacheDir}:{}),
    ...(ssdCacheMaxGb!==undefined?{ssdCacheMaxGb}:{}),
    ...(pleRamMode!==undefined?{pleRamMode}:{}),
    ...(prefillChunkMode!==undefined?{prefillChunkMode}:{}),
    ...(visionResidencyMode!==undefined?{visionResidencyMode}:{}),
    ...(imageEmbedCacheMb!==undefined?{imageEmbedCacheMb}:{}),
    ...(maxImagesPerPrompt!==undefined?{maxImagesPerPrompt}:{}),
    ...(maxVideosPerPrompt!==undefined?{maxVideosPerPrompt}:{}),
    ...(videoFps!==undefined?{videoFps}:{}),
    ...(videoMaxFrames!==undefined?{videoMaxFrames}:{}),
    ...(epChoice!==undefined?{ep:epChoice}:{})});
  if(reason) throw Error(String(reason));
  const savedGpuParts=String(saved.env?.CUDA_VISIBLE_DEVICES||'').split(',').map(s=>s.trim()).filter(Boolean);
  const keepSavedGpus=savedGpuParts.length===worldSize && savedGpuParts.every(g=>/^\d+$/.test(g)) && new Set(savedGpuParts).size===worldSize;
  const next=resolveCard(templates,card.id,{...c, ...hw, dp:dpVal,
    ...(keepSavedGpus?{cudaVisibleDevices:savedGpuParts.join(',')}:{}),
    ...(epChoice!==undefined?{ep:epChoice}:{}),
    engineRuntime,
    ...(denseQuant!==undefined?{denseQuant}:{}),
    ...(lmHeadQuant!==undefined?{lmHeadQuant}:{}),
    ...(ssdCacheDir!==undefined?{ssdCacheDir}:{}),
    ...(ssdCacheMaxGb!==undefined?{ssdCacheMaxGb}:{}),
    ...(pleRamMode!==undefined?{pleRamMode}:{}),
    ...(prefillChunkMode!==undefined?{prefillChunkMode}:{}),
    ...(visionResidencyMode!==undefined?{visionResidencyMode}:{}),
    ...(imageEmbedCacheMb!==undefined?{imageEmbedCacheMb}:{}),
    ...(maxImagesPerPrompt!==undefined?{maxImagesPerPrompt}:{}),
    ...(maxVideosPerPrompt!==undefined?{maxVideosPerPrompt}:{}),
    ...(videoFps!==undefined?{videoFps}:{}),
    ...(videoMaxFrames!==undefined?{videoMaxFrames}:{}),
    cache:cache==='native'?'native':'none',
    ...Object.fromEntries(['context','batch','threshold','cpuGiB'].filter(key=>Object.hasOwn(params,key)).map(key=>[key,number(params[key],key)]))});
  const out={...copy(saved),...copy(next),id:saved.personal?saved.id:card.id,name:saved.personal?saved.name:card.name,
    ...(saved.personal?{personal:true,sourceCardId:card.id}:{}),
    binds:copy(saved.binds||[]),power:normPower(next),cacheRoot:saved.cacheRoot||next.cacheRoot};
  if(!Object.hasOwn(params,'powerGpus')){
    const savedPowParts=String(saved.power?.gpus||'').split(',').map(s=>s.trim()).filter(Boolean);
    if(savedPowParts.length===worldSize && savedPowParts.every(g=>/^\d+$/.test(g)) && new Set(savedPowParts).size===worldSize){
      out.power.gpus=savedPowParts.join(',');
    }
  }
  out.engineRuntime = 'sm75-rt';
  for (const prop of ['ssdCacheDir','ssdCacheMaxGb','pleRamMode','prefillChunkMode','visionResidencyMode','imageEmbedCacheMb','maxImagesPerPrompt','maxVideosPerPrompt','videoFps','videoMaxFrames']) {
    if (!Object.hasOwn(next, prop)) delete out[prop];
  }
  if (denseQuant && denseQuant !== 'int8-group128') out.denseQuant = denseQuant;
  else if (Object.hasOwn(params,'denseQuant')) delete out.denseQuant;
  if (lmHeadQuant && lmHeadQuant !== 'w8a16') out.lmHeadQuant = lmHeadQuant;
  else if (Object.hasOwn(params,'lmHeadQuant')) delete out.lmHeadQuant;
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
  if(keepSavedGpus) out.env.CUDA_VISIBLE_DEVICES=savedGpuParts.join(',');
  else out.env.CUDA_VISIBLE_DEVICES=next.env.CUDA_VISIBLE_DEVICES;
  if(visionResidencyMode==='off' || params.disableVision===true){
    out.env.SM75_VISION='0';
    out.visionResidencyMode='off';
    delete out.disableVision;
  }else if(visionResidencyMode==='resident'){
    out.env.SM75_VISION='resident';
    out.visionResidencyMode='resident';
    delete out.disableVision;
    if(has(out.args,'--vision')) out.args=setArg(out.args,'--vision',null);
  }else{
    if(card.model==='muse_glimmer'){
      out.env.SM75_VISION='ephemeral';
    }else{
      delete out.env.SM75_VISION;
    }
    delete out.visionResidencyMode;
    delete out.disableVision;
    if(has(out.args,'--vision')) out.args=setArg(out.args,'--vision',null);
  }
  if(state.modelOverride?.weight===c.weight) out.args[0]=out.defaultModel=state.modelOverride.path;
  for(const [key,flag] of Object.entries(flags)){
    if(!Object.hasOwn(params,key) || ['tp','dp','context','batch','threshold','cpuGiB'].includes(key)) continue;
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
    if (!Number.isSafeInteger(kVal) || kVal < 1 || kVal > 32) throw Error('激活专家数 (top-k) 须在 1–32 之间');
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
  if (!out.personal) validateCard(out);
  else {
    const checkCopy = {...out, id: card.id, personal: false};
    delete checkCopy.personal;
    validateCard(checkCopy);
  }
  return out;
}

export function choose(state,key,value) {
  const s=copy(state);
  const c=s.choice;
  if(c.tp==null) c.tp=4;
  if(c.dp==null) c.dp=1;
  const contextKey=()=>[c.weight,c.method,c.kv,c.tp,c.dp,c.seqs].join('/');
  const original=contextKey();
  if(primary.includes(key)) {
    const prevTp=c.tp, prevDp=c.dp;
    c[key]=(key==='seqs'||key==='tp'||key==='dp')?Number(value):value;
    if(key==='seqs') {
      s.explicitSeq=true;
      delete s.streaming;
    }
    if(key==='tp' && c.tp!==prevTp) {
      delete s.manual.dcp;
      delete s.manual.ep;
      delete s.manual.batch;
      delete s.manual.threshold;
      delete s.manual.powerGpus;
      delete s.streaming;
      if(c.tp*c.dp>8) c.dp=Math.max(1,Math.floor(8/c.tp));
      if(!s.explicitSeq) {
        const rec=recommend(s.id,{weight:c.weight,method:c.method,kv:c.kv,tp:c.tp,dp:c.dp});
        c.seqs=rec.seqs;
      }
    }
    if(key==='dp' && c.dp!==prevDp) {
      delete s.manual.powerGpus;
    }
  } else if (key==='ep') {
    if (value===undefined || value===null || value==='' || value==='yes' || value===true) delete s.manual.ep;
    else if (value==='no' || value===false) s.manual.ep=1;
    else s.manual.ep=Number(value);
  } else if (key==='cache'){
    if(value==='lmcache' && s.manual.cache!=='lmcache'){
      s.beforeLM={method:c.method,kv:c.kv};
      Object.assign(c,{method:'none',kv:'fp8'});
    }else if(s.manual.cache==='lmcache' && s.beforeLM){
      Object.assign(c,s.beforeLM,{seqs:c.seqs}); delete s.beforeLM;
    }
    s.manual.cache=value;
  } else if (key==='engineRuntime') {
    normalizeEngineRuntime(value);
    delete s.manual.engineRuntime;
  } else if (key==='denseQuant') {
    const dq = value === undefined ? 'int8-group128' : normalizeDenseQuant(value);
    if (dq === 'int8-group128') delete s.manual.denseQuant;
    else s.manual.denseQuant = dq;
  } else if (key==='lmHeadQuant') {
    const lhq = value === undefined ? 'w8a16' : normalizeLmHeadQuant(value);
    if (lhq === 'w8a16') delete s.manual.lmHeadQuant;
    else s.manual.lmHeadQuant = lhq;
  } else if (key==='ssdCacheDir') {
    const dir = String(value ?? '').trim();
    if (!dir) delete s.manual.ssdCacheDir;
    else s.manual.ssdCacheDir = dir;
  } else if (key==='ssdCacheMaxGb') {
    if (value === undefined || value === '' || Number(value) === DEFAULT_SSD_CACHE_MAX_GB) delete s.manual.ssdCacheMaxGb;
    else s.manual.ssdCacheMaxGb = Number(value);
  } else if (key==='pleRamMode') {
    const mode = value === undefined ? 'auto' : normalizePleRamMode(value);
    if (mode === 'auto') delete s.manual.pleRamMode;
    else s.manual.pleRamMode = mode;
  } else if (key==='prefillChunkMode') {
    delete s.manual.batch;
    if (String(s.id || '').startsWith('muse-glimmer')) {
      delete s.manual.prefillChunkMode;
    } else {
      const mode = value === undefined ? 'auto' : normalizePrefillChunkMode(value, s.id);
      if (mode === 'auto') delete s.manual.prefillChunkMode;
      else s.manual.prefillChunkMode = mode;
    }
  } else if (key==='visionResidencyMode') {
    const mode = value === undefined ? 'ephemeral' : normalizeVisionResidencyMode(value);
    if (mode === 'off') {
      s.manual.visionResidencyMode = 'off';
      s.manual.disableVision = true;
    } else if (mode === 'resident') {
      s.manual.visionResidencyMode = 'resident';
      delete s.manual.disableVision;
    } else {
      delete s.manual.visionResidencyMode;
      delete s.manual.disableVision;
    }
  } else if (key==='imageEmbedCacheMb') {
    if (value === undefined || value === '' || Number(value) === DEFAULT_IMAGE_EMBED_CACHE_MB) delete s.manual.imageEmbedCacheMb;
    else s.manual.imageEmbedCacheMb = Number(value);
  } else if (key==='disableVision') {
    if (value) {
      s.manual.disableVision = true;
      delete s.manual.visionResidencyMode;
    } else {
      delete s.manual.disableVision;
      delete s.manual.visionResidencyMode;
    }
  } else if (key==='maxImagesPerPrompt' || key==='maxVideosPerPrompt' || key==='videoFps' || key==='videoMaxFrames') {
    if (value === undefined || value === null) delete s.manual[key];
    else s.manual[key] = value === '' ? '' : Number(value);
  } else {
    const target=key.startsWith('draft')?(s.branches[branchKey(c)]??={}):s.manual;
    if(value===undefined) delete target[key];
    else target[key]=value;
  }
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
  const cid = profile?.sourceCardId || profile?.id || '';
  if(!profile || profile.format!=='nvfp4' || !cid.startsWith('qwen4-'))return '';
  const s=selectionOf(profile);
  if(s.tp!==4 || s.dp!==1 || s.context!==-1||s.method!=='dflash'||nativeLimit(profile,models)!==1048576)return '';
  const tested={1:{4096:{nvfp4:1048576},5120:{nvfp4:1048576}},2:{4096:{nvfp4:942080},5120:{nvfp4:942080}},
    4:{4096:{fp8:240640,nvfp4:436480},5120:{fp8:240640,nvfp4:436480}}};
  const tokens=tested[s.seqs]?.[s.batch]?.[s.kv];
  const expectedThreshold = s.seqs === 1 ? 0 : s.seqs === 2 ? 2560 : 1920;
  if(!tokens || s.threshold!==expectedThreshold)return '';
  const reference=resolveCard(templates,cid,{weight:s.weight,kv:s.kv,method:s.method,ep:s.ep,seqs:s.seqs,batch:s.batch,threshold:s.threshold});
  const normalized=p=>groups(p.args).filter(g=>!['--served-model-name','--auto-sleep-idle-timeout','--host','--port'].includes(groupKey(g)));
  if(profile.args[0]!==reference.args[0]||!eq(normalized(profile),normalized(reference))||profile.lmcache?.enabled||
     !eq(Object.entries(profile.env).sort(),Object.entries(reference.env).sort()))return '';
  return '<span class="rc-muted">4 × T10 参考窗口　'+(s.seqs===1?'单路 ':'每路 ')+fmt(tokens)+' tokens</span>';
}

function badgesHtml(p, card) {
  let s;
  try { s = fieldValues(p); } catch { return ''; }
  const isQ4 = card?.model === 'qwen4' || p.modelFamily === 'qwen4_exp' || /qwen4/i.test(p.args?.[0] || '');
  const parts = [];
  if (isQ4 && s.tp >= 2) {
    parts.push(s.ep > 1
      ? '<span class="rc-badge rc-badge-ok">EP'+s.ep+'</span>'
      : '<span class="rc-badge rc-badge-muted">纯 TP'+s.tp+'</span>');
  } else if (s.tp >= 8) {
    parts.push('<span class="rc-badge rc-badge-ok">TP8</span>');
  }
  if (s.dp > 1) {
    parts.push('<span class="rc-badge rc-badge-info">DP'+s.dp+'</span>');
  }
  if (isQ4) {
    const k = Number(s.expertsPerTok || 8);
    if (k !== 8) {
      parts.push('<span class="rc-badge '+(k<8?'rc-badge-info':'rc-badge-warn')+'">top-k='+k+'</span>');
    }
  }
  parts.push('<span class="rc-badge rc-badge-info">SM75-RT</span>');
  parts.push('<span class="rc-badge rc-badge-muted">'+esc(shortCtx(s.context))+'</span>');
  return '<span class="rc-badges">'+parts.join('')+'</span>';
}

function facts(profile, runtime=null, models=[]) {
  if(!profile) return '<span class="rc-muted">引擎未运行</span>';
  let s;
  try { s=fieldValues(profile); } catch {return esc(profile.name||profile.id);}
  const isQ4 = profile.modelFamily === 'qwen4_exp' || /qwen4/i.test(profile.args?.[0] || '');
  const independent = s.seqs>1 && s.context===-1 &&
    (s.kv==='nvfp4' || profile.env?.SM75_FIT_FP8_PER_SEQ==='1');
  const limit = runtime ? runtime.maxModelLen : s.context;
  const native=nativeLimit(profile,models);
  const kVal = Number(s.expertsPerTok || 8);
  const kLine = isQ4
    ? (kVal === 8
        ? '<span>激活专家　top-k = 8（训练原生）</span>'
        : '<span class="'+(kVal>8?'rc-warn-text':'rc-ok-text')+'">激活专家　top-k = '+kVal+' · 自动 token_alpha 校准'+(kVal>8?'（2×专家，约慢 10%）':'（减半专家，提速）')+'</span>')
    : '';
  const rtLine = '<span>推理引擎　SM75-RT</span>';
  const advParts = [];
  if (s.ssdCacheDir) advParts.push('L3 SSD ' + s.ssdCacheMaxGb + 'G');
  if (s.pleRamMode && s.pleRamMode !== 'auto') advParts.push('PLE=' + s.pleRamMode);
  if (s.prefillChunkMode && s.prefillChunkMode !== 'auto' && s.prefillChunkMode !== 'locked_2048') advParts.push('Chunk=' + s.prefillChunkMode);
  if (s.visionResidencyMode && s.visionResidencyMode !== 'ephemeral') advParts.push('ViT=' + s.visionResidencyMode);
  if (Number.isFinite(s.imageEmbedCacheMb) && s.imageEmbedCacheMb !== DEFAULT_IMAGE_EMBED_CACHE_MB) advParts.push('图缓存=' + s.imageEmbedCacheMb + 'M');
  const modelKey = profile.modelFamily === 'muse_glimmer' || /muse|glimmer/i.test(profile.args?.[0] || '') ? 'muse_glimmer'
    : isQ4 ? 'qwen4' : 'qwen38';
  const recImg = recommendedMaxImagesPerPrompt(modelKey, {tp: s.tp || 4, seqs: s.seqs || 1, weight: s.weight});
  const recVid = recommendedVideoConfig(modelKey, {tp: s.tp || 4, seqs: s.seqs || 1, weight: s.weight});
  if (profile.maxImagesPerPrompt != null || (Number.isFinite(s.maxImagesPerPrompt) && s.maxImagesPerPrompt !== recImg)) {
    advParts.push('图≤' + s.maxImagesPerPrompt);
  }
  if (profile.maxVideosPerPrompt != null || profile.videoFps != null || profile.videoMaxFrames != null
      || s.maxVideosPerPrompt !== recVid.maxVideos || s.videoFps !== recVid.videoFps || s.videoMaxFrames !== recVid.videoMaxFrames) {
    advParts.push(s.maxVideosPerPrompt > 0
      ? '视频≤' + s.maxVideosPerPrompt + ' (' + s.videoFps + 'fps/' + s.videoMaxFrames + '帧)'
      : '视频=关');
  }
  const advLine = advParts.length ? '<span>高级覆盖　' + esc(advParts.join(' · ')) + '</span>' : '';
  return '<b>'+esc(s.weight.toUpperCase())+' 权重 · '+esc(s.kv.toUpperCase())+' KV · '+esc(methods[s.method]||s.method)+(s.draftTokens?'-'+s.draftTokens:'')+'</b>'+
    rtLine+
    advLine+
    '<span>硬件并行　TP '+s.tp+(s.dp>1?' × DP '+s.dp:'')+(s.dcp>1?' / DCP '+s.dcp:'')+(s.ep>1?' / EP '+s.ep:(isQ4&&s.tp===4?' / 纯 TP4':''))+'　·　并发 '+s.seqs+' 路</span>'+
    kLine+
    '<span>上下文　'+(s.seqs===1?'单路独占':independent?'每路独立':'共享池')+' · '+
      (limit>0?fmt(limit)+' tokens':runtime?'等待引擎就绪':'按可用显存自动最大')+(native?'（原生 '+shortCtx(native)+'）':'')+'</span>'+
    (runtime?.kvPoolTokens?'<span>运行中 KV 总池　'+fmt(runtime.kvPoolTokens)+' tokens</span>':'');
}

function input(key,value,type='number') {
  return '<input type="'+type+'" '+(type==='number'?'step="'+(key==='util'?'0.01':'1')+'" min="0"':'')+
    ' data-field="'+key+'" aria-label="'+esc(captions[key])+'" value="'+esc(value)+'">';
}
function sequenceControl(count, tpNow=4) {
  const presets = tpNow >= 8 ? [1,2,4,8] : [1,2,4];
  return '<div class="rc-seqs"><input type="number" inputmode="numeric" min="1" step="1" '+
    'data-field="seqs" aria-label="'+captions.seqs+'" value="'+esc(count)+'">'+
    presets.map(n=>btn('seq',n,'data-seqs="'+n+'" aria-label="设置为 '+n+' 路" aria-pressed="'+(count===n)+'"')).join('')+
    '</div>';
}
function cpuKvControl(cache, cpuVal) {
  const numVal = cache === 'none' ? 0 : (cpuVal ?? 16);
  if (cache === 'lmcache' || cache === 'custom') {
    return '<div class="rc-inline-note"><span>当前使用：'+esc(cacheNames[cache])+'（可在下方专家覆写中切换）</span></div>';
  }
  return '<div class="rc-seqs"><input type="number" inputmode="numeric" min="0" step="1" '+
    'data-field="cpuQuick" aria-label="CPU KV 卸载 (GiB)" value="'+esc(numVal)+'">'+
    [0,8,16,32].map(n=>btn('cpu-preset',n===0?'关':n+'G','data-cpu="'+n+'" aria-pressed="'+(Number(numVal)===n)+'"')).join('')+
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

function templateBrief(t) {
  try {
    const p = t.profile;
    const s = fieldValues(p);
    const modelShort = /qwen4/i.test(p.args?.[0]||'') ? 'Qwen4' : /qwen3[._]?8/i.test(p.args?.[0]||'') ? 'Qwen3.8' : (p.args?.[0]||'').split('/').at(-1);
    return [modelShort, s.weight.toUpperCase(), s.kv.toUpperCase()+' KV',
      (methods[s.method]||s.method)+(s.draftTokens?'-'+s.draftTokens:''),
      'TP'+s.tp, s.seqs+' 路'].join(' · ');
  } catch {
    return t.profile?.format ? t.profile.format.toUpperCase() : '自定义模板';
  }
}

export function mountCards(document,{api,reload,openPersonal,guard,notify,canRestart,share}) {
  const root=document.getElementById('scenarioCards');
  let templates=[], personal=[], profiles=[], defaults={}, runtime={}, selected, editingTemplate=null, state, saved, before, models=[];
  let busy=false, error='', advanced=false, powerOpen=false, dirty=false, preview=false, editorOpen=false;
  const hwOpts=()=>totalMiBOpt({totalMiB:defaults.hostGpuTotalMiB});
  function reset(p, tpl=null) {
    editingTemplate = tpl ? copy(tpl) : null;
    selected = tpl ? cardForProfile(tpl.profile) : visibleCard(p);
    saved = copy(tpl ? tpl.profile : p);
    if (tpl) {
      saved.personal = true;
      if (selected) saved.sourceCardId = selected.id;
    }
    before = selected ? makeDraft(templates, selected, saved, hwOpts()) : null;
    state = before ? copy(before) : null;
    dirty = false; error = ''; preview = false;
  }
  function discard() {
    if(busy) return false;
    if(!dirty) return true;
    if(!confirm('当前配置有未保存的修改，放弃修改并继续？')) return false;
    reset(saved, editingTemplate); render(); return true;
  }
  function snapshot() {
    if(!dirty) {
      if (!saved.personal) validateCard(saved);
      return copy(saved);
    }
    return materialize(templates,selected,saved,state,hwOpts());
  }
  function activeTargetId() {
    return editingTemplate ? (editingTemplate.profile?.id || saved?.id) : selected?.id;
  }
  function showRuntime(){
    const runbar=root.querySelector('[data-runbar]');
    if(runbar){
      const rp=runtime.runningProfile;
      const rid=runtime.profile;
      const matchedProfile=rp || (rid ? profiles.find(x=>x.id===rid) : null);
      const rName=matchedProfile?.name || rid || '';
      const rSel=matchedProfile ? (()=> { try { return selectionOf(matchedProfile); } catch { return null; } })() : null;
      const rPhase=runtime.phase==='ready'?'运行中':'加载中…';
      const rBrief=rSel ? 'SM75-RT · '+esc((matchedProfile.format||rSel.weight||'').toUpperCase())+' · '+esc(String(rSel.kv||'').toUpperCase())+' KV · TP'+rSel.tp+(rSel.dp>1?'×DP'+rSel.dp:'')+' · '+rSel.seqs+' 路' : '';
      if(rid){
        runbar.innerHTML='<span class="rc-runbar-dot '+(runtime.phase==='ready'?'is-ready':'is-loading')+'"></span>'+
          '<strong class="rc-runbar-name">'+esc(rName)+'</strong>'+
          '<span class="rc-runbar-state">'+esc(rPhase)+'</span>'+
          (rBrief?'<span class="rc-runbar-meta">'+rBrief+'</span>':'')+
          '<button type="button" class="rc-card-btn rc-runbar-stop danger" data-do="stop" data-stop-target="runtime">停止</button>';
      }else{
        runbar.innerHTML='<span class="rc-runbar-dot is-stopped"></span>'+
          '<span class="rc-runbar-meta">当前无运行中模型 · 点击任意卡片「切换并启动」即可一键启动，或点「编辑配置」展开参数</span>';
      }
    }
    const node=root.querySelector('[data-live]');
    const targetId = activeTargetId();
    if(node){
      const p=runtime.runningProfile;
      const same=p && p.id===targetId && !dirty && eq(fieldValues(p),fieldValues(saved)) && p.args[0]===saved.args[0];
      const rSel=p?selectionOf(p):null;
      const runBrief=rSel?'SM75-RT · '+esc((p.format||rSel.weight).toUpperCase())+' 权重 · '+esc(rSel.kv.toUpperCase())+' KV · '+esc(methods[rSel.method]||rSel.method)+' · TP'+rSel.tp+(rSel.dp>1?'×DP'+rSel.dp:'')+(rSel.ep>1?'+EP'+rSel.ep:'')+' · '+rSel.seqs+' 路':'';
      const rolledBack=p && p.id===targetId && !dirty && !same;
      node.innerHTML='<strong>当前运行</strong><div class="rc-facts">'+
        (p?'<span>'+esc(p.name||p.id)+' · '+(runtime.phase==='ready'?'就绪':'加载中')+'</span>'+
          (same?facts(p,runtime,models):'<span>'+runBrief+'</span>'+(rolledBack?'<span class="rc-err">⚠ 实际运行参数与已保存配置不一致（若刚重启，可能启动失败已自动回滚）</span>':'<span>所选参数尚未生效，应用后重新计算容量</span>')):
        runtime.profile?'<span>读取运行快照中…</span>':facts(null))+'</div>';
    }
    (root.querySelectorAll('[data-card]')||[]).forEach(el=>{
      const cardId=el.dataset?.card;
      const live=Boolean(cardId && cardId===runtime.profile);
      const tag=el.querySelector?.('.rc-live');
      if(tag) tag.textContent=live?(runtime.phase==='ready'?'● 运行中':'加载中'):'';
      el.classList?.toggle('rc-running',live);
      const applyBtn=el.querySelector?.('.rc-card-apply');
      if(applyBtn){
        if(live){
          applyBtn.textContent=runtime.phase==='ready'?'● 运行中':'加载中…';
          applyBtn.disabled=true;
        }else{
          applyBtn.textContent='切换并启动';
          applyBtn.disabled=false;
        }
      }
      const stopBtn=el.querySelector?.('.rc-card-stop');
      if(stopBtn) stopBtn.hidden=!live;
    });
    (root.querySelectorAll('[data-tpl-card]')||[]).forEach(el=>{
      const live=Boolean(el.dataset?.tplProfileId && el.dataset.tplProfileId===runtime.profile);
      const tag=el.querySelector?.('.rc-live');
      if(tag) tag.textContent=live?(runtime.phase==='ready'?'● 运行中':'加载中'):'';
      el.classList?.toggle('rc-running',live);
    });
    (root.querySelectorAll('[data-do="stop"]')||[]).forEach(el=>{
      if(el.dataset?.stopTarget==='runtime') el.hidden=!runtime.profile;
      else if(el.dataset?.cardId) el.hidden=runtime.profile!==el.dataset.cardId;
      else el.hidden=runtime.profile!==targetId;
    });
    const apply=root.querySelector('[data-do="apply"]');
    if(apply) apply.textContent=runtime.profile?'应用并重启':'应用并启动';
  }
  function render(editing){
    if(!selected){root.replaceChildren();return;}
    const c=state.choice, q4=selected.model==='qwen4', manual=current(state);
    const hostGpus=Number.isFinite(Number(defaults.hostGpuCount))?Number(defaults.hostGpuCount):0;
    const hw=hwOpts();
    const rec=recommend(selected.id,{...c, ...hw});
    const tpNow=Number(c.tp||4), dpNow=Number(c.dp||1);
    const cache=manual.cache||'native';
    let next,reason='',ref;
    try{ref=fieldValues(baseline(templates,selected.id,c,'native',hw));}catch{ref={...rec};}
    try{
      next=snapshot();
      const limit=nativeLimit(next,models);
      if(limit && selectionOf(next).context>limit)throw Error('超出模型原生上限 '+fmt(limit));
    }catch(e){next=null;reason=e.message;}
    const val=k=>manual[k]??ref[k]??'';
    const field=(k,control,override=Object.hasOwn(manual,k),hint='')=>
      '<div class="rc-field"><div class="rc-label"><span>'+esc(captions[k]||k)+'</span>'+
      (override?btn('restore','恢复默认','data-key="'+k+'"'):'')+'</div>'+control+
      (hint?'<small class="rc-hint">'+esc(hint)+'</small>':'')+'</div>';
    const num=k=>field(k,input(k,val(k)),Object.hasOwn(manual,k),expertHints[k]||'');
    const toggle=k=>field(k,list(k,[['yes','开启'],['no','关闭']],val(k)?'yes':'no'),Object.hasOwn(manual,k),expertHints[k]||'');
    const advOverrideCount = Object.keys(manual).filter(k => advKeys.has(k) || (k==='cache' && manual.cache!=='native')).length;

    // 1. Compact running summary bar + inline error banner + 6 scenario cards (valid <article> with nested action buttons)
    let ui='<div class="rc-runbar" data-runbar></div>'+(!editorOpen && error ? '<p class="rc-err" role="alert">'+esc(error)+'</p>' : '')+'<div class="rc-grid">'+CARDS.map(card=>{
      const p=profiles.find(p=>p.id===card.id);
      if(!p)return '';
      const s=selectionOf(p);
      const isDefault=defaults.autoStart&&defaults.defaultProfile===card.id;
      const activeCard = !editingTemplate && card.id===selected.id;
      const editingThis = editorOpen && activeCard;
      const live = card.id===runtime.profile;
      return '<article class="rc-card'+(editingThis?' rc-selected':'')+(live?' rc-running':'')+'" data-card="'+card.id+'" aria-current="'+(editingThis?'true':'false')+'">'+
        '<span class="rc-tag"><span>'+(card.scene==='long'?'长上下文':'多并发')+'</span>'+
        '<span class="rc-live">'+(live?(runtime.phase==='ready'?'● 运行中':'加载中'):'')+'</span></span>'+
        '<strong>'+esc(card.name.split(' · ')[0])+'</strong>'+
        '<span class="rc-card-meta">'+esc(p.format.toUpperCase())+' · '+esc(s.kv.toUpperCase())+' KV · '+esc(methods[s.method]||'自定义')+(s.draftTokens?'-'+s.draftTokens:'')+' · TP'+s.tp+' · '+s.seqs+' 路</span>'+
        badgesHtml(p, card)+
        (isDefault?'<span class="rc-pin">★ 开机默认</span>':'')+
        '<div class="rc-card-actions">'+
          '<button type="button" class="rc-card-btn rc-card-apply" data-do="card-apply" data-card-id="'+card.id+'"'+(live?' disabled':'')+'>'+(live?(runtime.phase==='ready'?'● 运行中':'加载中…'):'切换并启动')+'</button>'+
          '<button type="button" class="rc-card-btn rc-card-edit" data-do="card-edit" data-card-id="'+card.id+'">'+(editingThis?'收起编辑':'编辑配置')+'</button>'+
          '<button type="button" class="rc-card-btn rc-card-stop danger" data-do="stop" data-card-id="'+card.id+'"'+(live?'':' hidden')+'>停止</button>'+
        '</div></article>';
    }).join('')+'</div>';

    // 2. Main card / template editor panel (collapsed by default on load)
    ui+='<div class="rc-panel'+(editingTemplate?' rc-panel-tpl':'')+'"'+(editorOpen?'':' hidden')+'>';
    if (editingTemplate) {
      ui+='<div class="rc-title"><span class="rc-tpl-pill">个人模板</span><h3>'+esc(editingTemplate.name)+'</h3>'+
        '<span>'+(dirty?'有未保存的修改':'v'+(editingTemplate.revision||1))+'</span>'+
        btn('tpl-rename-active','改名')+btn('tpl-close','收起编辑')+'</div>';
    } else {
      ui+='<div class="rc-title"><h3>'+esc(selected.name)+'</h3>'+
        '<span>'+(dirty?'有未保存的修改':'已保存')+'</span>'+btn('panel-close','收起编辑')+btn('reset','整卡恢复推荐')+'</div>';
    }

    // Live vs next comparison
    ui+='<div class="rc-compare"><div data-live></div><div><strong>'+(editingTemplate?'模板参数':'下次启动')+(dirty?' · 草稿':'')+'</strong><div class="rc-facts">'+
      (next?facts(next,null,models)+referenceWindow(next,templates,models):'<span class="rc-err">'+esc(reason)+'</span>')+'</div></div></div>';

    // Section A: Model & Inference (4 clean columns)
    const kNum = Number(val('expertsPerTok')||8);
    const kHint = kNum===8 ? '原生 8 专家（默认，无需范数校准）'
      : kNum<8 ? '自动开启 token_alpha 校准（减专家提速）'
      : '自动开启 token_alpha (上限 2.0，双倍专家约慢 10%)';
    const methodControl = '<div class="rc-method-row">'+
      list('method',Object.entries(methods).map(([id,v])=>[id,id==='dspark'&&q4?'DSpark · 暂无草稿':v,(id==='dspark'&&q4)||(cache==='lmcache'&&id!=='none')]),c.method)+
      (c.method!=='none'
        ? '<input type="number" class="rc-draft-num" min="1" max="16" step="1" data-field="draftTokens" title="草稿 token 数" aria-label="草稿数" value="'+esc(val('draftTokens'))+'">'
        : '')+
      '</div>';

    ui+='<div class="rc-section-title">模型与推理方式</div><div class="rc-fields rc-core4">'+
      field('weight',list('weight',[['fp8','FP8'],['nvfp4','NVFP4']],c.weight))+
      field('kv',list('kv',[['fp8','FP8（默认）'],['nvfp4',(q4||selected.model==='muse_glimmer')?'NVFP4（可选）':'NVFP4 · 仅 Qwen4/Muse',(!q4&&selected.model!=='muse_glimmer')||cache==='lmcache'],['auto','自动 · '+rec.resolvedKV.toUpperCase()]],c.kv==='auto'?'fp8':c.kv),c.kv!=='fp8'&&c.kv!=='auto')+
      field('method',methodControl,Object.hasOwn(manual,'draftTokens'),c.method!=='none'?'右侧数字为投机草稿数':'')+
      (q4
        ? field('expertsPerTok',list('expertsPerTok',[['8','8 · 默认（原生）'],['4','4 · 提速（减半专家）'],['6','6 · 均衡提速'],['12','12 · 轻度提质'],['16','16 · 提质（2×专家）']],String(kNum)),kNum!==8,kHint)
        : field('expertsPerTok','<input type="text" readonly disabled value="稠密模型（固定全激活）">',false,'Qwen3.8 为 27B 稠密架构'))+
      '</div>';

    // Section B: Hardware & Usage Environment
    const epVal=String(val('ep')||rec.ep||1);
    const epControl = q4
      ? (tpNow===1
          ? field('ep','<input type="text" readonly disabled aria-label="'+esc(captions.ep)+'" value="单卡无需 EP (EP=1)">',false)
          : tpNow===2
            ? field('ep',list('ep',[['2','EP2（默认）'],['1','EP1（关闭）']],epVal),Object.hasOwn(manual,'ep'))
            : tpNow===4
              ? field('ep',list('ep',[['4','开启 · TP4+EP4（默认，Prefill 提速）'],['2','EP2（均衡）'],['1','关闭 · 纯 TP4（Decode 最优）']],epVal),Object.hasOwn(manual,'ep'))
              : field('ep',list('ep',[['4','EP4（默认 · DCP4 均衡）'],['8','EP8（无 all_to_all）'],['1',c.weight==='fp8'?'EP1（FP8 TP8 不支持）':'EP1（纯 TP8）',c.weight==='fp8']],epVal),Object.hasOwn(manual,'ep')))
      : field('ep','<input type="text" readonly disabled aria-label="'+esc(captions.ep)+'" value="稠密模型无需 EP (EP=1)">',false);
    const gpuWarn = defaults.hostGpuCount === 0
      ? '<p class="rc-err">⚠ 未检测到可用 GPU（nvidia-smi 不可用），请检查驱动或容器挂载</p>'
      : '';

    ui+='<div class="rc-section-title">硬件与使用环境</div>'+gpuWarn+'<div class="rc-fields rc-core4">'+
      field('tp',list('tp',[[1,'1 卡 · TP1'],[2,'2 卡 · TP2'],[4,'4 卡 · TP4'],[8,hostGpus>=8?'8 卡 · TP8（自动 DCP4/大批）':'8 卡 · TP8（需 8 卡环境）']],tpNow),tpNow!==4)+
      field('dp',list('dp',[[1,'1 副本 · DP1'],[2,'2 副本 · DP2',tpNow*2>8],[4,'4 副本 · DP4',tpNow*4>8]],dpNow),dpNow!==1,expertHints.dp)+
      epControl+
      field('seqs',sequenceControl(c.seqs,tpNow),c.seqs!==selected.defaults.seqs)+
      field('context',list('contextMode',[['auto','自动最大 · 按显存'],
        ['manual','手动输入 tokens']],
        manual.context!=null?'manual':'auto')+
        (manual.context!=null?input('context',manual.context):''))+
      '</div>';

    // Section C: CPU KV Offload & Power (compact 2 columns, fine power details folded)
    const pMode=val('powerMode')||'pstate';
    const powerCompact = '<div class="rc-power-inline">'+
      list('powerMode',[['pstate','常驻 P-State（空闲进 P8）'],['sleep','自动休眠（exit）']],pMode)+
      (pMode==='pstate'
        ? '<label class="rc-inline-unit"><span>空闲</span>'+input('powerIdle',val('powerIdle'))+'<span>秒进 P8</span></label>'
        : '<label class="rc-inline-unit"><span>空闲</span>'+input('sleepIdle',val('sleepIdle'))+'<span>分钟休眠</span></label>')+
      '</div>'+
      (pMode==='pstate'
        ? '<details class="rc-subfold" '+(powerOpen?'open':'')+'><summary>pstated 细节（负载 / 频率 / GPU）</summary><div class="rc-fields rc-core3">'+
          ['powerUtil','powerConfirm','powerLow','powerHigh','powerPoll'].map(num).join('')+
          field('powerGpus',input('powerGpus',val('powerGpus'),'text'))+'</div></details>'
        : '');

    ui+='<div class="rc-section-title">内存卸载与电源</div><div class="rc-fields rc-core2">'+
      field('cpuGiB',cpuKvControl(cache,val('cpuGiB')),Object.hasOwn(manual,'cpuGiB')||cache!=='native','设 0 关闭原生 CPU KV 卸载')+
      field('powerMode',powerCompact,Object.keys(powerFields).some(k=>Object.hasOwn(manual,k))||Object.hasOwn(manual,'sleepIdle'))+
      '</div>';

    // Section D: Collapsible Expert Overrides (all performance knobs live here, default closed)
    const isMuse = selected.model === 'muse_glimmer';
    const visionDisabled = Boolean(val('disableVision'));
    const visionModeVal = visionDisabled ? 'off' : (val('visionResidencyMode') || 'ephemeral');
    const ssdDirVal = String(val('ssdCacheDir') || '');
    const ssdMaxVal = val('ssdCacheMaxGb') ?? DEFAULT_SSD_CACHE_MAX_GB;
    const pleModeVal = val('pleRamMode') || 'auto';
    const chunkModeVal = isMuse ? 'locked_2048' : (val('prefillChunkMode') || 'auto');
    const imgCacheVal = val('imageEmbedCacheMb') ?? DEFAULT_IMAGE_EMBED_CACHE_MB;
    const visionOffNow = visionModeVal === 'off';
    const maxImgManual = Object.hasOwn(manual,'maxImagesPerPrompt');
    const maxImgVal = maxImgManual ? manual.maxImagesPerPrompt : rec.maxImagesPerPrompt;
    const maxVidManual = Object.hasOwn(manual,'maxVideosPerPrompt');
    const maxVidVal = maxVidManual ? manual.maxVideosPerPrompt : rec.maxVideosPerPrompt;
    const effMaxVideos = visionOffNow ? 0 : (Number.isFinite(Number(maxVidVal)) && String(maxVidVal).trim() !== '' ? Number(maxVidVal) : rec.maxVideosPerPrompt);
    const vidControlsDisabled = visionOffNow || effMaxVideos <= 0;
    const vidFpsManual = Object.hasOwn(manual,'videoFps');
    const vidFpsVal = vidFpsManual ? manual.videoFps : rec.videoFps;
    const vidFramesManual = Object.hasOwn(manual,'videoMaxFrames');
    const vidFramesVal = vidFramesManual ? manual.videoMaxFrames : rec.videoMaxFrames;
    const advControls =
      '<h4>存储与视觉</h4><div class="rc-fields rc-core2">'+
      field('ssdCacheDir','<div class="rc-seqs">'+
        '<input type="text" data-field="ssdCacheDir" aria-label="'+esc(captions.ssdCacheDir)+'" placeholder="/var/cache/sm75-ssd（留空=关闭）" value="'+esc(ssdDirVal)+'">'+
        '<input type="number" min="1" step="1" style="max-width:96px" data-field="ssdCacheMaxGb" title="SSD 配额上限 (GiB)" aria-label="'+esc(captions.ssdCacheMaxGb)+'" value="'+esc(ssdMaxVal)+'">'+
        '</div>',Object.hasOwn(manual,'ssdCacheDir')||Object.hasOwn(manual,'ssdCacheMaxGb'),expertHints.ssdCacheDir)+
      field('pleRamMode',q4
        ? list('pleRamMode',[['auto','auto · 自动（默认）'],['ram','ram · 常驻内存'],['disk','disk · 磁盘 mmap']],pleModeVal)
        : '<input type="text" readonly disabled aria-label="'+esc(captions.pleRamMode)+'" value="当前模型无需 PLE（默认 auto）">',
        Object.hasOwn(manual,'pleRamMode'),expertHints.pleRamMode)+
      field('prefillChunkMode',isMuse
        ? list('prefillChunkMode',[['locked_2048','锁定 2048（SWA-2048 安全）']],'locked_2048','disabled')
        : list('prefillChunkMode',[['auto','auto · 自动调优（默认）'],['12288','12288 · 大块预填充'],['5120','5120 · 标准块']],chunkModeVal),
        !isMuse&&Object.hasOwn(manual,'prefillChunkMode'),expertHints.prefillChunkMode)+
      field('visionResidencyMode','<div class="rc-seqs">'+
        list('visionResidencyMode',[['ephemeral','ephemeral · 按需释放（默认）'],['resident','resident · 常驻显存'],['off','off · 禁用视觉塔']],visionModeVal)+
        '<input type="number" min="0" step="128" style="max-width:104px" data-field="imageEmbedCacheMb" title="图像特征缓存 (MiB，0=关闭)" aria-label="'+esc(captions.imageEmbedCacheMb)+'" value="'+esc(imgCacheVal)+'">'+
        '</div>',Object.hasOwn(manual,'visionResidencyMode')||Object.hasOwn(manual,'imageEmbedCacheMb')||visionDisabled,expertHints.visionResidencyMode+'；右侧为特征缓存 MiB（默认 2048，0=关闭）')+
      field('maxImagesPerPrompt','<div class="rc-seqs">'+
        list('maxImagesMode',[['auto','自动最优 · 当前推荐 '+rec.maxImagesPerPrompt+' 张'],['manual','自定义 (1–128)']],maxImgManual?'manual':'auto',visionOffNow?'disabled':'')+
        '<input type="number" min="1" max="128" step="1" style="max-width:96px" data-field="maxImagesPerPrompt" aria-label="'+esc(captions.maxImagesPerPrompt)+'" value="'+esc(maxImgVal)+'"'+(visionOffNow||!maxImgManual?' disabled hidden':'')+'>'+
        '</div>',maxImgManual,expertHints.maxImagesPerPrompt)+
      field('maxVideosPerPrompt','<div class="rc-seqs">'+
        list('maxVideosMode',[['auto','自动最优 · 当前推荐 '+rec.maxVideosPerPrompt+' 段'],['manual','自定义 (0–8)']],maxVidManual?'manual':'auto',visionOffNow?'disabled':'')+
        '<input type="number" min="0" max="8" step="1" style="max-width:96px" data-field="maxVideosPerPrompt" aria-label="'+esc(captions.maxVideosPerPrompt)+'" value="'+esc(maxVidVal)+'"'+(visionOffNow||!maxVidManual?' disabled hidden':'')+'>'+
        '</div>',maxVidManual,expertHints.maxVideosPerPrompt)+
      field('videoFps',
        '<input type="number" min="0.25" max="8" step="0.25" data-field="videoFps" aria-label="'+esc(captions.videoFps)+'" value="'+esc(vidFpsVal)+'"'+(vidControlsDisabled?' disabled':'')+'>',
        vidFpsManual,vidControlsDisabled?'视频输入已关闭 (0 段)':expertHints.videoFps)+
      field('videoMaxFrames','<div class="rc-seqs">'+
        list('videoMaxFramesMode',[['auto','自动最优 · 当前推荐 '+rec.videoMaxFrames+' 帧'],['manual','自定义 (4–128)']],vidFramesManual?'manual':'auto',vidControlsDisabled?'disabled':'')+
        '<input type="number" min="4" max="128" step="2" style="max-width:96px" data-field="videoMaxFrames" aria-label="'+esc(captions.videoMaxFrames)+'" value="'+esc(vidFramesVal)+'"'+(vidControlsDisabled||!vidFramesManual?' disabled hidden':'')+'>'+
        '</div>',vidFramesManual,vidControlsDisabled?'视频输入已关闭 (0 段)':expertHints.videoMaxFrames)+
      '</div><p class="rc-hint rc-mm-hint">4 卡 16G 默认按场景并发自动防 OOM；Qwen4/Qwen3.8 原生支持图像与视频，当前权重不含原生音频编码器</p>';
    const visionControl = '<label class="rc-inline-unit"><input type="checkbox" role="switch" data-field="disableVision" aria-label="'+esc(captions.disableVision)+'"'+(visionDisabled?' checked':'')+'><span>'+(visionDisabled?'已禁用（纯文本模式）':'默认开启（视觉可用）')+'</span></label>';
    const visionHint = visionDisabled ? '纯文本模式可释放 GPU 0 约 +0.96 GiB 显存' : '默认关闭即保持视觉可用；勾选后可释放 GPU 0 约 +0.96 GiB 显存';
    ui+='<details class="rc-adv" '+(advanced?'open':'')+'><summary>专家覆写与底层参数'+(advOverrideCount?' · '+advOverrideCount+' 项手动值':' · 默认全自动最优')+'</summary>'+
      advControls+
      '<div class="rc-fields">'+
      field('engineRuntime','<input type="text" readonly disabled aria-label="推理引擎" value="SM75-RT">',false,expertHints.engineRuntime)+
      field('denseQuant',list('denseQuant',[['int8-group128','int8-group128（默认）'],['w8a16','w8a16'],['fp16','fp16']],val('denseQuant')||'int8-group128'),Object.hasOwn(manual,'denseQuant'),expertHints.denseQuant)+
      field('lmHeadQuant',list('lmHeadQuant',[['w8a16','w8a16（默认）'],['fp16','fp16'],['int8-group128','int8-group128']],val('lmHeadQuant')||'w8a16'),Object.hasOwn(manual,'lmHeadQuant'),expertHints.lmHeadQuant)+
      field('disableVision',visionControl,Object.hasOwn(manual,'disableVision'),visionHint)+
      ['util','batch','threshold','dcp','pcp'].map(num).join('')+
      field('graph',list('graph',[['FULL_DECODE_ONLY','FULL_DECODE_ONLY'],['NONE','NONE'],['PIECEWISE','PIECEWISE']],val('graph')),Object.hasOwn(manual,'graph'),expertHints.graph)+
      ['prefix','checkpoint','gds','leaf'].map(toggle).join('')+
      (['dflash','dspark'].includes(c.method)?field('draftModel',input('draftModel',val('draftModel'),'text')):'')+
      '</div><h4>缓存后端覆写</h4><div class="rc-fields">'+
      field('cache',list('cache',Object.entries(cacheNames).filter(([k])=>k!=='custom'||state.custom),cache))+
      (cache==='native'?num('cpuGiB'):cache==='lmcache'?Object.entries(lmFields).map(([k,l])=>field(k,input(k,manual[k]??state.lm?.[l]??lmDefaults[l],k==='disk'?'text':'number'))).join(''):'')+'</div>'+
      (cache==='custom'?'<p>已保留原自定义连接器。如需切换，请先确认停用原配置。</p>':'')+
      (cache==='lmcache'?'<p>LMCache · 实验性配置。磁盘留空时不落盘，应用时检查端口与容量。</p>':'')+
      field('extra','<textarea rows="2" spellcheck="false" aria-label="扩展参数" data-field="extra">'+esc(manual.extra??'[]')+'</textarea>')+
      '<small>按 JSON 数组填写额外启动参数，例如 ["--seed","42"]。</small>'+
      '<div class="rc-row">'+list('source',[['','载入预设旧档…'],...templates.filter(t=>identify(t)===selected.id).map(t=>[t.id,t.name])],'')+btn('export','导出当前配置 JSON')+'</div></details>';

    const changes=next?viewDiff(saved,next):[];
    ui+='<p class="rc-err" role="alert">'+esc(error||reason)+'</p>';
    ui+='<div class="rc-preview-wrap">';
    if(next){
      ui+='<details class="rc-preview" '+(preview?'open':'')+'><summary>启动命令预览'+(changes.length?' · '+changes.length+' 项变更':'')+'</summary>'+
        changes.map(x=>'<div>'+esc(x)+'</div>').join('')+
        '<pre>'+esc(JSON.stringify(formatSm75RtPreview({...next, ...hw}),null,2))+'</pre></details>';
    }
    ui+='</div>';

    // Action bar
    const off=next?'':'disabled';
    if (editingTemplate) {
      ui+='<div class="rc-row rc-actions">'+
        btn('tpl-delete-active','删除模板','class="danger"')+
        btn('export','导出 JSON',off)+
        btn('template','另存为新模板',off)+
        btn('stop','停止','hidden')+
        btn('cancel','撤销',dirty?'':'disabled')+
        btn('tpl-save','保存修改到模板',!dirty||!next?'disabled':'')+
        btn('apply','应用并启动','class="primary" '+off)+'</div>'+
        '<small>修改保存到本个人模板，不影响上方四张场景卡的已保存参数。</small></div>';
    } else {
      ui+='<div class="rc-row rc-actions">'+
        btn('pin','设为开机默认',dirty||!next?'disabled':'')+
        btn('template','另存为个人模板',off)+
        btn('stop','停止','hidden')+
        btn('cancel','撤销',dirty?'':'disabled')+
        btn('save','保存下次启动',!dirty||!next?'disabled':'')+
        btn('apply','应用并重启','class="primary" '+off)+'</div>'+
        '<small>保存不会重启引擎；开机默认单独锁定，修改后需重新指定。</small></div>';
    }

    // 3. Personal Templates section (full CRUD cards)
    ui+='<div class="rc-tpl-section"><div class="rc-tpl-head"><h3>我的模板</h3><span class="rc-muted">'+(personal.length?personal.length+' 个已保存模板，支持直接编辑、改名、一键启动与删除':'暂无个人模板，可在上方调整参数后点击「另存为个人模板」')+'</span></div>';
    if(personal.length){
      ui+='<div class="rc-tpl-grid">'+personal.map(t=>{
        const isEditing = editingTemplate?.id === t.id;
        const tplCard = cardForProfile(t.profile);
        return '<article class="rc-tpl-card'+(isEditing?' rc-tpl-editing':'')+'" data-tpl-card="'+esc(t.id)+'" data-tpl-profile-id="'+esc(t.profile?.id||'')+'">'+
          '<div class="rc-tpl-card-head"><strong>'+esc(t.name)+'</strong><span class="rc-tpl-ver">v'+esc(t.revision||1)+'</span><span class="rc-live"></span></div>'+
          '<div class="rc-tpl-meta">'+esc(templateBrief(t))+'</div>'+
          badgesHtml(t.profile, tplCard)+
          '<div class="rc-tpl-actions">'+
            btn('tpl-edit','编辑','data-tpl-id="'+esc(t.id)+'"')+
            btn('tpl-rename','改名','data-tpl-id="'+esc(t.id)+'"')+
            btn('tpl-apply','一键启动','class="primary" data-tpl-id="'+esc(t.id)+'"')+
            btn('tpl-export','导出','data-tpl-id="'+esc(t.id)+'"')+
            btn('tpl-delete','删除','class="danger" data-tpl-id="'+esc(t.id)+'"')+
          '</div></article>';
      }).join('')+'</div>';
    }
    ui+='</div>';

    if(editing && root.ownerDocument){
      const tmp=root.ownerDocument.createElement('template');
      tmp.innerHTML=ui;
      for(const selector of ['.rc-compare','.rc-err','.rc-actions','.rc-title','.rc-preview-wrap','.rc-adv summary']){
        const curEl = root.querySelector(selector), nextEl = tmp.content.querySelector(selector);
        if (curEl && nextEl) curEl.replaceWith(nextEl);
      }
      const selector='[data-field="'+editing.dataset.field+'"]';
      const curLabel = editing.closest('.rc-field')?.querySelector('.rc-label');
      const nextLabel = tmp.content.querySelector(selector)?.closest('.rc-field')?.querySelector('.rc-label');
      if (curLabel && nextLabel) curLabel.replaceWith(nextLabel);
      if(editing.dataset.field==='seqs'){
        for(const key of ['contextMode','batch','threshold']){
          const fSel='[data-field="'+key+'"]';
          const cField=root.querySelector(fSel)?.closest('.rc-field');
          const nField=tmp.content.querySelector(fSel)?.closest('.rc-field');
          if(cField && nField) cField.replaceWith(nField);
        }
        root.querySelectorAll('[data-seqs]').forEach(b=>
          b.setAttribute('aria-pressed',String(Number(b.dataset.seqs)===c.seqs)));
      }
      if(editing.dataset.field==='cpuQuick'){
        root.querySelectorAll('[data-cpu]').forEach(b=>
          b.setAttribute('aria-pressed',String(Number(b.dataset.cpu)===Number(editing.value))));
      }
      if(editing.dataset.field==='maxVideosPerPrompt'){
        for(const depKey of ['videoFps','videoMaxFrames']){
          const dSel='[data-field="'+depKey+'"]';
          const cField=root.querySelector(dSel)?.closest('.rc-field');
          const nField=tmp.content.querySelector(dSel)?.closest('.rc-field');
          if(cField && nField) cField.replaceWith(nField);
        }
      }
    } else root.innerHTML=ui;
    root.inert=busy;
    showRuntime();
  }

  function change(target,editing=false) {
    const key=target.dataset.field;
    if(!key || busy) return;
    advanced=root.querySelector('.rc-adv')?.open ?? advanced;
    powerOpen=root.querySelector('.rc-subfold')?.open ?? powerOpen;
    preview=root.querySelector('.rc-preview')?.open ?? preview;
    let v=target.value;
    if(key==='source'){
      if(!v)return;
      const p=templates.find(t=>t.id===v);
      if(!p||!confirm('将用旧档参数替换当前草稿，保存前可撤销。')){target.value='';return;}
      state=makeDraft(templates,selected,p,hwOpts());
    }else if(key==='cpuQuick'){
      const n = Number(v);
      if (!Number.isFinite(n) || n < 0) return;
      if (n === 0) {
        state = choose(state, 'cache', 'none');
        state = choose(state, 'cpuGiB', undefined);
      } else {
        state = choose(state, 'cache', 'native');
        if (state.manual.cache === 'native') delete state.manual.cache;
        state = choose(state, 'cpuGiB', n === 16 ? undefined : n);
      }
    }else if(key==='contextMode'){
      const preferred=recommend(selected.id,state.choice).context;
      state=choose(state,'context',v==='manual'?(preferred>0?preferred:''):undefined);
      delete state.streaming;
    }else if(key==='maxImagesMode'){
      const recMm=recommend(selected.id,{...state.choice,...(defaults.hostGpuTotalMiB?{totalMiB:defaults.hostGpuTotalMiB}:{})});
      state=choose(state,'maxImagesPerPrompt',v==='manual'?(state.manual.maxImagesPerPrompt??recMm.maxImagesPerPrompt):undefined);
    }else if(key==='maxVideosMode'){
      const recMm=recommend(selected.id,{...state.choice,...(defaults.hostGpuTotalMiB?{totalMiB:defaults.hostGpuTotalMiB}:{})});
      state=choose(state,'maxVideosPerPrompt',v==='manual'?(state.manual.maxVideosPerPrompt??recMm.maxVideosPerPrompt):undefined);
    }else if(key==='videoMaxFramesMode'){
      const recMm=recommend(selected.id,{...state.choice,...(defaults.hostGpuTotalMiB?{totalMiB:defaults.hostGpuTotalMiB}:{})});
      state=choose(state,'videoMaxFrames',v==='manual'?(state.manual.videoMaxFrames??recMm.videoMaxFrames):undefined);
    }else{
      if(key==='cache'){
        const msg=v==='lmcache'?'启用 LMCache 将关闭推测解码、关闭原生 CPU KV，使用 FP8 主 KV。切回后可恢复上一组选择。':
          state.manual.cache==='custom'?'切换后下次启动不使用自定义连接器，原参数仍保留在此卡。':'';
        if(msg&&!confirm(msg)){render();return;}
      }
      if(key in switches || key==='gds') v=v==='yes';
      if(target.type==='checkbox') v=Boolean(target.checked);
      state=choose(state,key,v);
    }
    dirty=!eq(before,state);error='';render(editing?target:null);
  }
  root.addEventListener('input',e=>{
    if(e.target.type==='checkbox') return;
    if(['INPUT','TEXTAREA'].includes(e.target.tagName)) change(e.target,true);
  });
  root.addEventListener('change',e=>{
    if(e.target.dataset.field==='seqs' || e.target.dataset.field==='cpuQuick'){
      change(e.target,true);
    }else if(e.target.type==='checkbox' || !['INPUT','TEXTAREA'].includes(e.target.tagName)) change(e.target);
  });
  root.addEventListener('click',async e=>{
    const button=e.target.closest('button');
    if(!button||busy||button.disabled)return;
    const action=button.dataset.do;
    try{
      if(action==='card-edit'){
        const cardId=button.dataset.cardId;
        if(editorOpen && !editingTemplate && selected?.id===cardId){
          if(!discard())return;
          editorOpen=false;render();return;
        }
        if(selected?.id!==cardId || editingTemplate){
          if(!discard() || !(await guard()))return;
          const nextProfile=profiles.find(p=>p.id===cardId);
          if(!nextProfile)return;
          reset(nextProfile);
          advanced=false;powerOpen=false;
        }
        editorOpen=true;render();return;
      }
      if(action==='panel-close'){
        if(!discard())return;
        editorOpen=false;render();return;
      }
      if(action==='card-apply'){
        const cardId=button.dataset.cardId;
        const targetProfile=profiles.find(p=>p.id===cardId);
        if(!targetProfile) throw Error('未找到目标场景卡配置');
        if(!canRestart()) throw Error('请先结束当前快速会话。');
        const isSameSelected = !editingTemplate && selected?.id===cardId;
        let pendingSave = null;
        if(isSameSelected && dirty){
          pendingSave = snapshot();
        }else if(dirty){
          if(!discard())return;
        }
        const actionDesc = pendingSave ? '保存当前修改并' : '';
        if(runtime.profile && runtime.profile!==cardId){
          const curName=runtime.runningProfile?.name || profiles.find(x=>x.id===runtime.profile)?.name || runtime.profile;
          if(!confirm('当前正在运行「'+curName+'」。\n确认停止原模型，'+actionDesc+'切换到「'+targetProfile.name+'」并启动？'))return;
        }else if(runtime.profile===cardId){
          if(!confirm('确认停止当前实例，'+actionDesc+'重新启动「'+targetProfile.name+'」？'))return;
        }else{
          if(!confirm('确认'+actionDesc+'启动「'+targetProfile.name+'」？'))return;
        }
        busy=true;error='';root.inert=true;
        if(pendingSave){
          await api('/console-api/profiles/validate',pendingSave);
          await api('/console-api/profiles',pendingSave);
          reset(pendingSave);
        }
        notify((runtime.profile?'正在停止原模型并切换到「':'正在启动模型「')+targetProfile.name+'」，请等待引擎就绪…');
        await api('/console-api/profiles/'+encodeURIComponent(cardId)+'/apply',{});
        await reload();
        notify('模型「'+targetProfile.name+'」已就绪');
        return;
      }
      if(button.dataset.card){
        if(!discard() || !(await guard()))return;
        reset(profiles.find(p=>p.id===button.dataset.card));
        advanced=false;powerOpen=false;editorOpen=true;render();return;
      }
      if(action==='seq'){
        change({dataset:{field:'seqs'},value:button.dataset.seqs});return;
      }
      if(action==='cpu-preset'){
        change({dataset:{field:'cpuQuick'},value:button.dataset.cpu});return;
      }
      if(action==='cancel'){reset(saved, editingTemplate);render();return;}
      if(action==='tpl-close'){
        if(!discard())return;
        const fallback = profiles.find(p=>p.id===selected?.id) || profiles.find(visibleCard);
        if(fallback) reset(fallback);
        editorOpen=false;render();return;
      }
      if(action==='tpl-edit' || action==='personal'){
        if(!discard())return;
        const t = action==='tpl-edit'
          ? personal.find(x=>x.id===button.dataset.tplId)
          : personal[Number(button.dataset.index)];
        if(!t?.profile) return;
        const matchCard = cardForProfile(t.profile);
        if(matchCard) {
          reset(t.profile, t);
          advanced=false;powerOpen=false;editorOpen=true;render();
        } else if (openPersonal) {
          await openPersonal({...copy(t.profile), name:t.name});
        }
        return;
      }
      if(action==='tpl-rename' || action==='tpl-rename-active'){
        const tplId = action==='tpl-rename-active' ? editingTemplate?.id : button.dataset.tplId;
        const t = personal.find(x=>x.id===tplId) || editingTemplate;
        if(!t) return;
        const nextName = prompt('修改个人模板名称', t.name);
        if(!nextName?.trim() || nextName.trim() === t.name) return;
        busy=true;root.inert=true;
        const updated = await api('/console-api/templates/'+encodeURIComponent(t.id)+'/update', {name: nextName.trim()});
        if(editingTemplate?.id === t.id) {
          editingTemplate = {...editingTemplate, name: updated.name, revision: updated.revision};
          saved.name = updated.name;
        }
        await reload();notify('模板名称已更新为「'+updated.name+'」');return;
      }
      if(action==='tpl-delete' || action==='tpl-delete-active'){
        const tplId = action==='tpl-delete-active' ? editingTemplate?.id : button.dataset.tplId;
        const t = personal.find(x=>x.id===tplId) || editingTemplate;
        if(!t) return;
        if(runtime.profile && t.profile?.id === runtime.profile) throw Error('该模板正在运行中，请先停止模型再删除');
        if(!confirm('确定删除个人模板「'+t.name+'」？\n\n此操作仅删除模板配置，不影响模型文件。')) return;
        busy=true;root.inert=true;
        await api('/console-api/templates/'+encodeURIComponent(t.id)+'/delete', {});
        if(editingTemplate?.id === t.id) {
          editingTemplate = null;
          dirty = false;
          editorOpen = false;
          const fallback = profiles.find(visibleCard);
          if(fallback) reset(fallback);
        }
        await reload();notify('个人模板「'+t.name+'」已删除');return;
      }
      if(action==='tpl-export'){
        const t = personal.find(x=>x.id===button.dataset.tplId);
        if(!t?.profile) return;
        const clean = copy(t.profile);
        clean.name = t.name;
        delete clean.cardEditor;
        await share(clean);return;
      }
      if(action==='tpl-apply'){
        const t = personal.find(x=>x.id===button.dataset.tplId);
        if(!t) return;
        if(!canRestart()) throw Error('请先结束当前快速会话。');
        if(!confirm((runtime.profile?'将使用个人模板重启引擎，请确认。\n':'将使用个人模板启动引擎，请确认。\n')+t.name+'\n'+templateBrief(t))) return;
        busy=true;root.inert=true;
        notify('正在按模板启动模型，请等待引擎就绪…');
        await api('/console-api/templates/'+encodeURIComponent(t.id)+'/apply', {});
        await reload();notify('已提交模板启动请求');return;
      }
      if(action==='reset'||action==='restore'){
        advanced=root.querySelector('.rc-adv')?.open ?? advanced;
        powerOpen=root.querySelector('.rc-subfold')?.open ?? powerOpen;
        const key=button.dataset.key;
        if(action==='reset'){
          if(!confirm('将清除本卡手动值并恢复推荐组合（含默认 k=8 + EP4），保存前可撤销。'))return;
          const hw=hwOpts();
          state=makeDraft(templates,selected,resolveCard(templates,selected.id,{...selected.defaults,...hw}),hw);
          state.reset=true;
        }else if(key==='kv')state=choose(state,'kv','auto');
        else if(key==='tp')state=choose(state,'tp',4);
        else if(key==='dp')state=choose(state,'dp',1);
        else if(key==='ep')state=choose(state,'ep',undefined);
        else if(key==='seqs'){
          state=choose(state,'seqs',selected.defaults.seqs);
          state.explicitSeq=false;
        }else if(key==='cache'||key==='cpuGiB'){
          state=choose(state,'cache','native'); delete state.manual.cache; delete state.manual.cpuGiB;
        }else if(key==='powerMode'){
          for(const pk of [...Object.keys(powerFields),'sleepIdle']) delete state.manual[pk];
        }else if(key==='method'){
          delete (state.branches[branchKey(state.choice)]||{}).draftTokens;
        }else state=choose(state,key,undefined);
        dirty=!eq(before,state);error='';render();return;
      }
      const targetId = activeTargetId();
      const route='/console-api/profiles/'+encodeURIComponent(targetId);
      if(action==='stop'){
        const stopId = button.dataset.stopTarget==='runtime'
          ? (runtime.profile || targetId)
          : (button.dataset.cardId || targetId);
        if(!stopId) return;
        if(!confirm('确定停止当前运行的模型？'))return;
        busy=true;root.inert=true;
        await api('/console-api/profiles/'+encodeURIComponent(stopId)+'/stop',{}); await reload();return;
      }
      const p=snapshot();
      if(action==='export'){
        const clean=copy(p);
        delete clean.cardEditor;
        await share(clean);return;
      }
      if(action==='template'){
        const defaultName = editingTemplate ? editingTemplate.name + ' · 副本' : p.name;
        const name=prompt('个人模板名称',defaultName);
        if(!name?.trim())return;
        busy=true;root.inert=true;
        const tplProfile = copy(p);
        tplProfile.sourceCardId = selected.id;
        tplProfile.personal = true;
        await api('/console-api/templates',{name:name.trim(),profile:tplProfile});
        await reload();notify('个人模板已保存');return;
      }
      if(action==='tpl-save' && editingTemplate){
        busy=true;root.inert=true;
        const tplProfile = copy(p);
        tplProfile.sourceCardId = selected.id;
        tplProfile.personal = true;
        const updated = await api('/console-api/templates/'+encodeURIComponent(editingTemplate.id)+'/update', {
          name: editingTemplate.name, profile: tplProfile,
        });
        reset(updated.profile, updated);
        await reload();notify('个人模板「'+updated.name+'」已更新');return;
      }
      if(action==='pin'){
        if(dirty||editingTemplate||!confirm('将此卡已保存的参数设为开机默认？'))return;
        busy=true;root.inert=true;
        await api(route+'/default',{}); await reload();notify('已锁定开机默认参数');return;
      }
      if(!['save','apply'].includes(action))return;
      const applying=action==='apply';
      if(applying&&!canRestart())throw Error('请先结束当前快速会话。');
      const changes=viewDiff(saved,p);
      if(!confirm([applying?(runtime.profile?'将停止当前运行模型并按新配置重启，请确认。':'将保存并启动引擎，请确认。'):'仅保存下次启动参数，当前服务保持不变。',editingTemplate?editingTemplate.name:p.name,...changes].join('\n')))return;
      busy=true;error='';root.inert=true;
      if(editingTemplate){
        const tplProfile = copy(p);
        tplProfile.sourceCardId = selected.id;
        tplProfile.personal = true;
        if(dirty){
          const updated = await api('/console-api/templates/'+encodeURIComponent(editingTemplate.id)+'/update', {
            name: editingTemplate.name, profile: tplProfile,
          });
          reset(updated.profile, updated);
        }
        if(applying){
          notify((runtime.profile?'正在停止原模型并按模板「':'正在按模板「')+editingTemplate.name+'」启动模型，请等待引擎就绪…');
          await api('/console-api/templates/'+encodeURIComponent(editingTemplate.id)+'/apply', {});
        }
        await reload();notify(applying?'模板模型已就绪':'个人模板已保存');return;
      }
      if(applying)await api('/console-api/profiles/validate',p);
      if(dirty){
        await api('/console-api/profiles',p);
        reset(p);
      }
      if(applying){
        notify((runtime.profile?'正在停止原模型并按「':'正在按「')+p.name+'」启动模型，请等待引擎就绪…');
        await api(route+'/apply',{});
      }
      await reload();notify(applying?'模型「'+p.name+'」已就绪':'已保存，当前运行参数未改变');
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
      if(editingTemplate){
        const freshTpl = personal.find(t=>t.id===editingTemplate.id);
        if(freshTpl) {
          if(!dirty) reset(freshTpl.profile, freshTpl);
          render();return;
        }
        editingTemplate = null;
      }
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

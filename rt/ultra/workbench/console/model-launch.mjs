import {readTemplates} from './card-store.mjs';
import {resolveCard, ensureSm75Optimizations} from './public/card-rules.mjs';
import {inferenceProfile, inferenceProfiles} from './inference-profiles.mjs';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {argValue, setArg, retargetContextModel} from './public/context-config.js';


// Profile references are authoritative. Directory scans and older registrations
// must not silently turn an explicitly configured draft into a main model.
export function profileModelRoles(profiles) {
  const roles = new Map();
  const actual = value => { try { return typeof value === 'string' ? fs.realpathSync(value) : null; } catch { return null; } };
  for (const profile of profiles) {
    const model = actual(profile.args?.[0]);
    if (model) roles.set(model, 'main');
  }
  for (const profile of profiles) {
    try {
      const spec = JSON.parse(argValue(profile.args || [], '--speculative-config', '{}'));
      const draft = actual(spec.model);
      if (draft && roles.get(draft) !== 'main') roles.set(draft, 'draft');
    } catch {}
  }
  return roles;
}
export function catalogModelRole(actualPath, referencedRoles, existingRole, scannedRole = 'main') {
  return referencedRoles.get(actualPath) || (existingRole === 'main' ? 'main' : scannedRole);
}

export function modelFormat(config) {
  const q = config.quantization_config || config.text_config?.quantization_config || {};
  const method = String(q.quant_method || '').toLowerCase();
  const scheme = JSON.stringify(q).toLowerCase();
  if (scheme.includes('nvfp4')) return 'nvfp4';
  if (method.includes('awq')) return 'awq';
  if (method.includes('gptq')) return 'gptq';
  if (method === 'compressed-tensors' && /"num_bits":4/.test(scheme) && scheme.includes('"type":"int"')) return 'awq';
  if (method.includes('fp8') || scheme.includes('float8') || scheme.includes('fp8')) return 'fp8';
  if (method.includes('int8') || (method === 'compressed-tensors' && /"num_bits":8/.test(scheme) && scheme.includes('"type":"int"'))) return 'int8';
  if (method) return 'custom';
  return String(config.dtype || config.torch_dtype || config.text_config?.dtype || '').includes('bfloat16') ? 'bf16' : 'fp16';
}
const modelFlags = ['--quantization','--tokenizer','--tokenizer-mode','--tokenizer-revision','--revision','--code-revision',
  '--speculative-config','--scheduler-cls','--tool-call-parser','--reasoning-parser','--chat-template',
  '--chat-template-content-format','--tool-parser-plugin','--enable-auto-tool-choice','--hf-overrides',
  '--rope-scaling','--rope-theta','--config-format','--load-format','--model-loader-extra-config'];
export function createModelDraft(model, source, {settings, cards = [], preset = 'default', standalone = true} = {}) {
  if (!model || model.role === 'draft') throw Error('请选择主模型；草稿在加速配置中选择');
  const selectedProfile=inferenceProfiles().find(p=>p.id===preset);
  if (selectedProfile) {
    let config={};
    try {config=JSON.parse(fs.readFileSync(path.join(model.path,'config.json'),'utf8'));} catch {}
    const identity=JSON.stringify({type:model.modelType,config});
    const match=selectedProfile.modelFamily==='qwen4_exp' ? /qwen4_exp|Qwen4Exp/.test(identity) : /qwen3_[58]|Qwen3_[58]/.test(identity);
    if(!match)throw Error('模型与所选卡片的模型系列不匹配');
    if(!['fp8','nvfp4'].includes(model.format))throw Error('请选择兼容的 FP8 或 NVFP4 权重');
    const profile=resolveCard(readTemplates(),preset,{weight:model.format});
    profile.args[0]=model.path;
    profile.cacheRoot=settings.cacheRoot;
    const tp=Number(argValue(profile.args,'--tensor-parallel-size','1'));
    const dp=Number(argValue(profile.args,'--data-parallel-size','1'));
    if (cards.length && cards.length < tp * dp) throw Error(`此模板需要 ${tp * dp} 张 GPU（TP${tp} × DP${dp}）`);
    profile.id='personal-'+crypto.randomUUID().slice(0,12);
    profile.personal=true;
    profile.sourceCardId=preset;
    return {profile:ensureSm75Optimizations(profile, {upgradeDefaults: true}),notices:[]};
  }
  const same = source?.args?.[0] === model.path;
  const tp = cards.length || 1;
  let args = source ? retargetContextModel(source.args, model.path, model.context) : [model.path,
    '--dtype','float16','--tensor-parallel-size',String(tp),'--max-num-seqs','1',
    '--max-num-batched-tokens','8192','--gpu-memory-utilization','0.87','--max-model-len','auto',
    '--enable-prefix-caching'];
  const notices = [];
  if (source && !same) {
    for (const flag of modelFlags) args = setArg(args, flag, null);
    notices.push('已清除原模型的量化、草稿、解析器及位置编码覆盖，请按当前模型配置。');
  }
  args = setArg(args, '--served-model-name', same ? argValue(args, '--served-model-name', model.name) : model.name);
  if (preset === 'single-long') args = setArg(args, '--max-num-seqs', 1);
  else if (preset === 'multi-user') args = setArg(args, '--max-num-seqs', 16);
  else if (preset === 'coding') args = setArg(args, '--max-num-seqs', 8);
  else if (!['default','custom'].includes(preset)) throw Error('场景模板不存在');
  const fromNext=source?.modelFamily==='qwen4_exp' || source?.env?.VLLM_SM75_QSA_FP8_MAIN_KV!==undefined;
  if(source && !same && fromNext) {
    for(const flag of ['--engram-config','--enable-expert-parallel','--enable-ep-weight-filter','--language-model-only','--cpu-offload-params']) args=setArg(args,flag,null);
  }
  const env = Object.fromEntries(Object.entries(source?.env || {}).filter(([key]) =>
    (key === 'VLLM_SM75_NEXT_MIXED_TOKEN_BUDGET' || !/key|token|secret|password|authorization/i.test(key)) &&
    !(!same && fromNext && /^(VLLM_SM75_QSA_|VLLM_SM75_NEXT_|VLLM_SPARSE_INDEXER_|VLLM_SM75_QWEN38_)/.test(key))));
  const profile = ensureSm75Optimizations({id:'personal-'+crypto.randomUUID().slice(0,12),personal:true,name:model.name+' · '+({'single-long':'单人长上下文','multi-user':'多人并发',coding:'Coding',custom:'自定义',default:'默认'}[preset]),
    format:model.format, backend:standalone?'native':(source?.backend || 'docker'), port:8000,
    cacheRoot:settings.cacheRoot, args, env, binds:same ? structuredClone(source?.binds || []) : [],
    power:source?.power ? structuredClone(source.power) : {mode:'pstate',idleSeconds:1,util:5,confirm:0,low:8,high:16,poll:5,gpus:cards.map((g,i)=>String(g.index ?? i)).join(',') || '0'},
    ...(source?.lmcache ? {lmcache:structuredClone(source.lmcache)} : {})}, {upgradeDefaults: true});
  if (same && source?.image) profile.image = source.image;
  return {profile, notices};
}
export function preflightModel(profile, {cards = [], requireWeights = true} = {}) {
  const dir = profile.args[0];
  if (!path.isAbsolute(dir)) throw Error('启动前请从模型库选择已下载的本地模型');
  const configFile = path.join(dir,'config.json');
  if (!fs.existsSync(configFile)) throw Error('模型目录缺少 config.json');
  const config = JSON.parse(fs.readFileSync(configFile,'utf8'));
  const tp = Number(argValue(profile.args,'--tensor-parallel-size','1'));
  const dp = Number(argValue(profile.args,'--data-parallel-size','1'));
  if (!Number.isSafeInteger(tp) || tp < 1) throw Error('TP 卡数必须是正整数');
  if (!Number.isSafeInteger(dp) || dp < 1) throw Error('DP 副本数必须是正整数');
  const worldSize = tp * dp;
  if (worldSize > 8) throw Error('TP × DP 总卡数不能超过 8');
  if (cards.length && worldSize > cards.length) throw Error(`TP(${tp}) × DP(${dp}) = ${worldSize} 超过当前可用 GPU 数量 (${cards.length})`);
  if (['bf16','bfloat16'].includes(argValue(profile.args,'--dtype'))) throw Error('SM75 请使用 float16 计算精度');
  if (requireWeights) {
    const entries = fs.readdirSync(dir);
    const index = entries.find(name => /(?:safetensors|bin)\.index\.json$/.test(name));
    if (index) {
      const shards = Object.values(JSON.parse(fs.readFileSync(path.join(dir,index),'utf8')).weight_map || {});
      if (!shards.length) throw Error('模型权重索引为空');
      for (const name of new Set(shards)) {
        const full = path.resolve(dir,name), relative = path.relative(dir,full);
        if (relative.startsWith('..') || path.isAbsolute(relative) || !fs.existsSync(full)) throw Error('模型权重分片缺失或路径无效：'+name);
      }
    } else if (!entries.some(name => /\.(safetensors|bin|pt|pth)$/.test(name))) throw Error('模型权重尚未下载完整');
  }
  const raw = argValue(profile.args,'--speculative-config');
  if (raw) {
    const spec = JSON.parse(raw);
    if (['dflash','dspark'].includes(spec.method)) {
      if (!spec.model || !fs.existsSync(path.join(spec.model,'config.json'))) throw Error('请先选择已下载的匹配 '+(spec.method==='dspark'?'DSpark':'DFlash2')+' 草稿');
      if (!path.isAbsolute(spec.model)) throw Error('草稿必须是已下载的本地绝对路径');
      const draft = JSON.parse(fs.readFileSync(path.join(spec.model,'config.json'),'utf8'));
      if (spec.method === 'dspark') {
        if (!Number.isSafeInteger(spec.num_speculative_tokens) || spec.num_speculative_tokens < 1) throw Error('DSpark 投机 tokens 必须是正整数');
        if (spec.draft_tensor_parallel_size !== undefined && (!Number.isSafeInteger(spec.draft_tensor_parallel_size) || spec.draft_tensor_parallel_size < 1)) throw Error('草稿 TP 卡数必须是正整数');
        if (cards.length && spec.draft_tensor_parallel_size > cards.length) throw Error('草稿 TP 卡数超过当前可用 GPU 数量');
        if (spec.enable_adaptive_verification !== undefined && typeof spec.enable_adaptive_verification !== 'boolean') throw Error('DSpark 自适应验证必须为布尔值');
      }
      const targetVocab = config.text_config?.vocab_size ?? config.vocab_size;
      const draftVocab = draft.text_config?.vocab_size ?? draft.vocab_size;
      if (targetVocab && draftVocab && targetVocab !== draftVocab) throw Error('草稿与主模型词表大小不匹配');
    }
  }
  return {ok:true,model:dir,tp};
}

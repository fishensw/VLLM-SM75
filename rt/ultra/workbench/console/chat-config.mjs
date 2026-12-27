import fs from 'node:fs';
import path from 'node:path';
import {detectModelKey, recommendedMaxImagesPerPrompt, recommendedVideoConfig} from './public/card-rules.mjs';
export const thinkingBudgets={low:1024,medium:4096,high:16384};
export const MUSE_GLIMMER_SAMPLING=Object.freeze({temperature:1.0,top_p:0.95,top_k:64});
export const MUSE_GLIMMER_EFFORTS=Object.freeze({off:null,low:'low',medium:'medium',high:'high',xhigh:'xhigh'});
export const MUSE_GLIMMER_DEFAULT_EFFORT='xhigh';
export const museThinkingBudgets=Object.freeze({low:8,medium:32,high:256,xhigh:512});
function isMuseProfile(p,thinkingParser){
 if(thinkingParser==='muse_glimmer')return true;
 const family=String(p?.modelFamily||'').toLowerCase();
 if(family==='muse_glimmer'||family.includes('muse')||family.includes('glimmer'))return true;
 const modelPath=String(p?.args?.[0]||'').toLowerCase();
 return modelPath.includes('muse')||modelPath.includes('glimmer');
}
export function chatConfig(p){
 const val=k=>{const i=p.args.indexOf(k);return i<0?undefined:p.args[i+1];};
 let generation={};const source=val('--generation-config');
 try{generation=JSON.parse(fs.readFileSync(path.join(source&&source!=='auto'&&source!=='vllm'?source:p.args[0],'generation_config.json'),'utf8'));}catch{}
 try{Object.assign(generation,JSON.parse(val('--override-generation-config')||'{}'));}catch{}
 const sampling={};for(const k of ['temperature','top_p','top_k','min_p','repetition_penalty','presence_penalty','frequency_penalty','max_new_tokens'])if(typeof generation[k]==='number')sampling[k==='max_new_tokens'?'max_tokens':k]=generation[k];
 const rawParser=val('--reasoning-parser');
 const muse=isMuseProfile(p,rawParser);
 if(muse){
  const hasFileSampling=Object.keys(sampling).length>0;
  for(const [k,v] of Object.entries(MUSE_GLIMMER_SAMPLING))if(sampling[k]===undefined)sampling[k]=v;
  return {
   input:modelInput(p),
   sampling,
   thinking:true,
   thinkingParser:rawParser||'muse_glimmer',
   budgets:museThinkingBudgets,
   reasoningEfforts:['low','medium','high','xhigh'],
   defaultReasoningEffort:typeof generation.reasoning_effort==='string'&&['low','medium','high','xhigh'].includes(generation.reasoning_effort)?generation.reasoning_effort:MUSE_GLIMMER_DEFAULT_EFFORT,
   source:hasFileSampling?'模型生成配置':'Muse-Glimmer 默认采样',
  };
 }
 return {input:modelInput(p),sampling,thinking:!!rawParser,thinkingParser:rawParser,budgets:thinkingBudgets,source:Object.keys(sampling).length?'模型生成配置':'推理服务默认值'};
}
export function harnessThinking(p){
 const cfg = chatConfig(p);
 if (cfg.thinkingParser === 'muse_glimmer' || isMuseProfile(p, cfg.thinkingParser)) return {
   reasoningEfforts: {off:null, low:'low', medium:'medium', high:'high', xhigh:'xhigh'},
   defaultReasoningEffort: MUSE_GLIMMER_DEFAULT_EFFORT,
   compat: {thinkingFormat:'chat-template', chatTemplateKwargs:{
     enable_thinking:{$var:'thinking.enabled'}, reasoning_effort:{$var:'thinking.effort', omitWhenOff:true},
   }},
 };
 if (cfg.thinkingParser === 'qwen4') return {
   reasoningEfforts: {off:null, low:'low', high:'high', xhigh:'xhigh'},
   compat: {thinkingFormat:'chat-template', chatTemplateKwargs:{
     enable_thinking:{$var:'thinking.enabled'}, reasoning_effort:{$var:'thinking.effort', omitWhenOff:true},
   }},
 };
 return cfg.thinking?{reasoningEfforts:{off:null,low:'low',medium:'medium',high:'high'},compat:{thinkingFormat:'qwen-chat-template',thinkingTokenBudgetField:'thinking_token_budget'}}:{};}

function readFlagValue(args, flag) {
  let found = null;
  for (let i = 1; i < args.length; i++) {
    const tok = String(args[i]);
    if (tok === flag) found = args[i + 1] ?? null;
    else if (tok.startsWith(flag + '=')) found = tok.slice(flag.length + 1);
  }
  return found;
}

function parseMmCount(val) {
  if (val == null || val === '') return null;
  if (typeof val === 'object') {
    const c = Number(val.count);
    return Number.isSafeInteger(c) && c >= 0 ? c : null;
  }
  const n = Number(val);
  return Number.isSafeInteger(n) && n >= 0 ? n : null;
}

export function modelMediaLimits(p) {
  const args = Array.isArray(p?.args) ? p.args : [];
  const modelKey = detectModelKey(p) || (isMuseProfile(p, readFlagValue(args, '--reasoning-parser')) ? 'muse_glimmer' : 'qwen38');
  const tp = Number(readFlagValue(args, '--tensor-parallel-size')) || 4;
  const seqs = Number(readFlagValue(args, '--max-num-seqs')) || 1;
  const recImages = recommendedMaxImagesPerPrompt(modelKey, { tp, seqs, weight: p?.format });
  const recVideo = recommendedVideoConfig(modelKey, { tp, seqs, weight: p?.format });
  const disabledResult = {
    maxImages: 0,
    maxVideos: 0,
    videoFps: recVideo.videoFps,
    videoMaxFrames: recVideo.videoMaxFrames,
    allowImage: false,
    allowVideo: false,
    allowAudio: false,
  };

  if (p?.disableVision === true || p?.vision === 'off' || p?.vision === false) return disabledResult;
  const propVision = String(p?.visionResidencyMode ?? '').trim().toLowerCase();
  if (['off', '0', 'false', 'no', 'disabled'].includes(propVision)) return disabledResult;
  const envVision = String(p?.env?.SM75_VISION ?? '').trim().toLowerCase();
  if (['0', 'off', 'false', 'no', 'disabled'].includes(envVision)) return disabledResult;
  const cliVision = String(readFlagValue(args, '--vision') ?? '').trim().toLowerCase();
  if (['0', 'off', 'false', 'no', 'disabled'].includes(cliVision)) return disabledResult;
  if (args.includes('--language-model-only')) return disabledResult;

  let limit = {};
  const mmRaw = readFlagValue(args, '--limit-mm-per-prompt');
  if (mmRaw) {
    try {
      const parsed = JSON.parse(mmRaw);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) limit = parsed;
    } catch {}
  }

  const directImages = readFlagValue(args, '--max-images-per-prompt');
  const directVideos = readFlagValue(args, '--max-videos-per-prompt');
  const directFps = readFlagValue(args, '--video-fps');
  const directFrames = readFlagValue(args, '--video-max-frames');
  const mmImages = parseMmCount(limit.image);
  const mmVideos = parseMmCount(limit.video);

  const hasExplicitMm = directImages != null || directVideos != null || mmRaw != null
    || p?.maxImagesPerPrompt != null || p?.maxVideosPerPrompt != null;

  const rawImages = directImages != null && directImages !== '' ? parseMmCount(directImages)
    : p?.maxImagesPerPrompt != null && p?.maxImagesPerPrompt !== '' ? parseMmCount(p.maxImagesPerPrompt)
    : mmImages;
  if (rawImages === 0) return disabledResult;

  let hasVisionConfig = null;
  if (args[0]) {
    try {
      const cfg = JSON.parse(fs.readFileSync(path.join(args[0], 'config.json'), 'utf8'));
      hasVisionConfig = Boolean(cfg.vision_config);
    } catch {
      hasVisionConfig = null;
    }
  }
  if (hasVisionConfig === false) return disabledResult;
  if (hasVisionConfig === null && !hasExplicitMm) return disabledResult;

  const maxImages = rawImages != null && rawImages > 0 ? Math.min(128, rawImages) : recImages;
  const rawVideos = directVideos != null && directVideos !== '' ? parseMmCount(directVideos)
    : p?.maxVideosPerPrompt != null && p?.maxVideosPerPrompt !== '' ? parseMmCount(p.maxVideosPerPrompt)
    : mmVideos;
  const maxVideos = rawVideos != null ? Math.min(8, Math.max(0, rawVideos)) : recVideo.maxVideos;

  const fpsNum = directFps != null && directFps !== '' ? Number(directFps)
    : p?.videoFps != null && p?.videoFps !== '' ? Number(p.videoFps)
    : NaN;
  const videoFps = Number.isFinite(fpsNum) && fpsNum > 0 ? Math.min(8, Math.max(0.25, fpsNum)) : recVideo.videoFps;

  const framesNum = directFrames != null && directFrames !== '' ? Number(directFrames)
    : p?.videoMaxFrames != null && p?.videoMaxFrames !== '' ? Number(p.videoMaxFrames)
    : NaN;
  const videoMaxFrames = Number.isSafeInteger(framesNum) && framesNum > 0
    ? Math.min(128, Math.max(4, framesNum))
    : recVideo.videoMaxFrames;

  return {
    maxImages,
    maxVideos,
    videoFps,
    videoMaxFrames,
    allowImage: maxImages > 0,
    allowVideo: maxImages > 0 && maxVideos > 0,
    allowAudio: false,
  };
}

export function modelInput(p) {
  const limits = modelMediaLimits(p);
  if (!limits.allowImage) return ['text'];
  return limits.allowVideo ? ['text', 'image', 'video'] : ['text', 'image'];
}

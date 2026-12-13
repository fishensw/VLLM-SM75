// Shared by the quick-chat footer and the compact header in this browser tab.
export function mergeUsage(previous, next) {
  if (!next) return previous;
  const result = {...previous, ...next};
  for (const name of ['prompt_tokens_details','input_tokens_details']) {
    if (previous?.[name] || next[name]) result[name]={...previous?.[name],...next[name]};
  }
  return result;
}

export function chatReading(usage, start, first, now) {
  const prompt = usage?.prompt_tokens ?? usage?.input_tokens;
  const cached = usage?.prompt_tokens_details?.cached_tokens ??
    usage?.input_tokens_details?.cached_tokens ?? usage?.cached_tokens;
  const generated = usage?.completion_tokens ?? usage?.output_tokens;
  const valid = Number.isSafeInteger(prompt) && prompt > 0 && Number.isSafeInteger(cached)
    && cached >= 0 && cached <= prompt;
  const hasFirst = Number.isFinite(first) && first > start && now >= first;
  return {
    prefill: hasFirst && valid ? 1000 * (prompt-cached) / (first-start) : null,
    decode: hasFirst && now > first && Number.isSafeInteger(generated) && generated > 0
      ? 1000 * generated / (now-first) : null,
    cacheHit: valid ? 100 * cached / prompt : null,
    cacheTokens: valid ? {cached, total:prompt} : null,
  };
}

export function hitText(percent) {
  if (!Number.isFinite(percent) || percent<0 || percent>100) return '—';
  if (percent > 0 && percent < 0.1) return '<0.1';
  if (percent > 99.9 && percent < 100) return '>99.9';
  return String(+percent.toFixed(1));
}

export function chatCacheInfo(reading) {
  if (!reading.cacheTokens) return '缓存命中 —';
  const {cached,total}=reading.cacheTokens;
  return '缓存命中 '+hitText(reading.cacheHit)+'%（'+cached+' / '+total+'）';
}

// Older managers supply the same engine samples as windowPrefill/windowDecode.
// Discard retained rates after an interruption, engine change or sampling gap.
export function headerState() {
  let last={}, chat=null, chatPeak={}, previousAt=null;
  function reset(){
    chat=null;
    chatPeak={};
    last={};
    previousAt=null;
  }
  function sample(data={}, clock=Date.now()){
    if (!data.fresh || !data.running || data.gap) {
      reset();
      return {...data,prefill:null,decode:null,cacheHit:null,cacheTokens:null};
    }
    const t=Number.isFinite(data.sampledAt)?data.sampledAt:clock;
    if(previousAt!==null && (t<previousAt || t-previousAt>15000))reset();
    previousAt=t;
    const out={...data};
    for (const key of ['prefill','decode']) {
      const fallback=key==='prefill'?data.windowPrefill:data.windowDecode;
      if ('rateVersion' in data) {
        delete last[key];
        continue;
      }
      const rate = data[key] ?? fallback;
      const ttl = key === 'decode' ? 15000 : 60000;
      if (Number.isFinite(rate) && rate>0) {
        if (!last[key] || t - last[key].t > ttl || rate >= last[key].rate) last[key]={rate,t};
      }
      out[key]=last[key] && t-last[key].t<=60000 ? last[key].rate : rate===0 ? 0 : null;
    }
    return out;
  }
  return {
    sample, reset,
    update(reading){
      if (!reading) {
        chat=null;
        chatPeak={};
        return;
      }
      for (const key of ['prefill','decode']) {
        const v = reading[key];
        if (Number.isFinite(v) && v > 0) {
          chatPeak[key] = Number.isFinite(chatPeak[key]) ? Math.max(chatPeak[key], v) : v;
        }
      }
      chat={
        ...reading,
        prefill: chatPeak.prefill ?? reading.prefill,
        decode: chatPeak.decode ?? reading.decode,
      };
    },
    view(snapshot,inChat){
      if(!inChat || !chat || snapshot.running===false) return snapshot;
      const r=chat;
      // Never infer a single request's cache count from other clients' traffic.
      return {...snapshot, prefill:r.prefill??snapshot.prefill, decode:r.decode??snapshot.decode,
        cacheHit:r.cacheHit, cacheTokens:r.cacheTokens, chatSample:true};
    }
  };
}

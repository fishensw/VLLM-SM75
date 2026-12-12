// Installed inside MonitorCore, shared by the dashboard and the Node sampler.
// Never divide cached input by the number of generated tokens or by the KV pool.
function promptReuse(deltaMetrics) {
  const input = sum(deltaMetrics, 'prompt_tokens_total');
  let cached = sum(deltaMetrics, 'prompt_tokens_cached_total');
  let total = input;
  if (cached === null || input === null) {
    const bySource = entries(deltaMetrics, 'prompt_tokens_by_source_total');
    const computed = bySource.filter(x => x.labels.source === 'local_compute');
    const reused = bySource.filter(x => ['local_cache_hit', 'external_kv_transfer'].includes(x.labels.source));
    if (input !== null && computed.length && reused.length && bySource.every(x => Number.isFinite(x.value))) {
      cached = reused.reduce((s,x) => s+x.value, 0);
    } else {
      // An external lookup can cover the same tokens as a local query.
      // Older engines expose only local prefix queries; never add both denominators.
      cached = sum(deltaMetrics, 'prefix_cache_hits_total');
      total = sum(deltaMetrics, 'prefix_cache_queries_total');
    }
  }
  if (!(total > 0) || !Number.isFinite(cached) || cached < 0 || cached > total) return null;
  return {cached, total, percent: 100 * cached / total};
}

function engineSnapshot(rows, now = Date.now(), failed = false) {
  const last = rows.at(-1);
  const fresh = !failed && !!last && now >= last.t && now - last.t <= 15000;
  const none = {fresh, prefill:null, decode:null, cacheHit:null, cacheTokens:null,
                cacheSeconds:0, prefillAt:null, decodeAt:null};
  if (!fresh || last.gap) return none;
  const native = requestRates(last.m, now);
  const out = {...none, prefill:native.prefill, decode:native.decode,
    prefillAt:native.prefill === null ? null : native.sampledAt,
    decodeAt:native.decode === null ? null : native.sampledAt};
  let first = last;
  // Scan contiguous intervals only. Short jobs often start and finish inside
  // a single scrape. Their actual phase times avoid idle-time dilution.
  const completedRate = (cur, prev, tokens, time) => {
    const num = sum(cur.m, tokens), base = sum(prev.m, tokens);
    const end = sum(cur.m, time), start = sum(prev.m, time);
    if (num === null || base === null || end === null || start === null ||
        num <= base || end <= start) return null;
    return (num - base) / (end - start);
  };
  for (let i=rows.length-1; i>0; i--) {
    const cur=rows[i], prev=rows[i-1];
    if (cur.gap || cur.t <= prev.t || cur.t-prev.t > 15000 ||
        prev.t < last.t-60000 || counterReset(cur.m,prev.m)) break;
    first=prev;
    for (const key of ['prefill','decode']) {
      if (out[key] !== null) continue;
      const tokens = key === 'prefill' ? 'request_prefill_kv_computed_tokens_sum' : 'request_generation_tokens_sum';
      const phase = completedRate(cur,prev,tokens,'request_'+key+'_time_seconds_sum');
      const speed = phase ?? cur[key];
      if (Number.isFinite(speed) && speed > 0) {
        out[key]=speed;
        out[key+'At']=cur.t;
      }
    }
  }
  if (first !== last) {
    for (const key of ['prefill','decode']) {
      if (out[key] === null && last[key] === 0) out[key]=0;
    }
    const reuse = promptReuse(delta(last.m,first.m));
    if (reuse) {
      out.cacheHit = reuse.percent;
      out.cacheTokens = {cached:reuse.cached, total:reuse.total};
    }
    out.cacheSeconds=(last.t-first.t)/1000;
  }
  return out;
}

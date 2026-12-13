// Installed inside MonitorCore, shared by the dashboard and the Node sampler.
// Never divide cached input by the number of generated tokens or by the KV pool.
const COMPACT_KEEP = new Set([
  'vllm:num_requests_running',
  'vllm:num_requests_waiting',
  'vllm:prompt_tokens_total',
  'vllm:prompt_tokens_created',
  'vllm:prompt_tokens_cached_total',
  'vllm:prompt_tokens_by_source_total',
  'vllm:generation_tokens_total',
  'vllm:request_success_total',
  'vllm:kv_cache_usage_perc',
  'vllm:cache_config_info',
  'vllm:engine_sleep_state',
  'vllm:kv_offload_load_bytes_total',
  'vllm:kv_offload_store_bytes_total',
  'vllm:num_preemptions_total',
  'vllm:prefix_cache_hits_total',
  'vllm:prefix_cache_queries_total',
  'vllm:request_prompt_tokens_sum',
  'vllm:request_prompt_tokens_count',
  'vllm:request_prompt_tokens_bucket',
  'vllm:request_generation_tokens_sum',
  'vllm:request_generation_tokens_count',
  'vllm:request_generation_tokens_bucket',
  'vllm:request_prefill_kv_computed_tokens_sum',
  'vllm:request_prefill_time_seconds_sum',
  'vllm:request_prefill_time_seconds_bucket',
  'vllm:request_decode_time_seconds_sum',
  'vllm:request_decode_time_seconds_bucket',
  'vllm:time_to_first_token_seconds_bucket',
  'vllm:inter_token_latency_seconds_bucket',
  'vllm:e2e_request_latency_seconds_bucket',
  'vllm:request_queue_time_seconds_bucket',
]);

function compactMetrics(m) {
  if (!m || typeof m !== 'object') return {};
  const out = {};
  for (const [k, v] of Object.entries(m)) {
    if (COMPACT_KEEP.has(k) ||
        k.startsWith('vllm:sm75_request_') ||
        (k.startsWith('vllm:spec_decode_') && !k.endsWith('_created'))) {
      out[k] = v;
    }
  }
  return out;
}

function completedRate(cur, prev, tokens, time) {
  const num = sum(cur.m, tokens), base = sum(prev.m, tokens);
  const end = sum(cur.m, time), start = sum(prev.m, time);
  if (num === null || base === null || end === null || start === null ||
      num <= base || end <= start) return null;
  return (num - base) / (end - start);
}

function throughputTrend(points) {
  return points.map((p, i) => {
    if (p.gap) return {...p, prefill: null, decode: null};
    const prev = i > 0 ? points[i - 1] : null;
    const contiguous = !!prev && !prev.gap && p.t > prev.t && p.t - prev.t <= 15000 &&
      !!p.m && !!prev.m && !counterReset(p.m, prev.m);
    const rate = key => {
      const tokens = key === 'prefill'
        ? 'request_prefill_kv_computed_tokens_sum'
        : 'request_generation_tokens_sum';
      const phase = contiguous
        ? completedRate(p, prev, tokens, 'request_' + key + '_time_seconds_sum')
        : null;
      const live = Number.isFinite(p[key]) && p[key] > 0 ? p[key] : null;
      if (phase !== null && live !== null) return Math.max(phase, live);
      return phase ?? live;
    };
    return {...p, prefill: rate('prefill'), decode: rate('decode')};
  });
}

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
  const peak = {prefill: null, decode: null};
  const peakAt = {prefill: null, decode: null};
  let recentDecode = null, recentDecodeAt = null;
  // Scan contiguous intervals only. Prefer un-diluted completed phase speeds
  // and track recent peaks so fast prefill/decode bursts show up immediately.
  for (let i=rows.length-1; i>0; i--) {
    const cur=rows[i], prev=rows[i-1];
    if (cur.gap || cur.t <= prev.t || cur.t-prev.t > 15000 ||
        prev.t < last.t-60000 || counterReset(cur.m,prev.m)) break;
    first=prev;
    for (const key of ['prefill','decode']) {
      if (out[key] !== null) continue;
      const tokens = key === 'prefill' ? 'request_prefill_kv_computed_tokens_sum' : 'request_generation_tokens_sum';
      const phase = completedRate(cur,prev,tokens,'request_'+key+'_time_seconds_sum');
      const live = Number.isFinite(cur[key]) && cur[key] > 0 ? cur[key] : null;
      const speed = phase !== null && live !== null ? Math.max(phase, live) : (phase ?? live);
      if (Number.isFinite(speed) && speed > 0) {
        if (peak[key] === null || speed > peak[key]) {
          peak[key] = speed;
          peakAt[key] = cur.t;
        }
        if (key === 'decode' && last.t - cur.t <= 15000 &&
            (recentDecode === null || speed > recentDecode)) {
          recentDecode = speed;
          recentDecodeAt = cur.t;
        }
      }
    }
  }
  if (out.prefill === null && peak.prefill !== null) {
    out.prefill = peak.prefill;
    out.prefillAt = peakAt.prefill;
  }
  if (out.decode === null) {
    if (recentDecode !== null) {
      out.decode = recentDecode;
      out.decodeAt = recentDecodeAt;
    } else if (peak.decode !== null) {
      out.decode = peak.decode;
      out.decodeAt = peakAt.decode;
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

// Exercise native vLLM /metrics parser, manager snapshot (Scheme A), CPU offload diagnostics, and top-bar UI.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const root = resolve(process.argv[2] || '/opt/sm75-workbench/console');
const load = name => import(pathToFileURL(resolve(root, name)).href);
const {liveSummary} = await load('live-summary.mjs');
const {metrics} = await load('telemetry.mjs');
const ui = await load('public/live-summary.js');

const n = 1800000000000;
const sample = (t, values, extra = {}) => ({
  t,
  ...extra,
  m: metrics.parsePrometheus(
    Object.entries(values)
      .map(([key, val]) => 'vllm:' + key + '{engine="0",model_name="Qwen4"} ' + val)
      .join('\n'),
  ),
});

const base = {
  num_requests_running: 0,
  prompt_tokens_total: 1000,
  prompt_tokens_cached_total: 800,
  request_prefill_kv_computed_tokens_sum: 200,
  request_prefill_time_seconds_sum: 1,
  request_generation_tokens_sum: 12,
  request_decode_time_seconds_sum: 0.25,
  prefix_cache_hits_total: 20,
  prefix_cache_queries_total: 30,
};
const done = {
  ...base,
  prompt_tokens_total: 5000,
  prompt_tokens_cached_total: 4000,
  request_prefill_kv_computed_tokens_sum: 1000,
  request_prefill_time_seconds_sum: 1.5,
  request_generation_tokens_sum: 312,
  request_decode_time_seconds_sum: 2.25,
};
const a = sample(n - 10000, base);
const b = sample(n - 5000, done, {prefill: 160, decode: 60});
const idle = sample(n, done, {prefill: 0, decode: 0});
const summary = (rows, extra) => liveSummary(rows, null, {now: n, ...extra});

// 1. Scheme A: idle holds the latest completed native phase speed within 60s.
let result = summary([a, b, idle]);
assert.deepEqual([result.prefill, result.decode, result.cacheHit], [1600, 150, 80]);
assert.equal(result.prefillMode, 'recent');
assert.equal(result.decodeMode, 'recent');
assert.equal(result.rateVersion, 3);
assert.equal(result.cacheTokens.cached, 3200);
assert.equal(result.cacheTokens.total, 4000);
assert.equal(result.cacheSeconds, 10);

// 2. Idle with no activity inside window returns 0/null appropriately; gap/failed/stale reset.
assert.equal(summary([b, idle]).cacheHit, null);
assert.equal(summary([b, idle]).decode, 0);
assert.equal(summary([a, b, {...idle, gap: true}]).prefill, null);
assert.equal(summary([a, b, idle], {failed: true}).cacheHit, null);
assert.equal(summary([a, b, idle], {now: n + 16000}).decode, null);
assert.equal(summary([b, sample(n, base)]).cacheHit, null);
assert.equal(
  summary([
    sample(n - 5000, {...base, prompt_tokens_created: 1}),
    sample(n, {...done, prompt_tokens_created: 2}),
  ]).decode,
  null,
);

// 3. Prefix reuse & tiered source metrics.
const mix = metrics.parsePrometheus(
  'vllm:prompt_tokens_total 500\n' +
    'vllm:prompt_tokens_by_source_total{source="local_compute"} 100\n' +
    'vllm:prompt_tokens_by_source_total{source="local_cache_hit"} 200\n' +
    'vllm:prompt_tokens_by_source_total{source="external_kv_transfer"} 200\n' +
    'vllm:prompt_tokens_cached_by_source_total{source="device"} 200\n' +
    'vllm:prompt_tokens_cached_by_source_total{source="host"} 200',
);
const reuse = metrics.promptReuse(mix);
assert.equal(reuse.percent, 80);
assert.equal(reuse.device, 200);
assert.equal(reuse.host, 200);

// 4. Live active streaming shows current native live throughput, NOT a stale historical spike!
const liveNow = summary([
  sample(n - 4000, base, {prefill: 0, decode: 0}),
  sample(n - 3000, base, {prefill: 9452, decode: 210}),
  sample(n - 2000, base, {prefill: 1893, decode: 142}),
  sample(n - 1000, base, {prefill: 0, decode: 115}),
  sample(n, {...base, num_requests_running: 1}, {prefill: 0, decode: 95}),
]);
assert.equal(liveNow.decode, 95);
assert.equal(liveNow.decodeMode, 'live');
assert.equal(liveNow.prefill, 1893); // most recent prefill, not older 9452 spike
assert.equal(liveNow.prefillMode, 'recent');

// 5. Trend series prefers exact phase speed for prefill completion, live rate for decode.
const trend = metrics.throughputTrend([a, b, idle]);
assert.equal(trend[1].prefill, 1600);
assert.equal(trend[1].decode, 60);
assert.equal(trend[2].prefill, null);

// 6. Compaction keeps vLLM 0.35.0 native offload/TPOT/tiered metrics and drops GC/created.
const compacted = metrics.compactMetrics(
  metrics.parsePrometheus(
    'python_gc_objects_collected_total 99\n' +
      'vllm:kv_offload_size_bucket{le="1"} 5\n' +
      'vllm:kv_offload_total_bytes_total{transfer_type="CPU_to_GPU"} 0\n' +
      'vllm:kv_offload_config_info{cpu_kv_cache_size_bytes="17178624000"} 1\n' +
      'vllm:prompt_tokens_cached_by_source_total{source="device"} 1280\n' +
      'vllm:request_time_per_output_token_seconds_sum 1.5\n' +
      'vllm:prompt_tokens_total 42\n' +
      'vllm:spec_decode_num_drafts_total 7\n' +
      'vllm:spec_decode_num_drafts_created 123',
  ),
);
assert.deepEqual(Object.keys(compacted).sort(), [
  'vllm:kv_offload_config_info',
  'vllm:kv_offload_total_bytes_total',
  'vllm:prompt_tokens_cached_by_source_total',
  'vllm:prompt_tokens_total',
  'vllm:request_time_per_output_token_seconds_sum',
  'vllm:spec_decode_num_drafts_total',
]);

// 7. Offload diagnostics: missing lazy load_bytes_total falls back to 0 (not null/—), detects capacity inversion & host hits.
const offInv = metrics.parsePrometheus(
  'vllm:cache_config_info{kv_cache_size_tokens="1907606",kv_offloading_size="16.0"} 1\n' +
    'vllm:kv_offload_config_info{cpu_kv_cache_size_bytes="17178624000",cpu_kv_cache_size_tokens="1479819",cpu_num_chunks="2330"} 1\n' +
    'vllm:kv_offload_total_bytes_total{transfer_type="CPU_to_GPU"} 0\n' +
    'vllm:kv_offload_total_bytes_total{transfer_type="GPU_to_CPU"} 10000000000\n' +
    'vllm:kv_offload_store_bytes_total 10000000000\n' +
    'vllm:kv_offload_store_time_total 2.5\n' +
    'vllm:kv_cache_usage_perc 0.03\n' +
    'vllm:prompt_tokens_cached_by_source_total{source="device"} 290560\n' +
    'vllm:prompt_tokens_cached_by_source_total{source="host"} 0',
);
const diagInv = metrics.offloadStats(offInv, offInv);
assert.equal(diagInv.enabled, true);
assert.equal(diagInv.loadBytes, 0);
assert.equal(diagInv.storeBytes, 10000000000);
assert.equal(diagInv.storeBps, 4000000000);
assert.equal(diagInv.invertedCapacity, true);
assert.equal(diagInv.diagTone, 'warn');

const offHit = metrics.parsePrometheus(
  'vllm:cache_config_info{kv_cache_size_tokens="100000",kv_offloading_size="32.0"} 1\n' +
    'vllm:kv_offload_config_info{cpu_kv_cache_size_bytes="34359738368",cpu_kv_cache_size_tokens="500000",cpu_num_chunks="1000"} 1\n' +
    'vllm:kv_offload_load_bytes_total 500000000\n' +
    'vllm:kv_offload_load_time_total 0.2\n' +
    'vllm:prompt_tokens_cached_by_source_total{source="device"} 1000\n' +
    'vllm:prompt_tokens_cached_by_source_total{source="host"} 16384',
);
const diagHit = metrics.offloadStats(offHit, offHit);
assert.equal(diagHit.loadBytes, 500000000);
assert.equal(diagHit.loadBps, 2500000000);
assert.equal(diagHit.invertedCapacity, false);
assert.equal(diagHit.diagTone, 'ok');

// 8. Top bar strictly reflects native engine metrics and is NOT hijacked by quick-chat estimates.
const state = ui.headerState();
const snap = {running: true, fresh: true, prefill: 3100, decode: 145, prefillMode: 'live', decodeMode: 'live', cacheHit: 50, sampledAt: n};
const active = state.sample(snap);
assert.equal(active.prefill, 3100);
assert.equal(active.decode, 145);
state.update({prefill: 9999, decode: 999});
assert.equal(state.view(active, true).prefill, 3100);
assert.equal(state.view(active, true).decode, 145);

// 9. Tiered bucket pruning: preserves origin, 15s anchors and latest while stripping redundant intermediate buckets.
const bigBucket = Array.from({length: 30}, (_, i) => `vllm:time_to_first_token_seconds_bucket{le="${(i + 1) * 0.1}"} ${i + 1}`).join('\n');
const fullText = 'vllm:num_requests_running 1\nvllm:prompt_tokens_total 500\nvllm:generation_tokens_total 100\n' + bigBucket;
const seqRows = Array.from({length: 60}, (_, i) => ({
  t: n - (59 - i) * 1000,
  m: metrics.compactMetrics(metrics.parsePrometheus(fullText)),
  prefill: 1000,
  decode: 100,
}));
const beforeSize = JSON.stringify(seqRows).length;
metrics.pruneHistory(seqRows, 15000);
const afterSize = JSON.stringify(seqRows).length;
assert.ok(afterSize < beforeSize * 0.25, `Expected >75% shrink, got ${beforeSize} -> ${afterSize}`);
assert.equal(metrics.hasBuckets(seqRows[0].m), true);
assert.equal(metrics.hasBuckets(seqRows.at(-1).m), true);
assert.equal(metrics.hasBuckets(seqRows[1].m), false);
assert.equal(metrics.sum(seqRows[1].m, 'prompt_tokens_total'), 500);

// 10. Source hygiene assertions (incl. OOM prevention guards).
const headerSrc = readFileSync(resolve(root, 'public/live-summary.js'), 'utf8');
assert(headerSrc.includes('sm75-native-metrics-v3'));
assert(!headerSrc.includes('compactRate(data[key])'));
assert(headerSrc.includes('setTimeout(tick, 1000)'));
const dashSrc = readFileSync(resolve(root, '../vllm/entrypoints/serve/instrumentator/dashboard.html'), 'utf8');
assert(dashSrc.includes('sm75-native-metrics-v3'));
assert(!dashSrc.includes('sm75_request_'));
assert(dashSrc.includes('POLL=1000'));
assert(dashSrc.includes('compactMetrics(parsePrometheus('));
assert(dashSrc.includes('pruneHistory(history)'));
assert(dashSrc.includes('lastThemeMode===event.data.mode'));
const appSrc = readFileSync(resolve(root, 'public/app.js'), 'utf8');
assert(appSrc.includes('appliedFrames'));
assert(appSrc.includes('isRelevantMount'));
console.log('Native /metrics v3, CPU offload diagnostics & OOM prevention tests passed.');

// Exercise native vLLM /metrics parser, manager snapshot (Scheme A), CPU offload diagnostics, and top-bar UI.
import assert from 'node:assert/strict';
import {mkdtempSync, readFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const root = resolve(process.argv[2] || '/opt/sm75-workbench/console');
const load = name => import(pathToFileURL(resolve(root, name)).href);
const {liveSummary} = await load('live-summary.mjs');
const telemetryMod = await load('telemetry.mjs');
const {metrics, Telemetry, summarizeV030} = telemetryMod;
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
      'sm75_rt_info{version="v0.2.1-ultra"} 1\n' +
      'vllm:cpu_kv_offload_restored_bytes_total 4096\n' +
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
  'sm75_rt_info',
  'vllm:cpu_kv_offload_restored_bytes_total',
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

// 10. Source hygiene assertions (incl. OOM prevention guards & SM75-RT sm75_rt_info / CPU KV).
const headerSrc = readFileSync(resolve(root, 'public/live-summary.js'), 'utf8');
assert(headerSrc.includes('sm75-native-metrics-v3'));
assert(headerSrc.includes('SM75-RT'));
assert(!headerSrc.includes('compactRate(data[key])'));
assert(headerSrc.includes('setTimeout(tick, 1000)'));
const STALE_VERSIONS = ['v0.2.2.0', 'v0.2.0.0', 'v0.2.1-beta3'];
for (const staleVer of STALE_VERSIONS) {
  assert(!headerSrc.includes(staleVer), `live-summary.js must not hardcode stale ${staleVer}`);
}
const dashSrc = readFileSync(resolve(root, '../dashboard/dashboard.html'), 'utf8');
assert(dashSrc.includes('sm75-native-metrics-v3'));
assert(dashSrc.includes('sm75_rt_info'));
assert(dashSrc.includes('vllm:cpu_kv_offload_restored_bytes_total'));
assert(dashSrc.includes('vllm:cpu_kv_offload_saved_bytes_total'));
assert(dashSrc.includes('sm75_cpu_kv_cpu_to_gpu_bytes_total'));
assert(dashSrc.includes('sm75_cpu_kv_gpu_to_cpu_bytes_total'));
assert(dashSrc.includes("mKey==='dspark'?'DSpark'"));
assert(dashSrc.includes('d.spec_configured!==undefined'));
assert(!dashSrc.includes('sm75_request_'));
assert(dashSrc.includes('POLL=1000'));
assert(dashSrc.includes('compactMetrics(parsePrometheus('));
assert(dashSrc.includes('pruneHistory(history)'));
assert(dashSrc.includes('lastThemeMode===event.data.mode'));
const appSrc = readFileSync(resolve(root, 'public/app.js'), 'utf8');
assert(appSrc.includes('appliedFrames'));
assert(appSrc.includes('isRelevantMount'));
const rtOffload = metrics.offloadStats(
  metrics.parsePrometheus('vllm:cpu_kv_offload_restored_bytes_total 8388608\nvllm:cpu_kv_offload_saved_bytes_total 16777216\nsm75_rt_info{version="v0.2.1-ultra"} 1\n'),
  metrics.parsePrometheus('vllm:cpu_kv_offload_restored_bytes_total 8388608\nvllm:cpu_kv_offload_saved_bytes_total 16777216\n'),
);
assert.equal(rtOffload.enabled, true);
assert.equal(rtOffload.loadBytes, 8388608);
assert.equal(rtOffload.storeBytes, 16777216);
const rtAltOffload = metrics.offloadStats(
  metrics.parsePrometheus('sm75_cpu_kv_cpu_to_gpu_bytes_total 4096\nsm75_cpu_kv_gpu_to_cpu_bytes_total 8192\n'),
  metrics.parsePrometheus('sm75_cpu_kv_cpu_to_gpu_bytes_total 4096\nsm75_cpu_kv_gpu_to_cpu_bytes_total 8192\n'),
);
assert.equal(rtAltOffload.enabled, true);
assert.equal(rtAltOffload.loadBytes, 4096);
assert.equal(rtAltOffload.storeBytes, 8192);
const noCacheRate = metrics.sampleRates(
  metrics.parsePrometheus('vllm:prompt_tokens_total 600\nvllm:generation_tokens_total 100\n'),
  metrics.parsePrometheus('vllm:prompt_tokens_total 100\nvllm:generation_tokens_total 0\n'),
  2,
);
assert.equal(noCacheRate.prefill, 250);
assert.equal(noCacheRate.decode, 50);

// 11. v0.3.0 /metrics v3 extension groups: L2 state, .sm75pack cache, and trimmed spec accounting.
const v030Missing = summary([a, b, idle]);
assert.equal(v030Missing.l2_state, null);
assert.equal(v030Missing.pack_cache, null);
assert.equal(v030Missing.spec_accounting, null);

const v030Prom = [
  'vllm:num_requests_running{engine="0",model_name="Qwen4"} 1',
  'vllm:num_requests_waiting{engine="0",model_name="Qwen4"} 0',
  'vllm:kv_cache_usage_perc{engine="0",model_name="Qwen4"} 0.25',
  'sm75_l2_state_slots{engine="0",kind="capacity",model_name="Qwen4"} 32',
  'sm75_l2_state_slots{engine="0",kind="used",model_name="Qwen4"} 12',
  'sm75_l2_state_ops_total{engine="0",model_name="Qwen4",op="demote"} 9',
  'sm75_l2_state_ops_total{engine="0",model_name="Qwen4",op="zero_copy_demote"} 7',
  'sm75_l2_state_ops_total{engine="0",model_name="Qwen4",op="promote"} 5',
  'sm75_l2_state_ops_total{engine="0",model_name="Qwen4",op="hit"} 18',
  'sm75_l2_state_ops_total{engine="0",model_name="Qwen4",op="evict"} 2',
  'sm75_pack_cache_hit{engine="0",model_name="Qwen4"} 1',
  'sm75_pack_cache_load_seconds{engine="0",model_name="Qwen4"} 0.425000',
  'sm75_pack_cache_bytes{engine="0",model_name="Qwen4"} 1073741824',
  'sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4",stage="proposed"} 40',
  'sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4",stage="accepted"} 30',
  'sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4",stage="delivered"} 28',
  'sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4",stage="verified"} 40',
].join('\n');

const telDir = mkdtempSync(join(tmpdir(), 'sm75-tel-v030-'));
try {
  const tel = new Telemetry(telDir);
  const obs = tel.observe('qwen4-test', v030Prom, n);
  assert.deepEqual(JSON.parse(JSON.stringify(obs.m.sm75_pack_cache_hit)), [{labels: {engine: '0', model_name: 'Qwen4'}, value: 1}]);
  const sV030 = liveSummary([obs], null, {now: n});
  assert.deepEqual(sV030.l2_state, {
    capacity: 32,
    used: 12,
    demote: 9,
    zero_copy_demote: 7,
    promote: 5,
    hit: 18,
    evict: 2,
  });
  assert.deepEqual(sV030.pack_cache, {
    hit: true,
    load_seconds: 0.425,
    bytes: 1073741824,
  });
  assert.deepEqual(sV030.spec_accounting, {
    proposed: 40,
    accepted: 30,
    delivered: 28,
    verified: 40,
    accept_rate: 75,
  });
  // Stale, failed, or gap samples gracefully degrade v0.3.0 fields to null.
  assert.equal(liveSummary([obs], null, {now: n + 20000}).l2_state, null);
  assert.equal(liveSummary([obs], null, {now: n, failed: true}).pack_cache, null);
  assert.equal(liveSummary([{...obs, gap: true}], null, {now: n}).spec_accounting, null);
  // Zero-valued defaults parse cleanly without division-by-zero.
  const zeroSummary = summarizeV030(metrics.parsePrometheus(
    'sm75_l2_state_slots{kind="capacity"} 0\n' +
    'sm75_pack_cache_hit 0\n' +
    'sm75_spec_accounting_tokens_total{stage="proposed"} 0\n',
  ));
  assert.equal(zeroSummary.l2_state.capacity, 0);
  assert.equal(zeroSummary.pack_cache.hit, false);
  assert.equal(zeroSummary.spec_accounting.accept_rate, null);
} finally {
  rmSync(telDir, {recursive: true, force: true});
}

// Verify mountV030MonitorCard renders missing & populated metrics and handles on-demand diagnostics.
const makeNode = (tag) => {
  const node = {
    tagName: tag.toUpperCase(),
    children: [],
    dataset: {},
    style: {cssText: ''},
    textContent: '',
    hidden: false,
    disabled: false,
    title: '',
    attributes: {},
    ownerDocument: null,
    append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = [...items]; },
    setAttribute(k, v) { this.attributes[k] = String(v); },
    querySelectorAll(pred) {
      const out = [];
      const walk = (x) => {
        for (const ch of x.children || []) {
          if (pred(ch)) out.push(ch);
          walk(ch);
        }
      };
      walk(this);
      return out;
    },
  };
  return node;
};
const mockDoc = {
  createElement(tag) { const n = makeNode(tag); n.ownerDocument = mockDoc; return n; },
  getElementById(id) { return id === 'sm75VersionBadge' ? { textContent: 'RT v0.2.1' } : null; },
};
const cardHost = mockDoc.createElement('div');
const diagCalls = [];
const v030Ui = ui.mountV030MonitorCard(cardHost, {
  fetchImpl: async (url) => {
    diagCalls.push(url);
    return {
      json: async () => url.endsWith('/doctor')
        ? {ok: true, available: true, status: 'ok', command: 'doctor', data: {device_count: 4}}
        : {ok: false, available: false, status: 'unavailable', command: 'plan', error: '未找到 sm75-rt 二进制文件'},
    };
  },
});
const allNodes = cardHost.querySelectorAll(() => true);
const cardTitleEl = allNodes.find(x => x.tagName === 'STRONG');
assert(cardTitleEl, 'monitor card title must exist');
for (const staleVer of STALE_VERSIONS) {
  assert(!cardTitleEl.textContent.includes(staleVer), `monitor card title must not hardcode stale ${staleVer}`);
}
assert.equal(cardTitleEl.textContent, 'SM75-RT v0.2.1 运行状态与诊断');
const byMetric = (k) => allNodes.find(x => x.dataset.v030Metric === k);
const byDiag = (k) => allNodes.find(x => x.dataset.diag === k);
const diagStatusEl = allNodes.find(x => x.dataset.v030DiagStatus !== undefined);
const diagOutEl = allNodes.find(x => x.dataset.v030DiagOutput !== undefined);
v030Ui.update({});
assert.equal(byMetric('l2_state').children[1].textContent, '— · 未上报');
assert.equal(byMetric('pack_cache').children[1].textContent, '— · 未上报');
assert.equal(byMetric('spec_accounting').children[1].textContent, '— · 未上报');
v030Ui.update({
  l2_state: {capacity: 32, used: 12, demote: 9, zero_copy_demote: 7, promote: 5, hit: 18, evict: 2},
  pack_cache: {hit: true, load_seconds: 0.425, bytes: 1073741824},
  spec_accounting: {proposed: 40, accepted: 30, delivered: 28, verified: 40, accept_rate: 75},
});
assert(byMetric('l2_state').children[1].textContent.includes('命中 18'));
assert(byMetric('pack_cache').children[1].textContent.includes('425.0 ms'));
assert(byMetric('spec_accounting').children[1].textContent.includes('75.0%'));
await byDiag('doctor').onclick();
await byDiag('plan').onclick();
assert.deepEqual(diagCalls, ['/console-api/diagnostics/doctor', '/console-api/diagnostics/plan']);
assert(diagStatusEl.textContent.includes('未找到 sm75-rt'));
assert(diagOutEl.textContent.includes('unavailable'));

// 12. v0.2.2 C-V022-MT1: DP=2 x TP=2 aggregated /metrics stability (matches sm75-core island_gauges engine="0" exposition).
const dpTelDir = mkdtempSync(join(tmpdir(), 'sm75-tel-dp2-'));
try {
  const dpTel = new Telemetry(dpTelDir);
  const dpObsRows = [];
  for (let i = 0; i < 20; i++) {
    const dpProm = [
      'sm75_rt_info{arch="qwen4_moe_35b_a3b",dcp="2",dp="2",engine="0",ep="2",kv_dtype="nvfp4",metrics_version="3",model_name="Qwen4",quant="nvfp4_mixed",runtime="sm75-rt",spec_method="dflash2",tp="2",version="v0.2.1-ultra"} 1',
      'vllm:num_requests_running{engine="0",model_name="Qwen4"} 3',
      'vllm:num_requests_waiting{engine="0",model_name="Qwen4"} 0',
      `vllm:kv_cache_usage_perc{engine="0",model_name="Qwen4"} ${(0.20 + (i % 3) * 0.02).toFixed(2)}`,
      `vllm:prompt_tokens_total{engine="0",model_name="Qwen4"} ${2000 + i * 512}`,
      `vllm:generation_tokens_total{engine="0",model_name="Qwen4"} ${200 + i * 64}`,
    ].join('\n');
    const obs = dpTel.observe('qwen4-dp2', dpProm, n + i * 1000);
    assert.equal(obs.m.sm75_rt_info[0].labels.dp, '2');
    assert.equal(obs.m.sm75_rt_info[0].labels.tp, '2');
    assert.equal(metrics.sum(obs.m, 'num_requests_running'), 3, `running count flapped at sample ${i}`);
    assert.ok(obs.kv !== null && obs.kv > 0, `kv usage must remain non-zero across DP=2 load at sample ${i}, got ${obs.kv}`);
    dpObsRows.push(obs);
  }
  const dpSum = liveSummary(dpObsRows, null, {now: n + 19000});
  assert.ok(dpSum.kv !== null && dpSum.kv > 0, 'DP=2 liveSummary kv must be non-null and > 0');

  // Multi-series engine="0" + engine="1" KV average check.
  const multiObs = dpTel.observe(
    'qwen4-dp2-multi',
    'vllm:num_requests_running{engine="0",model_name="Qwen4"} 2\n' +
    'vllm:num_requests_running{engine="1",model_name="Qwen4"} 1\n' +
    'vllm:kv_cache_usage_perc{engine="0",model_name="Qwen4"} 0.20\n' +
    'vllm:kv_cache_usage_perc{engine="1",model_name="Qwen4"} 0.40\n',
    n,
  );
  assert.equal(metrics.sum(multiObs.m, 'num_requests_running'), 3);
  assert.ok(Math.abs(multiObs.kv - 30) < 1e-6, `expected averaged KV 30%, got ${multiObs.kv}`);
} finally {
  // Let any fire-and-forget flushAsync temp writes settle before cleaning temp dir on Windows.
  await new Promise(r => setTimeout(r, 30));
  rmSync(dpTelDir, {recursive: true, force: true, maxRetries: 5, retryDelay: 25});
}

// 13. L3 V5 SSD Prometheus telemetry (all 7 sm75_ssd_kv_* metrics).
const ssdMetricFixtures = {
  sm75_ssd_kv_used_bytes: 12884901888,
  sm75_ssd_kv_quota_bytes: 274877906944,
  sm75_ssd_kv_restore_bytes_total: 4294967296,
  sm75_ssd_kv_restore_mib_per_s: 1942.75,
  sm75_ssd_kv_hit_tokens_total: 524288,
  sm75_ssd_kv_skipped_quota_total: 3,
  sm75_ssd_kv_d2_defer_timeouts_total: 1,
};
const ssdMetricNames = Object.keys(ssdMetricFixtures);
const telemetrySrc = readFileSync(resolve(root, 'telemetry.mjs'), 'utf8');
for (const name of ssdMetricNames) {
  assert.ok(telemetrySrc.includes(name), `telemetry.mjs must declare ${name}`);
}
const ssdTelDir = mkdtempSync(join(tmpdir(), 'sm75-tel-v0220-ssd-'));
try {
  const ssdTel = new Telemetry(ssdTelDir);
  const ssdProm = [
    'sm75_rt_info{arch="qwen4_moe_35b_a3b",engine="0",metrics_version="3",version="v0.2.1-ultra"} 1',
    'vllm:num_requests_running{engine="0",model_name="Qwen4"} 1',
    'vllm:num_requests_waiting{engine="0",model_name="Qwen4"} 0',
    'vllm:kv_cache_usage_perc{engine="0",model_name="Qwen4"} 0.35',
    ...Object.entries(ssdMetricFixtures).map(
      ([name, val]) => `${name}{engine="0",model_name="Qwen4"} ${val}`,
    ),
  ].join('\n');
  const ssdObs = ssdTel.observe('qwen4-ssd', ssdProm, n);
  for (const [name, expected] of Object.entries(ssdMetricFixtures)) {
    assert.ok(Array.isArray(ssdObs.m[name]) && ssdObs.m[name].length === 1, `missing ${name} in obs.m`);
    assert.equal(ssdObs.m[name][0].value, expected, `unexpected value for ${name}`);
  }
  const ssdSummary = typeof telemetryMod.summarizeSsdKv === 'function'
    ? telemetryMod.summarizeSsdKv(ssdObs.m)
    : typeof telemetryMod.summarizeV0220 === 'function'
      ? telemetryMod.summarizeV0220(ssdObs.m)?.ssd_kv ?? telemetryMod.summarizeV0220(ssdObs.m)
      : summarizeV030(ssdObs.m)?.ssd_kv ?? null;
  if (ssdSummary) {
    const pick = keys => keys.map(k => ssdSummary[k]).find(v => v !== undefined);
    assert.equal(pick(['used_bytes', 'usedBytes']), ssdMetricFixtures.sm75_ssd_kv_used_bytes);
    assert.equal(pick(['quota_bytes', 'quotaBytes']), ssdMetricFixtures.sm75_ssd_kv_quota_bytes);
    assert.equal(pick(['restore_bytes_total', 'restoreBytesTotal', 'restoreBytes']), ssdMetricFixtures.sm75_ssd_kv_restore_bytes_total);
    assert.equal(pick(['restore_mib_per_s', 'restoreMibPerS', 'restoreMiBps']), ssdMetricFixtures.sm75_ssd_kv_restore_mib_per_s);
    assert.equal(pick(['hit_tokens_total', 'hitTokensTotal', 'hitTokens']), ssdMetricFixtures.sm75_ssd_kv_hit_tokens_total);
    assert.equal(pick(['skipped_quota_total', 'skippedQuotaTotal', 'skippedQuota']), ssdMetricFixtures.sm75_ssd_kv_skipped_quota_total);
    assert.equal(pick(['d2_defer_timeouts_total', 'd2DeferTimeoutsTotal', 'd2DeferTimeouts']), ssdMetricFixtures.sm75_ssd_kv_d2_defer_timeouts_total);
  }
  const ssdZeroProm = [
    'vllm:num_requests_running{engine="0",model_name="Qwen4"} 0',
    ...ssdMetricNames.map(name => `${name}{engine="0",model_name="Qwen4"} 0`),
  ].join('\n');
  const ssdZeroObs = ssdTel.observe('qwen4-ssd-zero', ssdZeroProm, n + 1000);
  for (const name of ssdMetricNames) {
    assert.equal(ssdZeroObs.m[name]?.[0]?.value, 0, `zero default broken for ${name}`);
  }
  // Multi-island DP=2 preserves separate engine series for SSD KV counters.
  const ssdMultiProm = [
    'vllm:num_requests_running{engine="0",model_name="Qwen4"} 1',
    'vllm:num_requests_running{engine="1",model_name="Qwen4"} 1',
    'sm75_ssd_kv_used_bytes{engine="0",model_name="Qwen4"} 4096',
    'sm75_ssd_kv_used_bytes{engine="1",model_name="Qwen4"} 8192',
    'sm75_ssd_kv_restore_mib_per_s{engine="0",model_name="Qwen4"} 1900.5',
    'sm75_ssd_kv_hit_tokens_total{engine="0",model_name="Qwen4"} 65536',
  ].join('\n');
  const ssdMultiObs = ssdTel.observe('qwen4-ssd-dp2', ssdMultiProm, n + 2000);
  assert.equal(ssdMultiObs.m.sm75_ssd_kv_used_bytes.length, 2);
  assert.equal(ssdMultiObs.m.sm75_ssd_kv_restore_mib_per_s[0].value, 1900.5);
  assert.equal(ssdMultiObs.m.sm75_ssd_kv_hit_tokens_total[0].value, 65536);
} finally {
  await new Promise(r => setTimeout(r, 30));
  rmSync(ssdTelDir, {recursive: true, force: true, maxRetries: 5, retryDelay: 25});
}

console.log('SM75-RT v0.2.1 /metrics v3, sm75_rt_info, DP=2 multi-island stability, v0.3.0 L2/pack/spec metrics, 7 sm75_ssd_kv_* metrics, monitor card title hygiene, CPU offload diagnostics & OOM prevention tests passed.');

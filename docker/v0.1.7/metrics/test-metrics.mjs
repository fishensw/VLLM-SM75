// Exercise the installed dashboard parser, manager, and browser module together.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const root=resolve(process.argv[2] || '/opt/sm75-workbench/console');
const load=name=>import(pathToFileURL(resolve(root,name)).href);
const {liveSummary}=await load('live-summary.mjs');
const {metrics}=await load('telemetry.mjs');
const ui=await load('public/live-summary.js');
const n=1800000000000;
const sample=(t,values,extra={})=>({
  t, ...extra, m:metrics.parsePrometheus(Object.entries(values)
    .map(([key,val])=>'vllm:'+key+'{engine="0",model_name="Qwen4"} '+val).join('\n'))});
const base={num_requests_running:0,prompt_tokens_total:1000,prompt_tokens_cached_total:800,
  request_prefill_kv_computed_tokens_sum:200,request_prefill_time_seconds_sum:1,
  request_generation_tokens_sum:12,request_decode_time_seconds_sum:0.25,
  prefix_cache_hits_total:20,prefix_cache_queries_total:30};
const done={...base,prompt_tokens_total:5000,prompt_tokens_cached_total:4000,
  request_prefill_kv_computed_tokens_sum:1000,request_prefill_time_seconds_sum:1.5,
  request_generation_tokens_sum:312,request_decode_time_seconds_sum:2.25};
const a=sample(n-10000,base),b=sample(n-5000,done,{prefill:160,decode:60});
const idle=sample(n,done,{prefill:0,decode:0});
const summary=(rows,extra)=>liveSummary(rows,null,{now:n,...extra});
let result=summary([a,b,idle]);
assert.deepEqual([result.prefill,result.decode,result.cacheHit],[1600,150,80]);
assert.equal(result.cacheTokens.cached,3200);
assert.equal(result.cacheTokens.total,4000);
assert.equal(result.cacheSeconds,10);
assert.equal(summary([b,idle]).cacheHit,null);
assert.equal(summary([b,idle]).decode,0);
assert.equal(summary([a,b,{...idle,gap:true}]).prefill,null);
assert.equal(summary([a,b,idle],{failed:true}).cacheHit,null);
assert.equal(summary([a,b,idle],{now:n+16000}).decode,null);
assert.equal(summary([b,sample(n,base)]).cacheHit,null);
assert.equal(summary([sample(n-5000,{...base,prompt_tokens_created:1}),sample(n,{...done,prompt_tokens_created:2})]).decode,null);
assert.equal(summary([sample(n-5000,{prefix_cache_queries_total:100,prefix_cache_hits_total:23}),
                      sample(n,{prefix_cache_queries_total:200,prefix_cache_hits_total:23})]).cacheHit,0);
const local=(t,hits,queries)=>sample(t,{prefix_cache_queries_total:queries,prefix_cache_hits_total:hits});
assert.equal(summary([local(n-5000,20,100),local(n,50,140)]).cacheHit,75);
assert.equal(summary([local(n-5000,20,100),local(n,200,140)]).cacheHit,null);
assert.equal(summary([a,sample(n,{...done,prompt_tokens_cached_total:0})]).cacheHit,null);
assert.equal(summary([a,sample(n,{...done,prompt_tokens_cached_total:9000})]).cacheHit,null);
const mix=metrics.parsePrometheus('vllm:prompt_tokens_total 500\nvllm:prompt_tokens_by_source_total{source="local_compute"} 100\nvllm:prompt_tokens_by_source_total{source="local_cache_hit"} 200\nvllm:prompt_tokens_by_source_total{source="external_kv_transfer"} 200');
assert.equal(metrics.promptReuse(mix).percent,80);
const during=summary([a,sample(n,{...base,num_requests_running:1},{decode:189,prefill:950})]);
assert.deepEqual([during.prefill,during.decode],[950,189]);
// Fast 1s peak capture: prefill peak over 60s and decode peak over recent 15s.
const burst=summary([
  sample(n-4000,base,{prefill:0,decode:0}),
  sample(n-3000,base,{prefill:9452,decode:88}),
  sample(n-2000,base,{prefill:1893,decode:142}),
  sample(n-1000,base,{prefill:0,decode:115}),
  sample(n,base,{prefill:0,decode:95}),
]);
assert.deepEqual([burst.prefill,burst.decode],[9452,142]);
// Recent 15s decode peak supersedes older decode peak while prefill keeps 60s peak.
const decay=summary([
  sample(n-30000,base,{prefill:0,decode:0}),
  sample(n-25000,base,{prefill:8200,decode:180}),
  sample(n-15000,base,{prefill:0,decode:110}),
  sample(n-5000,base,{prefill:0,decode:105}),
  sample(n,base,{prefill:0,decode:95}),
]);
assert.deepEqual([decay.prefill,decay.decode],[8200,110]);
// Trend keeps completed phase burst even when sample-window rate was diluted.
const trend=metrics.throughputTrend([a,b,idle]);
assert.equal(trend[1].prefill,1600);
assert.equal(trend[1].decode,150);
assert.equal(trend[2].prefill,null);
// Compaction keeps needed vllm metrics and drops unrelated process/gc metrics.
const compacted=metrics.compactMetrics(metrics.parsePrometheus(
  'python_gc_objects_collected_total 99\nvllm:kv_offload_size_bucket{le="1"} 5\nvllm:prompt_tokens_total 42\nvllm:spec_decode_num_drafts_total 7\nvllm:spec_decode_num_drafts_created 123'));
assert.deepEqual(Object.keys(compacted).sort(),['vllm:prompt_tokens_total','vllm:spec_decode_num_drafts_total']);
const gauge=summary([sample(n,{sm75_request_timing_updated_seconds:n/1000,
  sm75_request_prefill_tokens_per_second:222,sm75_request_decode_tokens_per_second:115})]);
assert.deepEqual([gauge.prefill,gauge.decode],[222,115]);
const usage=ui.mergeUsage({prompt_tokens:3526,prompt_tokens_details:{cached_tokens:3200}},
  {completion_tokens:300,prompt_tokens_details:{created_cache_tokens:0}});
const value=ui.chatReading(usage,0,200,1700);
assert.deepEqual([value.prefill,value.decode],[1630,200]);
assert.equal(ui.chatCacheInfo(value),'缓存命中 90.8%（3200 / 3526）');
const miss=ui.chatReading({prompt_tokens:73,completion_tokens:3003,prompt_tokens_details:{cached_tokens:0}},0,440,16280);
assert.equal(ui.chatCacheInfo(miss),'缓存命中 0%（0 / 73）');
assert.equal(miss.decode.toFixed(1),'189.6');
for (const cnt of [undefined,null,-1,74,1.5]) {
  const invalid=ui.chatReading({prompt_tokens:73,prompt_tokens_details:{cached_tokens:cnt}},0,null,0);
  assert.equal(ui.chatCacheInfo(invalid),'缓存命中 —');
  assert.equal(invalid.prefill,null);
}
assert.equal(ui.hitText(0.001),'<0.1');
assert.equal(ui.hitText(99.99),'>99.9');
const state=ui.headerState();
const snap={running:true,fresh:true,windowPrefill:2000,windowDecode:190,cacheHit:0,sampledAt:n};
const active=state.sample(snap);
assert.equal(active.prefill,2000);assert.equal(active.decode,190);
assert.equal(state.sample({...snap,windowDecode:0,sampledAt:n+5000}).decode,190);
state.update(value);
assert.equal(state.view(active,true).decode,200);
// Chat peak keeps max decode during the same stream and resets on null.
state.update({...value,decode:150});
assert.equal(state.view(active,true).decode,200);
state.update({...value,decode:240});
assert.equal(state.view(active,true).decode,240);
state.update(null);
assert.equal(state.view(active,true).decode,190);
assert.equal(state.view(active,false).decode,190);
assert.equal(state.view(active,false).cacheHit,0);
state.reset();
assert.equal(state.view({},true).decode,undefined);
assert.equal(state.sample({...snap,fresh:false}).cacheHit,null);
const header=readFileSync(resolve(root,'public/live-summary.js'),'utf8');
assert(!/llm[ _-]*(test|speedtest)|口径/i.test(header));
assert(!header.includes('compactRate(data[key])'));
assert(header.includes('setTimeout(tick, 1000)'));
const srv=readFileSync(resolve(root,'server.mjs'),'utf8');
assert(srv.includes('continuous_usage_stats: true'));
assert(srv.includes('}, 1000);'));
const dash=readFileSync(resolve(root,'../vllm/entrypoints/serve/instrumentator/dashboard.html'),'utf8');
assert(dash.includes('POLL=1000'));
assert(dash.includes('当前范围暂无推理吞吐'));
const dashIds=new Set([...dash.matchAll(/id="([^"]+)"/g)].map(m=>m[1]));
const missingIds=[...new Set([...dash.matchAll(/(?:set|\$)\('([^']+)'/g)].map(m=>m[1]))].filter(id=>!dashIds.has(id));
assert.deepEqual(missingIds,[]);
const appJs=readFileSync(resolve(root,'public/app.js'),'utf8');
assert(appJs.includes('1048576') && appJs.includes('GiB/s'));
console.log('PASS 1s peak rates, plain integer display, trend points, compaction, prompt reuse, PCIe GiB/s and UI');

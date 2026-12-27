/* sm75-live-metrics-v2 */
import fs from 'node:fs';import path from 'node:path';import vm from 'node:vm';
const html=fs.readFileSync(new URL('../dashboard/dashboard.html',import.meta.url),'utf8');
const scope={};vm.createContext(scope);vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],scope);export const metrics=scope.MonitorCore;
export const SSD_KV_METRIC_NAMES=Object.freeze([
 'sm75_ssd_kv_used_bytes',
 'sm75_ssd_kv_quota_bytes',
 'sm75_ssd_kv_restore_bytes_total',
 'sm75_ssd_kv_restore_mib_per_s',
 'sm75_ssd_kv_hit_tokens_total',
 'sm75_ssd_kv_skipped_quota_total',
 'sm75_ssd_kv_d2_defer_timeouts_total',
]);
export const V030_METRIC_NAMES=Object.freeze([
 'sm75_l2_state_slots',
 'sm75_l2_state_ops_total',
 'sm75_pack_cache_hit',
 'sm75_pack_cache_load_seconds',
 'sm75_pack_cache_bytes',
 'sm75_spec_accounting_tokens_total',
 ...SSD_KV_METRIC_NAMES,
]);
export function extractV030Metrics(raw){
 const out={};if(!raw||typeof raw!=='object')return out;
 for(const name of V030_METRIC_NAMES){
  const list=raw[name];
  if(Array.isArray(list)&&list.length)out[name]=list.filter(x=>x&&Number.isFinite(x.value));
 }
 return out;
}
function sumEntries(list,labelKey,labelValue){
 if(!Array.isArray(list)||!list.length)return null;
 const matched=labelKey?list.filter(x=>x?.labels?.[labelKey]===labelValue):list;
 if(!matched.length||matched.some(x=>!Number.isFinite(x.value)))return null;
 return matched.reduce((acc,x)=>acc+x.value,0);
}
function maxEntries(list){
 if(!Array.isArray(list)||!list.length)return null;
 const vals=list.map(x=>x?.value).filter(Number.isFinite);
 return vals.length?Math.max(...vals):null;
}
export function summarizeSsdKv(m){
 if(!m||typeof m!=='object')return null;
 const hasAny=SSD_KV_METRIC_NAMES.some(name=>Array.isArray(m[name])&&m[name].length>0);
 if(!hasAny)return null;
 const used_bytes=Math.max(0,sumEntries(m.sm75_ssd_kv_used_bytes)??0);
 const quota_bytes=Math.max(0,sumEntries(m.sm75_ssd_kv_quota_bytes)??0);
 const restore_bytes_total=Math.max(0,sumEntries(m.sm75_ssd_kv_restore_bytes_total)??0);
 const restore_mib_per_s=Math.max(0,maxEntries(m.sm75_ssd_kv_restore_mib_per_s)??0);
 const hit_tokens_total=Math.max(0,sumEntries(m.sm75_ssd_kv_hit_tokens_total)??0);
 const skipped_quota_total=Math.max(0,sumEntries(m.sm75_ssd_kv_skipped_quota_total)??0);
 const d2_defer_timeouts_total=Math.max(0,sumEntries(m.sm75_ssd_kv_d2_defer_timeouts_total)??0);
 const active=quota_bytes>0||used_bytes>0||restore_bytes_total>0||restore_mib_per_s>0||hit_tokens_total>0||skipped_quota_total>0||d2_defer_timeouts_total>0;
 return{
  active,
  used_bytes,
  quota_bytes,
  restore_bytes_total,
  restore_mib_per_s,
  hit_tokens_total,
  skipped_quota_total,
  d2_defer_timeouts_total,
  usage_pct:quota_bytes>0?Math.min(100,(100*used_bytes)/quota_bytes):null,
 };
}
export function summarizeV030(m){
 if(!m||typeof m!=='object')return{l2_state:null,pack_cache:null,spec_accounting:null,ssd_kv:null};
 const slots=m.sm75_l2_state_slots;
 const ops=m.sm75_l2_state_ops_total;
 const l2_state=(Array.isArray(slots)&&slots.length)||(Array.isArray(ops)&&ops.length)?{
  capacity:sumEntries(slots,'kind','capacity'),
  used:sumEntries(slots,'kind','used'),
  demote:sumEntries(ops,'op','demote')??0,
  zero_copy_demote:sumEntries(ops,'op','zero_copy_demote')??0,
  promote:sumEntries(ops,'op','promote')??0,
  hit:sumEntries(ops,'op','hit')??0,
  evict:sumEntries(ops,'op','evict')??0,
 }:null;
 const packHit=sumEntries(m.sm75_pack_cache_hit);
 const packLoad=sumEntries(m.sm75_pack_cache_load_seconds);
 const packBytes=sumEntries(m.sm75_pack_cache_bytes);
 const pack_cache=(packHit!==null||packLoad!==null||packBytes!==null)?{
  hit:(packHit??0)>=1,
  load_seconds:packLoad!==null&&packLoad>=0?packLoad:null,
  bytes:packBytes!==null&&packBytes>=0?packBytes:null,
 }:null;
 const specEntries=m.sm75_spec_accounting_tokens_total;
 const spec_accounting=(Array.isArray(specEntries)&&specEntries.length)?(()=>{
  const proposed=sumEntries(specEntries,'stage','proposed')??0;
  const accepted=sumEntries(specEntries,'stage','accepted')??0;
  const delivered=sumEntries(specEntries,'stage','delivered')??0;
  const verified=sumEntries(specEntries,'stage','verified')??0;
  return{
   proposed,
   accepted,
   delivered,
   verified,
   accept_rate:proposed>0?Math.min(100,(100*accepted)/proposed):null,
  };
 })():null;
 return{l2_state,pack_cache,spec_accounting,ssd_kv:summarizeSsdKv(m)};
}
export class Telemetry {
 constructor(root){this.root=root;this.rows=new Map();this.lastSave=new Map();this.failed=new Set();this.flushSeq=0;fs.mkdirSync(root,{recursive:true});}
 file(id){if(!/^[a-z0-9][a-z0-9.-]{0,63}$/.test(id)||id.includes('..')||id.endsWith('.'))throw Error('invalid telemetry id');return path.join(this.root,id+'.json');}
 prune(validIds){const allowed=validIds instanceof Set?validIds:new Set(validIds);for(const id of [...this.rows.keys()]){if(!allowed.has(id)){this.rows.delete(id);this.lastSave.delete(id);this.failed.delete(id);}}}
 serialize(id){const rows=this.read(id);if(metrics.pruneHistory)metrics.pruneHistory(rows);let data=JSON.stringify(rows);while(data.length>2_000_000&&rows.length>2){rows.shift();data=JSON.stringify(rows);}return data;}
 read(id){if(!this.rows.has(id)){try{const loaded=JSON.parse(fs.readFileSync(this.file(id)));this.rows.set(id,metrics.pruneHistory?metrics.pruneHistory(loaded):loaded);}catch{this.rows.set(id,[]);}}const rows=this.rows.get(id);while(rows.length&&rows[0].t<Date.now()-900000)rows.shift();return rows;}
 miss(id){this.failed.add(id);}
 observe(id,text,t=Date.now()){
  const raw=metrics.parsePrometheus(text);if(metrics.sum(raw,'num_requests_running')===null)throw Error('engine metrics unavailable');const m=metrics.compactMetrics?metrics.compactMetrics(raw):raw;Object.assign(m,extractV030Metrics(raw));
  const rows=this.read(id);let prev=rows.at(-1);if(prev&&metrics.counterReset(m,prev.m)){rows.length=0;prev=null;}
  const gap=this.failed.delete(id),rates=gap?{prefill:null,decode:null}:metrics.sampleRates(m,prev?.m,prev?(t-prev.t)/1000:0);
  const kv=m['vllm:kv_cache_usage_perc'];const kvVals=Array.isArray(kv)?kv.map(x=>x?.value).filter(Number.isFinite):[];rows.push({t,m,...rates,gap,kv:kvVals.length>=1?(kvVals.reduce((s,v)=>s+v,0)/kvVals.length)*100:null,waiting:metrics.sum(m,'num_requests_waiting')});
  while(rows.length&&rows[0].t<t-900000)rows.shift();if(rows.length>240){const kept=[];let lastOld=-Infinity;for(const r of rows){if(t-r.t<=90000||r.gap||r.prefill>0||r.decode>0||r.t-lastOld>=5000){kept.push(r);if(t-r.t>90000)lastOld=r.t;}}rows.length=0;rows.push(...kept.slice(-450));}
  if(metrics.pruneHistory)metrics.pruneHistory(rows);
  if(t-(this.lastSave.get(id)||0)>30000){this.lastSave.set(id,t);void this.flushAsync(id);}return rows.at(-1);
 }
 async flushAsync(id){const file=this.file(id);const tmp=`${file}.${process.pid}.${++this.flushSeq}.tmp`;try{const data=this.serialize(id);await fs.promises.writeFile(tmp,data,{mode:0o600});await fs.promises.rename(tmp,file);}catch{await fs.promises.unlink(tmp).catch(()=>{});}}
 flush(id){const file=this.file(id);const tmp=`${file}.${process.pid}.${++this.flushSeq}.tmp`;const data=this.serialize(id);fs.writeFileSync(tmp,data,{mode:0o600});fs.renameSync(tmp,file);}
}

/* sm75-live-metrics-v2 */
import fs from 'node:fs';import path from 'node:path';import vm from 'node:vm';
const html=fs.readFileSync(new URL('../vllm/entrypoints/serve/instrumentator/dashboard.html',import.meta.url),'utf8');
const scope={};vm.createContext(scope);vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],scope);export const metrics=scope.MonitorCore;
export class Telemetry {
 constructor(root){this.root=root;this.rows=new Map();this.lastSave=new Map();this.failed=new Set();this.flushSeq=0;fs.mkdirSync(root,{recursive:true});}
 file(id){if(!/^[a-z0-9-]+$/.test(id))throw Error('invalid telemetry id');return path.join(this.root,id+'.json');}
 prune(validIds){const allowed=validIds instanceof Set?validIds:new Set(validIds);for(const id of [...this.rows.keys()]){if(!allowed.has(id)){this.rows.delete(id);this.lastSave.delete(id);this.failed.delete(id);}}}
 serialize(id){const rows=this.read(id);if(metrics.pruneHistory)metrics.pruneHistory(rows);let data=JSON.stringify(rows);while(data.length>2_000_000&&rows.length>2){rows.shift();data=JSON.stringify(rows);}return data;}
 read(id){if(!this.rows.has(id)){try{const loaded=JSON.parse(fs.readFileSync(this.file(id)));this.rows.set(id,metrics.pruneHistory?metrics.pruneHistory(loaded):loaded);}catch{this.rows.set(id,[]);}}const rows=this.rows.get(id);while(rows.length&&rows[0].t<Date.now()-900000)rows.shift();return rows;}
 miss(id){this.failed.add(id);}
 observe(id,text,t=Date.now()){
  const raw=metrics.parsePrometheus(text);if(metrics.sum(raw,'num_requests_running')===null)throw Error('engine metrics unavailable');const m=metrics.compactMetrics?metrics.compactMetrics(raw):raw;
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

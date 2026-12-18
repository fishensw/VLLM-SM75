import {DatabaseSync} from 'node:sqlite';
import path from 'node:path';
import fs from 'node:fs';
import crypto from 'node:crypto';

export const presets = [
 {id:'single-long',name:'单人长上下文',values:{'--max-num-seqs':'1','--max-num-batched-tokens':'8192'}},
 {id:'multi-user',name:'多人并发',values:{'--max-num-seqs':'16','--max-num-batched-tokens':'8192'}},
 {id:'coding',name:'Coding',values:{'--max-num-seqs':'8','--max-num-batched-tokens':'8192'}},
 {id:'power-idle',name:'低功耗待机',values:{'--auto-sleep-idle-timeout':'30','--auto-sleep-offload-target':'exit'}},
];
// Patches preserve every advanced argument not explicitly selected by a preset.
export function applyPreset(args,id){const preset=presets.find(p=>p.id===id);if(!preset)throw Error('模板不存在');const out=[...args];for(const [flag,value] of Object.entries(preset.values)){const i=out.indexOf(flag);if(i>=0)out.splice(i,2,flag,value);else out.push(flag,value);}return out;}
const MAX_SPEEDTEST_HISTORY = 200;

function trimText(value, limit = 4096) {
 if (typeof value !== 'string') return undefined;
 return value.length > limit ? value.slice(0, limit) + '…[已截断]' : value;
}

export function sanitizeSpeedtestRecord(raw) {
 if (!raw || typeof raw !== 'object') throw Error('测速记录格式无效');
 const id = raw.id != null && String(raw.id).trim() ? String(raw.id).trim() : String(Date.now());
 const numericId = /^\d+$/.test(id) ? Number(id) : Date.now();
 const keepDetail = raw.saveDetailContent === true;
 const results = Array.isArray(raw.results) ? raw.results.map(item => {
  if (!item || typeof item !== 'object') return item;
  const {promptText, outputText, reasoningText, reasoningContent, concurrentDetails, ...rest} = item;
  const cleanDetails = Array.isArray(concurrentDetails) ? concurrentDetails.map(d => {
   if (!d || typeof d !== 'object') return d;
   const {prompt_text, output_content, reasoning_content, ...dRest} = d;
   if (!keepDetail) return dRest;
   return {
    ...dRest,
    ...(prompt_text ? {prompt_text: trimText(prompt_text, 2048)} : {}),
    ...(output_content ? {output_content: trimText(output_content, 4096)} : {}),
    ...(reasoning_content ? {reasoning_content: trimText(reasoning_content, 4096)} : {}),
   };
  }) : undefined;
  return {
   ...rest,
   ...(cleanDetails ? {concurrentDetails: cleanDetails} : {}),
   ...(keepDetail && promptText ? {promptText: trimText(promptText, 2048)} : {}),
   ...(keepDetail && outputText ? {outputText: trimText(outputText, 4096)} : {}),
   ...(keepDetail && (reasoningText || reasoningContent) ? {reasoningText: trimText(reasoningText || reasoningContent, 4096)} : {}),
  };
 }) : [];
 return {
  id: numericId,
  timestamp: typeof raw.timestamp === 'string' && raw.timestamp ? raw.timestamp : new Date(numericId).toLocaleString('zh-CN'),
  notes: typeof raw.notes === 'string' ? raw.notes.slice(0, 2000) : '',
  config: raw.config && typeof raw.config === 'object' ? structuredClone(raw.config) : {},
  results,
  stats: raw.stats && typeof raw.stats === 'object' ? structuredClone(raw.stats) : {},
  savedAt: Number(raw.savedAt) || Date.now(),
 };
}

export class Store {
 constructor(root){fs.mkdirSync(root,{recursive:true,mode:0o700});this.db=new DatabaseSync(path.join(root,'workbench.sqlite'));this.db.exec('PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS records(kind TEXT NOT NULL,id TEXT NOT NULL,value TEXT NOT NULL,PRIMARY KEY(kind,id))');this.root=root;}
 get(kind,id){const r=this.db.prepare('SELECT value FROM records WHERE kind=? AND id=?').get(kind,id);return r?JSON.parse(r.value):null;}
 list(kind){return this.db.prepare('SELECT value FROM records WHERE kind=? ORDER BY id').all(kind).map(r=>JSON.parse(r.value));}
 put(kind,id,value){this.db.prepare('INSERT INTO records VALUES(?,?,?) ON CONFLICT(kind,id) DO UPDATE SET value=excluded.value').run(kind,id,JSON.stringify(value));return value;}
 delete(kind,id){return this.db.prepare('DELETE FROM records WHERE kind=? AND id=?').run(kind,id).changes > 0;}
 settings(){return this.get('settings','main')||{modelRoot:process.env.SM75_MODEL_ROOT||path.join(this.root,'models'),cacheRoot:path.join(this.root,'cache'),defaultProfile:'',autoStart:false,defaultChatProfile:'',source:'huggingface'};}
 saveSettings(input,profiles){const s={...this.settings(),...input};for(const k of ['modelRoot','cacheRoot']){if(typeof s[k]!=='string'||!path.isAbsolute(s[k])||s[k].includes('\0'))throw Error('模型与缓存目录须为绝对路径');}for(const k of ['modelRoot','cacheRoot']){s[k]=path.normalize(s[k].trim());if(s[k]===path.parse(s[k]).root)throw Error('请选择具体子目录，例如 /data/model 或 /data/cache');let parent=s[k];while(!fs.existsSync(parent)&&path.dirname(parent)!==parent)parent=path.dirname(parent);if(!fs.statSync(parent).isDirectory())throw Error('目录路径不能指向文件');fs.accessSync(parent,fs.constants.W_OK);}if(s.modelRoot===s.cacheRoot)throw Error('模型目录与编译缓存目录必须分开设置');for(const k of ['defaultProfile','defaultChatProfile'])if(s[k]&&!profiles.some(p=>p.id===s[k]))throw Error('默认配置不存在');if(typeof s.autoStart!=='boolean'||!['huggingface','modelscope'].includes(s.source))throw Error('设置格式无效');if(s.autoStart&&!s.defaultProfile)throw Error('自动启动需要指定默认配置');return this.put('settings','main',s);}
 saveTemplate(name,profile,id){if(typeof name!=='string'||!name.trim()||name.length>100)throw Error('填写模板名称');const old=id?this.get('template',id):null;if(id&&!old)throw Error('模板不存在');const tplId=old?.id||crypto.randomUUID();const clean=structuredClone(profile);clean.personal=true;clean.id='tpl-'+tplId.replace(/[^a-z0-9]/gi,'').slice(0,12).toLowerCase();clean.name=name.trim();const value={id:tplId,name:name.trim(),revision:(old?.revision||0)+1,profile:clean,updated:Date.now()};this.put('template-version',`${value.id}:${value.revision}`,value);return this.put('template',value.id,value);}
 updateTemplate(id,{name,profile}={}){const old=this.get('template',id);if(!old)throw Error('模板不存在');const nextName=name!==undefined?String(name).trim():old.name;if(!nextName||nextName.length>100)throw Error('填写模板名称（1–100 字）');const nextProfile=profile!==undefined?structuredClone(profile):structuredClone(old.profile);nextProfile.personal=true;nextProfile.id='tpl-'+old.id.replace(/[^a-z0-9]/gi,'').slice(0,12).toLowerCase();nextProfile.name=nextName;const value={id:old.id,name:nextName,revision:(old.revision||0)+1,profile:nextProfile,updated:Date.now()};this.put('template-version',`${value.id}:${value.revision}`,value);return this.put('template',value.id,value);}
 deleteTemplate(id){const old=this.get('template',id);if(!old)throw Error('模板不存在');this.db.prepare('DELETE FROM records WHERE kind=? AND id=?').run('template',id);this.db.prepare('DELETE FROM records WHERE kind=? AND id LIKE ?').run('template-version',`${id}:%`);return {ok:true,id};}
 listSpeedtestHistory(){return this.list('speedtest-history').sort((a,b)=>(Number(b.id)||0)-(Number(a.id)||0));}
 pruneSpeedtestHistory(){const all=this.listSpeedtestHistory();if(all.length<=MAX_SPEEDTEST_HISTORY)return;for(const old of all.slice(MAX_SPEEDTEST_HISTORY)){this.delete('speedtest-history',String(old.id));}}
 saveSpeedtestHistory(raw){const rec=sanitizeSpeedtestRecord(raw);this.put('speedtest-history',String(rec.id),rec);this.pruneSpeedtestHistory();return rec;}
 importSpeedtestHistory(items=[]){if(!Array.isArray(items))throw Error('历史记录应为数组');let added=0;for(const item of items){try{const rec=sanitizeSpeedtestRecord(item);const key=String(rec.id);if(!this.get('speedtest-history',key)){this.put('speedtest-history',key,rec);added++;}}catch{}}this.pruneSpeedtestHistory();return {added,records:this.listSpeedtestHistory()};}
 updateSpeedtestHistoryNotes(id,notes){const key=String(id||'').trim();const old=this.get('speedtest-history',key);if(!old)throw Error('测速记录不存在');const text=String(notes??'').slice(0,2000);old.notes=text;if(old.config&&typeof old.config==='object')old.config.notes=text;return this.put('speedtest-history',key,old);}
 deleteSpeedtestHistory(ids){if(ids==='all'){this.db.prepare('DELETE FROM records WHERE kind=?').run('speedtest-history');}else if(Array.isArray(ids)){for(const id of ids)this.delete('speedtest-history',String(id));}else if(ids!=null){this.delete('speedtest-history',String(ids));}return {ok:true,records:this.listSpeedtestHistory()};}
 registerModel(dir,name){const real=fs.realpathSync(dir);if(!fs.statSync(real).isDirectory()||!fs.existsSync(path.join(real,'config.json')))throw Error('模型目录必须包含 config.json');const config=JSON.parse(fs.readFileSync(path.join(real,'config.json')));const id=crypto.createHash('sha256').update(real).digest('hex').slice(0,16);const old=this.get('model',id)||{};return this.put('model',id,{...old,id,name:name||old.name||path.basename(real),path:real,source:'local',modelType:config.model_type||old.modelType||null,registered:old.registered||Date.now()});}
 close(){this.db.close();}
}

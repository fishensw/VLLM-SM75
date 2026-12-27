import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const directory=fileURLToPath(new URL('../profiles/',import.meta.url));
export function inferenceProfiles() {
  if(!fs.existsSync(directory))return [];
  return fs.readdirSync(directory).filter(n=>n.endsWith('.json')).map(n=>JSON.parse(fs.readFileSync(path.join(directory,n),'utf8')));
}
export function inferenceProfile(id, model, settings={cacheRoot:'/data/cache'}) {
  let original=inferenceProfiles().find(p=>p.id===id);
  if(!original && /^[a-z0-9][a-z0-9.-]{0,47}$/.test(id) && !id.includes('..') && !id.endsWith('.')){
    const file=path.join(directory,'..','legacy-profiles',id+'.json');
    if(fs.existsSync(file))original=JSON.parse(fs.readFileSync(file,'utf8'));
  }
  if(!original)throw Error('模型模板不存在');
  const variables={'${MODEL}':model,'${DRAFT_MODEL}':original.defaultDraftModel || model+'/runtime/mtp-int4-g32'};
  const expand=v=>typeof v==='string'?Object.entries(variables).reduce((s,[a,b])=>s.replaceAll(a,b),v)
    :Array.isArray(v)?v.map(expand):v&&typeof v==='object'?Object.fromEntries(Object.entries(v).map(([k,x])=>[k,expand(x)])):v;
  const p=expand(original);
  p.args=p.args.map(a=>typeof a==='string'?a:JSON.stringify(a));
  const env={...(p.env||{})};
  const visionDisabled=p.disableVision===true||settings?.disableVision===true||['0','off','false','no'].includes(String(env.SM75_VISION??'').trim().toLowerCase());
  if(visionDisabled)env.SM75_VISION='0';
  else if(settings?.disableVision===false)delete env.SM75_VISION;
  const out={...p,env,backend:'native',port:8000,cacheRoot:settings.cacheRoot,binds:[]};
  delete out.disableVision;
  return out;
}

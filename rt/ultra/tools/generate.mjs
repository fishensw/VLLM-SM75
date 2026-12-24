// Render the two template trees from one catalog at build time.
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
const [dir, engine] = process.argv.slice(2).map(s=>path.resolve(s));
const load = file=>import(pathToFileURL(path.join(dir,file)).href);
const {readTemplates,readyTemplates,canonical}=await load('card-store.mjs');
const {validateProfile}=await load('config.mjs');
const {CARDS,selectionOf,resolveCard}=await load('public/card-rules.mjs');
const templates=readTemplates(), visible=readyTemplates();
assert.equal(templates.length,14);
assert.equal(new Set(visible.map(p=>p.id)).size,4);
for(const p of templates){
  const c = canonical(p);
  validateProfile(c);
  assert.deepEqual(selectionOf(c),selectionOf(p));
  assert.deepEqual(c.args,p.args);
}
for(const p of visible){
  validateProfile(p);
  assert(CARDS.some(c=>c.id===p.id));
  assert.equal(p.engineRuntime,'sm75-rt');
  assert.equal(selectionOf(p).denseQuant,'int8-group128');
  assert.equal(selectionOf(p).lmHeadQuant,'w8a16');
  const row=structuredClone(p);
  row.args=row.args.map((a,i)=>!i?'${MODEL}':row.defaultDraftModel?
     a.replaceAll(row.defaultDraftModel,'${DRAFT_MODEL}'):a);
  for(const root of [engine,path.dirname(dir)]){
    fs.mkdirSync(path.join(root,'profiles'),{recursive:true});
    fs.writeFileSync(path.join(root,'profiles',row.id+'.json'),JSON.stringify(row,null,2)+'\n');
  }
}
for(const kv of ['fp8','nvfp4']) {
  const p=resolveCard(templates,'qwen4-35b-a3b-multi',{weight:'nvfp4',method:'dflash',kv,seqs:4});
  validateProfile(p);
  assert.equal(p.engineRuntime,'sm75-rt');
  assert.equal(selectionOf(p).context,-1);
}
console.log('Pure-RT Ultra: four sm75-rt runtime cards, 14 legacy profiles and two independent four-client profiles OK');

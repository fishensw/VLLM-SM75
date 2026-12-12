// Generate test inputs using exactly the image's installed browser module.
import fs from 'node:fs';
import {readTemplates} from '/opt/sm75-workbench/console/card-store.mjs';
import {resolveCard} from '/opt/sm75-workbench/console/public/card-rules.mjs';
const t = readTemplates();
for (const [tag,name,weight,kv,method,seqs] of [
  ['nv4','qwen4-35b-a3b-multi','nvfp4','nvfp4','dflash',4],
  ['fp4','qwen4-35b-a3b-multi','nvfp4','fp8','dflash',4],
  ['mtp','qwen4-35b-a3b-multi','fp8','fp8','mtp',2],
  ['dspark','qwen38-27b-long','nvfp4','fp8','dspark',1],
  ['long38','qwen38-27b-long','nvfp4','fp8','dflash',1],
]) {
  const data=resolveCard(t,name,{weight,kv,method,seqs});
  fs.writeFileSync('/cases/'+tag+'.json',JSON.stringify(data));
}

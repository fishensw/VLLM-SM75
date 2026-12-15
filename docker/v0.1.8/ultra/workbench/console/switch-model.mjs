export async function switchModel(target,{current,stop,start,gpus,force=false,required=1,sleep=ms=>new Promise(r=>setTimeout(r,ms)),attempts=120}){
 if(!force && current?.id===target.id)return {running:true,name:target.id};
 if(current)await stop(current);
 let misses=0;
 for(let i=0;i<attempts;i++){
  const cards=await gpus();
  if(!Array.isArray(cards) || cards.length<required ||
      cards.some(g=>!Number.isFinite(g.usedMiB)||g.usedMiB<0) ||
      (required>1 && new Set(cards.map(g=>g.index)).size<required)){
    if(++misses>=6 || i===attempts-1)throw Error('无法读取完整的 GPU 显存状态，未启动模型');
    await sleep(500);continue;
  }
  misses=0;
  if(cards.every(g=>g.usedMiB<=1000))return start(target);
  if(!current)throw Error('GPU 被其他服务占用，未启动模型');
  await sleep(500);
 }
 throw Error('旧模型显存尚未释放，新配置未启动，请查看日志');
}

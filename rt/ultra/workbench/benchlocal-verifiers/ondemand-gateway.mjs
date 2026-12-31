import fs from 'node:fs';
import http from 'node:http';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {connectChannel} from './ndjson.mjs';
const role=process.env.SM75_BENCHLOCAL_ROLE,token=process.env.SM75_JOB_TOKEN;
if(!['bugfind-15','cli-40','hermesagent-20'].includes(role)||!token||process.getuid()!==0)throw Error('Invalid execution container identity');
if(fs.existsSync('/dev/nvidia0'))throw Error('Execution container must not expose GPUs');
const innerPort=role==='cli-40'?4040:4010,root='/opt/sm75-workbench/benchlocal-verifiers',models=new Map();
const loopbackAgent=new http.Agent({keepAlive:false});
const channel=await connectChannel('/run/sm75-job.sock');let child,stopping=false,busy=false,activeCall=null,seq=0;
const requestBody=async req=>{let size=0;const chunks=[];for await(const chunk of req){size+=chunk.length;if(size>8*1024*1024)throw Error('Request too large');chunks.push(chunk);}return Buffer.concat(chunks);};
const relay=http.createServer(async(req,res)=>{
 if(!((req.method==='POST'&&req.url==='/benchlocal-inference/v1/chat/completions')||(req.method==='GET'&&req.url==='/benchlocal-inference/v1/models'))){res.writeHead(404).end();return;}
 if(models.size>=8){res.writeHead(429).end();return;}
 const id='m:'+String(++seq);let timer;
 try{
  const body=await requestBody(req);models.set(id,{res});
  timer=setTimeout(()=>{res.destroy(Error('Model proxy timeout'));},35*60*1000);
  res.on('close',()=>{clearTimeout(timer);if(models.delete(id))void channel.send({type:'model-abort',id}).catch(()=>{});});
  await channel.send({type:'model-open',id,method:req.method,path:req.url,headers:{authorization:String(req.headers.authorization||''),'content-type':'application/json'},data:body.toString('base64')});
 }catch{models.delete(id);clearTimeout(timer);if(!res.headersSent)res.writeHead(502);res.end();}
});
relay.requestTimeout=0;relay.headersTimeout=0;relay.keepAliveTimeout=65_000;
await new Promise((resolve,reject)=>{relay.once('error',reject);relay.listen(1615,'127.0.0.1',resolve);});
const env={PATH:'/opt/hermes-venv/bin:/opt/sm75-bench/rust/bin:/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin',HOME:'/home/verifier',USER:'verifier',LOGNAME:'verifier',LANG:'C.UTF-8',TMPDIR:'/tmp',PORT:String(innerPort),SM75_BENCH_VERIFIER_ROOT:root+'/'+role,PYTHONDONTWRITEBYTECODE:'1',NVIDIA_VISIBLE_DEVICES:'void',CUDA_VISIBLE_DEVICES:'',GOMAXPROCS:'2',HERMES_DISABLE_TELEMETRY:'1',NO_PROXY:'*',AGENT_BROWSER_EXECUTABLE_PATH:'/usr/bin/chromium',NODE_OPTIONS:'--disable-sigusr1 --max-old-space-size=768'};
child=spawn('/usr/local/bin/node',[root+'/'+role+'/server.mjs'],{cwd:root+'/'+role,uid:10001,gid:10001,env,detached:true,stdio:['ignore','ignore','pipe']});
let childError='';child.stderr.on('data',part=>{childError=(childError+String(part)).slice(-2000);});
child.on('error',()=>void shutdown());child.on('close',()=>{if(!stopping){console.error('评分进程退出');void shutdown();}});
async function shutdown(){if(stopping)return;stopping=true;if(activeCall)activeCall.abort.abort(Object.assign(Error('Gateway shutting down'),{name:'AbortError'}));for(const {res}of models.values())res.destroy();models.clear();relay.closeAllConnections();relay.close();channel.close();if(child?.pid)try{process.kill(-child.pid,'SIGKILL');}catch{}setTimeout(()=>process.exit(0),50);}
for(const signal of ['SIGINT','SIGTERM'])process.on(signal,()=>void shutdown());channel.on('close',()=>void shutdown());
channel.on('message',message=>{
 if(message.type==='call'){
  if(message.route==='/cancel'){void handleCancel(message);return;}
  void run(message);return;
 }
 const entry=models.get(message.id);if(!entry)return;
 if(message.type==='model-head'){const status=Number(message.status);if(!Number.isInteger(status)||status<100||status>599){entry.res.destroy();return;}if(!entry.res.headersSent)entry.res.writeHead(status,{'Content-Type':message.headers?.['content-type']||'application/json'});}
 else if(message.type==='model-data'){
  if(typeof message.data!=='string'||message.data.length>256*1024){entry.res.destroy();return;}
  if(entry.res.destroyed||entry.res.writableEnded)return;
  if(entry.res.writableLength>16*1024*1024){models.delete(message.id);entry.res.destroy(Error('Model response buffer overflow'));return;}
  entry.res.write(Buffer.from(message.data,'base64'));
 }
 else if(message.type==='model-end'){models.delete(message.id);if(!entry.res.destroyed&&!entry.res.writableEnded)entry.res.end();}
 else if(message.type==='model-error'){models.delete(message.id);if(!entry.res.headersSent&&!entry.res.destroyed)entry.res.writeHead(502);if(!entry.res.destroyed&&!entry.res.writableEnded)entry.res.end(JSON.stringify({error:'模型代理连接失败'}));}
});
const routes=new Set(['/run-scenario','/verify-answer','/verify-canonical','/verify-oneshot','/verify-multiround','/cancel']);
const localHttp=(urlStr,{method='GET',headers={},body,timeoutMs=0,signal,maxBytes=0}={})=>new Promise((resolve,reject)=>{
 const u=new URL(urlStr);const payload=body==null?null:(Buffer.isBuffer(body)?body:Buffer.from(String(body)));
 const reqHeaders={...headers};if(payload&&reqHeaders['Content-Length']==null&&reqHeaders['content-length']==null)reqHeaders['Content-Length']=String(payload.length);
 let settled=false,timer;const finish=(fn,val)=>{if(settled)return;settled=true;clearTimeout(timer);if(signal)signal.removeEventListener('abort',onAbort);fn(val);};
 const req=http.request({protocol:u.protocol,hostname:u.hostname,port:u.port,path:u.pathname+u.search,method,headers:reqHeaders,agent:loopbackAgent,timeout:0},res=>{
  const chunks=[];let bytes=0;
  res.on('data',c=>{bytes+=c.length;if(maxBytes>0&&bytes>maxBytes){req.destroy(Error('Result too large'));return;}chunks.push(c);});
  res.on('end',()=>finish(resolve,{status:res.statusCode||0,ok:(res.statusCode||0)>=200&&(res.statusCode||0)<300,text:Buffer.concat(chunks).toString('utf8')}));
  res.on('error',err=>finish(reject,err));
 });
 const onAbort=()=>{const err=signal.reason instanceof Error?signal.reason:Object.assign(Error('Aborted'),{name:'AbortError'});req.destroy(err);finish(reject,err);};
 if(signal){if(signal.aborted){onAbort();return;}signal.addEventListener('abort',onAbort,{once:true});}
 if(timeoutMs>0)timer=setTimeout(()=>{const err=Object.assign(Error('Request timed out'),{name:'TimeoutError'});req.destroy(err);finish(reject,err);},timeoutMs);
 req.on('error',err=>finish(reject,err));
 if(payload)req.write(payload);
 req.end();
});
async function handleCancel({id,body}){
 const scenarioId=typeof body?.scenarioId==='string'&&body.scenarioId?body.scenarioId:null;
 try{
  if(activeCall&&(!scenarioId||!activeCall.scenarioId||activeCall.scenarioId===scenarioId)){
   activeCall.abort.abort(Object.assign(Error('Scenario cancelled'),{name:'AbortError'}));
  }
  let innerHandled=false;
  try{
   const res=await localHttp('http://127.0.0.1:'+innerPort+'/cancel',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({scenarioId}),timeoutMs:4000,maxBytes:1024*1024});
   innerHandled=res.ok;
  }catch{}
  if(!innerHandled&&child?.pid&&(role==='bugfind-15'||role==='hermesagent-20'||role==='cli-40')){
   try{process.kill(child.pid,'SIGUSR2');}catch{}
  }
  await channel.send({type:'result',id,value:{status:200,body:{ok:true,cancelled:true,scenarioId}}}).catch(()=>{});
 }catch(error){
  await channel.send({type:'result',id,error:error.message||'Cancel failed'}).catch(()=>{});
 }
}
async function run({id,route,body}){
 if(busy){await channel.send({type:'result',id,error:'Executor busy'});return;}busy=true;
 const callAbort=new AbortController();
 const scenarioId=typeof body?.scenarioId==='string'?body.scenarioId:null;
 activeCall={id,route,scenarioId,abort:callAbort};
 try{
  if(!routes.has(route)||route==='/cancel')throw Error('Unsupported execution route');
  if(body?.model){const url=new URL(body.model.inferenceBaseUrl);if(url.origin!=='http://127.0.0.1:1615'||url.pathname!=='/benchlocal-inference/v1')throw Error('Invalid scoped model endpoint');}
  const genTimeoutSec=Number(body?.generation?.request_timeout_seconds||0);
  const timeoutMs=Math.max(30*60*1000,Number.isFinite(genTimeoutSec)&&genTimeoutSec>0?genTimeoutSec*4000:0);
  const result=await localHttp('http://127.0.0.1:'+innerPort+route,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),timeoutMs,signal:callAbort.signal,maxBytes:16*1024*1024});
  let value;try{value=JSON.parse(result.text);}catch{throw Error('Invalid verifier response');}
  await channel.send({type:'result',id,value:{status:result.status,body:value}});
 }catch(error){await channel.send({type:'result',id,error:error.message||'Execution failed'}).catch(()=>{});}finally{if(activeCall?.id===id)activeCall=null;busy=false;}
}
let ready=false;for(let attempt=0;attempt<80&&!stopping;attempt++){
 try{const response=await localHttp('http://127.0.0.1:'+innerPort+'/health',{timeoutMs:500});if(response.ok){ready=true;break;}}catch{}
 await new Promise(resolve=>setTimeout(resolve,100));
}
if(!ready){console.error('执行依赖启动失败：'+childError.slice(-500));await shutdown();}else await channel.send({type:'ready',token,role});

import {argValue} from './public/context-config.js';
const fitted = new Map();
const fitKey = p => JSON.stringify([p.id,p.port,p.args,p.env,p.lmcache]);
const isAuto = p => argValue(p.args,'--max-model-len') === '-1';
export function resolvedWindow(p) {
  return isAuto(p) ? fitted.get(fitKey(p)) : undefined;
}
export async function waitForEngine(profile, {key, alive, fetchImpl = fetch, sleep = ms => new Promise(r => setTimeout(r,ms)), timeout = 1200000, now = Date.now} = {}) {
  fitted.clear();
  const expected = argValue(profile.args,'--served-model-name',profile.args[0]);
  const end = now()+timeout;
  while (now() < end) {
    if (!alive()) throw Error('模型进程已退出，请查看启动日志');
    try {
      const health = await fetchImpl(`http://127.0.0.1:${profile.port}/health`,{signal:AbortSignal.timeout(3000),headers:{Authorization:'Bearer '+key}});
      if (health.ok) {
        const response = await fetchImpl(`http://127.0.0.1:${profile.port}/v1/models`,{signal:AbortSignal.timeout(3000),headers:{Authorization:'Bearer '+key}});
        if (response.ok) {
          const matched = (await response.json()).data?.find(model => model.id === expected);
          if (matched) {
            if (isAuto(profile)) {
              const len = Number(matched.max_model_len);
              if (Number.isSafeInteger(len) && len > 0) {
                fitted.set(fitKey(profile),len);
                console.log('SM75 resolved model API context',profile.id,len);
              } else {
                console.warn('SM75 model API omitted context',profile.id);
              }
            }
            return;
          }
        }
      }
    } catch {}
    await sleep(1000);
  }
  throw Error('模型启动等待超时，请查看日志后重试');
}

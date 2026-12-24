import {argValue} from './public/context-config.js';
const fitted = new Map();
const fitKey = p => JSON.stringify([p.id,p.port,p.args,p.env,p.lmcache,p.engineRuntime||'sm75-rt']);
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
        let detectedRuntime = 'sm75-rt';
        try {
          const healthJson = await health.json();
          if (healthJson && typeof healthJson.engine_runtime === 'string' && healthJson.engine_runtime) {
            detectedRuntime = healthJson.engine_runtime;
          }
        } catch {
          // Treat missing JSON body as sm75-rt on pure-RT Ultra.
        }
        const response = await fetchImpl(`http://127.0.0.1:${profile.port}/v1/models`,{signal:AbortSignal.timeout(3000),headers:{Authorization:'Bearer '+key}});
        if (response.ok) {
          const list = (await response.json()).data;
          const matched = list?.find(model => model.id === expected) || (detectedRuntime === 'sm75-rt' ? list?.[0] : null);
          if (matched) {
            const len = Number(matched.max_model_len);
            const validLen = Number.isSafeInteger(len) && len > 0 ? len : null;
            if (isAuto(profile)) {
              if (validLen) {
                fitted.set(fitKey(profile),validLen);
                console.log('SM75 resolved model API context',profile.id,validLen);
              } else {
                console.warn('SM75 model API omitted context',profile.id);
              }
            }
            return {engineRuntime: matched.engine_runtime || detectedRuntime, maxModelLen: validLen};
          }
        }
      }
    } catch {}
    await sleep(1000);
  }
  throw Error('模型启动等待超时，请查看日志后重试');
}

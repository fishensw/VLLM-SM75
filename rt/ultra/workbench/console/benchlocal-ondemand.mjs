import fs from 'node:fs';
import http from 'node:http';
import crypto from 'node:crypto';
import {connectChannel} from '../benchlocal-verifiers/ndjson.mjs';
import {tuneHttpServer} from './benchlocal-proxy.mjs';

export const EXECUTION_ROLES = ['bugfind-15', 'cli-40', 'hermesagent-20'];
const routes = new Set(['/run-scenario', '/verify-answer', '/verify-canonical', '/verify-oneshot', '/verify-multiround']);
const HEARTBEAT_INTERVAL_MS = 15_000;
const HEARTBEAT_TIMEOUT_MS = 15_000;
const MAX_MISSED_PONGS = 3;
const MAX_SUITE_RESTARTS = 2;

const loopbackAgent = new http.Agent({keepAlive: false});

const reply = (res, status, value) => {
  if (!res.destroyed && !res.writableEnded) {
    res.writeHead(status, {'Content-Type': 'application/json', 'Cache-Control': 'no-store'});
    res.end(JSON.stringify(value));
  }
};
const closeServer = server => {
  if (!server) return Promise.resolve();
  server.closeAllConnections?.();
  return new Promise(resolve => server.close(() => resolve()));
};
const listen = server => new Promise((resolve, reject) => {
  tuneHttpServer(server);
  server.once('error', reject);
  server.listen(0, '127.0.0.1', () => {
    server.removeListener('error', reject);
    resolve();
  });
});

const requestStream = (urlStr, {method = 'GET', headers = {}, body = null, signal = null} = {}) => new Promise((resolve, reject) => {
  const u = new URL(urlStr);
  const payload = body == null ? null : (Buffer.isBuffer(body) ? body : Buffer.from(body));
  const reqHeaders = {...headers};
  if (payload && reqHeaders['Content-Length'] == null && reqHeaders['content-length'] == null) {
    reqHeaders['Content-Length'] = String(payload.length);
  }
  let settled = false;
  const onAbort = () => {
    const err = signal.reason instanceof Error ? signal.reason : Object.assign(Error('Aborted'), {name: 'AbortError'});
    req.destroy(err);
    if (!settled) {
      settled = true;
      reject(err);
    }
  };
  const req = http.request({
    protocol: u.protocol,
    hostname: u.hostname,
    port: u.port,
    path: u.pathname + u.search,
    method,
    headers: reqHeaders,
    agent: loopbackAgent,
    timeout: 0,
  }, res => {
    if (settled) return;
    settled = true;
    res.on('close', () => { if (signal) signal.removeEventListener('abort', onAbort); });
    resolve({
      status: res.statusCode || 0,
      headers: {get: k => res.headers[String(k).toLowerCase()] ?? null},
      body: res,
    });
  });
  if (signal) {
    if (signal.aborted) {
      onAbort();
      return;
    }
    signal.addEventListener('abort', onAbort, {once: true});
  }
  req.on('error', err => {
    if (signal) signal.removeEventListener('abort', onAbort);
    if (!settled) {
      settled = true;
      reject(err);
    }
  });
  if (payload) req.write(payload);
  req.end();
});

export class OnDemandVerifiers {
  constructor({
    proxyHandler,
    onFailure = () => {},
    socketPath = process.env.SM75_BENCH_BROKER_SOCKET || '/run/sm75-benchlocal/control.sock',
  } = {}) {
    this.proxyHandler = proxyHandler;
    this.onFailure = onFailure;
    this.socketPath = socketPath;
    this.key = crypto.randomBytes(32).toString('hex');
    this.endpoints = {};
    this.gateways = new Map();
    this.pending = new Map();
    this.models = new Map();
    this.channel = null;
    this.connecting = null;
    this.heartbeat = null;
    this.missedPongs = 0;
    this.connectionDirty = false;
    this.inflightLifecycle = 0;
    this.suiteRestarts = new Map();
    this.activeRole = null;
    this.jobId = null;
    this.runId = null;
    this.proxyServer = null;
    this.preparing = null;
    this.releasing = null;
    this.expectedClose = false;
    this.probeResult = null;
  }

  async connect() {
    if (this.channel && !this.channel.closed && !this.channel.socket.destroyed && !this.connectionDirty) {
      return this.channel;
    }
    if (this.connecting) return this.connecting;
    this.connecting = (async () => {
      if (this.channel && !this.channel.closed) {
        this.expectedClose = true;
        this.channel.close('重新建立启动器连接');
        this.expectedClose = false;
      }
      const channel = await connectChannel(this.socketPath);
      this.channel = channel;
      this.connectionDirty = false;
      this.missedPongs = 0;
      channel.on('message', m => this.message(channel, m));
      channel.on('close', reason => {
        if (this.channel !== channel) return;
        this.channel = null;
        clearInterval(this.heartbeat);
        this.heartbeat = null;
        this.probeResult = null;
        this.connectionDirty = true;
        this.activeRole = null;
        this.jobId = null;
        const detail = /ECONNRESET|EPIPE/i.test(String(reason || ''))
          ? '宿主机按需执行启动器拒绝了当前容器（容器名或镜像已更新但宿主机启动器仍绑定旧实例，请重新绑定宿主机 benchlocal 实例）'
          : reason;
        for (const {reject, timer} of this.pending.values()) {
          clearTimeout(timer);
          reject(Error('按需执行启动器连接中断：' + detail));
        }
        this.pending.clear();
        for (const item of this.models.values()) item.abort();
        this.models.clear();
        // Do NOT call onFailure() -> BenchLocal.cancel() to abort the entire 90-question job!
        // Instead keep connectionDirty=true so the next execution call lazily reconnects & re-prepares.
      });
      const hello = await this.request('hello', {}, 10_000, channel);
      this.image = hello.image;
      this.protocolVersion = hello.protocolVersion || 1;
      clearInterval(this.heartbeat);
      this.heartbeat = setInterval(() => {
        void this.sendHeartbeatPing(channel);
      }, HEARTBEAT_INTERVAL_MS);
      this.heartbeat.unref();
      return channel;
    })();
    try {
      return await this.connecting;
    } finally {
      this.connecting = null;
    }
  }

  async sendHeartbeatPing(channel) {
    if (this.channel !== channel || channel.closed) return;
    // Keep sending pings even while start/stop/prepare/release is in flight (host-broker serves
    // ping out-of-band so lastPing stays fresh!); only suppress missed-pong teardown during lifecycle ops.
    try {
      await this.request('ping', {}, HEARTBEAT_TIMEOUT_MS, channel, {closeOnTimeout: false});
      this.missedPongs = 0;
    } catch {
      if (this.channel !== channel || channel.closed) return;
      if (this.preparing || this.releasing || this.inflightLifecycle > 0) return;
      this.missedPongs += 1;
      if (this.missedPongs >= MAX_MISSED_PONGS) {
        this.connectionDirty = true;
        channel.close('按需执行启动器连续 3 次心跳超时');
      }
    }
  }

  async request(type, fields = {}, timeout = 45_000, knownChannel = null, {closeOnTimeout = true} = {}) {
    const channel = knownChannel || await this.connect();
    const id = 'r:' + crypto.randomUUID();
    const isLifecycle = type === 'start' || type === 'stop' || type === 'cancel-run';
    if (isLifecycle) this.inflightLifecycle += 1;
    try {
      return await new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          this.pending.delete(id);
          reject(Error('按需执行请求超时'));
          if (closeOnTimeout && type !== 'ping') {
            this.connectionDirty = true;
            channel.close('操作超时');
          }
        }, timeout);
        this.pending.set(id, {resolve, reject, timer});
        void channel.send({type, id, ...fields}).catch(e => {
          clearTimeout(timer);
          this.pending.delete(id);
          reject(e);
        });
      });
    } finally {
      if (isLifecycle) this.inflightLifecycle = Math.max(0, this.inflightLifecycle - 1);
    }
  }

  message(channel, message) {
    if (this.channel !== channel) return;
    // Any valid frame received from host-broker proves liveness.
    this.missedPongs = 0;
    if (message.type === 'reply') {
      const p = this.pending.get(message.id);
      if (!p) return;
      this.pending.delete(message.id);
      clearTimeout(p.timer);
      message.error ? p.reject(Error(message.error)) : p.resolve(message.value);
      return;
    }
    if (message.type === 'fatal') {
      this.connectionDirty = true;
      channel.close(message.error || '执行容器已退出');
      return;
    }
    if (message.type === 'model-open') {
      void this.forwardModel(channel, message);
      return;
    }
    if (message.type === 'model-abort') {
      this.models.get(message.id)?.abort();
      this.models.delete(message.id);
    }
  }

  async forwardModel(channel, m) {
    if (!this.proxyServer || m.jobId !== this.jobId || this.models.has(m.id) || this.models.size >= 8) {
      await channel.send({type: 'model-error', id: m.id, jobId: m.jobId, error: 'Invalid model lease'}).catch(() => {});
      return;
    }
    if (!((m.method === 'POST' && m.path === '/benchlocal-inference/v1/chat/completions') || (m.method === 'GET' && m.path === '/benchlocal-inference/v1/models')) || typeof m.data !== 'string' || m.data.length > 12 * 1024 * 1024) {
      channel.close('无效模型请求');
      return;
    }
    const abort = new AbortController();
    this.models.set(m.id, {abort: () => abort.abort(), jobId: m.jobId});
    const send = value => channel.send({...value, id: m.id, jobId: m.jobId});
    try {
      const response = await requestStream('http://127.0.0.1:' + this.proxyServer.address().port + m.path, {
        method: m.method,
        headers: {'Content-Type': 'application/json', Authorization: String(m.headers?.authorization || '')},
        body: m.method === 'POST' ? Buffer.from(m.data, 'base64') : null,
        signal: abort.signal,
      });
      await send({
        type: 'model-head',
        status: response.status,
        headers: {'content-type': response.headers.get('content-type') || 'application/json'},
      });
      if (response.body) {
        for await (const part of response.body) {
          const data = Buffer.from(part);
          for (let offset = 0; offset < data.length; offset += 65536) {
            await send({type: 'model-data', data: data.subarray(offset, offset + 65536).toString('base64')});
          }
        }
      }
      await send({type: 'model-end'});
    } catch {
      await send({type: 'model-error', error: '模型请求失败或已取消'}).catch(() => {});
    } finally {
      this.models.delete(m.id);
    }
  }

  async readiness(force = false) {
    if (!force && this.probeResult && Date.now() - this.probeResult.at < 15_000) {
      return this.probeResult.states;
    }
    let reason = '';
    if (process.platform !== 'linux') {
      reason = '按需执行需要 Linux 宿主启动器';
    } else if (!fs.existsSync(this.socketPath)) {
      reason = '按需执行启动器尚未安装或启动';
    } else {
      // Use a short-lived read-only probe socket when no persistent channel is held,
      // or ping the existing live channel without disturbing active runs.
      try {
        if (this.channel && !this.channel.closed && !this.connectionDirty) {
          await this.request('hello', {}, 6000, this.channel, {closeOnTimeout: false});
        } else {
          const probe = await connectChannel(this.socketPath, {timeout: 5000});
          try {
            const id = 'r:' + crypto.randomUUID();
            await new Promise((resolve, reject) => {
              const timer = setTimeout(() => reject(Error('启动器握手超时')), 6000);
              probe.on('message', m => {
                if (m.type === 'reply' && m.id === id) {
                  clearTimeout(timer);
                  m.error ? reject(Error(m.error)) : resolve(m.value);
                } else if (m.type === 'fatal') {
                  clearTimeout(timer);
                  reject(Error(m.error || '启动器拒绝连接'));
                }
              });
              probe.on('close', why => {
                clearTimeout(timer);
                reject(Error(why || '启动器连接已关闭'));
              });
              void probe.send({type: 'hello', id}).catch(err => {
                clearTimeout(timer);
                reject(err);
              });
            });
          } finally {
            probe.close();
          }
        }
      } catch (error) {
        reason = '按需执行启动器未就绪：' + error.message;
      }
    }
    const states = Object.fromEntries(EXECUTION_ROLES.map(id => [id, {ready: !reason, reason, mode: 'ondemand'}]));
    this.probeResult = {at: Date.now(), states};
    return states;
  }

  async activate(selection, runId) {
    await this.releasing;
    const selected = selection.filter(id => EXECUTION_ROLES.includes(id));
    if (!selected.length) return;
    if (!/^[a-f0-9-]{36}$/.test(runId)) throw Error('无效评测任务');
    // Lazy connect: do NOT open the host-broker socket here at t=0!
    // Connection is deferred until `prepare(role)` when an execution pack actually begins.
    this.runId = runId;
    this.suiteRestarts.clear();
    this.proxyServer = http.createServer((req, res) => void this.proxyHandler(req, res));
    await listen(this.proxyServer);
    for (const role of selected) {
      const server = http.createServer((req, res) => void this.handle(role, req, res));
      await listen(server);
      this.gateways.set(role, server);
      this.endpoints[role] = 'http://127.0.0.1:' + server.address().port;
    }
  }

  async prepare(role, {isRecovery = false} = {}) {
    if (!this.connectionDirty && this.activeRole === role && this.jobId && this.channel && !this.channel.closed) {
      return;
    }
    if (this.preparing) await this.preparing;
    if (!this.connectionDirty && this.activeRole === role && this.jobId && this.channel && !this.channel.closed) {
      return;
    }
    if (this.activeRole && this.activeRole !== role && !this.connectionDirty) {
      throw Error('已有其他测试类占用执行环境');
    }
    if (!isRecovery) {
      this.suiteRestarts.set(role, 0);
    }
    const operation = (async () => {
      await this.connect();
      const result = await this.request('start', {runId: this.runId, role}, 60_000);
      this.activeRole = role;
      this.jobId = result.jobId;
      this.connectionDirty = false;
    })();
    this.preparing = operation;
    try {
      await operation;
    } finally {
      if (this.preparing === operation) this.preparing = null;
    }
  }

  async ensurePreparedForCall(role) {
    if (!this.connectionDirty && this.activeRole === role && this.jobId && this.channel && !this.channel.closed) {
      return;
    }
    const restarts = this.suiteRestarts.get(role) || 0;
    if (restarts >= MAX_SUITE_RESTARTS) {
      throw Error(`执行容器已重启 ${MAX_SUITE_RESTARTS} 次仍不可用`);
    }
    this.suiteRestarts.set(role, restarts + 1);
    await this.prepare(role, {isRecovery: true});
  }

  async cancelScenario(role, scenarioId = null) {
    if (this.activeRole !== role || !this.jobId || !this.runId || !this.channel || this.channel.closed || this.connectionDirty) {
      return;
    }
    // Per-scenario cancel forwards `/cancel` inside the active container WITHOUT destroying it!
    try {
      await this.request('call', {
        runId: this.runId,
        route: '/cancel',
        body: scenarioId ? {scenarioId} : {},
      }, 10_000, this.channel, {closeOnTimeout: false});
    } catch {
      // Best-effort: never tear down the container on a transient per-scenario cancel failure.
    }
  }

  async stopRole(role) {
    if (this.activeRole && role && role !== this.activeRole) return;
    if (this.runId && this.channel && !this.channel.closed) {
      try {
        await this.request('stop', {runId: this.runId}, 20_000);
      } catch (error) {
        this.connectionDirty = true;
        this.channel?.close('清理执行任务失败');
        throw error;
      }
    }
    for (const item of this.models.values()) item.abort();
    this.models.clear();
    this.activeRole = null;
    this.jobId = null;
  }

  async handle(role, req, res) {
    if (req.method === 'GET' && req.url === '/health') {
      reply(res, 200, {ok: true, connected: !!this.channel && !this.channel.closed, managed: true, mode: 'ondemand'});
      return;
    }
    const got = Buffer.from(String(req.headers.authorization || ''));
    const expected = Buffer.from('Bearer ' + this.key);
    if (got.length !== expected.length || !crypto.timingSafeEqual(got, expected)) {
      reply(res, 401, {error: 'Unauthorized'});
      return;
    }
    if (req.method !== 'POST' || !(routes.has(req.url) || ['/prepare', '/release', '/cancel'].includes(req.url))) {
      reply(res, 404, {error: 'Not found'});
      return;
    }
    try {
      if (req.url === '/prepare') {
        await this.prepare(role);
        reply(res, 200, {ready: true});
        return;
      }
      if (req.url === '/release') {
        await this.stopRole(role);
        reply(res, 200, {ok: true});
        return;
      }
      if (req.url === '/cancel') {
        let cancelBody = {};
        try {
          const chunks = [];
          let sz = 0;
          for await (const chunk of req) {
            sz += chunk.length;
            if (sz > 64 * 1024) break;
            chunks.push(chunk);
          }
          const text = Buffer.concat(chunks).toString('utf8').trim();
          if (text) cancelBody = JSON.parse(text);
        } catch {}
        if (cancelBody.hardStop === true) {
          await this.stopRole(role);
        } else {
          await this.cancelScenario(role, typeof cancelBody.scenarioId === 'string' ? cancelBody.scenarioId : null);
        }
        reply(res, 200, {ok: true});
        return;
      }

      let size = 0;
      const chunks = [];
      for await (const chunk of req) {
        size += chunk.length;
        if (size > 2 * 1024 * 1024) throw Error('执行请求过大');
        chunks.push(chunk);
      }
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      if (body.model) {
        const url = new URL(body.model.inferenceBaseUrl);
        if (url.origin !== 'http://127.0.0.1:1615' || url.pathname !== '/benchlocal-inference/v1') {
          throw Error('无效模型代理地址');
        }
      }

      await this.ensurePreparedForCall(role);
      const scenarioId = typeof body?.scenarioId === 'string' ? body.scenarioId : null;
      // Per-scenario abort on client disconnect must NOT destroy the verifier container!
      res.once('close', () => {
        if (!res.writableEnded) {
          void this.cancelScenario(role, scenarioId).catch(() => {});
        }
      });
      const callTimeoutMs = Math.max(
        35 * 60 * 1000,
        Number(body?.generation?.request_timeout_seconds || 0) * 4000 + 60_000,
      );
      const result = await this.request('call', {runId: this.runId, route: req.url, body}, callTimeoutMs);
      reply(res, result.status, result.body);
    } catch (error) {
      reply(res, 503, {error: error.message || '按需执行失败'});
    }
  }

  async release() {
    if (this.releasing) return this.releasing;
    const operation = (async () => {
      this.expectedClose = true;
      try {
        if (this.runId) await this.stopRole(this.activeRole).catch(() => {});
        if (this.preparing) await this.preparing.catch(() => {});
      } finally {
        clearInterval(this.heartbeat);
        this.heartbeat = null;
        this.channel?.close();
        this.channel = null;
        this.connectionDirty = false;
        this.runId = null;
        this.activeRole = null;
        this.jobId = null;
        this.suiteRestarts.clear();
        await Promise.all([...this.gateways.values()].map(closeServer));
        this.gateways.clear();
        this.endpoints = {};
        await closeServer(this.proxyServer);
        this.proxyServer = null;
        this.expectedClose = false;
      }
    })();
    this.releasing = operation;
    try {
      await operation;
    } finally {
      if (this.releasing === operation) this.releasing = null;
    }
  }

  async close() {
    await this.release();
    this.expectedClose = true;
    clearInterval(this.heartbeat);
    this.heartbeat = null;
    this.channel?.close();
    this.channel = null;
  }
}

import {preflightCpuKV} from './cpu-kv-resources.mjs';
import {argValue} from './public/context-config.js';
import {isLMCacheEnabled} from './public/lmcache-config.js';
import {ManagedLMCache, preflightLMCache, lmcacheEnvironment} from './lmcache-runtime.mjs';
import { managedHarnessConfig, harnessPatch, legacyHarnessConfig } from "./harness-config.mjs";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { cacheLayout, containerCache, flashinferWorkspace } from "./config.mjs";
import { buildSm75RtLaunchPlan, resolveSm75RtBin } from "./dual_engine_adapter.mjs";
import { readHardware } from "./hardware.mjs";

// Only expose the spawn argv. API credentials in the process environment stay private.

const NVAPI_CANDIDATES = Object.freeze([
  "/usr/local/nvidia/lib64/libnvidia-api.so.1",
  "/usr/local/nvidia/lib/libnvidia-api.so.1",
  "/usr/local/lib/libnvidia-api.so.1",
]);

export function findNvapiLib() {
  return NVAPI_CANDIDATES.find((candidate) => fs.existsSync(candidate)) || null;
}

const LEGACY_V030_VALUE_FLAGS = new Set([
  "--auto-sleep-idle-timeout",
  "--auto-sleep-offload-target",
  "--auto-sleep-reload-path",
  "--auto-sleep-page-cache-keep-interval",
  "--auto-sleep-disk-path",
  "--mamba-cache-mode",
  "--gdn-prefill-backend",
]);

export function sanitizeVllm035Args(rawArgs) {
  const out = [];
  for (let i = 0; i < rawArgs.length; i++) {
    const a = String(rawArgs[i]);
    const eq = a.indexOf("=");
    const flag = eq >= 0 ? a.slice(0, eq) : a;
    if (LEGACY_V030_VALUE_FLAGS.has(flag)) {
      if (eq < 0 && i + 1 < rawArgs.length && !String(rawArgs[i + 1]).startsWith("--")) {
        i += 1;
      }
      continue;
    }
    if (flag === "--scheduler-cls") {
      const val = eq >= 0 ? a.slice(eq + 1) : (i + 1 < rawArgs.length ? String(rawArgs[i + 1]) : "");
      if (val.includes("scheduler_sm75")) {
        if (eq < 0 && i + 1 < rawArgs.length) i += 1;
        continue;
      }
    }
    out.push(rawArgs[i]);
  }
  return out;
}

export function displayLaunchArgs(args) {
  const secret = /(?:api[-_]?key|access[-_]?token|auth[-_]?token|hf[-_]?token|password|credential|secret)/i;
  const clean = (key, value) => secret.test(key) ? '***' : value;
  let mask = false;
  return args.map(arg => {
    if (arg.startsWith('--')) {
      const equal = arg.indexOf('=');
      const flag = equal < 0 ? arg : arg.slice(0, equal);
      mask = secret.test(flag);
      if (mask && equal >= 0) return flag + '=***';
      if (equal < 0) return flag;
    }
    if (mask) return '***';
    if (secret.test(arg)) {
      const start = arg.startsWith('--') ? arg.indexOf('=') + 1 : 0;
      try { return arg.slice(0, start) + JSON.stringify(JSON.parse(arg.slice(start)), clean); }
      catch { return '***'; }
    }
    return arg;
  });
}

export function writeHarnessFile(file, text) {
  // The tool user owns this directory. Do not follow a replaced destination
  // symlink when the manager writes configuration on a later restart.
  const temporary = path.join(path.dirname(file), `.sm75-${randomUUID()}`);
  const fd = fs.openSync(temporary, "wx", 0o600);
  try {
    fs.writeFileSync(fd, text);
    fs.fchownSync(fd, 1000, 1000);
    fs.renameSync(temporary, file);
  } finally {
    fs.closeSync(fd);
    try {
      fs.unlinkSync(temporary);
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
  }
}

export class Standalone {
  constructor(root, key, options = {}) {
    this.preflightLMCache = options.preflight || preflightLMCache;
    this.preflightCpuKV = options.preflightCpuKV || preflightCpuKV;
    this.readHardware = options.readHardware || readHardware;
    this.onEngineChange = options.onEngineChange || (() => {});
    this._totalMiBCache = null;
    this.root = root;
    this.key = key;
    this.engine = null;
    this.harness = null;
    this.supervisor = null;
    this.lmcache = new ManagedLMCache({launch: (...args) => this.launch(...args), terminate: child => this.terminate(child), logRoot: root});
    this.cacheCleanup = null;
    this.closing = false;
    this.startFinished = null;
  }
  status(p) {
    const active = !!this.engine && this.engine.id === p.id;
    return {
      running: active,
      name: p.id,
      phase: active ? this.engine.phase || 'starting' : 'stopped',
      backend: "in-container",
      engineRuntime: active ? 'sm75-rt' : null,
      fallbackUsed: false,
      fallbackReason: null,
    };
  }
  markReady(engine) {
    engine.phase = 'ready';
    const file = path.join(this.root, engine.id + '.log');
    let fd;
    try {
      fd = fs.openSync(file, 'r');
      const end = fs.fstatSync(fd).size;
      const start = Math.max(engine.logOffset, end - 512 * 1024);
      const buf = Buffer.alloc(Math.max(0, end - start));
      const bytes = fs.readSync(fd, buf, 0, buf.length, start);
      const match = buf.toString('utf8', 0, bytes).match(/GPU KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x/);
      if (match) engine.launch.capacity = match[0];
    } catch (error) { console.warn('读取本次 KV 启动日志失败', error.code); }
    finally { if (fd !== undefined) fs.closeSync(fd); }
  }
  powerState() {
    try {
      return JSON.parse(fs.readFileSync("/tmp/pstate-state.json", "utf8"));
    } catch {
      return null;
    }
  }
  engineKey() {
    if (this.engine?.apiKey) return this.engine.apiKey;
    try {
      const k = JSON.parse(
        fs.readFileSync(path.join(this.root, "api-access.json"), "utf8"),
      ).key;
      return k || this.key;
    } catch {
      return this.key;
    }
  }
  async launch(bin, args, env, log, identity = {}) {
    const fd = fs.openSync(log, "a");
    try {
      const mergedEnv = { ...process.env, ...env };
      for (const [k, v] of Object.entries(mergedEnv)) {
        if (v === undefined) delete mergedEnv[k];
      }
      return await new Promise((resolve, reject) => {
        const child = spawn(bin, args, {
          env: mergedEnv,
          stdio: ["ignore", fd, fd],
          detached: true,
          ...identity,
        });
        child.once("error", reject);
        child.once("spawn", () => resolve(child));
      });
    } finally {
      fs.closeSync(fd);
    }
  }
  async terminate(child) {
    if (!child || child.exitCode !== null || child.signalCode != null) return;
    const gone = new Promise((resolve) => child.once("exit", resolve));
    try {
      process.kill(-child.pid, "SIGTERM");
    } catch {
      return;
    }
    let timer;
    await Promise.race([
      gone,
      new Promise((resolve) => (timer = setTimeout(resolve, 30000))),
    ]);
    clearTimeout(timer);
    if (child.exitCode === null && child.signalCode == null) {
      try {
        process.kill(-child.pid, "SIGKILL");
      } catch {}
      await gone;
    }
  }
  prepareCache(p) {
    const layout = cacheLayout(p.cacheRoot, p.format);
    for (const [key, target] of Object.entries(layout)) {
      fs.mkdirSync(target, { recursive: true });
      const link = containerCache[key];
      fs.mkdirSync(path.dirname(link), { recursive: true });
      let st;
      try {
        st = fs.lstatSync(link);
      } catch {}
      if (st?.isSymbolicLink()) {
        if (fs.readlinkSync(link) === target) continue;
        fs.unlinkSync(link);
      } else if (st) {
        if (!st.isDirectory() || fs.readdirSync(link).length)
          throw Error("缓存路径存在未迁移内容：" + link);
        fs.rmdirSync(link);
      }
      fs.symlinkSync(target, link, "dir");
    }
    return {
      ...layout,
      FLASHINFER_WORKSPACE_BASE: flashinferWorkspace(p.cacheRoot, true),
    };
  }
  async resolveHostTotalMiB(opts = {}) {
    const explicit = opts?.totalMiB;
    if (explicit != null && Number.isFinite(Number(explicit)) && Number(explicit) > 0) {
      return Number(explicit);
    }
    if (this._totalMiBCache && Date.now() - this._totalMiBCache.at < 10_000) {
      return this._totalMiBCache.value;
    }
    try {
      const hw = await this.readHardware();
      const gpus = Array.isArray(hw?.gpus) ? hw.gpus : [];
      const miBs = gpus.map((g) => Number(g?.totalMiB)).filter((n) => Number.isFinite(n) && n > 0);
      if (miBs.length) {
        const value = Math.min(...miBs);
        this._totalMiBCache = { value, at: Date.now() };
        return value;
      }
    } catch {}
    return null;
  }
  async start(p, opts = {}) {
    if (this.closing) throw Error("管理服务正在关闭");
    if (this.starting) throw Error("模型启动进行中");
    if (this.engine) {
      if (this.engine.id === p.id) return this.status(p);
      throw Error("请先停止当前模型");
    }
    this.starting = true;
    let finishStart;
    this.startFinished = new Promise(resolve => {finishStart = resolve;});
    let engineChild;
    try {
      if (this.cacheCleanup) { await this.cacheCleanup; this.cacheCleanup = null; }
      await this.preflightCpuKV(p);
      const rtBin = resolveSm75RtBin();
      if (!fs.existsSync(rtBin)) {
        throw Error("未找到 sm75-rt 二进制文件: " + rtBin);
      }
      if (isLMCacheEnabled(p)) {
        throw Error("已内置原生 CPU KV 卸载，请关闭外部 LMCache 服务后再启用");
      }
      const args = [...p.args];
      const i = args.indexOf("--port");
      if (i >= 0) args[i + 1] = String(p.port);
      else args.push("--port", String(p.port));
      if (p.power?.mode !== "pstate") {
        try {
          fs.unlinkSync("/tmp/pstate-state.json");
        } catch {}
      }
      if (p.power?.mode === "pstate") {
        const ai = args.indexOf("--auto-sleep-idle-timeout");
        if (ai >= 0) args[ai + 1] = "0";
        if (!findNvapiLib())
          throw Error(
            "P-State 需要挂载宿主 libnvidia-api.so.1 到 /usr/local/nvidia/lib64、/usr/local/nvidia/lib 或 /usr/local/lib",
          );
        const tpCount = Math.max(1, Number(argValue(args, "--tensor-parallel-size", "4")) || 4);
        const dpCount = Math.max(1, Number(argValue(args, "--data-parallel-size", "1")) || 1);
        const worldSize = tpCount * dpCount;
        const cvdRaw = p.env?.CUDA_VISIBLE_DEVICES ?? process.env.CUDA_VISIBLE_DEVICES ?? "";
        const cvdGpus = String(cvdRaw).replace(/\s+/g, "");
        const cvdValid = /^[0-9]+(,[0-9]+)*$/.test(cvdGpus);
        const defaultGpus = cvdValid
          ? cvdGpus
          : Array.from({length: worldSize}, (_, idx) => String(idx)).join(",");
        let targetGpus = p.power.gpus || defaultGpus;
        if (cvdValid) {
          const allowed = new Set(cvdGpus.split(","));
          const filtered = String(targetGpus).split(",").map((s) => s.trim()).filter((id) => allowed.has(id));
          targetGpus = filtered.length ? filtered.join(",") : cvdGpus;
        }
        const senv = {
          VLLM_API_KEY: undefined,
          PSTATE_GPUS: targetGpus,
          PSTATE_IDLE_TIMEOUT: String(
            Math.max(
              1,
              Math.round(
                p.power.idleSeconds ??
                  (p.power.idleMinutes != null ? p.power.idleMinutes * 60 : 1),
              ),
            ),
          ),
          PSTATE_UTIL: String(p.power.util ?? 5),
          PSTATE_CONFIRM: String(p.power.confirm ?? 0),
          PSTATE_LOW: String(p.power.low ?? 8),
          PSTATE_HIGH: String(p.power.high ?? 16),
          PSTATE_POLL: String(p.power.poll ?? 5),
          PSTATE_METRICS_URL: `http://127.0.0.1:${p.port}/metrics`,
        };
        this.supervisor = await this.launch(
          "bash",
          ["/opt/vllm-sm75/pstate-supervisor.sh"],
          senv,
          path.join(this.root, p.id + ".pstate.log"),
        );
      }
      if (this.closing) throw Error("管理服务正在关闭");
      const apiKey = this.engineKey();
      const log = path.join(this.root, p.id + ".log");
      const logOffset = fs.existsSync(log) ? fs.statSync(log).size : 0;
      const startedAt = new Date().toISOString();
      const totalMiB = await this.resolveHostTotalMiB(opts);
      const plan = buildSm75RtLaunchPlan(
        { ...p, args, engineRuntime: "sm75-rt" },
        {
          bin: rtBin,
          port: p.port,
          apiKey,
          ...(totalMiB != null && Number.isFinite(totalMiB) && totalMiB > 0 ? { totalMiB } : {}),
        },
      );
      const rtEnv = {
        ...(p.env?.CUDA_VISIBLE_DEVICES !== undefined
          ? { CUDA_VISIBLE_DEVICES: String(p.env.CUDA_VISIBLE_DEVICES) }
          : {}),
        ...plan.env,
        VLLM_API_KEY: apiKey,
      };
      const child = await this.launch(plan.bin, plan.args, rtEnv, log);
      const launchRecord = {
        startedAt,
        pid: child.pid,
        engineRuntime: "sm75-rt",
        command: displayLaunchArgs(plan.displayCommand),
      };
      engineChild = child;
      if (this.closing) {
        await this.terminate(child);
        throw Error("管理服务正在关闭，已停止本次模型进程");
      }
      this.engine = {
        id: p.id,
        child,
        phase: "starting",
        apiKey,
        profile: structuredClone({ ...p, engineRuntime: "sm75-rt" }),
        logOffset,
        engineRuntime: "sm75-rt",
        requestedRuntime: "sm75-rt",
        fallbackUsed: false,
        fallbackReason: null,
        launch: launchRecord,
      };
      this.onEngineChange();
      child.once("exit", async () => {
        if (this.engine?.child === child) {
          this.engine = null;
          this.onEngineChange();
        }
        if (this.supervisor) {
          const s = this.supervisor;
          this.supervisor = null;
          try {
            process.kill(-s.pid, "SIGINT");
          } catch {}
          try {
            await this.terminate(s);
          } catch {}
          try {
            fs.unlinkSync("/tmp/pstate-state.json");
          } catch {}
        }
      });
      return {
        started: true,
        backend: "in-container",
        engineRuntime: "sm75-rt",
        fallbackUsed: false,
        fallbackReason: null,
      };
    } catch (error) {
      const supervisor = this.supervisor;
      this.supervisor = null;
      if (supervisor) await this.terminate(supervisor);
      throw error;
    } finally {
      this.starting = false;
      finishStart();
    }
  }
  async stop(p) {
    if (this.starting) throw Error("模型启动进行中");
    if (this.engine?.id !== p.id) return;
    if (this.supervisor) {
      const s = this.supervisor;
      this.supervisor = null;
      try {
        process.kill(-s.pid, "SIGINT");
      } catch {}
      await this.terminate(s);
    }
    try {
      fs.unlinkSync("/tmp/pstate-state.json");
    } catch {}
    if (this.engine?.id === p.id) await this.terminate(this.engine.child);
    await this.lmcache.stop();
    await this.cacheCleanup;
  }
  logs(p, offset = 0) {
    const file = path.join(this.root, p.id + ".log");
    if (!fs.existsSync(file))
      return { text: "", offset: 0, size: 0, reset: true };
    const size = fs.statSync(file).size,
      cap = 8 * 1024 * 1024;
    let start = Number(offset) || 0;
    const reset = start <= 0 || start > size;
    if (reset) start = Math.max(0, size - cap);
    start = Math.max(start, size - cap);
    const length = size - start;
    if (length <= 0) return { text: "", offset: size, size, reset: false };
    const fd = fs.openSync(file, "r");
    try {
      const buf = Buffer.alloc(length);
      fs.readSync(fd, buf, 0, length, start);
      return { text: buf.toString(), offset: size, size, reset };
    } finally {
      fs.closeSync(fd);
    }
  }
  harnessLog() {
    return path.join(this.root, "harness-process.log");
  }
  async startHarness(p) {
    if (this.engine?.phase === 'ready') p = this.engine.profile;
    if (this.harness) {
      if (this.engine?.phase === 'ready' && this.harness.configFingerprint !== JSON.stringify(managedHarnessConfig(p))) await this.updateHarnessModel(p);
      return;
    }
    const home = "/dsh/home",
      work = "/dsh/workspace";
    fs.mkdirSync("/dsh", {recursive:true,mode:0o755});
    fs.chmodSync("/dsh",0o755);
    for (const dir of [home, work]) {
      fs.mkdirSync(dir, { recursive: true });
      fs.chownSync(dir, 1000, 1000);
      fs.chmodSync(dir, 0o700);
    }
    const config = managedHarnessConfig(p);
    const file = path.join(home, "settings.yaml");
    const { createRequire } = await import("node:module");
    const require = createRequire("/opt/harness/node_modules/anchor.cjs");
    const legacy = legacyHarnessConfig(file, config, require("yaml").parse);
    if (legacy) writeHarnessFile(file, JSON.stringify(legacy, null, 2));
    const overlay = path.join(home, "sm75-plugins.patch.json");
    writeHarnessFile(overlay, JSON.stringify(harnessPatch(config), null, 2));
    const dshArgs = [
      "/opt/harness/node_modules/@deepseek-ai/dsh/lib/bin.js",
      "--profile",
      "web",
      "--patch",
      overlay,
      "--no-open",
      "--host",
      "127.0.0.1",
      "--port",
      "3085",
    ];
    const dshEnv = {
      DSH_HOME: home,
      HOME: work,
      DSH_TELEMETRY_DISABLED: "1",
      SM75_ENGINE_KEY: this.engineKey(),
      SM75_WORKBENCH_CONTROL_KEY: randomUUID(),
      CUDA_VISIBLE_DEVICES: "",
    };
    const log = this.harnessLog();
    const logOffset = fs.existsSync(log) ? fs.statSync(log).size : 0;
    const child = await this.launchHarness(dshArgs, dshEnv, work);
    this.harness = { id: p.id, child, logOffset, configFingerprint:JSON.stringify(config), controlKey:dshEnv.SM75_WORKBENCH_CONTROL_KEY };
    child.once("exit", () => {
      if (this.harness?.child === child) this.harness = null;
    });
  }
  async harnessRequest(route, body) {
    const response = await fetch('http://127.0.0.1:'+(process.env.SM75_HARNESS_PORT || '3085')+route, {
      method:body === undefined ? 'GET' : 'POST',
      headers:{Authorization:'Bearer '+this.harness?.controlKey,'Content-Type':'application/json'},
      ...(body === undefined ? {} : {body:JSON.stringify(body)}), signal:AbortSignal.timeout(15000)});
    if (!response.ok) throw Error('工作台模型连接更新失败，请保留会话并重试');
    return response.json();
  }
  async assertHarnessIdle() {
    const state = await this.harnessRequest('/sm75/activity');
    if (state.busy) throw Error('工作台仍有任务运行，请等待或停止任务后切换模型');
  }
  async updateHarnessModel(p) {
    if (!this.harness) return;
    const config = managedHarnessConfig(p);
    await this.harnessRequest('/sm75/model',{...config,engineKey:this.engineKey()});
    this.harness.id = p.id;
    this.harness.configFingerprint = JSON.stringify(config);
  }
  async launchHarness(args, env, cwd) {
    // DSH can execute user tools. Never fall back to the manager's root identity.
    // Pass only its explicit environment, not management credentials inherited
    // from the container. The engine API key is intentionally included above.
    const childEnv = { ...env };
    for (const name of ["PATH", "LANG", "LC_ALL", "TZ", "NODE_EXTRA_CA_CERTS"])
      if (process.env[name] !== undefined) childEnv[name] = process.env[name];
    try {
      return await this.launch(
        "/usr/local/bin/node",
        args,
        childEnv,
        this.harnessLog(),
        { uid: 1000, gid: 1000, cwd, env: childEnv },
      );
    } catch (error) {
      if (error?.code === "EPERM")
        throw new Error(
          "DSH 无法切换到 UID/GID 1000；请检查容器降权能力和工作目录权限，禁止以 root 回退启动",
          { cause: error },
        );
      throw error;
    }
  }
  async stopHarness() {
    await this.terminate(this.harness?.child);
  }
  async close() {
    this.closing = true;
    if (this.starting) {
      await this.lmcache.stop();
      await this.startFinished;
    }
    if (this.supervisor) {
      const s = this.supervisor;
      this.supervisor = null;
      try {
        process.kill(-s.pid, "SIGINT");
        await this.terminate(s);
      } catch {}
    }
    await Promise.all([this.terminate(this.engine?.child), this.stopHarness()]);
    await this.lmcache.stop();
    if (this.cacheCleanup) await this.cacheCleanup;
  }
}

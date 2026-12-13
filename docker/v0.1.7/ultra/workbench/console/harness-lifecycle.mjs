import fs from 'node:fs';
import path from 'node:path';

// Serialize explicit actions and browser reconnects against the same child.
// Only lifecycle operations are retried. The proxy forwards each RPC once.
export class HarnessLifecycle {
  constructor({root, runtime, choose, ready, resetAuth, closing}) {
    Object.assign(this, {runtime, choose, ready, resetAuth, closing});
    this.file = path.join(root, 'workbench-enabled');
    this.queue = Promise.resolve();
    this.verified = null;
    try { this.mode = fs.readFileSync(this.file, 'utf8').trim(); }
    catch (error) { if (error.code !== 'ENOENT') throw error; }
  }

  serialize(fn) {
    const result = this.queue.then(fn);
    this.queue = result.catch(() => {});
    return result;
  }

  remember(mode) {
    if (this.mode === mode) return;
    fs.writeFileSync(this.file + '.new', mode + '\n', {mode:0o600});
    fs.renameSync(this.file + '.new', this.file);
    this.mode = mode;
  }

  ensure({intent = false, profile} = {}) {
    return this.serialize(async () => {
      if (this.closing()) throw Error('管理服务正在关闭');
      if (this.mode === 'stopped' && !intent) throw Error('工作台已停止');
      if (!this.runtime.harness || this.verified !== this.runtime.harness) {
        this.resetAuth();
        await this.runtime.startHarness(this.choose(profile));
        const current = this.runtime.harness;
        await this.ready(current);
        if (!current || this.runtime.harness !== current) throw Error('工作台进程已退出');
        this.verified = current;
      } else if (profile) {
        await this.runtime.startHarness(this.choose(profile));
      }
      this.remember('enabled');
    });
  }

  stop() {
    return this.serialize(async () => {
      this.remember('stopped');
      try { await this.runtime.stopHarness(); }
      finally { this.verified = null; this.resetAuth(); }
    });
  }
}

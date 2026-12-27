// Shared with the monitoring cards: load and temperature have different limits.
export function metricLevel(value, limits = [50, 75, 90]) {
  return !Number.isFinite(value) ? "unknown"
    : value >= limits[2] ? "high"
    : value >= limits[1] ? "elevated"
    : value >= limits[0] ? "medium" : "low";
}

export function engineStatus(data = {}) {
  if (data.running === false) return { text: "模型未运行", tone: "unknown", power: "" };
  if (data.running !== true) return { text: "状态待确认", tone: "unknown", power: "" };
  const idle = data.powerState?.mode === "idle";
  const power = data.powerMode !== "pstate" ? ""
    : idle ? "P8已进入"
    : data.powerState?.mode === "active" ? "驱动自动"
    : "P8待生效";
  return { text: data.fresh ? "模型运行" : "运行·待采样",
    tone: data.fresh ? "low" : "medium", power };
}

/* sm75-native-metrics-v3 */
// Shared helpers for quick-chat footer only; top bar strictly displays native engine /metrics.
export function mergeUsage(previous, next) {
  if (!next) return previous;
  const result = {...previous, ...next};
  for (const name of ['prompt_tokens_details','input_tokens_details']) {
    if (previous?.[name] || next[name]) result[name]={...previous?.[name],...next[name]};
  }
  return result;
}

export function chatReading(usage, start, first, now) {
  const prompt = usage?.prompt_tokens ?? usage?.input_tokens;
  const cached = usage?.prompt_tokens_details?.cached_tokens ??
    usage?.input_tokens_details?.cached_tokens ?? usage?.cached_tokens;
  const generated = usage?.completion_tokens ?? usage?.output_tokens;
  const valid = Number.isSafeInteger(prompt) && prompt > 0 && Number.isSafeInteger(cached)
    && cached >= 0 && cached <= prompt;
  const hasFirst = Number.isFinite(first) && first > start && now >= first;
  return {
    prefill: hasFirst && valid ? 1000 * (prompt-cached) / (first-start) : null,
    decode: hasFirst && now > first && Number.isSafeInteger(generated) && generated > 0
      ? 1000 * generated / (now-first) : null,
    cacheHit: valid ? 100 * cached / prompt : null,
    cacheTokens: valid ? {cached, total:prompt} : null,
  };
}

export function hitText(percent) {
  if (!Number.isFinite(percent) || percent<0 || percent>100) return '—';
  if (percent > 0 && percent < 0.1) return '<0.1';
  if (percent > 99.9 && percent < 100) return '>99.9';
  return String(+percent.toFixed(1));
}

export function chatCacheInfo(reading) {
  if (!reading.cacheTokens) return '缓存命中 —';
  const {cached,total}=reading.cacheTokens;
  return '缓存命中 '+hitText(reading.cacheHit)+'%（'+cached+' / '+total+'）';
}

// Top-bar state strictly mirrors native vLLM /metrics (Scheme A: live while active,
// latest completed/active native rate held for up to 60s when idle).
export function headerState() {
  let previousAt = null;
  function reset() {
    previousAt = null;
  }
  function sample(data = {}, clock = Date.now()) {
    if (!data.fresh || !data.running || data.gap) {
      reset();
      return {
        ...data,
        prefill: null,
        decode: null,
        prefillMode: 'idle',
        decodeMode: 'idle',
        prefillAt: null,
        decodeAt: null,
        cacheHit: null,
        cacheTokens: null,
        cacheDevice: null,
        cacheHost: null,
      };
    }
    const t = Number.isFinite(data.sampledAt) ? data.sampledAt : clock;
    if (previousAt !== null && (t < previousAt || t - previousAt > 15000)) reset();
    previousAt = t;
    return {...data};
  }
  return {
    sample,
    reset,
    // Kept as no-op for API compatibility; quick-chat estimates never override engine /metrics.
    update() {},
    view(snapshot) {
      return snapshot;
    },
  };
}

const fmtInt = (v) => (Number.isFinite(v) ? Math.round(v).toLocaleString("en-US") : "—");
const fmtDuration = (sec) => {
  if (!Number.isFinite(sec) || sec < 0) return "—";
  return sec < 1 ? (sec * 1000).toFixed(1) + " ms" : sec.toFixed(2) + " s";
};
const fmtBytes = (b) => {
  if (!Number.isFinite(b) || b < 0) return "—";
  if (b === 0) return "0 B";
  if (b >= 1073741824) return (b / 1073741824).toFixed(2) + " GiB";
  if (b >= 1048576) return (b / 1048576).toFixed(1) + " MiB";
  if (b >= 1024) return (b / 1024).toFixed(1) + " KiB";
  return Math.round(b) + " B";
};

export function mountV030MonitorCard(host, { fetchImpl = globalThis.fetch } = {}) {
  const doc = host.ownerDocument;
  const el = (tag, text) => {
    const node = doc.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  host.dataset.v030Mounted = "1";
  host.replaceChildren();
  host.style.cssText =
    "margin:14px 0;padding:14px 16px;border:1px solid var(--line,rgba(128,128,128,.28));border-radius:12px;background:var(--card,transparent);color:var(--ink,var(--text,inherit));display:grid;gap:12px";

  const head = el("div");
  head.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap";
  const badgeVer = doc.getElementById?.("sm75VersionBadge")?.textContent?.replace(/^RT\s+/i, "").trim();
  const title = el("strong", badgeVer ? `SM75-RT ${badgeVer} 运行状态与诊断` : "SM75-RT 运行状态与诊断");
  title.id = "sm75DiagTitle";
  title.style.cssText = "font-size:calc(14px * var(--ui-fs,1))";
  const btnRow = el("div");
  btnRow.style.cssText = "display:flex;align-items:center;gap:8px;flex-wrap:wrap";
  const doctorBtn = el("button", "运行 doctor");
  doctorBtn.type = "button";
  doctorBtn.dataset.diag = "doctor";
  const planBtn = el("button", "预检 plan");
  planBtn.type = "button";
  planBtn.dataset.diag = "plan";
  btnRow.append(doctorBtn, planBtn);
  head.append(title, btnRow);

  const grid = el("div");
  grid.style.cssText = "display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px";
  const cell = (labelText, key) => {
    const box = el("div");
    box.dataset.v030Metric = key;
    box.style.cssText =
      "padding:10px 12px;border:1px solid var(--line,rgba(128,128,128,.2));border-radius:8px;background:var(--bg,transparent);display:grid;gap:4px;min-width:0";
    const label = el("span", labelText);
    label.style.cssText = "font-size:calc(12px * var(--ui-fs,1));color:var(--muted,#8993a2)";
    const value = el("span", "— · 等待上报");
    value.style.cssText = "font-size:calc(13px * var(--ui-fs,1));font-variant-numeric:tabular-nums;overflow-wrap:anywhere";
    box.append(label, value);
    grid.append(box);
    return { box, value };
  };
  const l2Cell = cell("L1/L2 Premix+KV（命中 / 降级 / 容量）", "l2_state");
  const packCell = cell(".sm75pack 预打包热启缓存", "pack_cache");
  const specCell = cell("裁剪后 Spec 接受统计", "spec_accounting");
  const ssdCell = cell("L3 V5 SSD 前缀缓存", "ssd_kv");
  ssdCell.box.hidden = true;

  const diagStatus = el("p", "");
  diagStatus.setAttribute("role", "status");
  diagStatus.dataset.v030DiagStatus = "";
  diagStatus.style.cssText = "margin:0;font-size:calc(12px * var(--ui-fs,1));color:var(--muted,#8993a2)";
  diagStatus.hidden = true;

  const diagOut = el("pre", "");
  diagOut.dataset.v030DiagOutput = "";
  diagOut.style.cssText =
    "margin:0;max-height:220px;overflow:auto;padding:10px 12px;border-radius:8px;border:1px solid var(--line,rgba(128,128,128,.2));background:var(--bg,transparent);font-size:calc(12px * var(--ui-fs,1));white-space:pre-wrap;overflow-wrap:anywhere";
  diagOut.hidden = true;

  host.append(head, grid, diagStatus, diagOut);

  function update(data = {}) {
    const l2 = data?.l2_state;
    if (l2 && typeof l2 === "object") {
      l2Cell.value.textContent =
        `命中 ${fmtInt(l2.hit)} · 降级 ${fmtInt(l2.demote)}（零拷贝 ${fmtInt(l2.zero_copy_demote)}）· 提升 ${fmtInt(l2.promote)} · 容量 ${fmtInt(l2.used)}/${fmtInt(l2.capacity)}`;
      l2Cell.box.title = `淘汰：${fmtInt(l2.evict)}`;
    } else {
      l2Cell.value.textContent = "— · 未上报";
      l2Cell.box.title = "引擎未上报 sm75_l2_state_* 指标";
    }

    const pc = data?.pack_cache;
    if (pc && typeof pc === "object") {
      packCell.value.textContent =
        `${pc.hit ? "命中" : "未命中"} · 耗时 ${fmtDuration(pc.load_seconds)} · 体积 ${fmtBytes(pc.bytes)}`;
      packCell.box.title = ".sm75pack 预打包启动缓存";
    } else {
      packCell.value.textContent = "— · 未上报";
      packCell.box.title = "引擎未上报 sm75_pack_cache_* 指标";
    }

    const sa = data?.spec_accounting;
    if (sa && typeof sa === "object") {
      const rate = Number.isFinite(sa.accept_rate) ? ` (${sa.accept_rate.toFixed(1)}%)` : "";
      specCell.value.textContent =
        `接受 ${fmtInt(sa.accepted)} / 提出 ${fmtInt(sa.proposed)}${rate} · 交付 ${fmtInt(sa.delivered)} · 验证 ${fmtInt(sa.verified)}`;
      specCell.box.title = "sm75_spec_accounting_tokens_total";
    } else {
      specCell.value.textContent = "— · 未上报";
      specCell.box.title = "引擎未上报 sm75_spec_accounting_tokens_total";
    }

    const ssd = data?.ssd_kv;
    const ssdActive = Boolean(
      ssd && typeof ssd === "object" && (
        ssd.active === true ||
        (Number.isFinite(ssd.quota_bytes) && ssd.quota_bytes > 0) ||
        (Number.isFinite(ssd.used_bytes) && ssd.used_bytes > 0) ||
        (Number.isFinite(ssd.restore_bytes_total) && ssd.restore_bytes_total > 0) ||
        (Number.isFinite(ssd.restore_mib_per_s) && ssd.restore_mib_per_s > 0) ||
        (Number.isFinite(ssd.hit_tokens_total) && ssd.hit_tokens_total > 0) ||
        (Number.isFinite(ssd.skipped_quota_total) && ssd.skipped_quota_total > 0) ||
        (Number.isFinite(ssd.d2_defer_timeouts_total) && ssd.d2_defer_timeouts_total > 0)
      ),
    );
    ssdCell.box.hidden = !ssdActive;
    if (ssdActive) {
      const usedTxt = fmtBytes(ssd.used_bytes);
      const quotaTxt = Number.isFinite(ssd.quota_bytes) && ssd.quota_bytes > 0 ? ` / ${fmtBytes(ssd.quota_bytes)}` : "";
      const rateTxt = Number.isFinite(ssd.restore_mib_per_s) ? `${ssd.restore_mib_per_s.toFixed(1)} MiB/s` : "—";
      const hitTxt = fmtInt(ssd.hit_tokens_total);
      ssdCell.value.textContent = `已用 ${usedTxt}${quotaTxt} · 恢复 ${rateTxt} · 命中 ${hitTxt} tok`;
      ssdCell.box.title =
        `累计恢复：${fmtBytes(ssd.restore_bytes_total)} · 配额跳过：${fmtInt(ssd.skipped_quota_total)} · D2 延迟超时：${fmtInt(ssd.d2_defer_timeouts_total)}`;
    } else {
      ssdCell.value.textContent = "— · 未启用";
      ssdCell.box.title = "设置 SSD 缓存目录并重启后启用 L3 V5 SSD 前缀缓存";
    }
  }

  let running = false;
  async function runDiag(kind) {
    if (running || !["doctor", "plan"].includes(kind)) return;
    running = true;
    doctorBtn.disabled = true;
    planBtn.disabled = true;
    diagStatus.hidden = false;
    diagStatus.textContent = `正在执行只读 ${kind} 诊断…`;
    try {
      const res = await fetchImpl(`/console-api/diagnostics/${kind}`, { cache: "no-store" });
      const payload = await res.json();
      if (payload?.ok) {
        diagStatus.textContent = `${kind} 完成（只读 JSON）`;
        diagOut.textContent = JSON.stringify(payload.data, null, 2);
      } else {
        diagStatus.textContent = payload?.error || `${kind} 不可用`;
        diagOut.textContent = JSON.stringify(payload, null, 2);
      }
      diagOut.hidden = false;
    } catch (error) {
      diagStatus.textContent = `${kind} 请求失败：${error?.message || error}`;
      diagOut.hidden = true;
    } finally {
      running = false;
      doctorBtn.disabled = false;
      planBtn.disabled = false;
    }
  }

  doctorBtn.onclick = () => runDiag("doctor");
  planBtn.onclick = () => runDiag("plan");

  return { update, runDiag };
}

export function mountLiveSummary(
  host,
  { profile = () => "", enabled = () => true, inChat = () => false } = {},
) {
  const root = host.shadowRoot || host.attachShadow({ mode: "open" });
  root.innerHTML = `<style>
    :host{display:block;min-width:0;max-width:100%;color:var(--text,var(--dsw-alias-label-primary,inherit));font:400 calc(14px * var(--ui-fs,1))/1.5 var(--dsw-font-family,system-ui)}
    :host([hidden]){display:none}
    .bar{display:flex;flex-wrap:nowrap;align-items:center;gap:8px;width:max-content;min-height:36px;box-sizing:border-box;overflow:visible;white-space:nowrap}
    .status{display:inline-grid;grid-template-columns:6px 6em 4.4em;align-items:center;gap:5px;flex:0 0 auto;box-sizing:border-box;width:calc(10.4em + 25px);padding-right:8px;font-size:calc(15px * var(--ui-fs,1));border-right:1px solid var(--line,var(--dsw-alias-border-l3,#ccd3dc));white-space:nowrap}
    .status .engine,.status .power{min-width:0;overflow:hidden;text-overflow:ellipsis}
    .status .short{display:none}
    .item{display:grid;grid-template-columns:var(--label-width,2em) auto;align-items:baseline;column-gap:3px;flex:0 0 auto;white-space:nowrap}
    .dot{width:6px;height:6px;border-radius:50%;background:currentColor;flex-shrink:0}
    .label,.unit,.power{color:var(--muted,var(--dsw-alias-label-secondary,#8993a2))}
    .power.idle{color:var(--green,var(--dsw-alias-state-success-primary,#087f69))}
    .reading{display:inline-grid;grid-template-columns:var(--number-width,4ch) var(--unit-width,1em);align-items:baseline;column-gap:1px;min-width:0;white-space:nowrap;font:400 calc(16px * var(--ui-fs,1))/1.5 var(--dsw-font-family,system-ui);font-variant-numeric:tabular-nums}
    .item b{min-width:0;overflow:hidden;text-align:right;font:inherit;font-variant-numeric:tabular-nums}
    .label,.unit{min-width:0;overflow:hidden;font-size:calc(14px * var(--ui-fs,1));font-weight:400}
    .item[data-metric=temperature]{--label-width:2.2em;--number-width:3ch;--unit-width:1.5em}
    .item[data-metric=power]{--number-width:5ch}
    .item[data-metric=prefill]{--label-width:1em;--number-width:minmax(4ch,auto);--unit-width:0px}
    .item[data-metric=prefill] .reading{column-gap:0}
    .item[data-metric=prefill] .unit{display:none}
    .item[data-metric=decode]{--label-width:1em;--number-width:minmax(3ch,auto);--unit-width:2.5em}
    .item[data-metric=kv]{--label-width:2.5ch}
    .item[data-metric=cacheHit]{--number-width:5ch}
    @media (min-width:1600px){.item[data-metric=prefill],.item[data-metric=kv]{border-left:1px solid var(--line,var(--dsw-alias-border-l3,#ccd3dc));padding-left:6px}}
    @media (max-width:1450px){.bar{gap:4px}.status{display:inline-grid;grid-template-columns:6px 3em;gap:4px;flex:0 0 auto;width:calc(3em + 17px);padding-right:6px}.status .engine,.status .power{display:none}.status .short{display:inline;overflow:hidden;text-overflow:ellipsis}}
    [data-level=low]{color:var(--gpu-low,var(--dsw-alias-state-success-primary,#087f69))}
    [data-level=medium]{color:var(--gpu-medium,var(--dsw-alias-state-warn-primary,#8a6500))}
    [data-level=elevated]{color:var(--gpu-elevated,#c2680a)}
    [data-level=high]{color:var(--gpu-high,var(--dsw-alias-state-error-primary,#c62828))}
    [data-level=unknown]{color:var(--muted,var(--dsw-alias-label-secondary,#8993a2))}
    :host-context(body[data-ds-dark-theme]){--gpu-low:#58e0bc;--gpu-medium:#f5d35c;--gpu-elevated:#ffab55;--gpu-high:#ff7373;--green:#62e0b6}
    .bar:focus-visible{outline:2px solid var(--blue,var(--dsw-alias-link,#4285c5));outline-offset:-2px}
  </style><div class="bar" role="group" tabindex="0" aria-label="引擎运行状态与实时指标"><span class="status"><span class="dot" aria-hidden="true"></span><span class="engine">状态待确认</span><span class="power"></span><span class="short">待确认</span></span></div>`;
  const bar = root.querySelector(".bar"),
    status = root.querySelector(".status"),
    engine = root.querySelector(".engine"),
    power = root.querySelector(".power"),
    short = root.querySelector(".short");
  const fields = [
    ["temperature", "GPU", "°C", "可见 GPU 最高温度"],
    ["power", "功耗", "W", "可见 GPU 总功耗"],
    ["utilization", "核心", "%", "可见 GPU 中最高核心利用率；非核心频率"],
    ["memory", "显存", "%", "可见 GPU 中最高显存占用率（已用 / 总量），与 KV 缓存占用不同"],
    ["prefill", "P", "tok/s", "Prefill · SM75-RT 原生预填充速度"],
    ["decode", "D", "tok/s", "Decode · SM75-RT 原生生成速度"],
    ["kv", "KV", "%", "GPU KV 占用"],
    ["cacheHit", "命中", "%", "近 60 秒前缀缓存命中"],
  ];
  const cells = fields.map(([key, label, unit, title]) => {
    const cell = document.createElement("span");
    cell.className = "item";
    cell.dataset.metric = key;
    cell.title = title;
    cell.innerHTML = `<span class="label"></span><span class="reading"><b>—</b><span class="unit"></span></span>`;
    cell.querySelector(".label").textContent = label;
    cell.querySelector(".unit").textContent = unit;
    bar.append(cell);
    return { key, cell, value: cell.querySelector("b"), title };
  });
  let disposed = false,
    timer,
    controller,
    generation = 0;
  const rates = headerState();
  const cardHost = host.ownerDocument?.getElementById?.("v030MonitorCard");
  const v030Card = cardHost && !cardHost.dataset.v030Mounted ? mountV030MonitorCard(cardHost) : null;
  let snapshot = {}, engineStamp = null;
  function redraw() {
    const data = rates.view(snapshot, inChat());
    const state = engineStatus(data);
    engine.textContent = state.text;
    short.textContent = data.running === true
      ? data.fresh && data.powerState?.mode === "idle" ? "P8"
        : data.fresh ? "运行" : "待采样"
      : data.running === false ? "停止" : "待确认";
    status.dataset.level = state.tone;
    power.textContent = state.power;
    power.classList.toggle("idle", data.running === true && data.powerState?.mode === "idle");
    status.title = [data.profile, state.text, state.power, "SM75-RT 原生 /metrics · 每 1 秒采样",
      data.sampledAt ? "采样：" + new Date(data.sampledAt).toLocaleTimeString() : "等待采样",
      data.running === true && !data.fresh ? "等待新采样，当前吞吐与缓存数据不可用" : "",
      Number.isFinite(data.powerState?.idle_remaining) && data.powerState?.mode === "active"
        ? `距空闲 P8 约 ${Math.max(0, data.powerState.idle_remaining)} 秒` : ""].filter(Boolean).join("\n");
    for (const { key, cell, value, title } of cells) {
      const isRate = key === "prefill" || key === "decode";
      value.textContent = key === "cacheHit" ? hitText(data.cacheHit)
        : !Number.isFinite(data[key]) ? "—"
        : isRate || key === "temperature" || key === "power" ? String(Math.round(data[key]))
        : data[key].toLocaleString(undefined, {maximumFractionDigits: 1});
      if (["temperature", "kv", "utilization", "memory"].includes(key))
        value.dataset.level = metricLevel(data[key], key === "temperature" ? [60, 75, 85] : [50, 75, 90]);
      else if (!Number.isFinite(data[key])) value.dataset.level = "unknown";
      else delete value.dataset.level;
      cell.title = title;
      if (isRate && Number.isFinite(data[key])) {
        const mode = key === "prefill" ? data.prefillMode : data.decodeMode;
        const at = key === "prefill" ? data.prefillAt : data.decodeAt;
        const modeText = mode === "live" ? "实时" : mode === "recent" ? "最近一次" : "空闲";
        cell.title += ` · ${Math.round(data[key])} tok/s（${modeText}` +
          (at ? ` · ${new Date(at).toLocaleTimeString()}` : "") + "）";
      }
      if (key === "cacheHit") {
        const count = data.cacheTokens;
        cell.title = "近 60 秒原生前缀命中";
        if (count) {
          cell.title += ` · ${Math.round(count.cached)} / ${Math.round(count.total)} tokens`;
          if (Number.isFinite(data.cacheDevice) || Number.isFinite(data.cacheHost)) {
            cell.title += `\nGPU 命中: ${Math.round(data.cacheDevice || 0)} · CPU 命中: ${Math.round(data.cacheHost || 0)}`;
          }
        }
      }
      if ((key === "temperature" || key === "power") && data.gpus?.length)
        cell.title +=
          "\n" +
          data.gpus
            .map(
              (g) =>
                `GPU ${g.index}: ${g.temp ?? "—"} °C / ${g.power ?? "—"} W`,
            )
            .join("\n");
      if ((key === "utilization" || key === "memory") && data.gpus?.length)
        cell.title += "\n" + data.gpus.map((g) =>
          `GPU ${g.index}: ${Number.isFinite(g[key]) ? g[key].toFixed(1) : "—"}%`
        ).join("\n");
    }
  }
  function render(data = {}) {
    if (data.engineStartedAt && engineStamp !== data.engineStartedAt) {
      if (engineStamp !== null) rates.reset();
      engineStamp = data.engineStartedAt;
    }
    snapshot = rates.sample(data);
    redraw();
    v030Card?.update(data);
  }
  async function tick() {
    if (disposed) return;
    const current = generation;
    const active = enabled();
    if (active && !document.hidden) {
      const selected = profile();
      const request = new AbortController();
      controller = request;
      const timeout = setTimeout(() => request.abort(), 2000);
      try {
        const r = await fetch(
          "/console-api/live-summary" +
            (selected ? "?profile=" + encodeURIComponent(selected) : ""),
          { cache: "no-store", signal: request.signal },
        );
        if (!r.ok) throw Error("summary unavailable");
        const data = await r.json();
        if (!disposed && current === generation && selected === profile() && enabled()) render(data);
      } catch {
        if (!disposed && current === generation) render();
      } finally {
        clearTimeout(timeout);
      }
    } else if (!active) render();
    if (!disposed && current === generation) timer = setTimeout(tick, 1000);
  }
  function refresh() {
    if (disposed) return;
    generation++;
    clearTimeout(timer);
    controller?.abort();
    if (!enabled()) render();
    void tick();
  }
  render();
  host.hidden = false;
  document.addEventListener("visibilitychange", refresh);
  tick();
  const stop = () => {
    disposed = true;
    generation++;
    clearTimeout(timer);
    controller?.abort();
    document.removeEventListener("visibilitychange", refresh);
  };
  stop.chat = () => {};
  stop.engine = (stamp) => {
    if (engineStamp !== null && stamp !== engineStamp) {
      rates.reset();
      snapshot = {};
      redraw();
    }
    engineStamp = stamp;
  };
  stop.redraw = redraw;
  stop.refresh = refresh;
  return stop;
}

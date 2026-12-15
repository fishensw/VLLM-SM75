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
    ["prefill", "P", "tok/s", "Prefill · vLLM 原生预填充速度"],
    ["decode", "D", "tok/s", "Decode · vLLM 原生生成速度"],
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
    status.title = [data.profile, state.text, state.power, "vLLM 原生 /metrics · 每 1 秒采样",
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

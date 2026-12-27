import { metrics, summarizeV030 } from "./telemetry.mjs";

/* sm75-native-metrics-v3 */
export function liveSummary(
  rows,
  hardware,
  { now = Date.now(), failed = false } = {},
) {
  const last = rows.at(-1);
  const request = metrics.engineSnapshot(rows, now, failed);
  const { fresh } = request;
  const hardwareFresh =
    hardware &&
    now - hardware.time * 1000 <= 15000 &&
    now >= hardware.time * 1000;
  const gpus = hardwareFresh ? hardware.gpus || [] : [];
  const complete = (key) =>
    gpus.length > 0 && gpus.every((g) => Number.isFinite(g[key]));
  const memoryPercent = (g) =>
    Number.isFinite(g.usedMiB) &&
    Number.isFinite(g.totalMiB) &&
    g.totalMiB > 0 &&
    g.usedMiB >= 0 &&
    g.usedMiB <= g.totalMiB
      ? (100 * g.usedMiB) / g.totalMiB
      : null;
  const gpuDetails = gpus.map((g) => ({
    index: g.index,
    temp: g.temp,
    power: g.power,
    utilization:
      Number.isFinite(g.util) && g.util >= 0 && g.util <= 100 ? g.util : null,
    memory: memoryPercent(g),
  }));
  const maximum = (key) =>
    gpuDetails.length && gpuDetails.every((g) => Number.isFinite(g[key]))
      ? Math.max(...gpuDetails.map((g) => g[key]))
      : null;
  const v030 =
    fresh && !last?.gap && last?.m
      ? summarizeV030(last.m)
      : { l2_state: null, pack_cache: null, spec_accounting: null, ssd_kv: null };
  return {
    fresh,
    sampledAt: last?.t ?? null,
    prefill: request.prefill,
    decode: request.decode,
    prefillMode: request.prefillMode,
    decodeMode: request.decodeMode,
    prefillAt: request.prefillAt,
    decodeAt: request.decodeAt,
    requestTiming: request,
    windowPrefill: fresh ? last.prefill : null,
    windowDecode: fresh ? last.decode : null,
    kv: fresh ? last.kv : null,
    cacheHit: request.cacheHit,
    cacheTokens: request.cacheTokens,
    cacheDevice: request.cacheDevice,
    cacheHost: request.cacheHost,
    cacheSeconds: request.cacheSeconds,
    gap: !!last?.gap,
    rateVersion: 3,
    temperature: complete("temp") ? Math.max(...gpus.map((g) => g.temp)) : null,
    power: complete("power") ? gpus.reduce((sum, g) => sum + g.power, 0) : null,
    utilization: maximum("utilization"),
    memory: maximum("memory"),
    gpus: gpuDetails,
    l2_state: v030.l2_state,
    pack_cache: v030.pack_cache,
    spec_accounting: v030.spec_accounting,
    ssd_kv: v030.ssd_kv ?? null,
  };
}

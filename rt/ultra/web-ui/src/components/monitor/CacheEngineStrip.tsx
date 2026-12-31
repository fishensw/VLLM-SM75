import React from 'react';
import { AlertTriangle, CheckCircle2, Info } from 'lucide-react';
import { fmtBps, fmtBytes, fmtCompactNum } from '../MonitorCharts';

interface CacheEngineStripProps {
  kvCapRaw: Record<string, unknown>;
  l2Raw: Record<string, unknown>;
  cpuOffRaw: Record<string, unknown>;
  ssdRaw: Record<string, unknown>;
  dpSharingRaw?: Record<string, unknown> | null;
  totalsRaw: Record<string, unknown>;
  rtCfgInfo?: Record<string, unknown>;
  kvUsagePct: number | null;
  totalKvTokens: number | null;
  usedBlocks: number | null;
  totalBlocks: number | null;
  devCachedTok: number | null;
  hostCachedTok: number | null;
  prefixHitPct?: number | null;
  cachedIsCumulative?: boolean;
  specActive?: boolean;
}

function asNum(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function asStr(v: unknown): string | null {
  return typeof v === 'string' && v.trim() ? v : null;
}

function asBool(v: unknown): boolean | null {
  return typeof v === 'boolean' ? v : null;
}

function diagBannerToneClass(tone: string): string {
  if (tone === 'ok') return 'ok';
  if (tone === 'warn' || tone === 'warning' || tone === 'danger') return 'warn';
  return 'info';
}

export const CacheEngineStrip: React.FC<CacheEngineStripProps> = ({
  kvCapRaw,
  l2Raw,
  cpuOffRaw,
  ssdRaw,
  dpSharingRaw = null,
  totalsRaw,
  rtCfgInfo = {},
  kvUsagePct,
  totalKvTokens,
  usedBlocks,
  totalBlocks,
  devCachedTok,
  hostCachedTok,
  prefixHitPct = null,
  cachedIsCumulative,
  specActive = false,
}) => {
  // Tier 2: Shared Host RAM KV Cache
  const cpuBytes = asNum(cpuOffRaw.cpuBytes) ?? asNum(cpuOffRaw.capacity_bytes);
  const cpuTokens = asNum(cpuOffRaw.cpuTokens);
  const cpuOffEnabled = Boolean(cpuOffRaw.enabled ?? cpuOffRaw.active) && (cpuBytes ?? 0) > 0;
  const cpuInverted = Boolean(cpuOffRaw.invertedCapacity ?? cpuOffRaw.inversion_warning);
  const cpuDiagText = asStr(cpuOffRaw.diagText);
  const cpuDiagToneRaw = (
    asStr(cpuOffRaw.diagTone) || (cpuInverted ? 'warn' : cpuOffEnabled ? 'ok' : 'info')
  ).toLowerCase();
  const cpuDiagTone =
    cpuDiagToneRaw === 'ok' || cpuDiagToneRaw === 'warn' || cpuDiagToneRaw === 'warning'
      ? cpuDiagToneRaw
      : 'info';

  const loadBytes = asNum(cpuOffRaw.loadBytes);
  const storeBytes = asNum(cpuOffRaw.storeBytes);
  const loadBps = asNum(cpuOffRaw.loadBps);
  const storeBps = asNum(cpuOffRaw.storeBps);
  const cpuUsagePct = asNum(cpuOffRaw.cpuUsagePct) ?? asNum(cpuOffRaw.usage_pct);
  const cpuUsedBytes =
    asNum(cpuOffRaw.used_bytes) ??
    (cpuBytes !== null && cpuUsagePct !== null ? (cpuBytes * cpuUsagePct) / 100 : null);
  const l1HotMirroredEvictions = asNum(cpuOffRaw.l1HotMirroredEvictions) ?? 0;
  const showCpuOff =
    cpuOffEnabled || cpuInverted || (loadBytes ?? 0) > 0 || (storeBytes ?? 0) > 0;

  // Tier 3: NVMe SSD Persistent KV Cache
  const ssdActive = Boolean(ssdRaw.active);
  const ssdUsedBytes = asNum(ssdRaw.used_bytes) ?? 0;
  const ssdQuotaBytes = asNum(ssdRaw.quota_bytes) ?? 0;
  const ssdUsagePct =
    asNum(ssdRaw.usage_pct) ??
    (ssdQuotaBytes > 0 ? Math.min(100, Math.max(0, (ssdUsedBytes / ssdQuotaBytes) * 100)) : null);
  const ssdRestoreBytes = asNum(ssdRaw.restore_bytes_total) ?? 0;
  const ssdRestoreMibs = asNum(ssdRaw.restore_mib_per_s) ?? 0;
  const ssdHitTokens = asNum(ssdRaw.hit_tokens_total) ?? 0;
  const ssdSkippedQuota = asNum(ssdRaw.skipped_quota_total) ?? 0;
  const ssdD2Timeouts = asNum(ssdRaw.d2_defer_timeouts_total) ?? 0;
  const showSsd = ssdActive || ssdUsedBytes > 0 || ssdQuotaBytes > 0;

  // Cross-DP Sharing pill (rendered ONLY when DP > 1)
  const dpRec = dpSharingRaw && typeof dpSharingRaw === 'object' ? dpSharingRaw : null;
  const dpCount =
    asNum(dpRec?.dpCount) ??
    asNum(rtCfgInfo.dp) ??
    (typeof rtCfgInfo.dp === 'string' ? Number(rtCfgInfo.dp) || 1 : 1);
  const showDpPill = dpCount > 1;
  const dpHealthy = asNum(dpRec?.healthyIslands) ?? dpCount;
  const dpRouted = asNum(dpRec?.routedRequests) ?? 0;
  const dpAffinityHits = asNum(dpRec?.prefixAffinityHits) ?? 0;
  const dpAffinityPct =
    asNum(dpRec?.affinityHitPct) ??
    (dpRouted > 0 ? Math.min(100, Math.max(0, (dpAffinityHits / dpRouted) * 100)) : null);
  const dpSharedL2Tok = asNum(dpRec?.sharedL2CrossIslandTokens) ?? 0;
  const dpP2pTok = asNum(dpRec?.peerP2pTokens) ?? 0;
  const dpP2pActive = Boolean(dpRec?.peerP2pActive) || dpP2pTok > 0;
  const dpRedirects = asNum(dpRec?.overloadRedirects) ?? 0;
  const dpTooltip = [
    `数据并行岛：${Math.round(dpHealthy)} / ${Math.round(dpCount)} 健康`,
    `路由亲和命中：${Math.round(dpAffinityHits)} / ${Math.round(dpRouted)}`,
    `跨岛共享内存命中：${fmtCompactNum(dpSharedL2Tok)} tok`,
    dpP2pActive ? `跨岛 P2P 传输命中：${fmtCompactNum(dpP2pTok)} tok` : '跨岛 P2P：未激活（使用共享主机内存池）',
    dpRedirects > 0 ? `过载重定向：${Math.round(dpRedirects)}` : null,
  ]
    .filter(Boolean)
    .join('\n');

  const hiddenDisabled: string[] = [];
  if (!showCpuOff) hiddenDisabled.push('L2 主机内存缓存');
  if (!showSsd) hiddenDisabled.push('L3 NVMe SSD 缓存');
  if (!specActive) hiddenDisabled.push('投机解码');

  // Tier 1: GPU VRAM KV Cache
  const cacheDtype =
    asStr(kvCapRaw.cacheDtype) ||
    asStr(kvCapRaw.cache_dtype) ||
    asStr(rtCfgInfo.kvCacheDtype) ||
    asStr(rtCfgInfo.kv_cache_dtype);
  const prefixCachingEnabled = asBool(kvCapRaw.prefixCaching);
  const blockSize = asNum(kvCapRaw.blockSize);

  const totalDevCached = asNum(totalsRaw.deviceCachedTokens);
  const totalHostCached = asNum(totalsRaw.hostCachedTokens);
  const useCumCached =
    cachedIsCumulative !== undefined
      ? cachedIsCumulative
      : (devCachedTok === null || devCachedTok === 0) &&
        (hostCachedTok === null || hostCachedTok === 0) &&
        ((totalDevCached ?? 0) > 0 || (totalHostCached ?? 0) > 0);
  const displayDevCached = useCumCached ? (totalDevCached ?? devCachedTok) : devCachedTok;
  const displayHostCached = useCumCached ? (totalHostCached ?? hostCachedTok) : hostCachedTok;
  const showCachedCumTag = useCumCached && (displayDevCached !== null || displayHostCached !== null);

  const prefixHits = asNum(kvCapRaw.prefixHits);
  const prefixQueries = asNum(kvCapRaw.prefixQueries);
  const computedHitPct =
    prefixQueries !== null && prefixQueries > 0 && prefixHits !== null
      ? Math.min(100, Math.max(0, (prefixHits / prefixQueries) * 100))
      : prefixHitPct;

  // Architecture-specific state details (rendered in collapsed <details> ONLY when non-zero;
  // strictly purged of internal code names and fabricated external-prefix counters)
  const stateCap = asNum(l2Raw.capacity);
  const stateUsed = asNum(l2Raw.used);
  const showStateSlots = (stateUsed !== null && stateUsed > 0) || (stateCap !== null && stateCap > 0);
  const stateHit = asNum(l2Raw.hit) ?? 0;
  const statePromote = asNum(l2Raw.promote) ?? 0;
  const stateDemote = asNum(l2Raw.demote) ?? 0;
  const stateEvict = asNum(l2Raw.evict) ?? 0;
  const showStateActivity = stateHit > 0 || statePromote > 0 || stateDemote > 0 || stateEvict > 0;

  const ckptSaves = asNum(kvCapRaw.pool3Saves) ?? 0;
  const ckptRestores = asNum(kvCapRaw.pool3Restores) ?? 0;
  const ckptEvictions = asNum(kvCapRaw.pool3Evictions) ?? 0;
  const showCkptOps = ckptSaves > 0 || ckptRestores > 0 || ckptEvictions > 0;

  const swaRingRaw =
    kvCapRaw.swaRing && typeof kvCapRaw.swaRing === 'object'
      ? (kvCapRaw.swaRing as Record<string, unknown>)
      : null;
  const swaRingBytesPerRank =
    asNum(swaRingRaw?.swaBytesPerRank) ??
    asNum(swaRingRaw?.bytesPerRank) ??
    asNum(swaRingRaw?.bytes_per_rank);
  const swaGlobalBytesPerRank =
    asNum(swaRingRaw?.globalBytesPerRank) ?? asNum(swaRingRaw?.global_bytes_per_rank);
  const swaRingUsed = asNum(swaRingRaw?.used);
  const swaRingCap = asNum(swaRingRaw?.capacity);
  const showSwaRing =
    Boolean(swaRingRaw) &&
    ((swaRingBytesPerRank !== null && swaRingBytesPerRank > 0) ||
      (swaGlobalBytesPerRank !== null && swaGlobalBytesPerRank > 0) ||
      (swaRingCap !== null && swaRingCap > 0) ||
      (swaRingUsed !== null && swaRingUsed > 0));

  const archStateDetails: Array<{ label: string; value: string }> = [];
  if (showCkptOps) {
    archStateDetails.push({
      label: '线性注意力显存检查点 (存/取/逐)',
      value: `${Math.round(ckptSaves)} / ${Math.round(ckptRestores)} / ${Math.round(ckptEvictions)}`,
    });
  }
  if (showStateSlots) {
    archStateDetails.push({
      label: '递归状态主机缓存槽位',
      value: `${stateUsed !== null ? Math.round(stateUsed) : 0} / ${stateCap !== null ? Math.round(stateCap) : '—'}`,
    });
  }
  if (showStateActivity) {
    archStateDetails.push({
      label: '递归状态流转 (命/升/降/逐)',
      value: `${Math.round(stateHit)} / ${Math.round(statePromote)} / ${Math.round(stateDemote)} / ${Math.round(stateEvict)}`,
    });
  }
  if (showSwaRing) {
    const swaText =
      swaRingBytesPerRank !== null && swaRingBytesPerRank > 0
        ? swaGlobalBytesPerRank !== null && swaGlobalBytesPerRank > 0
          ? `${fmtBytes(swaRingBytesPerRank)} / ${fmtBytes(swaGlobalBytesPerRank)} (每卡)`
          : `${fmtBytes(swaRingBytesPerRank)} (每卡)`
        : swaGlobalBytesPerRank !== null && swaGlobalBytesPerRank > 0
          ? `${fmtBytes(swaGlobalBytesPerRank)} (每卡)`
          : `${swaRingUsed ?? 0}/${swaRingCap ?? '—'}`;
    archStateDetails.push({
      label: '滑窗 KV 环形池',
      value: swaText,
    });
  }

  // Token Cumulative Totals & Request Finish Reasons
  const promptTokens = asNum(totalsRaw.promptTokens);
  const genTokens = asNum(totalsRaw.generationTokens);
  const totalTokens =
    asNum(totalsRaw.totalTokens) ??
    (promptTokens !== null || genTokens !== null ? (promptTokens ?? 0) + (genTokens ?? 0) : null);
  const cachedPromptTokens = asNum(totalsRaw.cachedPromptTokens);
  const finishStop = asNum(totalsRaw.requestSuccessStop);
  const finishLength = asNum(totalsRaw.requestSuccessLength);
  const finishAbort = asNum(totalsRaw.requestSuccessAbort);

  const reusePct =
    promptTokens !== null && promptTokens > 0 && cachedPromptTokens !== null
      ? Math.min(100, Math.max(0, (cachedPromptTokens / promptTokens) * 100))
      : null;

  const fmtFinishCount = (v: number | null) =>
    v !== null ? Math.round(v).toLocaleString() : '0';

  const kvPctClamped = kvUsagePct !== null ? Math.min(100, Math.max(0, kvUsagePct)) : 0;
  const kvBarColor =
    kvPctClamped >= 90 ? 'var(--danger)' : kvPctClamped >= 75 ? 'var(--warn)' : undefined;
  const cpuPctClamped = cpuUsagePct !== null ? Math.min(100, Math.max(0, cpuUsagePct)) : 0;
  const ssdPctClamped = ssdUsagePct !== null ? Math.min(100, Math.max(0, ssdUsagePct)) : 0;

  return (
    <section className="cache-strip-section" data-testid="monitor-cache-strip">
      <div className="cache-strip-header">
        <div className="flat-section-title" style={{ marginBottom: 0 }}>
          三级 KV 缓存与累计统计
        </div>
        {hiddenDisabled.length > 0 && (
          <span className="cache-disabled-note">未启用：{hiddenDisabled.join(' · ')}</span>
        )}
      </div>

      {/* Primary 2-Column Symmetric Grid */}
      <div className="cache-primary-grid">
        {/* Tier 1: L1 GPU VRAM KV Cache */}
        <div className="chart-card cache-card" data-testid="cache-card-gpu-kv">
          <div className="chart-card-head" style={{ minHeight: 22, gap: 6, flexWrap: 'wrap' }}>
            <span className="chart-card-title">L1 显存缓存</span>
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 5, flexWrap: 'wrap' }}>
              {cacheDtype && (
                <span className="chip mono" style={{ height: 20, padding: '0 7px' }}>
                  {cacheDtype}
                </span>
              )}
              {prefixCachingEnabled !== null && (
                <span
                  className={`chip ${prefixCachingEnabled ? 'chip-ok' : ''}`}
                  style={{ height: 20, padding: '0 7px' }}
                >
                  {prefixCachingEnabled ? '前缀复用已开' : '前缀复用已关'}
                </span>
              )}
              {showDpPill && (
                <span
                  className={`chip mono tnum ${dpP2pActive ? 'chip-accent' : 'chip-info'}`}
                  data-testid="cache-dp-sharing-pill"
                  style={{ height: 20, padding: '0 7px' }}
                  title={dpTooltip}
                >
                  DP{Math.round(dpCount)} 共享
                  {dpAffinityPct !== null ? ` · 亲和 ${dpAffinityPct.toFixed(0)}%` : ''}
                  {dpP2pActive ? ' · P2P' : ''}
                </span>
              )}
            </div>
          </div>

          <div className="cache-progress-wrap">
            <div className="cache-progress-head">
              <span className="secondary">
                已用 / 总块数
                {usedBlocks !== null && totalBlocks !== null && (
                  <span className="mono tnum" style={{ marginLeft: 6, color: 'var(--text-primary)' }}>
                    {Math.round(usedBlocks).toLocaleString()} / {Math.round(totalBlocks).toLocaleString()} 块
                  </span>
                )}
              </span>
              <span className="mono tnum" style={{ fontWeight: 650, color: 'var(--text-primary)' }}>
                {kvUsagePct !== null ? `${kvUsagePct.toFixed(1)}%` : '—'}
              </span>
            </div>
            <div className="kv-bar-track" style={{ height: 7 }}>
              <div
                className="kv-bar-fill"
                style={{
                  width: `${kvPctClamped}%`,
                  ...(kvBarColor ? { background: kvBarColor } : {}),
                }}
              />
            </div>
          </div>

          <div className="cache-metric-grid">
            <div className="cache-metric-item">
              <span className="label">L1 显存总容量</span>
              <span className="val mono tnum">
                {totalKvTokens !== null ? `${fmtCompactNum(totalKvTokens)} tok` : '—'}
              </span>
            </div>
            <div className="cache-metric-item">
              <span className="label">页块粒度</span>
              <span className="val mono tnum">
                {blockSize !== null ? `${Math.round(blockSize)} tok` : '—'}
              </span>
            </div>
            <div className="cache-metric-item">
              <span className="label">L1 显存命中{showCachedCumTag ? ' (累计)' : ''}</span>
              <span className="val mono tnum">
                {displayDevCached !== null ? `${fmtCompactNum(displayDevCached)} tok` : '—'}
              </span>
            </div>
            <div className="cache-metric-item">
              <span className="label">L2 内存命中{showCachedCumTag ? ' (累计)' : ''}</span>
              <span className="val mono tnum">
                {displayHostCached !== null ? `${fmtCompactNum(displayHostCached)} tok` : '—'}
              </span>
            </div>
          </div>

          <div className="cache-prefix-row">
            <span className="secondary">前缀命中 / 查询</span>
            <span
              className="mono tnum"
              style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontWeight: 500 }}
            >
              <span>
                {prefixHits !== null || prefixQueries !== null
                  ? `${fmtCompactNum(prefixHits)} / ${fmtCompactNum(prefixQueries)}`
                  : '—'}
              </span>
              {computedHitPct !== null && (
                <span className="chip chip-ok mono tnum" style={{ height: 20, padding: '0 6px' }}>
                  {computedHitPct.toFixed(1)}%
                </span>
              )}
            </span>
          </div>

          {archStateDetails.length > 0 && (
            <details className="cache-adv-details">
              <summary>架构状态缓存</summary>
              <div className="cache-adv-body">
                {archStateDetails.map((item) => (
                  <div key={item.label} className="cache-adv-row">
                    <span className="secondary">{item.label}</span>
                    <span className="mono tnum">{item.value}</span>
                  </div>
                ))}
              </div>
            </details>
          )}
        </div>

        {/* Token Cumulative Totals & Finish Reasons */}
        <div className="chart-card cache-card" data-testid="cache-card-tokens">
          <div className="chart-card-head" style={{ minHeight: 22 }}>
            <span className="chart-card-title">Token 累计与请求结束</span>
            {reusePct !== null && (
              <span className="chip chip-accent mono tnum" style={{ height: 20, padding: '0 7px' }}>
                输入复用 {reusePct.toFixed(1)}%
              </span>
            )}
          </div>

          <div className="token-stat-grid">
            <div className="token-stat-tile">
              <span className="token-stat-label">总计 Token</span>
              <strong className="token-stat-val">{fmtCompactNum(totalTokens)}</strong>
            </div>
            <div className="token-stat-tile">
              <span className="token-stat-label">输入 Token</span>
              <strong className="token-stat-val">{fmtCompactNum(promptTokens)}</strong>
            </div>
            <div className="token-stat-tile">
              <span className="token-stat-label">输出 Token</span>
              <strong className="token-stat-val">{fmtCompactNum(genTokens)}</strong>
            </div>
            <div className="token-stat-tile">
              <span className="token-stat-label">缓存复用输入</span>
              <strong
                className="token-stat-val"
                style={(cachedPromptTokens ?? 0) > 0 ? { color: 'var(--ok)' } : undefined}
              >
                {fmtCompactNum(cachedPromptTokens)}
              </strong>
            </div>
          </div>

          <div className="finish-reason-bar">
            <span className={`finish-pill${(finishStop ?? 0) > 0 ? ' ok' : ''}`}>
              <span className="finish-dot" aria-hidden="true" />
              正常结束 <strong className="mono tnum">{fmtFinishCount(finishStop)}</strong>
            </span>
            <span className={`finish-pill${(finishLength ?? 0) > 0 ? ' warn' : ''}`}>
              <span className="finish-dot" aria-hidden="true" />
              长度截断 <strong className="mono tnum">{fmtFinishCount(finishLength)}</strong>
            </span>
            <span className={`finish-pill${(finishAbort ?? 0) > 0 ? ' danger' : ''}`}>
              <span className="finish-dot" aria-hidden="true" />
              请求中断 <strong className="mono tnum">{fmtFinishCount(finishAbort)}</strong>
            </span>
          </div>
        </div>
      </div>

      {/* Optional Tier 2 (L2 Host RAM) & Tier 3 (L3 NVMe SSD) Row — hidden when disabled */}
      {(showCpuOff || showSsd) && (
        <div className={`cache-tier-grid${showCpuOff && showSsd ? '' : ' single'}`}>
          {showCpuOff && (
            <div className="chart-card cache-card" data-testid="cache-card-cpu-offload">
              <div className="chart-card-head" style={{ minHeight: 22 }}>
                <span className="chart-card-title">L2 主机内存缓存</span>
                <div style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <span className="chip" style={{ height: 20, padding: '0 7px' }}>
                    {showDpPill ? `共享主机池 (DP×${Math.round(dpCount)})` : '锁页主机池'}
                  </span>
                  <span
                    className={`chip ${cpuOffEnabled ? (cpuInverted ? 'chip-warn' : 'chip-ok') : ''}`}
                    style={{ height: 20, padding: '0 7px' }}
                  >
                    {cpuInverted ? '容量倒挂告警' : '已启用'}
                  </span>
                </div>
              </div>

              <div className="cache-progress-wrap">
                <div className="cache-progress-head">
                  <span className="secondary">
                    实时驻留 / 配额
                    {cpuTokens !== null && cpuTokens > 0 && (
                      <span className="mono tnum" style={{ marginLeft: 6, color: 'var(--text-primary)' }}>
                        {fmtCompactNum(cpuTokens)} tok
                      </span>
                    )}
                  </span>
                  <span className="mono tnum" style={{ fontWeight: 600 }}>
                    {cpuUsagePct !== null ? `${cpuUsagePct.toFixed(1)}%` : '0.0%'} ·{' '}
                    {fmtBytes(cpuUsedBytes ?? 0)} / {fmtBytes(cpuBytes)}
                  </span>
                </div>
                <div className="kv-bar-track" style={{ height: 7 }}>
                  <div className="kv-bar-fill" style={{ width: `${cpuPctClamped}%` }} />
                </div>
              </div>

              {cpuDiagText && (
                <div
                  className={`diag-banner ${diagBannerToneClass(cpuDiagTone)}`}
                  style={{ padding: '7px 11px' }}
                >
                  {cpuDiagTone === 'warn' || cpuDiagTone === 'warning' ? (
                    <AlertTriangle size={13} style={{ flexShrink: 0, marginTop: 1 }} />
                  ) : cpuDiagTone === 'ok' ? (
                    <CheckCircle2 size={13} style={{ flexShrink: 0, marginTop: 1 }} />
                  ) : (
                    <Info size={13} style={{ flexShrink: 0, marginTop: 1 }} />
                  )}
                  <span>{cpuDiagText}</span>
                </div>
              )}

              <div className="cache-metric-grid">
                <div className="cache-metric-item">
                  <span className="label">L2 恢复 (内存→显存)</span>
                  <span className="val mono tnum">
                    {fmtBytes(loadBytes)} · {fmtBps(loadBps)}
                  </span>
                </div>
                <div className="cache-metric-item">
                  <span className="label">L2 写入 (显存→内存)</span>
                  <span className="val mono tnum">
                    {fmtBytes(storeBytes)} · {fmtBps(storeBps)}
                  </span>
                </div>
                <div className="cache-metric-item">
                  <span className="label">
                    {l1HotMirroredEvictions > 0 ? '零拷贝镜像淘汰' : 'L2 命中词元'}
                  </span>
                  <span className="val mono tnum">
                    {l1HotMirroredEvictions > 0
                      ? `${Math.round(l1HotMirroredEvictions).toLocaleString()} 块`
                      : `${fmtCompactNum(asNum(cpuOffRaw.hostHits) ?? displayHostCached ?? 0)} tok`}
                  </span>
                </div>
                <div className="cache-metric-item">
                  <span className="label">分配失败 / 逐出块数</span>
                  <span className="val mono tnum">
                    {Math.round(asNum(cpuOffRaw.allocFailures) ?? 0).toLocaleString()} /{' '}
                    {Math.round(asNum(cpuOffRaw.evictions) ?? 0).toLocaleString()}
                  </span>
                </div>
              </div>
            </div>
          )}

          {showSsd && (
            <div className="chart-card cache-card" data-testid="cache-card-ssd">
              <div className="chart-card-head" style={{ minHeight: 22 }}>
                <span className="chart-card-title">L3 NVMe SSD 缓存</span>
                <span className="chip chip-ok" style={{ height: 20, padding: '0 7px' }}>
                  已启用
                </span>
              </div>

              <div className="cache-progress-wrap">
                <div className="cache-progress-head">
                  <span className="secondary">磁盘配额占用</span>
                  <span className="mono tnum" style={{ fontWeight: 600 }}>
                    {ssdUsagePct !== null ? `${ssdUsagePct.toFixed(1)}%` : '—'} ·{' '}
                    {fmtBytes(ssdUsedBytes)} / {fmtBytes(ssdQuotaBytes)}
                  </span>
                </div>
                <div className="kv-bar-track" style={{ height: 7 }}>
                  <div className="kv-bar-fill" style={{ width: `${ssdPctClamped}%` }} />
                </div>
              </div>

              <div className="cache-metric-grid">
                <div className="cache-metric-item">
                  <span className="label">回载吞吐</span>
                  <span className="val mono tnum">{ssdRestoreMibs.toFixed(1)} MiB/s</span>
                </div>
                <div className="cache-metric-item">
                  <span className="label">累计回载</span>
                  <span className="val mono tnum">{fmtBytes(ssdRestoreBytes)}</span>
                </div>
                <div className="cache-metric-item">
                  <span className="label">命中 Token</span>
                  <span className="val mono tnum">{fmtCompactNum(ssdHitTokens)}</span>
                </div>
                <div className="cache-metric-item">
                  <span className="label">配额跳过 / 回载超时</span>
                  <span className="val mono tnum">
                    {Math.round(ssdSkippedQuota).toLocaleString()} /{' '}
                    {Math.round(ssdD2Timeouts).toLocaleString()}
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
};

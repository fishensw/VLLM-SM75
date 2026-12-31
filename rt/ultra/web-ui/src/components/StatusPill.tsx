import React, { useEffect, useRef, useState } from 'react';
import { Clock } from 'lucide-react';
import { useApp } from '../state/AppContext';
import {
  formatSeconds,
  isTransitionActive,
  loadSourceLabel,
  stageLabel,
  useStopwatch,
} from '../state/useStopwatch';

function fmtMs(ms: number | undefined): string {
  if (!ms || ms <= 0) return '—';
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
}

export const StatusPill: React.FC = () => {
  const { runtime, serverOffsetMs, setRoute } = useApp();
  const [open, setOpen] = useState(false);
  const anchorRef = useRef<HTMLDivElement>(null);

  const transition = runtime?.transition ?? null;
  const active = isTransitionActive(runtime?.phase, Boolean(transition));
  const startedAtMs = transition?.startedAtMs ?? runtime?.launch?.startedAtMs ?? null;
  const elapsedMs = useStopwatch(active, startedAtMs, serverOffsetMs);

  const phase = runtime?.phase ?? 'stopped';
  const summary = runtime?.lastLoadSummary ?? null;

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      if (anchorRef.current && !anchorRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', onDoc);
    return () => document.removeEventListener('mousedown', onDoc);
  }, [open]);

  if (active) {
    const curStage = transition?.currentStage || phase;
    const verb = transition?.fromProfileId ? '切换中' : '加载中';
    return (
      <div className="popover-anchor" ref={anchorRef}>
        <button
          type="button"
          className="status-pill loading tnum"
          data-testid="runtime-status-pill"
          onClick={() => setRoute('models')}
          title={transition?.toProfileName || '模型加载中'}
        >
          <span className="status-dot loading" />
          <span>
            {verb} {formatSeconds(elapsedMs)} · {stageLabel(curStage)}
          </span>
        </button>
      </div>
    );
  }

  if (phase === 'failed') {
    return (
      <div className="popover-anchor" ref={anchorRef}>
        <button
          type="button"
          className="status-pill failed"
          data-testid="runtime-status-pill"
          onClick={() => setOpen((v) => !v)}
          title={runtime?.error || '引擎启动失败'}
        >
          <span className="status-dot failed" />
          <span className="ellipsis">启动失败</span>
        </button>
        {open && (
          <div className="popover-panel align-left pos-below" style={{ minWidth: 280 }}>
            <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 4, color: 'var(--danger)' }}>
              引擎异常
            </div>
            <div style={{ fontSize: 12, color: 'var(--text-secondary)', wordBreak: 'break-word' }}>
              {runtime?.error || '请查看性能监控诊断抽屉中的实时日志。'}
            </div>
          </div>
        )}
      </div>
    );
  }

  if (phase === 'ready') {
    const modelLabel = runtime?.servedModelName || runtime?.runningProfile?.name || '就绪';
    return (
      <div className="popover-anchor" ref={anchorRef}>
        <button
          type="button"
          className="status-pill ready tnum"
          data-testid="runtime-status-pill"
          onClick={() => setOpen((v) => !v)}
          onMouseEnter={() => {
            if (summary) setOpen(true);
          }}
          onMouseLeave={() => setOpen(false)}
        >
          <span className="status-dot ready" />
          <span className="ellipsis" style={{ maxWidth: 160 }}>
            {modelLabel}
          </span>
          {summary && summary.total_load_ms > 0 && (
            <>
              <span className="gpu-strip-sep" />
              <Clock size={11} className="muted" />
              <span className="muted">
                上次加载 {formatSeconds(summary.total_load_ms)}
              </span>
            </>
          )}
        </button>
        {open && summary && (
          <div
            className="popover-panel align-left pos-below tnum"
            data-testid="load-summary-popover"
            style={{ minWidth: 256 }}
          >
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                marginBottom: 6,
                paddingBottom: 6,
                borderBottom: '1px solid var(--border-hairline)',
                fontSize: 12,
              }}
            >
              <strong style={{ fontWeight: 600 }}>{summary.profile_name}</strong>
              <span className="chip chip-accent">{loadSourceLabel(summary.load_source)}</span>
            </div>
            <div className="breakdown-row">
              <span>停旧</span>
              <span className="mono">{fmtMs(summary.stop_old_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>PLE</span>
              <span className="mono">{fmtMs(summary.ple_ram_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>权重 IO</span>
              <span className="mono">{fmtMs(summary.pack_or_io_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>H2D 量化</span>
              <span className="mono">{fmtMs(summary.h2d_quant_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>KV 分配</span>
              <span className="mono">{fmtMs(summary.kv_alloc_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>Graph 预热</span>
              <span className="mono">{fmtMs(summary.cudagraph_warmup_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>视觉</span>
              <span className="mono">{fmtMs(summary.vision_load_ms)}</span>
            </div>
            <div className="breakdown-row total">
              <span>总计</span>
              <span className="mono">{fmtMs(summary.total_load_ms)}</span>
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="popover-anchor" ref={anchorRef}>
      <button
        type="button"
        className="status-pill tnum"
        data-testid="runtime-status-pill"
        onClick={() => setRoute('models')}
      >
        <span className="status-dot" />
        <span>未运行</span>
        {summary && summary.total_load_ms > 0 && (
          <>
            <span className="gpu-strip-sep" />
            <span className="muted">上次加载 {formatSeconds(summary.total_load_ms)}</span>
          </>
        )}
      </button>
    </div>
  );
};

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, ExternalLink, Info, RefreshCw, RotateCw } from 'lucide-react';
import { api } from '../api/client';
import type { SpeedTestAppStatus, ThemeMode } from '../api/types';
import { useApp } from '../state/AppContext';

declare global {
  interface Window {
    __sm75InitializeFrameAppearance?: (frame: HTMLIFrameElement) => void;
  }
}

const DEFAULT_APP_URL = '/bench-app/speedtest/';
const DEFAULT_LEADERBOARD_URL =
  'https://gengchaogit.github.io/llm_speedtest/LLM_Speed_Test_v3_Leaderboard.html';
const THEME_STYLE_ID = 'sm75-speedtest-theme';

interface FramePalette {
  bg: string;
  surface: string;
  elevated: string;
  field: string;
  field2: string;
  field3: string;
  track: string;
  active: string;
  line: string;
  lineStrong: string;
  ink: string;
  muted: string;
  blue: string;
  onBlue: string;
  link: string;
  green: string;
  amber: string;
  danger: string;
  chipOkBg: string;
  chipWarnBg: string;
  chipErrBg: string;
  backdrop: string;
}

const PALETTES: Record<ThemeMode, FramePalette> = {
  dark: {
    bg: '#0b0e14',
    surface: '#0f131a',
    elevated: '#161b24',
    field: '#0b0f16',
    field2: '#131924',
    field3: '#1b2330',
    track: '#202938',
    active: '#1c2f4a',
    line: 'rgba(255, 255, 255, 0.11)',
    lineStrong: 'rgba(255, 255, 255, 0.18)',
    ink: '#eef2f7',
    muted: '#9aa4b2',
    blue: '#3b82f6',
    onBlue: '#ffffff',
    link: '#7cb3ff',
    green: '#34d399',
    amber: '#fbbf24',
    danger: '#f87171',
    chipOkBg: 'rgba(52, 211, 153, 0.14)',
    chipWarnBg: 'rgba(251, 191, 36, 0.14)',
    chipErrBg: 'rgba(248, 113, 113, 0.14)',
    backdrop: 'rgba(5, 8, 14, 0.72)',
  },
  light: {
    bg: '#f6f8fa',
    surface: '#ffffff',
    elevated: '#f8fafc',
    field: '#ffffff',
    field2: '#f3f6fa',
    field3: '#eaeff5',
    track: '#dde3ec',
    active: '#e7f0ff',
    line: 'rgba(15, 23, 42, 0.12)',
    lineStrong: 'rgba(15, 23, 42, 0.2)',
    ink: '#0f172a',
    muted: '#475569',
    blue: '#2563eb',
    onBlue: '#ffffff',
    link: '#1d4ed8',
    green: '#047857',
    amber: '#b45309',
    danger: '#b91c1c',
    chipOkBg: 'rgba(4, 120, 87, 0.1)',
    chipWarnBg: 'rgba(180, 83, 9, 0.1)',
    chipErrBg: 'rgba(185, 28, 28, 0.1)',
    backdrop: 'rgba(15, 23, 42, 0.36)',
  },
};

function buildSpeedTestFrameCss(theme: ThemeMode, fontPx: number): string {
  const p = PALETTES[theme] || PALETTES.dark;
  const scale = Number.isFinite(fontPx) && fontPx > 0 ? Math.max(0.75, Math.min(1.5, fontPx / 14)) : 1;
  const vars = [
    `color-scheme:${theme}`,
    `--ui-fs:${scale}`,
    `--sm75-bg:${p.bg}`,
    `--sm75-surface:${p.surface}`,
    `--sm75-elevated:${p.elevated}`,
    `--sm75-field:${p.field}`,
    `--sm75-field2:${p.field2}`,
    `--sm75-field3:${p.field3}`,
    `--sm75-track:${p.track}`,
    `--sm75-active:${p.active}`,
    `--sm75-line:${p.line}`,
    `--sm75-line-strong:${p.lineStrong}`,
    `--sm75-ink:${p.ink}`,
    `--sm75-muted:${p.muted}`,
    `--sm75-blue:${p.blue}`,
    `--sm75-on-blue:${p.onBlue}`,
    `--sm75-link:${p.link}`,
    `--sm75-green:${p.green}`,
    `--sm75-amber:${p.amber}`,
    `--sm75-danger:${p.danger}`,
  ].join(';');

  const common = `
:root,:root[data-sm75-theme="${theme}"]{${vars}}
*,*::before,*::after{box-sizing:border-box}
html{background:var(--sm75-bg)!important;color:var(--sm75-ink)!important;font-size:calc(16px * var(--ui-fs, 1))}
body{background:var(--sm75-bg)!important;color:var(--sm75-ink)!important;font-size:calc(14px * var(--ui-fs, 1));margin:0;padding:12px 14px;overflow-x:auto}
.container{max-width:100%!important;overflow:visible!important}
.header,.top-bar,.toolbar,.header-actions,.header-buttons,.action-buttons,.button-group,.btn-group,.controls,.control-buttons,.config-header,.section-header{
  display:flex;flex-wrap:wrap!important;align-items:center;gap:8px;max-width:100%!important;overflow:visible!important
}
button,.btn,.btn-primary,.btn-secondary,.history-btn,.history-btn-secondary{
  max-width:100%;white-space:nowrap;flex-shrink:0
}
.container,.card,.panel,.config-section,.chart-container,.tab-content,.section,.config-card,#userCodeWidget,#chartContainer,#comparisonChartContainer,table{
  border-color:var(--sm75-line)!important
}
`;

  if (theme === 'light') {
    return `${common}
a{color:var(--sm75-link)}
.container,.card,.panel,.config-section,.chart-container,.section,.config-card,#chartContainer,#comparisonChartContainer{
  background:var(--sm75-surface)!important;color:var(--sm75-ink)!important;border-color:var(--sm75-line)!important
}
input,select,textarea{
  background:var(--sm75-field);color:var(--sm75-ink);border-color:var(--sm75-line-strong)
}
.progress-container{background:var(--sm75-track)!important}
`;
  }

  return `${common}
.container,.card,.panel,.config-section,.chart-container,.tab-content,.section,.config-card,#userCodeWidget,#chartContainer,#comparisonChartContainer,.question-card,table{
  background:var(--sm75-surface)!important;color:var(--sm75-ink)!important;border-color:var(--sm75-line)!important;box-shadow:none!important
}
.api-description,.history-content,.history-modal-content,.modal-content,.batch-upload-content,.result-section,.comparison-section,.notes-panel,.detail-dialog,.detail-section,.history-record,.concurrent-stats,.log-section,.result-table-container,.api-call-body,.upload-modal-content,#uploadModal .modal-content,#shareModal .modal-content{
  background:var(--sm75-field2)!important;color:var(--sm75-ink)!important;border-color:var(--sm75-line-strong)!important
}
.history-modal,.modal,.detail-modal,.upload-modal,#uploadModal,#shareModal,#historyModal{
  background-color:${p.backdrop}!important
}
.history-modal-header,.detail-header,.modal-header{
  background:var(--sm75-field3)!important;color:var(--sm75-ink)!important;border-bottom-color:var(--sm75-line)!important
}
.modal-footer,.history-modal-footer,.detail-footer{
  background:var(--sm75-field3)!important;border-top-color:var(--sm75-line)!important
}
.detail-field-value,.detail-content-block,.detail-concurrent-item,.summary-card,.stat-card,.metric-card,.info-box{
  background:var(--sm75-surface)!important;color:var(--sm75-ink)!important;border-color:var(--sm75-line)!important
}
h1,h2,h3,h4,h5,label,legend,p,summary,.section-title,.detail-section-title,.detail-field-label,.detail-block-label,.detail-subsection-title,.detail-concurrent-item-title,.history-record-time,.history-record-info,.history-modal-close,.modal-title,.close,.close-btn,#userCodeWidget *{
  color:var(--sm75-ink)!important
}
.notes,.help-text,.hint,.subtitle,.form-text,.model-suggest-status,#selectedCount,.log-time,.history-empty,.muted,small{
  color:var(--sm75-muted)!important
}
.api-description h3,.concurrent-stats h3,.log-info,.log-line.info,a{
  color:var(--sm75-link)!important
}
.log-success,.log-line.success,.concurrent-stats .stat-value,#results .success{
  color:var(--sm75-green)!important
}
.log-warning,.log-line.warning{
  color:var(--sm75-amber)!important
}
.log-danger,.log-line.danger,#results .error{
  color:var(--sm75-danger)!important
}
input:not([type="checkbox"]):not([type="radio"]):not([type="range"]):not([type="color"]),select,textarea{
  background:var(--sm75-field)!important;color:var(--sm75-ink)!important;border-color:var(--sm75-line-strong)!important
}
input::placeholder,textarea::placeholder{
  color:var(--sm75-muted)!important;opacity:0.85
}
.api-option,.btn-secondary,.history-btn-secondary,.history-btn-back{
  background:var(--sm75-field3)!important;color:var(--sm75-ink)!important;border-color:var(--sm75-line-strong)!important
}
.api-option:hover:not(.active),.btn-secondary:hover:not(:disabled),.history-btn-secondary:hover:not(:disabled),.history-btn-back:hover:not(:disabled){
  background:var(--sm75-active)!important
}
.api-option.active{
  background:var(--sm75-blue)!important;color:var(--sm75-on-blue)!important;border-color:var(--sm75-blue)!important
}
#results th,.result-table th,table thead th{
  background:var(--sm75-field3)!important;color:var(--sm75-ink)!important;border-color:var(--sm75-line)!important
}
#results td,.result-table td,table tbody td,.log-line{
  color:var(--sm75-ink)!important;border-color:var(--sm75-line)!important
}
#results tr:nth-child(even),table tbody tr:nth-child(even){
  background:var(--sm75-field2)!important
}
.status-pending,.status-skipped{
  background:var(--sm75-field3)!important;color:var(--sm75-muted)!important
}
.progress-container{
  background:var(--sm75-track)!important;border-color:var(--sm75-line)!important
}
.container > div[style*="background: #fffbf0"],[data-sm75-benchmark-notice]{
  background:${p.chipWarnBg}!important;color:var(--sm75-amber)!important;border-color:var(--sm75-amber)!important
}
.alert-warning,.warning-box{
  background:${p.chipWarnBg}!important;color:var(--sm75-amber)!important;border-color:var(--sm75-amber)!important
}
.alert-success,.success-box{
  background:${p.chipOkBg}!important;color:var(--sm75-green)!important;border-color:var(--sm75-green)!important
}
.alert-danger,.alert-error,.error-box{
  background:${p.chipErrBg}!important;color:var(--sm75-danger)!important;border-color:var(--sm75-danger)!important
}
::-webkit-scrollbar{width:9px;height:9px}
::-webkit-scrollbar-track{background:var(--sm75-bg)}
::-webkit-scrollbar-thumb{background:rgba(255,255,255,0.18);border-radius:6px}
::-webkit-scrollbar-thumb:hover{background:rgba(255,255,255,0.28)}
`;
}

function syncChartJsTheme(win: Window, theme: ThemeMode, fontPx: number): void {
  const chartLib = (win as Window & {
    Chart?: {
      defaults?: {
        color?: string;
        borderColor?: string;
        font?: { size?: number };
      };
      instances?: Record<
        string,
        {
          options?: {
            scales?: Record<
              string,
              {
                ticks?: { color?: string; font?: { size?: number } };
                grid?: { color?: string };
                title?: { color?: string };
              }
            >;
            plugins?: {
              legend?: { labels?: { color?: string } };
              title?: { color?: string };
            };
          };
          update?: (mode?: string) => void;
        }
      >;
    };
  }).Chart;
  if (!chartLib?.defaults) return;
  const p = PALETTES[theme] || PALETTES.dark;
  const baseFont = Math.max(10, Math.round(12 * (fontPx / 14)));
  chartLib.defaults.color = p.muted;
  chartLib.defaults.borderColor = p.line;
  if (chartLib.defaults.font) chartLib.defaults.font.size = baseFont;
  for (const instance of Object.values(chartLib.instances || {})) {
    const opts = instance?.options;
    if (opts?.scales) {
      for (const axis of Object.values(opts.scales)) {
        if (axis?.ticks) axis.ticks.color = p.muted;
        if (axis?.grid) axis.grid.color = p.line;
        if (axis?.title) axis.title.color = p.ink;
      }
    }
    if (opts?.plugins?.legend?.labels) opts.plugins.legend.labels.color = p.ink;
    if (opts?.plugins?.title) opts.plugins.title.color = p.ink;
    instance?.update?.('none');
  }
}

function appendCacheBuster(url: string, key: number): string {
  if (key <= 0) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}_r=${key}`;
}

export const SpeedTestPanel: React.FC = () => {
  const { theme, fontPx, runtime, route, testingTab, toast } = useApp();
  const [status, setStatus] = useState<SpeedTestAppStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [restarting, setRestarting] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);
  const [runState, setRunState] = useState<{ running: boolean; completed: number; total: number }>({
    running: false,
    completed: 0,
    total: 0,
  });

  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const mountedRef = useRef(true);
  const appearanceRef = useRef<{ theme: ThemeMode; fontPx: number }>({ theme, fontPx });
  appearanceRef.current = { theme, fontPx };
  const isVisible = route === 'testing' && testingTab === 'speedtest';
  const wasVisibleRef = useRef(isVisible);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const applyFrameAppearance = useCallback((frame: HTMLIFrameElement | null) => {
    if (!frame) return;
    const { theme: activeTheme, fontPx: activeFontPx } = appearanceRef.current;
    let styledDirectly = false;
    try {
      const doc = frame.contentDocument;
      if (doc?.documentElement) {
        doc.querySelectorAll('style[data-sm75-frame-theme]').forEach((n) => n.remove());
        doc.documentElement.setAttribute('data-sm75-theme', activeTheme);
        doc.documentElement.setAttribute('data-sm75-benchmark', 'speedtest');
        if (doc.body) {
          doc.body.setAttribute('data-sm75-benchmark', 'speedtest');
        }
        let styleEl = doc.getElementById(THEME_STYLE_ID) as HTMLStyleElement | null;
        if (!styleEl) {
          styleEl = doc.createElement('style');
          styleEl.id = THEME_STYLE_ID;
          styleEl.setAttribute('data-sm75-theme', '1');
        }
        const css = buildSpeedTestFrameCss(activeTheme, activeFontPx);
        if (styleEl.textContent !== css) {
          styleEl.textContent = css;
        }
        (doc.head || doc.documentElement).appendChild(styleEl);
        styledDirectly = true;
      }
    } catch {
      // Document inaccessible; fall back to postMessage sync below
    }
    if (!frame.contentWindow) return;
    if (styledDirectly) {
      try {
        syncChartJsTheme(frame.contentWindow, activeTheme, activeFontPx);
      } catch {
        // Chart.js may not be loaded yet
      }
    } else {
      try {
        frame.contentWindow.postMessage(
          { type: 'sm75:theme-sync', theme: activeTheme, fontPx: activeFontPx },
          window.location.origin,
        );
      } catch {
        // Ignore transient frame messaging errors before commit
      }
    }
  }, []);

  // Register synchronous appearance hook invoked by frame-appearance.js inside iframe
  useEffect(() => {
    const hook = (frame: HTMLIFrameElement) => {
      if (
        frame &&
        frame !== iframeRef.current &&
        frame.getAttribute('data-testid') !== 'speedtest-iframe'
      ) {
        return;
      }
      applyFrameAppearance(frame);
    };
    window.__sm75InitializeFrameAppearance = hook;
    return () => {
      if (window.__sm75InitializeFrameAppearance === hook) {
        delete window.__sm75InitializeFrameAppearance;
      }
    };
  }, [applyFrameAppearance]);

  // Re-apply theme & font size whenever AppContext changes
  useEffect(() => {
    applyFrameAppearance(iframeRef.current);
  }, [theme, fontPx, applyFrameAppearance]);

  // Listen for same-origin live sweep progress state from speedtest-history-bridge.js
  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      if (event.origin !== window.location.origin) return;
      if (iframeRef.current?.contentWindow && event.source !== iframeRef.current.contentWindow) {
        return;
      }
      const data = event.data as {
        type?: unknown;
        running?: unknown;
        completed?: unknown;
        total?: unknown;
      } | null;
      if (!data || typeof data !== 'object' || data.type !== 'sm75:speedtest-state') return;
      setRunState({
        running: Boolean(data.running),
        completed: Number.isFinite(Number(data.completed))
          ? Math.max(0, Math.floor(Number(data.completed)))
          : 0,
        total: Number.isFinite(Number(data.total))
          ? Math.max(0, Math.floor(Number(data.total)))
          : 0,
      });
    };
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, []);

  // Repaint Chart.js canvases & sync theme when switching back to the SpeedTest tab
  useEffect(() => {
    const becameVisible = isVisible && !wasVisibleRef.current;
    wasVisibleRef.current = isVisible;
    if (!becameVisible) return;
    const frame = iframeRef.current;
    if (!frame) return;
    const rafId = window.requestAnimationFrame(() => {
      const { theme: activeTheme, fontPx: activeFontPx } = appearanceRef.current;
      applyFrameAppearance(frame);
      const win = frame.contentWindow;
      if (!win) return;
      try {
        win.dispatchEvent(new Event('resize'));
      } catch {
        // Frame may not be ready yet
      }
      try {
        win.postMessage(
          { type: 'sm75:theme-sync', theme: activeTheme, fontPx: activeFontPx },
          window.location.origin,
        );
      } catch {
        // Ignore transient frame messaging errors
      }
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [isVisible, applyFrameAppearance]);

  const fetchStatus = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const next = await api.getSpeedTestAppStatus();
      setStatus(next);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : '无法获取 LLM SpeedTest 服务状态');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchStatus();
  }, [fetchStatus]);

  const handleReloadIframe = useCallback(() => {
    if (
      runState.running &&
      !window.confirm('测速正在运行中，重载页面会中断当前进度，确定继续？')
    ) {
      return;
    }
    setRunState({ running: false, completed: 0, total: 0 });
    setReloadKey((k) => k + 1);
  }, [runState.running]);

  const handleRestartBackend = useCallback(async () => {
    if (
      runState.running &&
      !window.confirm('测速正在运行中，重启测速后端会中断当前测试，确定继续？')
    ) {
      return;
    }
    setRestarting(true);
    try {
      const next = await api.restartSpeedTestApp();
      setStatus(next);
      setLoadError(null);
      setRunState({ running: false, completed: 0, total: 0 });
      setReloadKey((k) => k + 1);
      toast('已重启 LLM SpeedTest 测速后端', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '重启测速后端失败', 'error');
    } finally {
      setRestarting(false);
    }
  }, [runState.running, toast]);

  const leaderboardUrl = status?.leaderboardUrl || DEFAULT_LEADERBOARD_URL;
  const iframeSrc = useMemo(
    () => appendCacheBuster(status?.url || DEFAULT_APP_URL, reloadKey),
    [status?.url, reloadKey],
  );
  const activeModelLabel = status?.activeModel || runtime?.servedModelName || '未加载模型';
  const versionLabel = status?.version || 'v3.5';

  const statusColor = loading
    ? 'var(--warn)'
    : !status?.installed || loadError
      ? 'var(--danger)'
      : status.running
        ? 'var(--ok)'
        : 'var(--warn)';
  const statusTitle = loading
    ? '正在检测测速服务状态…'
    : loadError
      ? `状态异常：${loadError}`
      : !status?.installed
        ? '组件未部署'
        : status.running
          ? '测速后端运行中'
          : '测速后端待机 / 未启动';

  const hostStyle: React.CSSProperties = {
    display: 'flex',
    flexDirection: 'column',
    flex: 1,
    minHeight: 0,
    width: '100%',
    height: '100%',
    overflow: 'hidden',
    background: 'var(--bg-canvas)',
  };

  const toolbarStyle: React.CSSProperties = {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
    rowGap: 6,
    minHeight: 38,
    padding: '6px 12px',
    flexWrap: 'wrap',
    borderBottom: '1px solid var(--border-hairline)',
    background: 'var(--bg-surface)',
    flexShrink: 0,
    overflow: 'visible',
  };

  const iframeStyle: React.CSSProperties = {
    flex: 1,
    minHeight: 0,
    width: '100%',
    height: '100%',
    border: 0,
    display: 'block',
    background: theme === 'dark' ? '#0b0e14' : '#f6f8fa',
  };

  return (
    <div className="speedtest-host" data-testid="speedtest-panel" style={hostStyle}>
      <div className="speedtest-toolbar" data-testid="speedtest-toolbar" style={toolbarStyle}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0, flex: '1 1 auto' }}>
          <span
            title={statusTitle}
            aria-label={statusTitle}
            style={{
              width: 7,
              height: 7,
              borderRadius: '50%',
              background: statusColor,
              flexShrink: 0,
            }}
          />
          <span
            style={{
              fontSize: 'var(--text-sm)',
              fontWeight: 600,
              color: 'var(--text-primary)',
              whiteSpace: 'nowrap',
            }}
          >
            LLM SpeedTest {versionLabel}
          </span>
          <span
            className="chip mono ellipsis"
            title={activeModelLabel}
            style={{ maxWidth: 260, height: 22, padding: '0 8px' }}
          >
            {activeModelLabel}
          </span>
          {runState.running && (
            <span
              className="chip chip-accent tnum"
              data-testid="speedtest-running-badge"
              title="后台 WebSocket 测速持续进行中，切换标签页或左侧导航不会中断"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                height: 22,
                padding: '0 8px',
                whiteSpace: 'nowrap',
              }}
            >
              <span className="status-dot loading" style={{ width: 6, height: 6 }} />
              <span>
                测速运行中（切换页面不会中断）
                {runState.total > 0 ? ` ${runState.completed}/${runState.total}` : ''}
              </span>
            </span>
          )}
          <span
            className="chip muted"
            data-testid="speedtest-dflash-note"
            title="SpeedTest 默认采用随机词+高温提示（极端高熵场景），投机解码接受率通常低于真实编程/长文任务，属正常现象"
            aria-label="SpeedTest 默认采用随机词+高温提示（极端高熵场景），投机解码接受率通常低于真实编程/长文任务，属正常现象"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              height: 22,
              padding: '0 7px',
              cursor: 'help',
              whiteSpace: 'nowrap',
              fontSize: 'var(--text-xs)',
            }}
          >
            <Info size={12} />
            <span>测速说明</span>
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', maxWidth: '100%' }}>
          <a
            href={leaderboardUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="btn btn-xs"
            data-testid="speedtest-leaderboard-link"
            style={{ textDecoration: 'none' }}
          >
            <ExternalLink size={12} />
            查看天梯榜
          </a>
          <button
            type="button"
            className="btn btn-xs"
            data-testid="speedtest-reload-btn"
            disabled={loading || !status?.installed}
            onClick={handleReloadIframe}
          >
            <RotateCw size={12} />
            重载页面
          </button>
          <button
            type="button"
            className="btn btn-xs"
            data-testid="speedtest-restart-btn"
            disabled={restarting || loading}
            onClick={() => void handleRestartBackend()}
          >
            <RefreshCw size={12} className={restarting ? 'spin' : ''} />
            重启测速后端
          </button>
        </div>
      </div>

      {loading && !status ? (
        <div
          className="empty-state"
          style={{
            flex: 1,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 10,
            padding: 32,
          }}
        >
          <RefreshCw size={22} className="spin muted" />
          <div className="secondary" style={{ fontSize: 'var(--text-sm)' }}>
            正在连接 LLM SpeedTest v3.5…
          </div>
        </div>
      ) : status && status.installed === false ? (
        <div
          className="empty-state"
          data-testid="speedtest-not-installed"
          style={{
            flex: 1,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 12,
            padding: 40,
            textAlign: 'center',
          }}
        >
          <AlertTriangle size={28} style={{ color: 'var(--warn)' }} />
          <div style={{ fontWeight: 600, fontSize: 'var(--text-md)', color: 'var(--text-primary)' }}>
            未检测到 LLM SpeedTest v3.5 组件
          </div>
          <div className="secondary" style={{ maxWidth: 500, lineHeight: 1.6, fontSize: 'var(--text-sm)' }}>
            宿主机目录 <span className="mono">/opt/sm75-workbench/llm-speedtest</span> 缺失原版{' '}
            <span className="mono">gengchaogit/llm_speedtest</span> v3.5 测速页面或后端依赖。请完成部署后重试检测。
          </div>
          {status.error && (
            <div className="chip chip-warn mono" style={{ maxWidth: 560, whiteSpace: 'normal', padding: '6px 10px' }}>
              {status.error}
            </div>
          )}
          <button
            type="button"
            className="btn btn-sm btn-primary"
            disabled={loading}
            onClick={() => void fetchStatus()}
          >
            <RefreshCw size={13} className={loading ? 'spin' : ''} />
            重试检测
          </button>
        </div>
      ) : !status && loadError ? (
        <div
          className="empty-state"
          style={{
            flex: 1,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 12,
            padding: 40,
            textAlign: 'center',
          }}
        >
          <AlertTriangle size={28} style={{ color: 'var(--danger)' }} />
          <div style={{ fontWeight: 600, fontSize: 'var(--text-md)', color: 'var(--text-primary)' }}>
            无法连接 LLM SpeedTest 服务
          </div>
          <div className="chip chip-danger mono" style={{ maxWidth: 560, whiteSpace: 'normal', padding: '6px 10px' }}>
            {loadError}
          </div>
          <button
            type="button"
            className="btn btn-sm btn-primary"
            disabled={loading}
            onClick={() => void fetchStatus()}
          >
            <RefreshCw size={13} className={loading ? 'spin' : ''} />
            重试检测
          </button>
        </div>
      ) : (
        <>
          {status?.error && (
            <div
              style={{
                padding: '5px 12px',
                fontSize: 'var(--text-xs)',
                color: 'var(--warn)',
                background: 'var(--warn-soft)',
                borderBottom: '1px solid var(--warn-border)',
                flexShrink: 0,
              }}
            >
              {status.error}
            </div>
          )}
          <iframe
            key={reloadKey}
            ref={iframeRef}
            src={iframeSrc}
            title="LLM SpeedTest v3.5"
            className="speedtest-iframe"
            data-testid="speedtest-iframe"
            style={iframeStyle}
            onLoad={() => {
              setRunState({ running: false, completed: 0, total: 0 });
              applyFrameAppearance(iframeRef.current);
              void api
                .getSpeedTestAppStatus()
                .then((next) => {
                  if (mountedRef.current) setStatus(next);
                })
                .catch(() => {});
            }}
          />
        </>
      )}
    </div>
  );
};

export default SpeedTestPanel;

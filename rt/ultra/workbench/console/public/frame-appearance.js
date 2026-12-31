// Embedded documents call the already loaded parent synchronously, before
// upstream CSS, scripts or remote chart libraries can paint their defaults,
// and listen for live sm75:theme-sync messages for instant theme/font updates.
(() => {
  const STYLE_ATTR = 'data-sm75-frame-theme';
  const PALETTES = {
    dark: {
      bg: '#0b0e14',
      card: '#0f131a',
      field: '#0b0f16',
      field2: '#161b24',
      field3: '#1d2431',
      line: 'rgba(255,255,255,0.12)',
      ink: '#eef2f7',
      muted: '#9aa4b2',
      blue: '#3b82f6',
      onBlue: '#ffffff',
      mint: '#34d399',
      amber: '#fbbf24',
      error: '#f87171',
      track: '#1d2431',
      active: 'rgba(59,130,246,0.18)',
      chipWaitBg: 'rgba(251,191,36,0.14)',
    },
    light: {
      bg: '#f6f8fa',
      card: '#ffffff',
      field: '#ffffff',
      field2: '#f8fafc',
      field3: '#f1f5f9',
      line: 'rgba(15,23,42,0.12)',
      ink: '#0f172a',
      muted: '#475569',
      blue: '#2563eb',
      onBlue: '#ffffff',
      mint: '#059669',
      amber: '#b45309',
      error: '#dc2626',
      track: '#e2e8f0',
      active: 'rgba(37,99,235,0.12)',
      chipWaitBg: '#fffbeb',
    },
  };

  let currentTheme = null;
  let currentFontPx = null;

  function clampFontPx(raw) {
    const n = Number(raw);
    if (!Number.isFinite(n)) return null;
    const rounded = Math.round(n);
    if (rounded < 12 || rounded > 17) return null;
    return rounded;
  }

  function normalizeTheme(raw) {
    return raw === 'light' || raw === 'dark' ? raw : null;
  }

  function buildFrameCss(mode, fontPx) {
    const p = PALETTES[mode] || PALETTES.dark;
    const px = fontPx ?? 14;
    const scale = px / 14;
    const vars = [
      `--ui-font-px:${px}px`,
      `--ui-fs:${scale}`,
      `--bg:${p.bg}`,
      `--bg-color:${p.bg}`,
      `--card:${p.card}`,
      `--card-bg:${p.card}`,
      `--field:${p.field}`,
      `--field2:${p.field2}`,
      `--field3:${p.field3}`,
      `--line:${p.line}`,
      `--border-color:${p.line}`,
      `--ink:${p.ink}`,
      `--text:${p.ink}`,
      `--text-color:${p.ink}`,
      `--muted:${p.muted}`,
      `--text-muted:${p.muted}`,
      `--blue:${p.blue}`,
      `--primary:${p.blue}`,
      `--primary-color:${p.blue}`,
      `--on-primary:${p.onBlue}`,
      `--mint:${p.mint}`,
      `--green:${p.mint}`,
      `--success-color:${p.mint}`,
      `--amber:${p.amber}`,
      `--error-text:${p.error}`,
      `--error-color:${p.error}`,
      `--track:${p.track}`,
      `--active:${p.active}`,
      `--chip-wait-bg:${p.chipWaitBg}`,
    ].join('!important;') + '!important';

    return (
      `:root,html,body{color-scheme:${mode};${vars}}` +
      `*{box-sizing:border-box}` +
      `html{font-size:${px}px!important;background:var(--bg)!important;color:var(--ink)!important}` +
      `body{background:var(--bg)!important;color:var(--ink)!important;font-size:${px}px!important;overflow-x:auto}` +
      `.container{max-width:100%!important;overflow:visible!important}` +
      `:is(.header,.top-bar,.toolbar,.header-actions,.header-buttons,.action-buttons,.button-group,.btn-group,.controls,.control-buttons,.config-header,.section-header,.modal-header){display:flex;flex-wrap:wrap!important;align-items:center;gap:8px;max-width:100%!important;overflow:visible!important}` +
      `:is(button,.btn,.btn-primary,.btn-secondary,.history-btn,.history-btn-secondary){max-width:100%;white-space:nowrap;flex-shrink:0}` +
      `:is(.container,.card,.panel,.config-section,.chart-container,.tab-content,.section,.config-card,#userCodeWidget,#chartContainer,#comparisonChartContainer,.modal-content,.history-modal-content,.history-content,.detail-dialog,.batch-upload-content,.result-section,.comparison-section,.notes-panel,.share-modal-content){background:var(--card)!important;color:var(--ink)!important;border-color:var(--line)!important}` +
      `:is(.api-description,.detail-section,.history-record,.concurrent-stats,.log-section,.result-table-container,.api-call-body,.detail-field-value,.detail-content-block,.detail-concurrent-item){background:var(--field2)!important;color:var(--ink)!important;border-color:var(--line)!important}` +
      `:is(.history-modal-header,.detail-header,#results th,.result-table th){background:var(--field3)!important;color:var(--ink)!important;border-color:var(--line)!important}` +
      `:is(#results td,.result-table td,.log-line,h1,h2,h3,h4,label,p,summary,.history-record-time,.history-record-info,.detail-section-title,.detail-field-label,.detail-block-label,.detail-subsection-title,.detail-concurrent-item-title){color:var(--ink)!important;border-color:var(--line)!important}` +
      `#results tr:nth-child(even){background:var(--field2)!important}` +
      `:is(input,select,textarea){background:var(--field)!important;color:var(--ink)!important;border-color:var(--line)!important}` +
      `:is(.api-option,.btn-secondary,.history-btn-secondary,.history-btn-back){background:var(--field2)!important;color:var(--ink)!important;border-color:var(--line)!important}` +
      `.api-option.active{background:var(--primary)!important;color:var(--on-primary)!important;border-color:var(--primary)!important}` +
      `:is(.notes,.model-suggest-status,#selectedCount,.log-time,.history-empty){color:var(--muted)!important}` +
      `:is(.api-description h3,a,.log-info,.log-line.info,.concurrent-stats h3){color:var(--blue)!important}` +
      `:is(.log-success,.log-line.success,.concurrent-stats .stat-value,#results .success){color:var(--green)!important}` +
      `:is(.log-warning,.log-line.warning){color:var(--amber)!important}` +
      `:is(.log-danger,.log-line.danger,#results .error){color:var(--error-text)!important}` +
      `:is(.container > div[style*="background: #fffbf0"],[data-sm75-benchmark-notice]){background:var(--chip-wait-bg)!important;color:var(--amber)!important;border-color:var(--amber)!important}`
    );
  }

  function syncCharts(mode, fontPx) {
    try {
      const C = window.Chart;
      if (!C?.defaults) return;
      const p = PALETTES[mode] || PALETTES.dark;
      const scale = (fontPx ?? 14) / 14;
      C.defaults.color = p.muted;
      C.defaults.borderColor = p.line;
      if (C.defaults.font) {
        C.defaults.font.size = Math.round(12 * scale);
      }
      for (const chart of Object.values(C.instances || {})) {
        for (const axis of Object.values(chart.options?.scales || {})) {
          if (axis.ticks) axis.ticks.color = p.muted;
          if (axis.grid) axis.grid.color = p.line;
        }
        if (chart.options?.plugins?.legend?.labels) {
          chart.options.plugins.legend.labels.color = p.ink;
        }
        if (typeof chart.update === 'function') {
          chart.update('none');
        }
      }
    } catch {}
  }

  function applyThemeSync(rawTheme, rawFontPx) {
    const mode = normalizeTheme(rawTheme) || currentTheme;
    const px = clampFontPx(rawFontPx) ?? currentFontPx;
    if (!mode && px === null) return;
    const effectiveMode = mode || 'dark';
    const effectivePx = px ?? 14;
    currentTheme = effectiveMode;
    currentFontPx = effectivePx;

    const root = document.documentElement;
    if (!root) return;
    root.setAttribute('data-theme', effectiveMode);
    root.setAttribute('data-sm75-benchmark', '');
    if (effectiveMode === 'dark') {
      root.setAttribute('data-ds-dark-theme', 'true');
    } else {
      root.removeAttribute('data-ds-dark-theme');
    }
    root.style.colorScheme = effectiveMode;
    root.style.setProperty('--ui-font-px', `${effectivePx}px`);
    root.style.setProperty('--ui-fs', String(effectivePx / 14));
    if (document.body) {
      document.body.setAttribute('data-sm75-benchmark', '');
    }

    let style = document.querySelector(`style[${STYLE_ATTR}]`);
    if (!style) {
      style = document.createElement('style');
      style.setAttribute(STYLE_ATTR, '1');
      (document.head || root).appendChild(style);
    }
    const nextCss = buildFrameCss(effectiveMode, effectivePx);
    if (style.textContent !== nextCss) {
      style.textContent = nextCss;
    }
    syncCharts(effectiveMode, effectivePx);
  }

  function readParentInitialAppearance() {
    let mode = null;
    let px = null;
    try {
      if (window.parent && window.parent !== window) {
        const parentRoot = window.parent.document?.documentElement;
        if (parentRoot) {
          mode = normalizeTheme(parentRoot.getAttribute('data-theme'));
          const parentPx = parentRoot.style?.getPropertyValue('--ui-font-px');
          if (parentPx) px = clampFontPx(Number.parseFloat(parentPx));
        }
      }
    } catch {}
    try {
      if (!mode) {
        mode = normalizeTheme(
          localStorage.getItem('sm75.theme') || localStorage.getItem('sm75-color-mode'),
        );
      }
      if (px === null) {
        px = clampFontPx(
          localStorage.getItem('sm75.fontPx') || localStorage.getItem('sm75-font-size'),
        );
      }
    } catch {}
    return {mode, px};
  }

  const initialize = () => {
    let handledByParent = false;
    try {
      const frame = window.frameElement;
      if (frame && window.parent !== window) {
        const hasParentInit = typeof window.parent.__sm75InitializeFrameAppearance === 'function';
        window.parent.__sm75InitializeFrameAppearance?.(frame);
        if (hasParentInit) handledByParent = true;
      }
    } catch {}
    if (!handledByParent) {
      const {mode, px} = readParentInitialAppearance();
      if (mode || px !== null) {
        applyThemeSync(mode || 'dark', px ?? 14);
      }
    } else if (currentTheme || currentFontPx !== null) {
      applyThemeSync(currentTheme, currentFontPx);
    }
  };

  window.addEventListener('message', ev => {
    try {
      if (ev.origin && ev.origin !== window.location.origin) return;
      if (window.parent && window.parent !== window && ev.source && ev.source !== window.parent) return;
      const data = ev.data;
      if (!data || typeof data !== 'object') return;
      if (data.type === 'sm75:theme-sync' || data.type === 'sm75:sync') {
        applyThemeSync(data.theme, data.fontPx);
      } else if (data.type === 'sm75-theme' && normalizeTheme(data.mode)) {
        applyThemeSync(data.mode, currentFontPx);
      }
    } catch {}
  });

  initialize();
  document.addEventListener('DOMContentLoaded', initialize, {once: true});
  window.addEventListener('load', () => {
    if (currentTheme) syncCharts(currentTheme, currentFontPx);
  }, {once: true});
})();

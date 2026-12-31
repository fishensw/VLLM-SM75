(() => {
  const HISTORY_KEY = 'llmPerfTestHistory';
  const API_BASE = '/console-api/speedtest/history';
  const MIGRATED_KEY = 'sm75-speedtest-history-migrated-v1';
  const UPSTREAM_DEFAULT_API_HOST = '10.0.0.50';
  const UPSTREAM_DEFAULT_MODEL = 'Qwen3-30B-A3B-Instruct-2507-Int4-W4A16';
  const LOCAL_DEFAULT_API_URL = 'http://127.0.0.1:8000/v1/chat/completions';
  let cache = [];
  let loadedFromServer = false;
  let writingLocal = false;
  let activeRun = false;
  let activeCompleted = 0;
  let activeTotal = 0;
  let runPersisted = false;
  let hasUnsavedRunResults = false;
  let activeRunId = 0;
  let lastProgressPostAt = 0;
  const origSetItem = Storage.prototype.setItem;
  const userTouched = typeof WeakSet === 'function' ? new WeakSet() : null;
  const boundInputs = typeof WeakSet === 'function' ? new WeakSet() : null;

  function readMeta() {
    const raw = window.__SM75_SPEEDTEST_META__;
    return raw && typeof raw === 'object' ? raw : null;
  }

  function trackUserInput(el) {
    if (!el || !boundInputs || !userTouched || boundInputs.has(el)) return;
    if (typeof el.addEventListener !== 'function') return;
    boundInputs.add(el);
    const markTouched = ev => {
      if (!ev || ev.isTrusted !== false) {
        userTouched.add(el);
      }
    };
    el.addEventListener('input', markTouched, true);
    el.addEventListener('change', markTouched, true);
  }

  function setInputValueSafe(el, nextValue) {
    if (!el || typeof nextValue !== 'string' || !nextValue) return false;
    el.value = nextValue;
    try {
      if (typeof el.dispatchEvent === 'function' && typeof Event === 'function') {
        el.dispatchEvent(new Event('input', {bubbles: true}));
        el.dispatchEvent(new Event('change', {bubbles: true}));
      }
    } catch {}
    return true;
  }

  function resolveEnginePort(meta, targetApiUrl) {
    const p = Number(meta?.enginePort);
    if (Number.isInteger(p) && p >= 1 && p <= 65535) return p;
    try {
      const parsed = new URL(targetApiUrl);
      if (parsed.port) return Number(parsed.port);
      return parsed.protocol === 'https:' ? 443 : 80;
    } catch {
      return 8000;
    }
  }

  function isDirectLocalOrLegacyHostname(hostname) {
    const h = String(hostname || '').trim().toLowerCase().replace(/^\[|\]$/g, '');
    if (!h) return false;
    if (h === '127.0.0.1' || h === 'localhost' || h === '::1' || h === '0.0.0.0') return true;
    if (h === UPSTREAM_DEFAULT_API_HOST) return true;
    const locHost = String(window.location?.hostname || '').trim().toLowerCase().replace(/^\[|\]$/g, '');
    if (locHost && h === locHost) return true;
    return false;
  }

  function isDirectLocalOrLegacyEngineUrl(rawUrl, enginePort) {
    const cur = String(rawUrl || '').trim();
    if (!cur) return true;
    if (cur.includes(UPSTREAM_DEFAULT_API_HOST)) return true;
    try {
      const parsed = new URL(cur);
      if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return false;
      const port = parsed.port ? Number(parsed.port) : (parsed.protocol === 'https:' ? 443 : 80);
      if (port !== enginePort) return false;
      return isDirectLocalOrLegacyHostname(parsed.hostname);
    } catch {
      return false;
    }
  }

  function isPrivateOrLocalHostname(hostname) {
    const h = String(hostname || '').trim().toLowerCase().replace(/^\[|\]$/g, '');
    if (!h) return false;
    if (h === '127.0.0.1' || h === 'localhost' || h === '::1' || h === '0.0.0.0') return true;
    const locHost = String(window.location?.hostname || '').trim().toLowerCase().replace(/^\[|\]$/g, '');
    if (locHost && h === locHost) return true;
    const m = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(h);
    if (!m) return false;
    const a = Number(m[1]);
    const b = Number(m[2]);
    if (a === 10 || a === 127) return true;
    if (a === 192 && b === 168) return true;
    if (a === 172 && b >= 16 && b <= 31) return true;
    return false;
  }

  /**
   * Returns true ONLY for stale local/LAN engine URLs targeting `:${enginePort}` (or upstream 10.0.0.50).
   * NEVER matches user-entered external API URLs (e.g. https://api.openai.com/..., https://api.anthropic.com/...).
   */
  function isStaleLocalEngineUrl(rawUrl, enginePort) {
    const cur = String(rawUrl || '').trim();
    if (!cur) return true;
    if (cur.includes(UPSTREAM_DEFAULT_API_HOST)) return true;
    try {
      const parsed = new URL(cur);
      if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return false;
      const port = parsed.port ? Number(parsed.port) : (parsed.protocol === 'https:' ? 443 : 80);
      if (port !== enginePort) return false;
      return isPrivateOrLocalHostname(parsed.hostname);
    } catch {
      return false;
    }
  }

  function normalizeStoredLocalSettings(targetApiUrl, enginePort, activeModel) {
    try {
      const exactUrlKeys = ['apiUrl', 'openai_apiUrl', 'llm_api_url', 'speedtest_apiUrl'];
      for (const k of exactUrlKeys) {
        const val = localStorage.getItem(k);
        if (typeof val === 'string' && val.trim() && isStaleLocalEngineUrl(val, enginePort) && val.trim() !== targetApiUrl) {
          origSetItem.call(localStorage, k, targetApiUrl);
        }
      }
      if (activeModel) {
        const exactModelKeys = ['modelName', 'openai_modelName', 'llm_model_name'];
        for (const k of exactModelKeys) {
          const val = localStorage.getItem(k);
          if (typeof val === 'string' && (!val.trim() || val.trim() === UPSTREAM_DEFAULT_MODEL)) {
            origSetItem.call(localStorage, k, activeModel);
          }
        }
      }
      // Normalize any saved JSON config object containing stale local/LAN `:${enginePort}` URLs
      for (let i = 0; i < localStorage.length; i++) {
        const key = localStorage.key(i);
        if (!key || key === HISTORY_KEY || key === MIGRATED_KEY || key.startsWith('sm75')) continue;
        const raw = localStorage.getItem(key);
        if (!raw || raw.length > 32768 || raw[0] !== '{') continue;
        try {
          const obj = JSON.parse(raw);
          if (!obj || typeof obj !== 'object' || Array.isArray(obj)) continue;
          let changed = false;
          let isLocalTarget = false;
          for (const urlField of ['apiUrl', 'openaiApiUrl', 'openai_apiUrl', 'url']) {
            if (typeof obj[urlField] === 'string' && isStaleLocalEngineUrl(obj[urlField], enginePort)) {
              isLocalTarget = true;
              if (obj[urlField].trim() !== targetApiUrl) {
                obj[urlField] = targetApiUrl;
                changed = true;
              }
            }
          }
          if (isLocalTarget && activeModel) {
            for (const modelField of ['modelName', 'openaiModelName', 'openai_modelName']) {
              if (
                typeof obj[modelField] === 'string' &&
                (!obj[modelField].trim() || obj[modelField].trim() === UPSTREAM_DEFAULT_MODEL)
              ) {
                obj[modelField] = activeModel;
                changed = true;
              }
            }
          }
          if (changed) {
            origSetItem.call(localStorage, key, JSON.stringify(obj));
          }
        } catch {}
      }
    } catch {}
  }

  function applyCoreMetaAutofill(preRun = false) {
    const meta = readMeta();
    const targetApiUrl =
      typeof meta?.apiUrl === 'string' && meta.apiUrl.trim()
        ? meta.apiUrl.trim()
        : LOCAL_DEFAULT_API_URL;
    const enginePort = resolveEnginePort(meta, targetApiUrl);
    const activeModel =
      typeof meta?.activeModel === 'string' && meta.activeModel.trim()
        ? meta.activeModel.trim()
        : '';

    const apiUrlEl = document.getElementById('apiUrl');
    if (apiUrlEl) {
      trackUserInput(apiUrlEl);
    }
    const apiUrlTouched = Boolean(apiUrlEl && userTouched && userTouched.has(apiUrlEl));
    const apiUrlCur = apiUrlEl ? String(apiUrlEl.value ?? '').trim() : '';
    const preserveUserRemoteUrl =
      apiUrlTouched && !isDirectLocalOrLegacyEngineUrl(apiUrlCur, enginePort);

    if (!preserveUserRemoteUrl) {
      normalizeStoredLocalSettings(targetApiUrl, enginePort, activeModel);
    }

    let targetsLocalEngine = false;
    if (apiUrlEl) {
      const shouldNormalize = apiUrlTouched
        ? (preRun && isDirectLocalOrLegacyEngineUrl(apiUrlCur, enginePort))
        : isStaleLocalEngineUrl(apiUrlCur, enginePort);
      if (shouldNormalize) {
        targetsLocalEngine = true;
        if (apiUrlCur !== targetApiUrl) {
          setInputValueSafe(apiUrlEl, targetApiUrl);
        }
      } else if (apiUrlTouched && isDirectLocalOrLegacyEngineUrl(apiUrlCur, enginePort)) {
        targetsLocalEngine = true;
      }
    }

    const modelNameEl = document.getElementById('modelName');
    if (modelNameEl) {
      trackUserInput(modelNameEl);
      const cur = String(modelNameEl.value ?? '').trim();
      const isUntouched = !userTouched || !userTouched.has(modelNameEl);
      const needsSync =
        !cur ||
        cur === UPSTREAM_DEFAULT_MODEL ||
        (targetsLocalEngine && isUntouched && cur !== activeModel);
      if (activeModel && isUntouched && needsSync) {
        setInputValueSafe(modelNameEl, activeModel);
      }
    }

    const apiKeyEl = document.getElementById('apiKey');
    if (apiKeyEl) {
      trackUserInput(apiKeyEl);
      const cur = String(apiKeyEl.value ?? '').trim();
      if (targetsLocalEngine && (!userTouched || !userTouched.has(apiKeyEl)) && !cur) {
        setInputValueSafe(apiKeyEl, 'sm75-managed');
      }
    }
  }

  function applyShareMetaAutofill() {
    const meta = readMeta();
    if (!meta) return;
    const sharePairs = [
      ['shareHardware', meta.hardwareHint],
      ['shareFramework', meta.framework],
      ['shareModelName', meta.activeModel],
      ['shareQuantization', meta.quantHint],
    ];
    for (const [id, rawVal] of sharePairs) {
      const value = typeof rawVal === 'string' ? rawVal.trim() : '';
      if (!value) continue;
      const el = document.getElementById(id);
      if (!el) continue;
      trackUserInput(el);
      const cur = String(el.value ?? '').trim();
      if (!cur && (!userTouched || !userTouched.has(el))) {
        setInputValueSafe(el, value);
      }
    }
  }

  function applyAllMetaAutofill() {
    try {
      applyCoreMetaAutofill();
      applyShareMetaAutofill();
    } catch {}
  }

  function readLocalRaw() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function trimText(value, limit = 4096) {
    if (typeof value !== 'string') return undefined;
    return value.length > limit ? value.slice(0, limit) + '…[已截断]' : value;
  }

  function sanitizeRecord(record, keepDetail = false) {
    if (!record || typeof record !== 'object') return record;
    const results = Array.isArray(record.results) ? record.results.map(item => {
      if (!item || typeof item !== 'object') return item;
      const {promptText, outputText, reasoningText, reasoningContent, concurrentDetails, ...rest} = item;
      const cleanDetails = Array.isArray(concurrentDetails) ? concurrentDetails.map(d => {
        if (!d || typeof d !== 'object') return d;
        const {prompt_text, output_content, reasoning_content, ...dRest} = d;
        if (!keepDetail) return dRest;
        return {
          ...dRest,
          ...(prompt_text ? {prompt_text: trimText(prompt_text, 2048)} : {}),
          ...(output_content ? {output_content: trimText(output_content, 4096)} : {}),
          ...(reasoning_content ? {reasoning_content: trimText(reasoning_content, 4096)} : {}),
        };
      }) : undefined;
      return {
        ...rest,
        ...(cleanDetails ? {concurrentDetails: cleanDetails} : {}),
        ...(keepDetail && promptText ? {promptText: trimText(promptText, 2048)} : {}),
        ...(keepDetail && outputText ? {outputText: trimText(outputText, 4096)} : {}),
        ...(keepDetail && (reasoningText || reasoningContent) ? {reasoningText: trimText(reasoningText || reasoningContent, 4096)} : {}),
      };
    }) : [];
    return {
      ...record,
      id: Number(record.id) || Date.now(),
      results,
    };
  }

  function writeLocalSafe(list) {
    const compact = list.slice(0, 30).map(r => sanitizeRecord(r, false));
    writingLocal = true;
    try {
      for (let keep = compact.length; keep >= 0; keep--) {
        try {
          origSetItem.call(localStorage, HISTORY_KEY, JSON.stringify(compact.slice(0, keep)));
          return true;
        } catch (e) {
          if (e?.name !== 'QuotaExceededError') return false;
        }
      }
      try { localStorage.removeItem(HISTORY_KEY); } catch {}
      return false;
    } finally {
      writingLocal = false;
    }
  }

  function mergeLists(serverList, localList) {
    const map = new Map();
    for (const r of [...serverList, ...localList]) {
      if (!r || r.id == null) continue;
      const k = String(r.id);
      if (!map.has(k)) map.set(k, r);
    }
    return [...map.values()].sort((a, b) => (Number(b.id) || 0) - (Number(a.id) || 0));
  }

  async function apiJson(url, payload) {
    const r = await fetch(url, {
      method: payload !== undefined ? 'POST' : 'GET',
      headers: payload !== undefined ? {'Content-Type': 'application/json'} : {},
      body: payload !== undefined ? JSON.stringify(payload) : undefined,
      credentials: 'same-origin',
      cache: 'no-store',
    });
    if (!r.ok) throw Error('HTTP ' + r.status);
    return r.json();
  }

  async function syncFromServer() {
    try {
      const localRecords = readLocalRaw();
      const serverData = await apiJson(API_BASE);
      const serverRecords = Array.isArray(serverData?.records) ? serverData.records : [];
      const serverIds = new Set(serverRecords.map(r => String(r.id)));
      const missingOnServer = localRecords.filter(r => r && r.id != null && !serverIds.has(String(r.id)));
      if (missingOnServer.length > 0) {
        const imported = await apiJson(API_BASE + '/import', {
          records: missingOnServer.map(r => sanitizeRecord(r, false)),
        });
        cache = Array.isArray(imported?.records) ? imported.records : mergeLists(serverRecords, missingOnServer);
      } else {
        cache = serverRecords;
      }
      loadedFromServer = true;
      try { origSetItem.call(localStorage, MIGRATED_KEY, '1'); } catch {}
      writeLocalSafe(cache);
      const modal = document.getElementById('historyModal');
      if (modal && modal.style.display === 'block' && typeof window.showHistoryList === 'function') {
        window.showHistoryList();
      }
    } catch (e) {
      console.warn('[SM75 测速历史] 服务端同步失败，回退本地缓存:', e);
    }
  }

  function emitRunState(running, completed = activeCompleted, total = activeTotal) {
    try {
      if (!window.parent || window.parent === window) return;
      window.parent.postMessage(
        {
          type: 'sm75:speedtest-state',
          running: Boolean(running),
          completed: Number.isFinite(Number(completed)) ? Math.max(0, Math.floor(Number(completed))) : 0,
          total: Number.isFinite(Number(total)) ? Math.max(0, Math.floor(Number(total))) : 0,
        },
        window.location.origin,
      );
    } catch {}
  }

  function collectCurrentConfig() {
    const apiType = document.querySelector('.api-option.active')?.dataset?.type || 'openai';
    return {
      apiUrl: document.getElementById('apiUrl')?.value?.trim() || '',
      modelName: document.getElementById('modelName')?.value?.trim() || '',
      apiType,
      minLength: parseInt(document.getElementById('minLength')?.value || '512', 10),
      maxLength: parseInt(document.getElementById('maxLength')?.value || '131072', 10),
      step: parseInt(document.getElementById('step')?.value || '128', 10),
      stepMultiplier: parseInt(document.getElementById('stepMultiplier')?.value || '2', 10),
      outputLength: parseInt(document.getElementById('outputLength')?.value || '512', 10),
      concurrency: parseInt(document.getElementById('concurrency')?.value || '1', 10),
      timeout: parseInt(document.getElementById('timeout')?.value || '30000', 10),
      notes: document.getElementById('notes')?.value?.trim() || '',
    };
  }

  function buildHistoryRecord(config, results, stats, keepDetail, forcedId) {
    const now = Number(forcedId) > 0 ? Number(forcedId) : Date.now();
    return {
      id: now,
      createdAt: now,
      timestamp: new Date(now).toLocaleString('zh-CN', {
        year: 'numeric', month: '2-digit', day: '2-digit',
        hour: '2-digit', minute: '2-digit', second: '2-digit',
      }),
      notes: config?.notes || '',
      config: {
        apiUrl: config?.apiUrl,
        modelName: config?.modelName,
        apiType: config?.apiType,
        minLength: config?.minLength,
        maxLength: config?.maxLength,
        step: config?.step,
        stepMultiplier: config?.stepMultiplier,
        outputLength: config?.outputLength,
        concurrency: config?.concurrency,
        temperature: config?.temperature,
        topP: config?.topP,
        presencePenalty: config?.presencePenalty,
        frequencyPenalty: config?.frequencyPenalty,
        timeout: config?.timeout,
      },
      results: Array.isArray(results) ? results : [],
      stats: stats || {},
      saveDetailContent: keepDetail,
    };
  }

  function flushPartialOnPageHide() {
    try {
      if (!hasUnsavedRunResults || runPersisted) return;
      if (!Array.isArray(window.testResultsData) || window.testResultsData.length === 0) return;
      let stats = {};
      if (typeof window.showConcurrencyStats === 'function') {
        try {
          stats = window.showConcurrencyStats() || {};
        } catch {}
      }
      const rawRecord = buildHistoryRecord(
        collectCurrentConfig(),
        window.testResultsData,
        stats,
        false,
        activeRunId || undefined,
      );
      const record = sanitizeRecord(rawRecord, false);
      activeRunId = record.id;
      runPersisted = true;
      hasUnsavedRunResults = false;
      cache = mergeLists([record], cache.filter(x => String(x.id) !== String(record.id))).slice(0, 200);
      try { window.currentTestHistoryId = record.id; } catch {}
      writeLocalSafe(cache);

      const payload = JSON.stringify({ ...record, saveDetailContent: false });
      const blob = new Blob([payload], { type: 'application/json' });
      let sent = false;
      if (typeof navigator?.sendBeacon === 'function' && blob.size <= 60000) {
        try {
          sent = navigator.sendBeacon(API_BASE, blob);
        } catch {}
      }
      if (!sent && typeof fetch === 'function') {
        try {
          fetch(API_BASE, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: payload,
            credentials: 'same-origin',
            keepalive: true,
          }).catch(() => {});
        } catch {}
      }
    } catch {}
  }

  function installBridge() {
    cache = readLocalRaw().map(r => sanitizeRecord(r, false));

    window.loadHistoryFromStorage = function () {
      try {
        return JSON.parse(JSON.stringify(cache));
      } catch {
        return [];
      }
    };

    window.saveTestToHistory = function (config, results, stats) {
      try {
        const keepDetail = Boolean(document.getElementById('saveDetailContent')?.checked);
        const rawRecord = buildHistoryRecord(config, results, stats, keepDetail, activeRunId || undefined);
        const record = sanitizeRecord(rawRecord, keepDetail);
        activeRunId = record.id;
        runPersisted = true;
        hasUnsavedRunResults = false;
        cache = mergeLists([record], cache.filter(x => String(x.id) !== String(record.id))).slice(0, 200);
        try { window.currentTestHistoryId = record.id; } catch {}
        writeLocalSafe(cache);
        apiJson(API_BASE, {...record, saveDetailContent: keepDetail})
          .then(saved => {
            if (saved?.id) {
              cache = mergeLists([saved], cache.filter(x => String(x.id) !== String(record.id))).slice(0, 200);
              writeLocalSafe(cache);
            }
          })
          .catch(err => console.warn('[SM75 测速历史] 服务端保存失败:', err));
        return true;
      } catch (e) {
        console.error('[SM75 测速历史] 保存异常:', e);
        return false;
      }
    };

    window.deleteHistoryRecord = function (recordId) {
      const target = String(recordId);
      cache = cache.filter(r => String(r.id) !== target);
      writeLocalSafe(cache);
      apiJson(API_BASE + '/' + encodeURIComponent(target) + '/delete', {}).catch(err =>
        console.warn('[SM75 测速历史] 服务端删除失败:', err),
      );
      return true;
    };

    window.clearAllHistory = function () {
      cache = [];
      try { localStorage.removeItem(HISTORY_KEY); } catch {}
      apiJson(API_BASE + '/clear', {ids: 'all'}).catch(err =>
        console.warn('[SM75 测速历史] 服务端清空失败:', err),
      );
      return true;
    };

    // Intercept bulk delete / note edits written through localStorage.setItem(HISTORY_KEY, ...)
    if (!Storage.prototype.setItem.__sm75HistoryPatched) {
      const patchedSetItem = function (k, v) {
        if (!writingLocal && this === localStorage && k === HISTORY_KEY) {
          try {
            const next = JSON.parse(String(v));
            if (Array.isArray(next)) {
              const prevIds = new Set(cache.map(r => String(r.id)));
              const nextMap = new Map(next.map(r => [String(r.id), r]));
              const deleted = [...prevIds].filter(id => !nextMap.has(id));
              if (deleted.length) {
                apiJson(API_BASE + '/clear', {ids: deleted}).catch(() => {});
              }
              for (const [id, rec] of nextMap) {
                const old = cache.find(x => String(x.id) === id);
                if (old && old.notes !== rec.notes) {
                  apiJson(API_BASE + '/' + encodeURIComponent(id) + '/notes', {notes: rec.notes || ''}).catch(() => {});
                }
              }
              cache = next.map(r => sanitizeRecord(r, false));
              return writeLocalSafe(cache);
            }
          } catch {}
        }
        return origSetItem.call(this, k, v);
      };
      patchedSetItem.__sm75HistoryPatched = true;
      Storage.prototype.setItem = patchedSetItem;
    }

    // Refresh from server whenever user opens history modal
    const viewBtn = document.getElementById('viewHistory');
    if (viewBtn && typeof viewBtn.addEventListener === 'function') {
      viewBtn.addEventListener('click', () => {
        syncFromServer();
      }, true);
    }

    // Non-invasive metadata auto-fill for local engine defaults & empty share dialog fields.
    // Never intercepts /api/upload, Supabase requests, or Blob export downloads.
    applyAllMetaAutofill();
    setTimeout(applyAllMetaAutofill, 0);
    if (typeof window.addEventListener === 'function') {
      window.addEventListener('load', applyAllMetaAutofill, {once: true});
      if (!window.__sm75PagehideBound) {
        window.__sm75PagehideBound = true;
        window.addEventListener('pagehide', () => {
          flushPartialOnPageHide();
          if (activeRun) {
            activeRun = false;
            emitRunState(false, activeCompleted, activeTotal);
          }
        });
      }
    }
    if (typeof document.addEventListener === 'function') {
      document.addEventListener('click', ev => {
        const target = ev.target && typeof ev.target.closest === 'function'
          ? ev.target.closest('button, [role="button"]')
          : null;
        if (target) {
          const id = String(target.id || '').toLowerCase();
          if (id.includes('start') || id.includes('run') || id.includes('test')) {
            try { applyCoreMetaAutofill(true); } catch {}
          }
        }
        setTimeout(applyShareMetaAutofill, 50);
      }, true);
    }

    // Wrap WebSocket so stale local URLs are normalized pre-run and unexpected close still saves history
    const NativeWS = window.WebSocket;
    if (typeof NativeWS === 'function' && !NativeWS.__sm75Wrapped) {
      const WrappedWS = function (url, protocols) {
        if (String(url).includes('/ws/test')) {
          try { applyCoreMetaAutofill(true); } catch {}
        }
        const ws = protocols !== undefined ? new NativeWS(url, protocols) : new NativeWS(url);
        if (String(url).includes('/ws/test')) {
          let sawComplete = false;
          let baselineResultCount = Array.isArray(window.testResultsData)
            ? window.testResultsData.length
            : 0;
          runPersisted = false;
          hasUnsavedRunResults = false;
          activeRunId = 0;
          activeCompleted = 0;
          activeTotal = 0;
          lastProgressPostAt = 0;
          ws.addEventListener('open', () => {
            activeRun = true;
            emitRunState(true, activeCompleted, activeTotal);
          });
          ws.addEventListener('message', ev => {
            try {
              const m = JSON.parse(ev.data);
              const nextCompleted = Number(
                m?.completed ?? m?.done ?? m?.current ?? m?.progress?.completed,
              );
              const nextTotal = Number(
                m?.total ?? m?.totalTests ?? m?.total_tests ?? m?.progress?.total,
              );
              const resultCount = Array.isArray(window.testResultsData)
                ? window.testResultsData.length
                : 0;
              if (resultCount < baselineResultCount) {
                baselineResultCount = resultCount;
              }
              const prevCompleted = activeCompleted;
              const prevTotal = activeTotal;
              if (Number.isFinite(nextCompleted) && nextCompleted >= 0) {
                activeCompleted = Math.floor(nextCompleted);
              } else if (resultCount > baselineResultCount && resultCount > activeCompleted) {
                activeCompleted = resultCount;
              }
              if (Number.isFinite(nextTotal) && nextTotal > 0) {
                activeTotal = Math.floor(nextTotal);
              }
              if (m?.type === 'complete' || m?.type === 'error') {
                sawComplete = true;
                activeRun = false;
                emitRunState(false, activeCompleted, activeTotal);
              } else {
                const msgType = typeof m?.type === 'string' ? m.type.toLowerCase() : '';
                const isProgressOrResult =
                  msgType.includes('progress') ||
                  msgType.includes('result') ||
                  /^(?:batch_complete|step_complete|item_complete|test_complete|data|sample)$/.test(msgType) ||
                  (Number.isFinite(nextCompleted) && nextCompleted > 0) ||
                  resultCount > baselineResultCount;
                if (isProgressOrResult) {
                  hasUnsavedRunResults = true;
                }
                const now = Date.now();
                const changed = activeCompleted !== prevCompleted || activeTotal !== prevTotal;
                if (!activeRun || changed || now - lastProgressPostAt >= 200) {
                  activeRun = true;
                  lastProgressPostAt = now;
                  emitRunState(true, activeCompleted, activeTotal);
                }
              }
            } catch {}
          });
          ws.addEventListener('error', () => {
            activeRun = false;
            emitRunState(false, activeCompleted, activeTotal);
          });
          ws.addEventListener('close', () => {
            activeRun = false;
            emitRunState(false, activeCompleted, activeTotal);
            if (!hasUnsavedRunResults || runPersisted) return;
            if (!sawComplete && Array.isArray(window.testResultsData) && window.testResultsData.length > 0) {
              setTimeout(() => {
                if (!hasUnsavedRunResults || runPersisted) return;
                if (typeof window.showConcurrencyStats === 'function' && typeof window.saveTestToHistory === 'function') {
                  try {
                    const stats = window.showConcurrencyStats();
                    if (stats) {
                      window.saveTestToHistory(collectCurrentConfig(), window.testResultsData, stats);
                    }
                  } catch {}
                }
              }, 150);
            }
          });
        }
        return ws;
      };
      WrappedWS.prototype = NativeWS.prototype;
      Object.setPrototypeOf(WrappedWS, NativeWS);
      WrappedWS.__sm75Wrapped = true;
      window.WebSocket = WrappedWS;
    }

    syncFromServer();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', installBridge, {once: true});
  } else {
    installBridge();
  }
})();

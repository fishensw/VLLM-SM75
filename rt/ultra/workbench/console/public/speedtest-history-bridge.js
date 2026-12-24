(() => {
  const HISTORY_KEY = 'llmPerfTestHistory';
  const API_BASE = '/console-api/speedtest/history';
  const MIGRATED_KEY = 'sm75-speedtest-history-migrated-v1';
  let cache = [];
  let loadedFromServer = false;
  let writingLocal = false;
  const origSetItem = Storage.prototype.setItem;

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
        const now = Date.now();
        const rawRecord = {
          id: now,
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
        const record = sanitizeRecord(rawRecord, keepDetail);
        cache = mergeLists([record], cache).slice(0, 200);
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
    if (viewBtn) {
      viewBtn.addEventListener('click', () => {
        syncFromServer();
      }, true);
    }

    // Wrap WebSocket so unexpected close after receiving results still finalizes & saves history
    const NativeWS = window.WebSocket;
    if (typeof NativeWS === 'function' && !NativeWS.__sm75Wrapped) {
      const WrappedWS = function (url, protocols) {
        const ws = protocols !== undefined ? new NativeWS(url, protocols) : new NativeWS(url);
        if (String(url).includes('/ws/test')) {
          let sawComplete = false;
          ws.addEventListener('message', ev => {
            try {
              const m = JSON.parse(ev.data);
              if (m?.type === 'complete' || m?.type === 'error') sawComplete = true;
            } catch {}
          });
          ws.addEventListener('close', () => {
            if (!sawComplete && Array.isArray(window.testResultsData) && window.testResultsData.length > 0) {
              setTimeout(() => {
                if (typeof window.showConcurrencyStats === 'function' && typeof window.saveTestToHistory === 'function') {
                  try {
                    const stats = window.showConcurrencyStats();
                    if (stats) {
                      const apiType = document.querySelector('.api-option.active')?.dataset?.type || 'openai';
                      window.saveTestToHistory({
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
                      }, window.testResultsData, stats);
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

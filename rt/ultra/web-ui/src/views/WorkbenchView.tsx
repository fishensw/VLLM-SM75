import React, { useCallback, useEffect, useRef, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { api } from '../api/client';
import type { DshSessionItem, Sm75WorkbenchTiming } from '../api/types';
import { useApp, type DshCommand } from '../state/AppContext';

const MARK_MOUNT = 'sm75:workbench:mount';
const MARK_IFRAME_MOUNT = 'sm75:workbench:iframe_mount';
const MARK_IFRAME_LOAD = 'sm75:workbench:iframe_load';
const MARK_DSH_READY = 'sm75:workbench:dsh_ready';
const MEASURE_FIRST_OPEN = 'sm75:workbench:first_open';
const READY_FALLBACK_MS = 250;

function nowPerfMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function recordPerfMark(name: string): number {
  const ts = nowPerfMs();
  try {
    if (typeof performance !== 'undefined' && typeof performance.mark === 'function') {
      performance.mark(name);
    }
  } catch {
    // ignore environments without User Timing support
  }
  return ts;
}

function recordFirstOpenMeasure(fallbackDurationMs: number): number {
  try {
    if (typeof performance !== 'undefined' && typeof performance.measure === 'function') {
      const entry = performance.measure(MEASURE_FIRST_OPEN, MARK_MOUNT, MARK_DSH_READY);
      if (entry && typeof entry.duration === 'number' && Number.isFinite(entry.duration)) {
        return entry.duration;
      }
      if (typeof performance.getEntriesByName === 'function') {
        const entries = performance.getEntriesByName(MEASURE_FIRST_OPEN);
        const latest = entries.length > 0 ? entries[entries.length - 1] : null;
        if (latest && typeof latest.duration === 'number' && Number.isFinite(latest.duration)) {
          return latest.duration;
        }
      }
    }
  } catch {
    // ignore environments without User Timing support
  }
  return Math.max(0, fallbackDurationMs);
}

function parseSessionsPayload(raw: unknown): DshSessionItem[] | null {
  if (!Array.isArray(raw)) return null;
  return raw
    .filter((s): s is Record<string, unknown> => Boolean(s && typeof s === 'object'))
    .map((s) => ({
      id: typeof s.id === 'string' ? s.id : '',
      title: typeof s.title === 'string' ? s.title : '未命名会话',
      createdAt: typeof s.createdAt === 'number' ? s.createdAt : null,
      updatedAt: typeof s.updatedAt === 'number' ? s.updatedAt : null,
      archived: typeof s.archived === 'boolean' ? s.archived : false,
      busy: typeof s.busy === 'boolean' ? s.busy : false,
      active: typeof s.active === 'boolean' ? s.active : false,
      messageCount: typeof s.messageCount === 'number' ? s.messageCount : null,
    }))
    .filter((s) => s.id.length > 0);
}

function sanitizeSameOriginUrl(raw: string | null | undefined, workspaceId: string): string {
  const fallback = `/dsh/w/${encodeURIComponent(workspaceId)}/`;
  if (!raw || typeof raw !== 'string') return fallback;
  const trimmed = raw.trim();
  if (trimmed.startsWith('/') && !trimmed.startsWith('//')) {
    return trimmed;
  }
  return fallback;
}

const WorkbenchView: React.FC = () => {
  const {
    workspaces,
    activeWorkspaceId,
    dshWorkerReady,
    dshDefaultWorkspaceId,
    setDshWorkerReady,
    theme,
    fontPx,
    fontScale,
    workbenchReloadKey,
    workbenchStopKey,
    setWorkbenchStatus,
    setDshState,
    setDshSessionsFromFrame,
    refreshDshSessions,
    consumePendingDshCommand,
    toast,
  } = useApp();

  const canDirectMountOnInit = Boolean(
    activeWorkspaceId &&
      dshWorkerReady &&
      dshDefaultWorkspaceId &&
      activeWorkspaceId === dshDefaultWorkspaceId,
  );

  const [loading, setLoading] = useState(false);
  const [frameReady, setFrameReady] = useState(false);
  const [stopped, setStopped] = useState(false);
  const [error, setError] = useState('');
  const [workerUrl, setWorkerUrl] = useState<string | null>(() =>
    canDirectMountOnInit ? `/dsh/w/${encodeURIComponent(activeWorkspaceId)}/` : null,
  );
  const [frameKey, setFrameKey] = useState(0);

  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const frameReadyRef = useRef(false);
  const frameDeliveredSessionsRef = useRef(false);
  const readyFallbackTimer = useRef<number | null>(null);
  const queuedCmdsRef = useRef<DshCommand[]>([]);
  const lastStopKey = useRef(workbenchStopKey);
  const lastReloadKey = useRef(workbenchReloadKey);
  const prevWorkspaceIdRef = useRef(activeWorkspaceId);
  const mountReqSeq = useRef(0);
  const dshWorkerReadyRef = useRef(dshWorkerReady);
  dshWorkerReadyRef.current = dshWorkerReady;
  const dshDefaultWorkspaceIdRef = useRef(dshDefaultWorkspaceId);
  dshDefaultWorkspaceIdRef.current = dshDefaultWorkspaceId;
  const workerUrlRef = useRef(workerUrl);
  workerUrlRef.current = workerUrl;
  const skippedEnsureRef = useRef(canDirectMountOnInit);
  const initialPreMountedWsRef = useRef<string | null>(
    canDirectMountOnInit ? activeWorkspaceId : null,
  );
  const firstOpenLockedMsRef = useRef<number | null>(null);
  const timingRef = useRef<Sm75WorkbenchTiming | null>(null);

  const publishTiming = useCallback((next: Sm75WorkbenchTiming) => {
    timingRef.current = next;
    try {
      window.__SM75_WORKBENCH_TIMING__ = { ...next };
    } catch {
      // ignore read-only window environments
    }
  }, []);

  const activeWorkspaceName =
    workspaces.find((ws) => ws.id === activeWorkspaceId)?.name || '';

  const enqueueCommand = useCallback((cmd: DshCommand) => {
    const queue = queuedCmdsRef.current;
    queue.push(cmd);
    if (queue.length > 16) queue.shift();
  }, []);

  const clearFallbackTimer = useCallback(() => {
    if (readyFallbackTimer.current !== null) {
      window.clearTimeout(readyFallbackTimer.current);
      readyFallbackTimer.current = null;
    }
  }, []);

  const postToFrame = useCallback((payload: Record<string, unknown>): boolean => {
    const win = iframeRef.current?.contentWindow;
    if (!win) return false;
    try {
      win.postMessage(payload, window.location.origin);
      return true;
    } catch {
      return false;
    }
  }, []);

  const postSyncToFrame = useCallback(() => {
    postToFrame({
      type: 'sm75:sync',
      theme,
      fontPx,
      fontScale,
      workspaceName: activeWorkspaceName,
    });
  }, [postToFrame, theme, fontPx, fontScale, activeWorkspaceName]);

  const sendDshCommand = useCallback(
    (cmd: DshCommand) => {
      consumePendingDshCommand();
      if (!frameReadyRef.current) {
        enqueueCommand(cmd);
        return;
      }
      const sent = postToFrame({
        type: 'sm75:cmd',
        ...cmd,
      });
      if (!sent) {
        enqueueCommand(cmd);
      }
    },
    [consumePendingDshCommand, enqueueCommand, postToFrame],
  );

  const flushPendingCommands = useCallback(() => {
    const queue = queuedCmdsRef.current.splice(0);
    const ctxCmd = consumePendingDshCommand();
    if (ctxCmd) queue.push(ctxCmd);
    for (const cmd of queue) {
      const sent = postToFrame({
        type: 'sm75:cmd',
        ...cmd,
      });
      if (!sent) {
        enqueueCommand(cmd);
      }
    }
  }, [consumePendingDshCommand, enqueueCommand, postToFrame]);

  const markFrameReady = useCallback(
    (source: 'postMessage' | 'fallback_250ms' = 'postMessage') => {
      const wasAlreadyReady = frameReadyRef.current;
      clearFallbackTimer();
      frameReadyRef.current = true;
      setFrameReady(true);
      if (!wasAlreadyReady) {
        const readyTs = recordPerfMark(MARK_DSH_READY);
        const cur = timingRef.current;
        if (cur) {
          const measured = recordFirstOpenMeasure(readyTs - cur.mountAtMs);
          if (firstOpenLockedMsRef.current === null) {
            firstOpenLockedMsRef.current = measured;
          }
          publishTiming({
            ...cur,
            readySource: source,
            dshReadyAtMs: readyTs,
            durationMs: measured,
            firstOpenMs: firstOpenLockedMsRef.current,
          });
        }
      }
      postSyncToFrame();
      flushPendingCommands();
    },
    [clearFallbackTimer, publishTiming, postSyncToFrame, flushPendingCommands],
  );

  const ensureMount = useCallback(
    async (opts?: { forceEnsure?: boolean }) => {
      const forceEnsure = Boolean(opts?.forceEnsure);
      const workspaceChanged = prevWorkspaceIdRef.current !== activeWorkspaceId;
      if (workspaceChanged) {
        prevWorkspaceIdRef.current = activeWorkspaceId;
        queuedCmdsRef.current = [];
        consumePendingDshCommand();
      }
      const reloadTriggered = workbenchReloadKey !== lastReloadKey.current;
      lastReloadKey.current = workbenchReloadKey;
      if (workspaceChanged || reloadTriggered || forceEnsure) {
        initialPreMountedWsRef.current = null;
      }

      if (!activeWorkspaceId) {
        clearFallbackTimer();
        frameReadyRef.current = false;
        frameDeliveredSessionsRef.current = false;
        setFrameReady(false);
        setDshState(null);
        setWorkerUrl(null);
        setError('');
        setStopped(false);
        setWorkbenchStatus({ state: 'idle', port: null, url: null, error: null });
        return;
      }

      const defaultWs = dshDefaultWorkspaceIdRef.current;
      const canSkipSerialEnsure = Boolean(
        !forceEnsure &&
          dshWorkerReadyRef.current &&
          defaultWs &&
          activeWorkspaceId === defaultWs,
      );

      if (canSkipSerialEnsure) {
        const directUrl = `/dsh/w/${encodeURIComponent(activeWorkspaceId)}/`;
        const isInitialPreMounted =
          initialPreMountedWsRef.current === activeWorkspaceId &&
          !workspaceChanged &&
          !reloadTriggered &&
          workerUrlRef.current === directUrl;

        // If React StrictMode re-runs the effect on the already-initialized initial pre-mount,
        // keep existing timing & in-flight iframe untouched.
        if (isInitialPreMounted && timingRef.current?.workspaceId === activeWorkspaceId) {
          skippedEnsureRef.current = true;
          setWorkbenchStatus({ state: 'ready', port: null, url: directUrl, error: null });
          return;
        }

        ++mountReqSeq.current;
        if (!isInitialPreMounted) {
          clearFallbackTimer();
          frameReadyRef.current = false;
          frameDeliveredSessionsRef.current = false;
          setFrameReady(false);
          setDshState(null);
        }
        skippedEnsureRef.current = true;

        const mountTs = recordPerfMark(MARK_MOUNT);
        const iframeMountTs = recordPerfMark(MARK_IFRAME_MOUNT);
        publishTiming({
          workspaceId: activeWorkspaceId,
          skippedEnsure: true,
          readySource: null,
          mountAtMs: mountTs,
          iframeMountAtMs: iframeMountTs,
          iframeLoadAtMs: null,
          dshReadyAtMs: null,
          ensureDurationMs: Math.max(0, iframeMountTs - mountTs),
          iframeLoadDurationMs: null,
          durationMs: null,
          firstOpenMs: firstOpenLockedMsRef.current,
        });

        setLoading(false);
        setStopped(false);
        setError('');
        if (!isInitialPreMounted) {
          setWorkerUrl(directUrl);
          setFrameKey((k) => k + 1);
        }
        setWorkbenchStatus({ state: 'ready', port: null, url: directUrl, error: null });
        return;
      }

      initialPreMountedWsRef.current = null;
      skippedEnsureRef.current = false;
      clearFallbackTimer();
      frameReadyRef.current = false;
      frameDeliveredSessionsRef.current = false;
      setFrameReady(false);
      setDshState(null);

      const seq = ++mountReqSeq.current;
      const mountTs = recordPerfMark(MARK_MOUNT);
      publishTiming({
        workspaceId: activeWorkspaceId,
        skippedEnsure: false,
        readySource: null,
        mountAtMs: mountTs,
        iframeMountAtMs: null,
        iframeLoadAtMs: null,
        dshReadyAtMs: null,
        ensureDurationMs: null,
        iframeLoadDurationMs: null,
        durationMs: null,
        firstOpenMs: firstOpenLockedMsRef.current,
      });

      setLoading(true);
      setStopped(false);
      setError('');
      setWorkbenchStatus({ state: 'starting', port: null, url: null, error: null });
      try {
        const res = await api.ensureDsh(activeWorkspaceId);
        if (seq !== mountReqSeq.current) return;
        const safeUrl = sanitizeSameOriginUrl(res.url, activeWorkspaceId);
        const iframeMountTs = recordPerfMark(MARK_IFRAME_MOUNT);
        const cur = timingRef.current;
        if (cur && cur.workspaceId === activeWorkspaceId) {
          publishTiming({
            ...cur,
            iframeMountAtMs: iframeMountTs,
            ensureDurationMs: Math.max(0, iframeMountTs - cur.mountAtMs),
          });
        }
        if (defaultWs && activeWorkspaceId === defaultWs) {
          setDshWorkerReady(true);
        }
        setWorkerUrl(safeUrl);
        setFrameKey((k) => k + 1);
        setWorkbenchStatus({
          state: 'ready',
          port: res.port ?? null,
          url: safeUrl,
          error: null,
        });
      } catch (err) {
        if (seq !== mountReqSeq.current) return;
        if (defaultWs && activeWorkspaceId === defaultWs) {
          setDshWorkerReady(false);
        }
        const msg = err instanceof Error ? err.message : '启动工作台失败';
        setWorkerUrl(null);
        setError(msg);
        setWorkbenchStatus({ state: 'error', port: null, url: null, error: msg });
      } finally {
        if (seq === mountReqSeq.current) {
          setLoading(false);
        }
      }
    },
    [
      activeWorkspaceId,
      workbenchReloadKey,
      clearFallbackTimer,
      consumePendingDshCommand,
      publishTiming,
      setDshState,
      setDshWorkerReady,
      setWorkbenchStatus,
    ],
  );

  // Mount or reload whenever activeWorkspaceId or topbar reload trigger changes
  useEffect(() => {
    void ensureMount();
  }, [ensureMount]);

  // Handle topbar "restart/stop instance" action
  useEffect(() => {
    if (workbenchStopKey === lastStopKey.current) return;
    lastStopKey.current = workbenchStopKey;
    if (!activeWorkspaceId) return;

    let cancelled = false;
    const restart = async () => {
      clearFallbackTimer();
      frameReadyRef.current = false;
      frameDeliveredSessionsRef.current = false;
      setFrameReady(false);
      setDshState(null);
      setLoading(true);
      setError('');
      setWorkerUrl(null);
      if (dshDefaultWorkspaceIdRef.current === activeWorkspaceId) {
        setDshWorkerReady(false);
      }
      setWorkbenchStatus({ state: 'starting', port: null, url: null, error: null });
      try {
        await api.stopDsh(activeWorkspaceId);
        if (cancelled) return;
        toast('正在刷新工作区环境…', 'info');
        await ensureMount({ forceEnsure: true });
      } catch (err) {
        if (cancelled) return;
        const msg = err instanceof Error ? err.message : '重启工作台实例失败';
        setStopped(true);
        setLoading(false);
        setError(msg);
        setWorkbenchStatus({ state: 'error', port: null, url: null, error: msg });
        toast(msg, 'error');
      }
    };
    void restart();
    return () => {
      cancelled = true;
    };
  }, [
    workbenchStopKey,
    activeWorkspaceId,
    clearFallbackTimer,
    ensureMount,
    setDshState,
    setDshWorkerReady,
    setWorkbenchStatus,
    toast,
  ]);

  // Hydrate unified session list as backup ONLY when iframe did not supply sessions
  useEffect(() => {
    if (frameReady && !frameDeliveredSessionsRef.current) {
      void refreshDshSessions(false);
    }
  }, [frameReady, refreshDshSessions]);

  // Listen for same-origin postMessage events from DSH iframe
  useEffect(() => {
    const onMessage = (ev: MessageEvent) => {
      if (ev.origin !== window.location.origin) return;
      const frameWin = iframeRef.current?.contentWindow;
      if (!frameWin || ev.source !== frameWin) return;
      const data = ev.data as Record<string, unknown> | null;
      if (!data || typeof data !== 'object') return;

      if (data.type === 'sm75:dsh-ready') {
        const panels = Array.isArray(data.panels)
          ? data.panels
              .filter((p): p is Record<string, unknown> => Boolean(p && typeof p === 'object'))
              .map((p) => ({
                id: typeof p.id === 'string' ? p.id : '',
                label: typeof p.label === 'string' ? p.label : undefined,
              }))
              .filter((p) => p.id.length > 0)
          : undefined;
        const rightSidebarOpen =
          typeof data.rightSidebarOpen === 'boolean' ? data.rightSidebarOpen : undefined;
        const activePanelId =
          typeof data.activePanelId === 'string'
            ? data.activePanelId
            : data.activePanelId === null
              ? null
              : undefined;
        const sidebarCollapsed =
          typeof data.sidebarCollapsed === 'boolean' ? data.sidebarCollapsed : undefined;

        setDshState((prev) => ({
          ...(prev ?? {}),
          ...(panels ? { panels } : {}),
          ...(rightSidebarOpen !== undefined ? { rightSidebarOpen } : {}),
          ...(activePanelId !== undefined ? { activePanelId } : {}),
          ...(sidebarCollapsed !== undefined ? { sidebarCollapsed } : {}),
        }));

        const sessions = parseSessionsPayload(data.sessions);
        if (sessions !== null) {
          frameDeliveredSessionsRef.current = true;
          const activeSessionId =
            typeof data.activeSessionId === 'string' ? data.activeSessionId : null;
          setDshSessionsFromFrame(activeSessionId, sessions);
        }
        markFrameReady('postMessage');
      } else if (data.type === 'sm75:dsh-error') {
        if (skippedEnsureRef.current) {
          skippedEnsureRef.current = false;
          setDshWorkerReady(false);
          void ensureMount({ forceEnsure: true });
        }
      } else if (data.type === 'sm75:dsh-state') {
        setDshState((prev) => ({
          ...(prev ?? {}),
          activePanelId: typeof data.activePanelId === 'string' ? data.activePanelId : null,
          sidebarCollapsed:
            typeof data.sidebarCollapsed === 'boolean' ? data.sidebarCollapsed : undefined,
          rightSidebarOpen:
            typeof data.rightSidebarOpen === 'boolean'
              ? data.rightSidebarOpen
              : prev?.rightSidebarOpen,
        }));
      } else if (data.type === 'sm75:sessions-updated') {
        const sessions = parseSessionsPayload(data.sessions);
        const activeSessionId =
          typeof data.activeSessionId === 'string' ? data.activeSessionId : null;
        if (sessions !== null) {
          frameDeliveredSessionsRef.current = true;
          setDshSessionsFromFrame(activeSessionId, sessions);
        }
      }
    };
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, [ensureMount, markFrameReady, setDshState, setDshSessionsFromFrame, setDshWorkerReady]);

  // Listen for shell/plugin command bus events targeting the DSH iframe
  useEffect(() => {
    const onCmd = (ev: Event) => {
      const detail = (ev as CustomEvent<DshCommand>).detail;
      if (!detail || typeof detail !== 'object' || !detail.action) return;
      sendDshCommand(detail);
    };
    window.addEventListener('sm75:dsh-cmd', onCmd);
    return () => window.removeEventListener('sm75:dsh-cmd', onCmd);
  }, [sendDshCommand]);

  // Sync theme and fontPx whenever they change
  useEffect(() => {
    postSyncToFrame();
  }, [postSyncToFrame, workerUrl, frameKey]);

  useEffect(() => {
    return () => clearFallbackTimer();
  }, [clearFallbackTimer]);

  const handleFrameError = useCallback(() => {
    if (skippedEnsureRef.current) {
      skippedEnsureRef.current = false;
      setDshWorkerReady(false);
      void ensureMount({ forceEnsure: true });
    }
  }, [ensureMount, setDshWorkerReady]);

  const handleFrameLoad = useCallback(() => {
    // If warm fast-path skipped ensureDsh and the proxy returned a JSON error payload instead of HTML,
    // recover transparently once via serial ensureDsh.
    if (skippedEnsureRef.current) {
      try {
        const docType = iframeRef.current?.contentDocument?.contentType || '';
        if (docType.includes('application/json')) {
          skippedEnsureRef.current = false;
          setDshWorkerReady(false);
          void ensureMount({ forceEnsure: true });
          return;
        }
      } catch {
        // ignore cross-origin or detached frame checks
      }
    }

    const loadTs = recordPerfMark(MARK_IFRAME_LOAD);
    const cur = timingRef.current;
    if (cur && cur.iframeLoadAtMs === null) {
      const startBase = cur.iframeMountAtMs ?? cur.mountAtMs;
      publishTiming({
        ...cur,
        iframeLoadAtMs: loadTs,
        iframeLoadDurationMs: Math.max(0, loadTs - startBase),
      });
    }

    postSyncToFrame();
    clearFallbackTimer();
    if (!frameReadyRef.current) {
      // Tighten fallback reveal timer to 250ms now that sm75-brand no longer blocks on dsh-watcher
      readyFallbackTimer.current = window.setTimeout(() => {
        readyFallbackTimer.current = null;
        if (!frameReadyRef.current) {
          markFrameReady('fallback_250ms');
        }
      }, READY_FALLBACK_MS);
    }
  }, [
    ensureMount,
    setDshWorkerReady,
    publishTiming,
    postSyncToFrame,
    clearFallbackTimer,
    markFrameReady,
  ]);

  if (!activeWorkspaceId) {
    return (
      <div className="workbench-host" data-testid="workbench-container">
        <div className="workbench-overlay">
          <div style={{ fontSize: 'var(--text-lg)', fontWeight: 600 }}>未选择工作区</div>
          <div className="muted" style={{ fontSize: 'var(--text-sm)' }}>
            请先在顶部切换器中选择或前往设置创建一个工作区。
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="workbench-host" data-testid="workbench-container">
      {workerUrl && (
        <iframe
          ref={iframeRef}
          key={frameKey}
          src={workerUrl}
          title="VLLM-SM75-RT DSH 工作台"
          className="workbench-iframe"
          data-testid="workbench-iframe"
          allow="clipboard-read; clipboard-write"
          style={{
            opacity: frameReady ? 1 : 0,
            transition: 'opacity 180ms var(--ease)',
            background: 'var(--bg-app)',
          }}
          onLoad={handleFrameLoad}
          onError={handleFrameError}
        />
      )}

      {(loading || (workerUrl && !frameReady && !error)) && (
        <div className="workbench-overlay" data-testid="workbench-loading">
          <div className="workbench-spinner" />
          <div style={{ fontSize: 'var(--text-md)', fontWeight: 600 }}>
            {loading ? '正在准备工作区环境…' : '正在同步主题与工作台界面…'}
          </div>
          <div className="muted" style={{ fontSize: 'var(--text-xs)' }}>
            完成后将自动呈现
          </div>
        </div>
      )}

      {!loading && error && (
        <div className="workbench-overlay" data-testid="workbench-error">
          <div style={{ color: 'var(--danger)', fontSize: 'var(--text-md)', fontWeight: 600 }}>
            工作台挂载失败
          </div>
          <div
            className="muted"
            style={{ maxWidth: 460, fontSize: 'var(--text-sm)', lineHeight: 1.55 }}
          >
            {error}
          </div>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => void ensureMount({ forceEnsure: true })}
          >
            <RefreshCw size={14} />
            重试连接
          </button>
        </div>
      )}

      {!loading && !error && (!workerUrl || stopped) && (
        <div className="workbench-overlay">
          <div style={{ fontSize: 'var(--text-md)', fontWeight: 600 }}>工作区实例未运行</div>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => void ensureMount({ forceEnsure: true })}
          >
            启动工作台
          </button>
        </div>
      )}
    </div>
  );
};

export default WorkbenchView;

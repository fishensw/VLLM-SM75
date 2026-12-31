import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BarChart3,
  Boxes,
  Clock,
  Edit3,
  FlaskConical,
  ListTodo,
  LogOut,
  MessageSquare,
  Moon,
  MoreHorizontal,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRight,
  Plus,
  Puzzle,
  RefreshCw,
  RotateCcw,
  Search,
  Settings,
  Sun,
  TerminalSquare,
  Trash2,
  type LucideIcon,
} from 'lucide-react';
import type {
  ModelsTab,
  NavRoute,
  PluginsTab,
  SettingsTab,
  TestTab,
  UnifiedSessionItem,
} from './api/types';
import { api } from './api/client';
import { AuthScreen } from './components/AuthScreen';
import { ConfirmDialog } from './components/ConfirmDialog';
import { GpuStrip } from './components/GpuStrip';
import { ToastHost } from './components/ToastHost';
import { TopbarJobsDrawer } from './components/TopbarJobsDrawer';
import { useApp } from './state/AppContext';
import {
  formatSeconds,
  loadSourceLabel,
  stageLabel,
  useStopwatch,
} from './state/useStopwatch';

import WorkbenchView from './views/WorkbenchView';

// Non-default routes use route-level code splitting while default WorkbenchView mounts eagerly (zero chunk waterfall)
const ChatView = lazy(() => import('./views/ChatView'));
const ModelsView = lazy(() => import('./views/ModelsView'));
const MonitorView = lazy(() => import('./views/MonitorView'));
const TestingView = lazy(() => import('./views/TestingView'));
const UsageView = lazy(() => import('./views/UsageView'));
const PluginsView = lazy(() => import('./views/PluginsView'));
const SettingsView = lazy(() => import('./views/SettingsView'));

interface NavItemDef {
  id: NavRoute;
  label: string;
  icon: LucideIcon;
  adminOnly?: boolean;
  dividerBefore?: boolean;
}

// Flat 8-item single-level primary navigation (7 for non-admin) — ZERO menu-inside-menu
const NAV_ITEMS: NavItemDef[] = [
  { id: 'workbench', label: '智能体工作台', icon: TerminalSquare },
  { id: 'chat', label: '直连对话', icon: MessageSquare },
  { id: 'models', label: '模型与运行', icon: Boxes, dividerBefore: true },
  { id: 'monitor', label: '性能监控', icon: Activity },
  { id: 'testing', label: '模型测试', icon: FlaskConical },
  { id: 'usage', label: '使用统计', icon: BarChart3 },
  { id: 'plugins', label: '插件', icon: Puzzle, adminOnly: true, dividerBefore: true },
  { id: 'settings', label: '设置', icon: Settings },
];

const MODELS_TABS: Array<{ id: ModelsTab; label: string }> = [
  { id: 'configs', label: '运行配置' },
  { id: 'local', label: '本地模型' },
  { id: 'search', label: '模型搜索下载' },
];

const TESTING_TABS: Array<{ id: TestTab; label: string }> = [
  { id: 'benchlocal', label: 'BenchLocal' },
  { id: 'speedtest', label: 'LLM SpeedTest' },
];

const PLUGINS_TABS: Array<{ id: PluginsTab; label: string }> = [
  { id: 'mcp', label: 'MCP 服务' },
  { id: 'skills', label: '技能与扩展' },
  { id: 'eval', label: '评测扩展' },
];

const SETTINGS_TABS: Array<{ id: SettingsTab; label: string; adminOnly?: boolean }> = [
  { id: 'appearance', label: '外观' },
  { id: 'sampling', label: '采样' },
  { id: 'account', label: '账号' },
  { id: 'workspaces', label: '工作区' },
  { id: 'users', label: '用户', adminOnly: true },
  { id: 'security', label: '安全', adminOnly: true },
  { id: 'storage', label: '存储', adminOnly: true },
  { id: 'audit', label: '审计', adminOnly: true },
];

function fmtMs(ms: number | undefined): string {
  if (!ms || ms <= 0) return '—';
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
}

/** Inline Topbar Model Status & Live 0.1s Load Timer Pill (keeps StatusPill.tsx untouched) */
const TopbarStatusPill: React.FC = () => {
  const { runtime, loadTiming, serverOffsetMs, setRoute, requestMonitorDrawer } = useApp();
  const [open, setOpen] = useState(false);
  const anchorRef = useRef<HTMLDivElement>(null);

  const elapsedMs = useStopwatch(loadTiming.active, loadTiming.startedAtMs, serverOffsetMs);
  const phase = runtime?.phase ?? 'stopped';
  const summary = loadTiming.lastSummary;

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (anchorRef.current && !anchorRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', onDown);
    return () => document.removeEventListener('mousedown', onDown);
  }, [open]);

  if (loadTiming.active) {
    const curStage = loadTiming.currentStage || phase;
    const verb = loadTiming.fromProfileId ? '切换中' : '加载中';
    return (
      <div className="popover-anchor" ref={anchorRef}>
        <button
          type="button"
          className="status-pill loading tnum"
          data-testid="runtime-status-pill"
          onClick={() => setRoute('models')}
          title={loadTiming.toProfileName || '模型加载中，点击查看阶段进度'}
        >
          <span className="status-dot loading" />
          <span className="ellipsis">
            {verb} <strong className="mono">{formatSeconds(elapsedMs)}</strong> ·{' '}
            {stageLabel(curStage)}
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
          <div className="popover-panel align-right pos-below" style={{ minWidth: 300 }}>
            <div
              style={{
                fontSize: 'var(--text-sm)',
                fontWeight: 600,
                marginBottom: 6,
                color: 'var(--danger)',
              }}
            >
              引擎启动异常
            </div>
            <div
              style={{
                fontSize: 'var(--text-xs)',
                color: 'var(--text-secondary)',
                wordBreak: 'break-word',
                lineHeight: 1.5,
              }}
            >
              {runtime?.error || '请前往性能监控的诊断抽屉查看实时日志。'}
            </div>
            <div className="menu-divider" />
            <button
              type="button"
              className="menu-item"
              onClick={() => {
                setOpen(false);
                requestMonitorDrawer('logs');
                setRoute('monitor');
              }}
            >
              <span>前往性能监控排查</span>
            </button>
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
          onClick={() => {
            if (summary) {
              setOpen((v) => !v);
            } else {
              setRoute('models');
            }
          }}
          title={summary ? '点击查看 8 阶段加载耗时明细' : '点击打开模型与运行'}
        >
          <span className="status-dot ready" />
          <span className="ellipsis" style={{ minWidth: 0 }}>
            {modelLabel}
          </span>
          {summary && summary.total_load_ms > 0 && (
            <>
              <span className="gpu-strip-sep" />
              <Clock size={12} className="muted" />
              <span className="muted mono">{formatSeconds(summary.total_load_ms)}</span>
            </>
          )}
        </button>
        {open && summary && (
          <div
            className="popover-panel align-right pos-below tnum"
            data-testid="load-summary-popover"
            style={{ minWidth: 276 }}
          >
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: 8,
                marginBottom: 8,
                paddingBottom: 8,
                borderBottom: '1px solid var(--border-hairline)',
                fontSize: 'var(--text-sm)',
              }}
            >
              <strong style={{ fontWeight: 600 }} className="ellipsis">
                {summary.profile_name}
              </strong>
              <span className="chip chip-accent">{loadSourceLabel(summary.load_source)}</span>
            </div>
            <div className="breakdown-row">
              <span>1. 停止旧模型</span>
              <span className="mono">{fmtMs(summary.stop_old_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>2. PLE 预载</span>
              <span className="mono">{fmtMs(summary.ple_ram_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>3. 权重读取</span>
              <span className="mono">{fmtMs(summary.pack_or_io_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>4. H2D 量化</span>
              <span className="mono">{fmtMs(summary.h2d_quant_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>5. KV 缓存分配</span>
              <span className="mono">{fmtMs(summary.kv_alloc_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>6. CUDA Graph 预热</span>
              <span className="mono">{fmtMs(summary.cudagraph_warmup_ms)}</span>
            </div>
            <div className="breakdown-row">
              <span>7. 视觉编码加载</span>
              <span className="mono">{fmtMs(summary.vision_load_ms)}</span>
            </div>
            <div className="breakdown-row total">
              <span>8. 端到端总计</span>
              <span className="mono">{fmtMs(summary.total_load_ms)}</span>
            </div>
            <div className="menu-divider" />
            <button
              type="button"
              className="menu-item"
              onClick={() => {
                setOpen(false);
                setRoute('models');
              }}
            >
              <span>管理模型与运行参数</span>
            </button>
          </div>
        )}
      </div>
    );
  }

  return (
    <button
      type="button"
      className="status-pill tnum"
      data-testid="runtime-status-pill"
      onClick={() => setRoute('models')}
      title="点击前往模型与运行启动模型"
    >
      <span className="status-dot" />
      <span>未运行</span>
      {summary && summary.total_load_ms > 0 && (
        <>
          <span className="gpu-strip-sep" />
          <span className="muted mono">上次 {formatSeconds(summary.total_load_ms)}</span>
        </>
      )}
    </button>
  );
};

const AppShell: React.FC = () => {
  const {
    user,
    isAdmin,
    version,
    route,
    setRoute,
    lastChatRoute,
    modelsTab,
    setModelsTab,
    testingTab,
    setTestingTab,
    pluginsTab,
    setPluginsTab,
    settingsTab,
    setSettingsTab,
    theme,
    toggleTheme,
    fontPx,
    effectiveSidebarCollapsed,
    toggleSidebar,
    workspaces,
    activeWorkspaceId,
    setActiveWorkspaceId,
    dshWorkerReady,
    dshDefaultWorkspaceId,
    setDshWorkerReady,
    activeDirectConvId,
    setActiveDirectConvId,
    startNewDirectConversation,
    renameDirectConversation,
    deleteDirectConversation,
    activeDshSessionId,
    selectDshSession,
    startNewDshSession,
    renameDshSession,
    archiveDshSession,
    unifiedSessions,
    triggerWorkbenchReload,
    stopActiveWorkbench,
    dispatchDshCommand,
    workbenchStatus,
    dshState,
    activeJobs,
    jobsDrawerOpen,
    setJobsDrawerOpen,
    sseConnected,
    logout,
  } = useApp();

  const [userMenuOpen, setUserMenuOpen] = useState(false);
  const [wbMenuOpen, setWbMenuOpen] = useState(false);
  const [hasVisitedWorkbench, setHasVisitedWorkbench] = useState(() => route === 'workbench');
  const [hasVisitedChat, setHasVisitedChat] = useState(() => route === 'chat');
  const [hasVisitedTesting, setHasVisitedTesting] = useState(() => route === 'testing' && isAdmin);
  const [sessionSearch, setSessionSearch] = useState('');
  const [renamingKey, setRenamingKey] = useState<string | null>(null);
  const [renamingTitle, setRenamingTitle] = useState('');
  const [sessionDeleteTarget, setSessionDeleteTarget] = useState<UnifiedSessionItem | null>(null);

  const menuRef = useRef<HTMLDivElement>(null);
  const wbMenuRef = useRef<HTMLDivElement>(null);
  const prewarmTriggeredRef = useRef(false);

  const sessionScenario: 'workbench' | 'chat' =
    route === 'chat' ? 'chat' : route === 'workbench' ? 'workbench' : lastChatRoute;
  const isChatRoute = route === 'workbench' || route === 'chat';
  const targetSessionKind = sessionScenario === 'chat' ? 'direct' : 'agent';

  const triggerDshPrewarmOnce = useCallback(() => {
    if (prewarmTriggeredRef.current || dshWorkerReady || hasVisitedWorkbench) {
      return;
    }
    prewarmTriggeredRef.current = true;
    const targetWsId = activeWorkspaceId || dshDefaultWorkspaceId || undefined;
    void api.prewarmDsh(targetWsId).then((res) => {
      if (res.ok && res.ready) {
        const matchesDefault =
          !dshDefaultWorkspaceId ||
          !res.workspaceId ||
          res.workspaceId === dshDefaultWorkspaceId;
        if (matchesDefault) {
          setDshWorkerReady(true);
        }
      }
    });
  }, [
    dshWorkerReady,
    hasVisitedWorkbench,
    activeWorkspaceId,
    dshDefaultWorkspaceId,
    setDshWorkerReady,
  ]);

  // Pillar 5: When landing on a non-workbench tab (e.g. #/models), prewarm DSH once during idle time
  useEffect(() => {
    if (
      route === 'workbench' ||
      hasVisitedWorkbench ||
      dshWorkerReady ||
      prewarmTriggeredRef.current
    ) {
      return;
    }
    const win = window as Window & {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
      cancelIdleCallback?: (handle: number) => void;
    };
    if (typeof win.requestIdleCallback === 'function') {
      const idleId = win.requestIdleCallback(
        () => {
          triggerDshPrewarmOnce();
        },
        { timeout: 2000 },
      );
      return () => {
        if (typeof win.cancelIdleCallback === 'function') {
          win.cancelIdleCallback(idleId);
        }
      };
    }
    const timerId = window.setTimeout(() => {
      triggerDshPrewarmOnce();
    }, 1500);
    return () => window.clearTimeout(timerId);
  }, [route, hasVisitedWorkbench, dshWorkerReady, triggerDshPrewarmOnce]);

  useEffect(() => {
    if (route === 'workbench') {
      setHasVisitedWorkbench(true);
    } else {
      setWbMenuOpen(false);
    }
    if (route === 'chat') {
      setHasVisitedChat(true);
    }
    if (!isAdmin) {
      setHasVisitedTesting(false);
    } else if (route === 'testing') {
      setHasVisitedTesting(true);
    }
  }, [route, isAdmin]);

  useEffect(() => {
    setSessionSearch('');
    setRenamingKey(null);
  }, [sessionScenario]);

  useEffect(() => {
    if (!userMenuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setUserMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', onDown);
    return () => document.removeEventListener('mousedown', onDown);
  }, [userMenuOpen]);

  useEffect(() => {
    if (!wbMenuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (wbMenuRef.current && !wbMenuRef.current.contains(e.target as Node)) {
        setWbMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setWbMenuOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [wbMenuOpen]);

  const scenarioSessions = useMemo(
    () => unifiedSessions.filter((s) => s.kind === targetSessionKind),
    [unifiedSessions, targetSessionKind],
  );

  const filteredSessions = useMemo(() => {
    const q = sessionSearch.trim().toLowerCase();
    if (!q) return scenarioSessions;
    return scenarioSessions.filter((s) => s.title.toLowerCase().includes(q));
  }, [scenarioSessions, sessionSearch]);

  const showWorkspaceSwitcher =
    (route === 'workbench' || route === 'chat') && workspaces.length > 0;
  const showAgentActions = route === 'workbench' && workspaces.length > 0;
  const isFlush =
    route === 'workbench' || route === 'chat' || route === 'testing' || route === 'settings';
  const avatarInitial = (user?.displayName || user?.username || 'U').trim().charAt(0) || 'U';
  const workbenchBusy = workbenchStatus.state === 'starting';

  // Compute divider placement cleanly even when adminOnly plugins item is hidden
  const visibleNavItems = NAV_ITEMS.filter((item) => !item.adminOnly || isAdmin);
  const visibleSettingsTabs = SETTINGS_TABS.filter((item) => !item.adminOnly || isAdmin);
  const needsDividerBefore = (item: NavItemDef, idx: number) => {
    if (item.id === 'models') return true;
    if (item.id === 'plugins') return true;
    if (item.id === 'settings' && idx > 0 && visibleNavItems[idx - 1].id !== 'plugins') return true;
    return false;
  };

  const handleNewSession = () => {
    if (sessionScenario === 'chat') {
      startNewDirectConversation();
    } else {
      startNewDshSession();
    }
  };

  const handleSelectSession = (item: UnifiedSessionItem) => {
    if (item.kind === 'agent') {
      selectDshSession(item.id);
    } else {
      setRoute('chat');
      setActiveDirectConvId(item.id);
    }
  };

  const handleCommitRename = async (item: UnifiedSessionItem) => {
    const nextTitle = renamingTitle.trim();
    setRenamingKey(null);
    if (!nextTitle || nextTitle === item.title) return;
    if (item.kind === 'agent') {
      await renameDshSession(item.id, nextTitle);
    } else {
      await renameDirectConversation(item.id, nextTitle);
    }
  };

  const handleConfirmDeleteSession = async () => {
    const target = sessionDeleteTarget;
    setSessionDeleteTarget(null);
    if (!target) return;
    if (target.kind === 'agent') {
      await archiveDshSession(target.id);
    } else {
      await deleteDirectConversation(target.id);
    }
  };

  const schedulePanelId =
    dshState?.panels?.find((p) => p.id === 'schedule' || p.id === 'automations')?.id || 'schedule';

  const renderTopbarLeft = () => {
    if (route === 'workbench') {
      return (
        <div className="topbar-ws-group">
          {showWorkspaceSwitcher && (
            <select
              className="select select-compact"
              data-testid="workspace-switcher"
              value={activeWorkspaceId}
              onChange={(e) => setActiveWorkspaceId(e.target.value)}
              aria-label="切换工作区"
              style={{ maxWidth: 'clamp(112px, 12vw, 168px)' }}
            >
              {workspaces.map((ws) => (
                <option key={ws.id} value={ws.id}>
                  {ws.name}
                </option>
              ))}
            </select>
          )}
          {showAgentActions && (
            <>
              <button
                type="button"
                className={`btn btn-sm topbar-wb-action${dshState?.rightSidebarOpen ? ' active' : ''}`}
                data-testid="workbench-rightbar-btn"
                disabled={workbenchBusy || !activeWorkspaceId}
                onClick={() => dispatchDshCommand({ action: 'toggleRightSidebar', track: 'files' })}
                title="展开或收起右侧文件与终端栏"
              >
                <PanelRight size={13} />
                <span>文件/终端</span>
              </button>
              <div className="popover-anchor" ref={wbMenuRef}>
                <button
                  type="button"
                  className="btn btn-ghost btn-icon xs"
                  data-testid="workbench-more-btn"
                  disabled={workbenchBusy || !activeWorkspaceId}
                  onClick={() => setWbMenuOpen((v) => !v)}
                  title="更多工作台操作"
                  aria-label="更多工作台操作"
                  aria-haspopup="menu"
                  aria-expanded={wbMenuOpen}
                >
                  <MoreHorizontal size={15} />
                </button>
                {wbMenuOpen && (
                  <div
                    className="popover-panel align-left pos-below"
                    role="menu"
                    style={{ minWidth: 180 }}
                  >
                    <button
                      type="button"
                      className="menu-item"
                      role="menuitem"
                      onClick={() => {
                        setWbMenuOpen(false);
                        dispatchDshCommand({ action: 'selectPanel', panelId: schedulePanelId });
                      }}
                    >
                      <span>自动化任务</span>
                    </button>
                    {dshState?.activePanelId && (
                      <button
                        type="button"
                        className="menu-item"
                        role="menuitem"
                        onClick={() => {
                          setWbMenuOpen(false);
                          dispatchDshCommand({ action: 'selectPanel', panelId: null });
                        }}
                      >
                        <span>返回对话</span>
                      </button>
                    )}
                    <button
                      type="button"
                      className="menu-item"
                      role="menuitem"
                      onClick={() => {
                        setWbMenuOpen(false);
                        dispatchDshCommand({ action: 'openSettings' });
                      }}
                    >
                      <span>工作台设置</span>
                    </button>
                    <div className="menu-divider" />
                    <button
                      type="button"
                      className="menu-item"
                      role="menuitem"
                      data-testid="workbench-reload-btn"
                      disabled={workbenchBusy || !activeWorkspaceId}
                      onClick={() => {
                        setWbMenuOpen(false);
                        triggerWorkbenchReload();
                      }}
                    >
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
                        <RefreshCw size={14} className={workbenchBusy ? 'spin' : ''} />
                        重载界面
                      </span>
                    </button>
                    <button
                      type="button"
                      className="menu-item"
                      role="menuitem"
                      data-testid="workbench-restart-btn"
                      disabled={workbenchBusy || !activeWorkspaceId}
                      onClick={() => {
                        setWbMenuOpen(false);
                        stopActiveWorkbench();
                      }}
                    >
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
                        <RotateCcw size={14} />
                        重启实例
                      </span>
                    </button>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      );
    }

    if (route === 'chat') {
      return (
        <div className="topbar-ws-group">
          {showWorkspaceSwitcher && (
            <select
              className="select select-compact"
              data-testid="workspace-switcher"
              value={activeWorkspaceId}
              onChange={(e) => setActiveWorkspaceId(e.target.value)}
              aria-label="切换工作区"
              style={{ maxWidth: 'clamp(112px, 12vw, 168px)' }}
            >
              {workspaces.map((ws) => (
                <option key={ws.id} value={ws.id}>
                  {ws.name}
                </option>
              ))}
            </select>
          )}
          <span className="topbar-section-label">直连对话</span>
        </div>
      );
    }

    if (route === 'models') {
      return (
        <div
          className="topbar-context-tabs"
          role="tablist"
          aria-label="模型与运行视图"
          data-testid="topbar-models-tabs"
        >
          {MODELS_TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={modelsTab === t.id}
              className={`seg-tab${modelsTab === t.id ? ' active' : ''}`}
              onClick={() => setModelsTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
      );
    }

    if (route === 'testing') {
      return (
        <div
          className="topbar-context-tabs"
          role="tablist"
          aria-label="模型测试工具"
          data-testid="topbar-testing-tabs"
        >
          {TESTING_TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={testingTab === t.id}
              className={`seg-tab${testingTab === t.id ? ' active' : ''}`}
              onClick={() => setTestingTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
      );
    }

    if (route === 'plugins') {
      return (
        <div
          className="topbar-context-tabs"
          role="tablist"
          aria-label="插件分类"
          data-testid="topbar-plugins-tabs"
        >
          {PLUGINS_TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={pluginsTab === t.id}
              className={`seg-tab${pluginsTab === t.id ? ' active' : ''}`}
              onClick={() => setPluginsTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
      );
    }

    if (route === 'settings') {
      return (
        <div
          className="topbar-context-tabs"
          role="tablist"
          aria-label="设置分类"
          data-testid="topbar-settings-tabs"
        >
          {visibleSettingsTabs.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={settingsTab === t.id}
              className={`seg-tab${settingsTab === t.id ? ' active' : ''}`}
              onClick={() => setSettingsTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
      );
    }

    if (route === 'monitor') {
      return <span className="topbar-section-label">性能监控</span>;
    }

    if (route === 'usage') {
      return <span className="topbar-section-label">使用统计</span>;
    }

    return null;
  };

  const renderNonWorkbenchView = () => {
    switch (route) {
      case 'models':
        return <ModelsView />;
      case 'monitor':
        return <MonitorView />;
      case 'usage':
        return <UsageView />;
      case 'plugins':
        return isAdmin ? <PluginsView /> : null;
      case 'settings':
        return <SettingsView />;
      default:
        return null;
    }
  };

  const showDirectChat = route === 'chat';
  const showAgentWorkbench = route === 'workbench';

  return (
    <div className={`app-shell${effectiveSidebarCollapsed ? ' collapsed' : ''}`}>
      {/* Single-Layer Outer Sidebar (236px <-> 54px) */}
      <aside className="app-sidebar" data-testid="sidebar">
        <div className="sidebar-brand">
          <div className="sidebar-brand-id">
            <img
              src="/brand/favicon.svg"
              alt="VLLM-SM75-RT"
              width={26}
              height={26}
              className="brand-logo"
            />
            {!effectiveSidebarCollapsed && (
              <div className="brand-lockup">
                <span className="brand-name ellipsis">VLLM-SM75-RT</span>
              </div>
            )}
          </div>
          {!effectiveSidebarCollapsed && (
            <button
              type="button"
              className="sidebar-collapse-btn"
              data-testid="sidebar-collapse-btn"
              onClick={toggleSidebar}
              title="收起导航栏"
              aria-label="收起导航栏"
            >
              <PanelLeftClose size={15} />
            </button>
          )}
        </div>

        <nav className="sidebar-nav" aria-label="主导航">
          {visibleNavItems.map((item, idx) => {
            const Icon = item.icon;
            const active = route === item.id;
            return (
              <React.Fragment key={item.id}>
                {needsDividerBefore(item, idx) && <div className="nav-divider" role="separator" />}
                <button
                  type="button"
                  className={`nav-item${active ? ' active' : ''}`}
                  data-testid={`nav-${item.id}`}
                  aria-current={active ? 'page' : undefined}
                  aria-label={item.label}
                  title={effectiveSidebarCollapsed ? item.label : undefined}
                  onMouseEnter={item.id === 'workbench' ? triggerDshPrewarmOnce : undefined}
                  onFocus={item.id === 'workbench' ? triggerDshPrewarmOnce : undefined}
                  onClick={() => setRoute(item.id)}
                >
                  <Icon size={16} strokeWidth={active ? 2.1 : 1.85} />
                  {!effectiveSidebarCollapsed && <span className="ellipsis">{item.label}</span>}
                </button>
              </React.Fragment>
            );
          })}
        </nav>

        {/* Scenario-Scoped Session List (Agent tasks on workbench, Direct conversations on chat) */}
        {!effectiveSidebarCollapsed && (
          <section
            className="sidebar-sessions"
            data-testid="sidebar-sessions"
            aria-label={sessionScenario === 'chat' ? '直连对话列表' : '智能体任务列表'}
          >
            <div className="sidebar-sessions-head">
              {!isChatRoute && (
                <div className="sidebar-sessions-scope-label" data-testid="sidebar-sessions-scope">
                  {sessionScenario === 'chat' ? '直连对话' : '智能体任务'}
                </div>
              )}
              <div className="sidebar-sessions-actions">
                <button
                  type="button"
                  className="sidebar-session-new-btn"
                  data-testid="sidebar-new-session-btn"
                  onClick={handleNewSession}
                  title={sessionScenario === 'chat' ? '新建直连对话' : '新建智能体任务'}
                >
                  <Plus size={14} />
                  <span>{sessionScenario === 'chat' ? '新对话' : '新任务'}</span>
                </button>
              </div>
              {(scenarioSessions.length > 0 || sessionSearch.length > 0) && (
                <div className="sidebar-session-search-wrap">
                  <Search size={13} className="sidebar-session-search-icon" />
                  <input
                    type="search"
                    autoComplete="off"
                    className="sidebar-session-search"
                    placeholder={sessionScenario === 'chat' ? '筛选对话…' : '筛选任务…'}
                    value={sessionSearch}
                    onChange={(e) => setSessionSearch(e.target.value)}
                  />
                </div>
              )}
            </div>

            <div className="sidebar-sessions-list">
              {filteredSessions.length === 0 ? (
                <div className="sidebar-sessions-empty">
                  {sessionSearch
                    ? sessionScenario === 'chat'
                      ? '无匹配对话'
                      : '无匹配任务'
                    : sessionScenario === 'chat'
                      ? '暂无对话'
                      : '暂无任务'}
                </div>
              ) : (
                filteredSessions.map((item) => {
                  const rowKey = `${item.kind}:${item.id}`;
                  const isRenaming = renamingKey === rowKey;
                  const isActive =
                    (item.kind === 'agent' &&
                      route === 'workbench' &&
                      item.id === activeDshSessionId) ||
                    (item.kind === 'direct' && route === 'chat' && item.id === activeDirectConvId);
                  return (
                    <div
                      key={rowKey}
                      role="button"
                      tabIndex={0}
                      className={`sidebar-session-row${isActive ? ' active' : ''}`}
                      data-testid="sidebar-session-row"
                      onClick={() => {
                        if (!isRenaming) handleSelectSession(item);
                      }}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && !isRenaming) handleSelectSession(item);
                      }}
                    >
                      {isRenaming ? (
                        <input
                          type="text"
                          autoComplete="off"
                          className="sidebar-session-rename-input"
                          value={renamingTitle}
                          onClick={(e) => e.stopPropagation()}
                          onChange={(e) => setRenamingTitle(e.target.value)}
                          onBlur={() => void handleCommitRename(item)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') void handleCommitRename(item);
                            if (e.key === 'Escape') setRenamingKey(null);
                          }}
                          autoFocus
                        />
                      ) : (
                        <>
                          {item.busy && (
                            <span
                              className="sidebar-session-busy-dot"
                              title="正在运行"
                              aria-label="正在运行"
                            />
                          )}
                          <span className="sidebar-session-title ellipsis" title={item.title}>
                            {item.title}
                          </span>
                          <div className="sidebar-session-actions">
                            <button
                              type="button"
                              className="sidebar-session-act-btn"
                              title="重命名"
                              aria-label={`重命名 ${item.title}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                setRenamingKey(rowKey);
                                setRenamingTitle(item.title);
                              }}
                            >
                              <Edit3 size={12} />
                            </button>
                            <button
                              type="button"
                              className="sidebar-session-act-btn danger"
                              title={item.kind === 'agent' ? '归档会话' : '删除会话'}
                              aria-label={`${item.kind === 'agent' ? '归档' : '删除'} ${item.title}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                setSessionDeleteTarget(item);
                              }}
                            >
                              <Trash2 size={12} />
                            </button>
                          </div>
                        </>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </section>
        )}

        <div className="sidebar-footer">
          <div
            className="sidebar-telemetry-state"
            title={sseConnected ? '实时遥测流已连接' : '正在重连遥测流'}
          >
            <span className={`sse-dot${sseConnected ? ' online' : ''}`} />
            {!effectiveSidebarCollapsed && (
              <span className="brand-version ellipsis">{version || 'v0.2.2'}</span>
            )}
          </div>
          {effectiveSidebarCollapsed && (
            <button
              type="button"
              className="sidebar-collapse-btn"
              data-testid="sidebar-collapse-btn"
              onClick={toggleSidebar}
              title="展开导航栏"
              aria-label="展开导航栏"
            >
              <PanelLeftOpen size={15} />
            </button>
          )}
        </div>
      </aside>

      {/* Main Column */}
      <div className="app-main">
        {/* Single 44px Context Topbar */}
        <header className="app-topbar" data-testid="topbar">
          <div className="topbar-left">{renderTopbarLeft()}</div>

          <div className="topbar-right">
            <TopbarStatusPill />

            <GpuStrip />

            <button
              type="button"
              className="btn btn-ghost btn-sm topbar-jobs-btn"
              data-testid="topbar-jobs-btn"
              onClick={() => setJobsDrawerOpen(!jobsDrawerOpen)}
              title="后台任务中心"
              aria-label="打开后台任务抽屉"
              style={{ gap: 5, height: 28, padding: '0 7px' }}
            >
              <ListTodo size={15} />
              {activeJobs.length > 0 && <span className="badge-count">{activeJobs.length}</span>}
            </button>

            <button
              type="button"
              className="btn btn-ghost btn-icon xs"
              data-testid="theme-toggle"
              onClick={toggleTheme}
              title={theme === 'dark' ? '切换浅色主题' : '切换深色主题'}
              aria-label="切换主题"
            >
              {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
            </button>

            <div className="popover-anchor" ref={menuRef}>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                data-testid="user-menu-btn"
                title={user?.displayName || user?.username || '账号'}
                onClick={() => setUserMenuOpen((v) => !v)}
                style={{ height: 28, padding: '0 6px 0 4px', gap: 6 }}
              >
                <span className="user-avatar">{avatarInitial}</span>
                <span
                  className="ellipsis topbar-user-name"
                  style={{ maxWidth: 104, fontSize: 'var(--text-xs)' }}
                >
                  {user?.displayName || user?.username || '账号'}
                </span>
              </button>
              {userMenuOpen && (
                <div className="popover-panel align-right pos-below" style={{ minWidth: 210 }}>
                  <div style={{ padding: '6px 10px 8px' }}>
                    <div
                      style={{
                        color: 'var(--text-primary)',
                        fontWeight: 600,
                        fontSize: 'var(--text-sm)',
                      }}
                    >
                      {user?.displayName || user?.username}
                    </div>
                    <div
                      className="muted mono"
                      style={{
                        fontSize: 'var(--text-xs)',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        marginTop: 2,
                      }}
                    >
                      <span>{user?.username}</span>
                      <span className="chip">{user?.role}</span>
                    </div>
                    <div className="muted tnum" style={{ fontSize: 'var(--text-xs)', marginTop: 4 }}>
                      当前字号 {fontPx}px
                    </div>
                  </div>
                  <div className="menu-divider" />
                  <button
                    type="button"
                    className="menu-item"
                    onClick={() => {
                      setUserMenuOpen(false);
                      setRoute('settings');
                    }}
                  >
                    <span>设置与偏好</span>
                  </button>
                  <button
                    type="button"
                    className="menu-item"
                    style={{ color: 'var(--danger)' }}
                    onClick={() => {
                      setUserMenuOpen(false);
                      setHasVisitedTesting(false);
                      void logout();
                    }}
                  >
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
                      <LogOut size={14} />
                      退出登录
                    </span>
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        {/* Main Content: Keep-Alive Agent Workbench + Direct Chat + Lazy Views */}
        <main className={`app-content${isFlush ? ' flush' : ''}`}>
          {hasVisitedWorkbench && (
            <div
              className="workbench-keepalive"
              style={{ display: showAgentWorkbench ? 'flex' : 'none' }}
              aria-hidden={!showAgentWorkbench}
            >
              <WorkbenchView />
            </div>
          )}

          {hasVisitedChat && (
            <div
              className="workbench-keepalive chat-keepalive"
              data-testid="chat-keepalive"
              style={{ display: showDirectChat ? 'flex' : 'none' }}
              aria-hidden={!showDirectChat}
            >
              <Suspense fallback={<div className="empty-state">加载直连对话…</div>}>
                <ChatView />
              </Suspense>
            </div>
          )}

          {hasVisitedTesting && isAdmin && (
            <div
              className="workbench-keepalive testing-keepalive"
              data-testid="testing-keepalive"
              style={{ display: route === 'testing' ? 'flex' : 'none' }}
              aria-hidden={route !== 'testing'}
            >
              <Suspense fallback={<div className="empty-state">加载模型测试…</div>}>
                <TestingView />
              </Suspense>
            </div>
          )}

          {route === 'testing' && !isAdmin && (
            <Suspense fallback={<div className="empty-state">加载模型测试…</div>}>
              <TestingView />
            </Suspense>
          )}

          {route !== 'workbench' && route !== 'chat' && route !== 'testing' && (
            <Suspense fallback={<div className="empty-state">加载视图…</div>}>
              {renderNonWorkbenchView()}
            </Suspense>
          )}
        </main>
      </div>

      <TopbarJobsDrawer />

      <ConfirmDialog
        open={Boolean(sessionDeleteTarget)}
        title={sessionDeleteTarget?.kind === 'agent' ? '归档会话' : '删除会话'}
        message={
          sessionDeleteTarget?.kind === 'agent'
            ? `确认归档智能体会话「${sessionDeleteTarget?.title || ''}」？`
            : `确认删除直连对话「${sessionDeleteTarget?.title || ''}」？此操作不可撤销。`
        }
        confirmLabel={sessionDeleteTarget?.kind === 'agent' ? '归档' : '删除'}
        danger={sessionDeleteTarget?.kind !== 'agent'}
        onCancel={() => setSessionDeleteTarget(null)}
        onConfirm={() => void handleConfirmDeleteSession()}
      />
    </div>
  );
};

const BootstrapAdminGate: React.FC = () => {
  const { version, refreshAuth, logout, toast } = useApp();
  const [username, setUsername] = useState('admin');
  const [displayName, setDisplayName] = useState('Administrator');
  const [password, setPassword] = useState('');
  const [confirmPw, setConfirmPw] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    if (password !== confirmPw) {
      setError('两次输入的密码不一致');
      return;
    }
    setBusy(true);
    try {
      await api.register({
        username: username.trim(),
        password,
        displayName: displayName.trim() || undefined,
      });
      await api.login({ username: username.trim(), password });
      await refreshAuth();
      toast('已初始化管理员账号', 'ok');
    } catch (err) {
      setError(err instanceof Error ? err.message : '初始化管理员失败');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="auth-screen">
      <form className="auth-box" onSubmit={handleSubmit} data-testid="bootstrap-admin-gate">
        <div className="auth-brand">
          <img
            src="/brand/favicon.svg"
            alt="VLLM-SM75-RT"
            width={64}
            height={64}
            className="auth-brand-logo"
          />
          <div className="auth-brand-title">
            <span>初始化管理员账号</span>
            <span className="chip chip-accent mono">{version}</span>
          </div>
          <div className="muted" style={{ fontSize: 'var(--text-sm)', lineHeight: 1.5 }}>
            当前使用启动令牌临时会话。请先创建管理员账号，再进入工作区、会话与密钥管理。
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <label className="field">
            <span className="field-label">管理员用户名</span>
            <input
              className="input input-lg"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoComplete="username"
              required
            />
          </label>
          <label className="field">
            <span className="field-label">显示名称</span>
            <input
              className="input input-lg"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              autoComplete="name"
            />
          </label>
          <label className="field">
            <span className="field-label">密码</span>
            <input
              type="password"
              className="input input-lg"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete="new-password"
              required
              autoFocus
            />
          </label>
          <label className="field">
            <span className="field-label">确认密码</span>
            <input
              type="password"
              className="input input-lg"
              value={confirmPw}
              onChange={(e) => setConfirmPw(e.target.value)}
              autoComplete="new-password"
              required
            />
          </label>
        </div>

        {error && (
          <div className="auth-error" role="alert">
            {error}
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => void logout()}>
            退出令牌会话
          </button>
          <button type="submit" className="btn btn-primary btn-lg" disabled={busy}>
            {busy ? '正在创建…' : '创建并进入控制台'}
          </button>
        </div>
      </form>
    </div>
  );
};

export const App: React.FC = () => {
  const { authLoading, authenticated, accountConfigured, user } = useApp();

  if (authLoading) {
    return (
      <div className="auth-screen">
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 14 }}>
          <img
            src="/brand/favicon.svg"
            alt="VLLM-SM75-RT"
            width={56}
            height={56}
            className="auth-brand-logo"
          />
          <span className="muted" style={{ fontSize: 'var(--text-sm)' }}>
            正在连接控制台…
          </span>
        </div>
      </div>
    );
  }

  const needsBootstrapAdmin = authenticated && !accountConfigured && user?.userId === 'local-admin';

  return (
    <>
      {!authenticated ? <AuthScreen /> : needsBootstrapAdmin ? <BootstrapAdminGate /> : <AppShell />}
      <ToastHost />
    </>
  );
};

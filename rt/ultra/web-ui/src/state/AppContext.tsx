import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { ApiError, api } from '../api/client';
import type {
  ActiveJobSummary,
  AuthPrincipal,
  BenchLocalEvent,
  ConversationRow,
  DefaultSamplingConfig,
  DshSessionItem,
  GpuTelemetryEvent,
  JobUpdateEvent,
  LoadTimingInfo,
  MetricsTickEvent,
  ModelsTab,
  NavRoute,
  PluginsTab,
  RuntimeSnapshot,
  SettingsTab,
  TestTab,
  ThemeMode,
  UnifiedSessionItem,
  UserPreferences,
  WorkspaceMode,
  WorkspaceRow,
} from '../api/types';
import { isTransitionActive } from './useStopwatch';

export interface ResolvedSamplingConfig {
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  max_tokens: number;
  presence_penalty: number;
  frequency_penalty: number;
  repetition_penalty: number;
  system_prompt: string;
}

export interface SamplingPresetDef {
  id: string;
  label: string;
  params: Omit<ResolvedSamplingConfig, 'system_prompt'>;
}

export const SYSTEM_DEFAULT_SAMPLING: ResolvedSamplingConfig = {
  temperature: 0.7,
  top_p: 0.9,
  top_k: 40,
  min_p: 0.05,
  max_tokens: 16384,
  presence_penalty: 0,
  frequency_penalty: 0,
  repetition_penalty: 1,
  system_prompt: '',
};

export const SAMPLING_PRESETS: SamplingPresetDef[] = [
  {
    id: 'balanced',
    label: '均衡',
    params: {
      temperature: 0.7,
      top_p: 0.9,
      top_k: 40,
      min_p: 0.05,
      max_tokens: 16384,
      presence_penalty: 0,
      frequency_penalty: 0,
      repetition_penalty: 1,
    },
  },
  {
    id: 'code',
    label: '精确代码',
    params: {
      temperature: 0.2,
      top_p: 0.85,
      top_k: 20,
      min_p: 0.05,
      max_tokens: 16384,
      presence_penalty: 0,
      frequency_penalty: 0,
      repetition_penalty: 1,
    },
  },
  {
    id: 'creative',
    label: '创意发散',
    params: {
      temperature: 1.0,
      top_p: 0.95,
      top_k: 64,
      min_p: 0.02,
      max_tokens: 16384,
      presence_penalty: 0.4,
      frequency_penalty: 0.2,
      repetition_penalty: 1,
    },
  },
  {
    id: 'summary',
    label: '长文总结',
    params: {
      temperature: 0.4,
      top_p: 0.9,
      top_k: 40,
      min_p: 0.05,
      max_tokens: 16384,
      presence_penalty: 0,
      frequency_penalty: 0.1,
      repetition_penalty: 1.05,
    },
  },
];

const SAMPLING_NUMERIC_KEYS = [
  'temperature',
  'top_p',
  'top_k',
  'min_p',
  'max_tokens',
  'presence_penalty',
  'frequency_penalty',
  'repetition_penalty',
] as const;

function sanitizeSamplingOverlay(raw: unknown): DefaultSamplingConfig | null {
  if (!raw || typeof raw !== 'object') return null;
  const src = raw as Record<string, unknown>;
  const out: DefaultSamplingConfig = {};
  for (const key of SAMPLING_NUMERIC_KEYS) {
    const val = src[key];
    if (typeof val === 'number' && Number.isFinite(val)) {
      out[key] = val;
    } else if (val === null) {
      out[key] = null;
    }
  }
  if (typeof src.system_prompt === 'string') {
    out.system_prompt = src.system_prompt;
  } else if (src.system_prompt === null) {
    out.system_prompt = null;
  }
  if (typeof src.apply_to_gateway === 'boolean') {
    out.apply_to_gateway = src.apply_to_gateway;
  }
  return out;
}

export function mergeSamplingDefaults(
  ...layers: Array<DefaultSamplingConfig | null | undefined>
): ResolvedSamplingConfig {
  const out: ResolvedSamplingConfig = { ...SYSTEM_DEFAULT_SAMPLING };
  for (const layer of layers) {
    if (!layer) continue;
    for (const key of SAMPLING_NUMERIC_KEYS) {
      const val = layer[key];
      if (typeof val === 'number' && Number.isFinite(val)) {
        out[key] = val;
      }
    }
    if (typeof layer.system_prompt === 'string') {
      out.system_prompt = layer.system_prompt;
    }
  }
  return out;
}

export interface ToastItem {
  id: number;
  kind: 'info' | 'ok' | 'warn' | 'error';
  message: string;
}

export interface MetricsPointLite {
  t: number;
  prefill: number | null;
  decode: number | null;
  kv: number | null;
  running: number;
  waiting: number;
  cacheHit: number | null;
}

export interface WorkbenchStatus {
  state: 'idle' | 'starting' | 'ready' | 'stopped' | 'error';
  port: number | null;
  url: string | null;
  error: string | null;
}

export interface DshCommand {
  action:
    | 'newSession'
    | 'selectSession'
    | 'archiveSession'
    | 'renameSession'
    | 'selectPanel'
    | 'toggleRightSidebar'
    | 'openSettings';
  sessionId?: string;
  title?: string;
  panelId?: string | null;
  track?: string;
}

export interface DshState {
  activePanelId?: string | null;
  sidebarCollapsed?: boolean;
  rightSidebarOpen?: boolean;
  panels?: Array<{ id: string; label?: string }>;
}

export interface AppContextValue {
  // Auth
  authLoading: boolean;
  authenticated: boolean;
  authExpired: boolean;
  user: AuthPrincipal | null;
  accountConfigured: boolean;
  allowRegistration: boolean;
  version: string;
  isAdmin: boolean;
  dshWorkerReady: boolean;
  dshDefaultWorkspaceId: string | null;
  setDshWorkerReady: (ready: boolean) => void;
  refreshAuth: () => Promise<void>;
  logout: () => Promise<void>;

  // Navigation, Context Tabs, Theme & Typography
  route: NavRoute;
  setRoute: (r: NavRoute) => void;
  lastChatRoute: 'workbench' | 'chat';
  workspaceMode: WorkspaceMode;
  setWorkspaceMode: (m: WorkspaceMode) => void;
  modelsTab: ModelsTab;
  setModelsTab: (t: ModelsTab) => void;
  testingTab: TestTab;
  setTestingTab: (t: TestTab) => void;
  openTesting: (t: TestTab) => void;
  pluginsTab: PluginsTab;
  setPluginsTab: (t: PluginsTab) => void;
  settingsTab: SettingsTab;
  setSettingsTab: (t: SettingsTab) => void;
  monitorDrawerRequest: string | null;
  requestMonitorDrawer: (tab: string | null) => void;
  theme: ThemeMode;
  setTheme: (t: ThemeMode) => void;
  toggleTheme: () => void;
  fontPx: number;
  setFontPx: (px: number) => void;
  fontScale: number;
  sidebarCollapsed: boolean;
  setSidebarCollapsed: (collapsed: boolean) => void;
  toggleSidebarCollapsed: () => void;
  effectiveSidebarCollapsed: boolean;
  toggleSidebar: () => void;
  refreshPreferences: () => Promise<void>;

  // Global & Personal Default Sampling
  defaultSampling: DefaultSamplingConfig | null;
  globalDefaultSampling: DefaultSamplingConfig | null;
  effectiveSampling: ResolvedSamplingConfig;
  saveUserDefaultSampling: (cfg: DefaultSamplingConfig) => Promise<void>;
  saveGlobalDefaultSampling: (cfg: DefaultSamplingConfig) => Promise<void>;
  refreshSamplingDefaults: () => Promise<void>;

  // Workspaces
  workspaces: WorkspaceRow[];
  activeWorkspaceId: string;
  setActiveWorkspaceId: (id: string) => void;
  refreshWorkspaces: () => Promise<void>;

  // Unified Session State (shared by .app-sidebar, WorkbenchView, and ChatView)
  directConversations: ConversationRow[];
  activeDirectConvId: string | null;
  setActiveDirectConvId: (id: string | null) => void;
  refreshDirectConversations: () => Promise<void>;
  startNewDirectConversation: () => void;
  directNewNonce: number;
  renameDirectConversation: (id: string, title: string) => Promise<void>;
  deleteDirectConversation: (id: string) => Promise<void>;
  dshSessions: DshSessionItem[];
  activeDshSessionId: string | null;
  setDshSessionsFromFrame: (activeSessionId: string | null, sessions: DshSessionItem[]) => void;
  refreshDshSessions: (wake?: boolean) => Promise<void>;
  selectDshSession: (sessionId: string) => void;
  startNewDshSession: () => void;
  renameDshSession: (sessionId: string, title: string) => Promise<void>;
  archiveDshSession: (sessionId: string) => Promise<void>;
  unifiedSessions: UnifiedSessionItem[];

  // Keep-Alive Workbench Control (zero .workbench-bar)
  workbenchReloadKey: number;
  triggerWorkbenchReload: () => void;
  workbenchStopKey: number;
  stopActiveWorkbench: () => void;
  workbenchStatus: WorkbenchStatus;
  setWorkbenchStatus: (s: WorkbenchStatus) => void;
  dshState: DshState | null;
  setDshState: React.Dispatch<React.SetStateAction<DshState | null>>;
  pendingDshCommand: DshCommand | null;
  dispatchDshCommand: (cmd: DshCommand) => void;
  consumePendingDshCommand: () => DshCommand | null;

  // Unified Topbar Jobs Drawer
  jobsDrawerOpen: boolean;
  setJobsDrawerOpen: (open: boolean) => void;
  activeJobs: ActiveJobSummary[];
  allJobs: ActiveJobSummary[];
  refreshJobs: () => Promise<void>;

  // Unified SSE Live State (single EventSource!)
  sseConnected: boolean;
  serverOffsetMs: number;
  runtime: RuntimeSnapshot | null;
  loadTiming: LoadTimingInfo;
  refreshRuntime: () => Promise<void>;
  gpuTelemetry: GpuTelemetryEvent | null;
  metricsTick: MetricsTickEvent | null;
  metricsSeries: MetricsPointLite[];
  lastJobUpdate: JobUpdateEvent | null;
  lastBenchLocalEvent: BenchLocalEvent | null;
  subscribeBenchLocalEvents: (cb: (ev: BenchLocalEvent) => void) => () => void;

  // Toasts
  toasts: ToastItem[];
  toast: (message: string, kind?: ToastItem['kind']) => void;
  dismissToast: (id: number) => void;
}

const AppContext = createContext<AppContextValue | null>(null);

const MAX_SERIES_POINTS = 450;
const JOBS_REFRESH_THROTTLE_MS = 5000;
const SSE_RETRY_DELAYS_MS = [2500, 5000, 15000] as const;
const DEFAULT_ROUTE_KEY = 'sm75.route';
const LAST_CHAT_ROUTE_KEY = 'sm75.lastChatRoute';
const MODELS_TAB_KEY = 'sm75.modelsTab';
const TESTING_TAB_KEY = 'sm75.testingTab';
const PLUGINS_TAB_KEY = 'sm75.pluginsTab';
const SETTINGS_TAB_KEY = 'sm75.settingsTab';
const THEME_KEY = 'sm75.theme';
const THEME_LEGACY_KEY = 'sm75-color-mode';
const FONT_PX_KEY = 'sm75.fontPx';
const FONT_PX_LEGACY_KEY = 'sm75-font-size';
const SIDEBAR_COLLAPSED_KEY = 'sm75.sidebarCollapsed';
const WORKSPACE_KEY = 'sm75.workspaceId';
const EFFECTIVE_SAMPLING_KEY = 'sm75.effectiveSampling';

const VALID_MODELS_TABS = new Set<ModelsTab>(['configs', 'local', 'search']);
const VALID_TEST_TABS = new Set<TestTab>(['benchlocal', 'speedtest']);
const VALID_PLUGINS_TABS = new Set<PluginsTab>(['mcp', 'skills', 'eval']);
const VALID_SETTINGS_TABS = new Set<SettingsTab>([
  'appearance',
  'sampling',
  'account',
  'workspaces',
  'users',
  'security',
  'storage',
  'audit',
]);
const ADMIN_SETTINGS_TABS = new Set<SettingsTab>(['users', 'security', 'storage', 'audit']);

const VALID_ROUTES = new Set<NavRoute>([
  'workbench',
  'chat',
  'models',
  'monitor',
  'testing',
  'usage',
  'plugins',
  'settings',
]);

function normalizeTimestampMs(raw?: number | null): number {
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw <= 0) return 0;
  return raw < 1e12 ? raw * 1000 : raw;
}

function clampFontPx(raw: unknown): number {
  const n = typeof raw === 'number' ? raw : parseInt(String(raw ?? ''), 10);
  if (!Number.isFinite(n)) return 14;
  return Math.min(17, Math.max(12, Math.round(n)));
}

function readInitialTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem(THEME_KEY) || localStorage.getItem(THEME_LEGACY_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // ignore
  }
  return 'dark';
}

function readInitialFontPx(): number {
  try {
    const raw = localStorage.getItem(FONT_PX_KEY) ?? localStorage.getItem(FONT_PX_LEGACY_KEY);
    return clampFontPx(raw);
  } catch {
    return 14;
  }
}

function readInitialEffectiveSampling(): ResolvedSamplingConfig {
  try {
    const raw = localStorage.getItem(EFFECTIVE_SAMPLING_KEY);
    if (!raw) return { ...SYSTEM_DEFAULT_SAMPLING };
    const parsed = JSON.parse(raw) as unknown;
    return mergeSamplingDefaults(sanitizeSamplingOverlay(parsed));
  } catch {
    return { ...SYSTEM_DEFAULT_SAMPLING };
  }
}

function writeEffectiveSamplingCache(cfg: ResolvedSamplingConfig): void {
  try {
    localStorage.setItem(EFFECTIVE_SAMPLING_KEY, JSON.stringify(cfg));
  } catch {
    // ignore
  }
}

function readInitialLastChatRoute(): 'workbench' | 'chat' {
  try {
    const hash = window.location.hash.replace(/^#\/?/, '');
    if (hash === 'chat' || hash === 'workbench') return hash;
    const savedLast = sessionStorage.getItem(LAST_CHAT_ROUTE_KEY);
    if (savedLast === 'chat' || savedLast === 'workbench') return savedLast;
    const savedRoute = localStorage.getItem(DEFAULT_ROUTE_KEY);
    if (savedRoute === 'chat' || savedRoute === 'workbench') return savedRoute;
  } catch {
    // ignore
  }
  return 'workbench';
}

function readInitialModelsTab(): ModelsTab {
  try {
    const saved = sessionStorage.getItem(MODELS_TAB_KEY) as ModelsTab;
    if (VALID_MODELS_TABS.has(saved)) return saved;
  } catch {
    // ignore
  }
  return 'configs';
}

function readInitialTestingTab(): TestTab {
  try {
    const saved = sessionStorage.getItem(TESTING_TAB_KEY) as TestTab;
    if (VALID_TEST_TABS.has(saved)) return saved;
  } catch {
    // ignore
  }
  return 'benchlocal';
}

function readInitialPluginsTab(): PluginsTab {
  try {
    const saved = sessionStorage.getItem(PLUGINS_TAB_KEY) as PluginsTab;
    if (VALID_PLUGINS_TABS.has(saved)) return saved;
  } catch {
    // ignore
  }
  return 'mcp';
}

function readInitialSettingsTab(): SettingsTab {
  try {
    const saved = sessionStorage.getItem(SETTINGS_TAB_KEY) as SettingsTab;
    if (VALID_SETTINGS_TABS.has(saved)) return saved;
  } catch {
    // ignore
  }
  return 'appearance';
}

function readInitialSidebarCollapsed(): boolean {
  try {
    return localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === '1';
  } catch {
    return false;
  }
}

function readInitialRoute(): NavRoute {
  try {
    const hash = window.location.hash.replace(/^#\/?/, '');
    if (VALID_ROUTES.has(hash as NavRoute)) return hash as NavRoute;
    const saved = localStorage.getItem(DEFAULT_ROUTE_KEY);
    if (VALID_ROUTES.has(saved as NavRoute)) return saved as NavRoute;
  } catch {
    // ignore
  }
  return 'workbench';
}

function isActiveState(state: string): boolean {
  return state === 'running' || state === 'queued' || state === 'pending' || state === 'downloading';
}

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [authLoading, setAuthLoading] = useState(true);
  const [authenticated, setAuthenticated] = useState(false);
  const [authExpired, setAuthExpired] = useState(false);
  const [user, setUser] = useState<AuthPrincipal | null>(null);
  const [accountConfigured, setAccountConfigured] = useState(true);
  const [allowRegistration, setAllowRegistration] = useState(false);
  const [version, setVersion] = useState('v0.2.2');
  const [dshWorkerReady, setDshWorkerReadyState] = useState(false);
  const [dshDefaultWorkspaceId, setDshDefaultWorkspaceId] = useState<string | null>(null);
  const [workspaces, setWorkspaces] = useState<WorkspaceRow[]>([]);
  const [activeWorkspaceId, setActiveWorkspaceIdState] = useState<string>(() => {
    try {
      return localStorage.getItem(WORKSPACE_KEY) || '';
    } catch {
      return '';
    }
  });

  const [route, setRouteState] = useState<NavRoute>(readInitialRoute);
  const [lastChatRoute, setLastChatRouteState] = useState<'workbench' | 'chat'>(
    readInitialLastChatRoute,
  );
  const [modelsTab, setModelsTabState] = useState<ModelsTab>(readInitialModelsTab);
  const [testingTab, setTestingTabState] = useState<TestTab>(readInitialTestingTab);
  const [pluginsTab, setPluginsTabState] = useState<PluginsTab>(readInitialPluginsTab);
  const [settingsTab, setSettingsTabState] = useState<SettingsTab>(readInitialSettingsTab);
  const [monitorDrawerRequest, setMonitorDrawerRequest] = useState<string | null>(null);
  const [theme, setThemeState] = useState<ThemeMode>(readInitialTheme);
  const [fontPx, setFontPxState] = useState<number>(readInitialFontPx);
  const [sidebarCollapsed, setSidebarCollapsedState] = useState<boolean>(readInitialSidebarCollapsed);
  const [defaultSampling, setDefaultSampling] = useState<DefaultSamplingConfig | null>(null);
  const [globalDefaultSampling, setGlobalDefaultSampling] = useState<DefaultSamplingConfig | null>(
    null,
  );
  const [effectiveSampling, setEffectiveSampling] = useState<ResolvedSamplingConfig>(
    readInitialEffectiveSampling,
  );
  const globalDefaultSamplingRef = useRef<DefaultSamplingConfig | null>(null);
  globalDefaultSamplingRef.current = globalDefaultSampling;

  // Unified sessions state (shared across .app-sidebar, WorkbenchView, and ChatView)
  const [directConversations, setDirectConversations] = useState<ConversationRow[]>([]);
  const [activeDirectConvId, setActiveDirectConvId] = useState<string | null>(null);
  const [directNewNonce, setDirectNewNonce] = useState(0);
  const [dshSessions, setDshSessions] = useState<DshSessionItem[]>([]);
  const [activeDshSessionId, setActiveDshSessionId] = useState<string | null>(null);
  const directReqSeq = useRef(0);
  const dshReqSeq = useRef(0);
  const prevWorkspaceRef = useRef<string>(activeWorkspaceId);

  const [workbenchReloadKey, setWorkbenchReloadKey] = useState(0);
  const [workbenchStopKey, setWorkbenchStopKey] = useState(0);
  const [workbenchStatus, setWorkbenchStatus] = useState<WorkbenchStatus>({
    state: 'idle',
    port: null,
    url: null,
    error: null,
  });
  const [dshState, setDshState] = useState<DshState | null>(null);
  const [pendingDshCommand, setPendingDshCommand] = useState<DshCommand | null>(null);
  const pendingDshCommandRef = useRef<DshCommand | null>(null);

  const [jobsDrawerOpen, setJobsDrawerOpen] = useState(false);
  const [remoteJobs, setRemoteJobs] = useState<ActiveJobSummary[]>([]);

  const [sseConnected, setSseConnected] = useState(false);
  const [serverOffsetMs, setServerOffsetMs] = useState(0);
  const [runtime, setRuntime] = useState<RuntimeSnapshot | null>(null);
  const prevRuntimePhaseRef = useRef<string | null>(null);
  const lastFailedToastErrRef = useRef<string>('');
  const [gpuTelemetry, setGpuTelemetry] = useState<GpuTelemetryEvent | null>(null);
  const [metricsTick, setMetricsTick] = useState<MetricsTickEvent | null>(null);
  const [metricsSeries, setMetricsSeries] = useState<MetricsPointLite[]>([]);
  const [lastJobUpdate, setLastJobUpdate] = useState<JobUpdateEvent | null>(null);
  const [lastBenchLocalEvent, setLastBenchLocalEvent] = useState<BenchLocalEvent | null>(null);
  const benchLocalListenersRef = useRef<Set<(ev: BenchLocalEvent) => void>>(new Set());
  const subscribeBenchLocalEvents = useCallback((cb: (ev: BenchLocalEvent) => void) => {
    benchLocalListenersRef.current.add(cb);
    return () => {
      benchLocalListenersRef.current.delete(cb);
    };
  }, []);

  const lastJobsRefreshAtRef = useRef(0);
  const jobsThrottleTimerRef = useRef<number | null>(null);
  const prevJobStatesRef = useRef<Map<string, string>>(new Map());

  const setDshWorkerReady = useCallback((ready: boolean) => {
    setDshWorkerReadyState(ready);
  }, []);

  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const toastSeq = useRef(1);
  const prefSaveTimer = useRef<number | null>(null);
  const prefDirty = useRef<Partial<UserPreferences>>({});

  const syncServerOffset = useCallback((serverNowMs?: number) => {
    if (typeof serverNowMs === 'number' && Number.isFinite(serverNowMs) && serverNowMs > 0) {
      setServerOffsetMs(serverNowMs - Date.now());
    }
  }, []);

  const toast = useCallback((message: string, kind: ToastItem['kind'] = 'info') => {
    const id = toastSeq.current++;
    setToasts((prev) => [...prev.slice(-4), { id, kind, message }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3800);
  }, []);

  const dismissToast = useCallback((id: number) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  // Debounced preference writer to /console-api/me/preferences
  const queuePreferencePersist = useCallback(
    (patch: Partial<UserPreferences>) => {
      if (!authenticated) return;
      prefDirty.current = { ...prefDirty.current, ...patch };
      if (prefSaveTimer.current !== null) {
        window.clearTimeout(prefSaveTimer.current);
      }
      prefSaveTimer.current = window.setTimeout(() => {
        prefSaveTimer.current = null;
        const payload = { ...prefDirty.current };
        prefDirty.current = {};
        void api.putMyPreferences(payload).catch(() => {
          // Silently ignore if backend hasn't mounted preferences yet
        });
      }, 280);
    },
    [authenticated],
  );

  const setRoute = useCallback((r: NavRoute) => {
    const next: NavRoute = VALID_ROUTES.has(r) ? r : 'workbench';
    setRouteState(next);
    if (next === 'workbench' || next === 'chat') {
      setLastChatRouteState(next);
      try {
        sessionStorage.setItem(LAST_CHAT_ROUTE_KEY, next);
      } catch {
        // ignore
      }
    }
    try {
      localStorage.setItem(DEFAULT_ROUTE_KEY, next);
      window.location.hash = `#/${next}`;
    } catch {
      // ignore
    }
  }, []);

  const workspaceMode: WorkspaceMode = route === 'chat' ? 'direct' : 'agent';

  const setWorkspaceMode = useCallback(
    (m: WorkspaceMode) => {
      setRoute(m === 'direct' ? 'chat' : 'workbench');
    },
    [setRoute],
  );

  const setModelsTab = useCallback((t: ModelsTab) => {
    const next: ModelsTab = VALID_MODELS_TABS.has(t) ? t : 'configs';
    setModelsTabState(next);
    try {
      sessionStorage.setItem(MODELS_TAB_KEY, next);
    } catch {
      // ignore
    }
  }, []);

  const setTestingTab = useCallback((t: TestTab) => {
    const next: TestTab = VALID_TEST_TABS.has(t) ? t : 'benchlocal';
    setTestingTabState(next);
    try {
      sessionStorage.setItem(TESTING_TAB_KEY, next);
    } catch {
      // ignore
    }
  }, []);

  const setPluginsTab = useCallback((t: PluginsTab) => {
    const next: PluginsTab = VALID_PLUGINS_TABS.has(t) ? t : 'mcp';
    setPluginsTabState(next);
    try {
      sessionStorage.setItem(PLUGINS_TAB_KEY, next);
    } catch {
      // ignore
    }
  }, []);

  const isAdmin = user?.role === 'admin';

  const setSettingsTab = useCallback(
    (t: SettingsTab) => {
      let next: SettingsTab = VALID_SETTINGS_TABS.has(t) ? t : 'appearance';
      if (!authLoading && authenticated && !isAdmin && ADMIN_SETTINGS_TABS.has(next)) {
        next = 'appearance';
      }
      setSettingsTabState(next);
      try {
        sessionStorage.setItem(SETTINGS_TAB_KEY, next);
      } catch {
        // ignore
      }
    },
    [authLoading, authenticated, isAdmin],
  );

  const openTesting = useCallback(
    (t: TestTab) => {
      setTestingTab(t);
      setRoute('testing');
    },
    [setTestingTab, setRoute],
  );

  const requestMonitorDrawer = useCallback((tab: string | null) => {
    setMonitorDrawerRequest(tab);
  }, []);

  const dispatchDshCommand = useCallback((cmd: DshCommand) => {
    pendingDshCommandRef.current = cmd;
    setPendingDshCommand(cmd);
    try {
      window.dispatchEvent(new CustomEvent<DshCommand>('sm75:dsh-cmd', { detail: cmd }));
    } catch {
      // ignore
    }
  }, []);

  const consumePendingDshCommand = useCallback((): DshCommand | null => {
    const cmd = pendingDshCommandRef.current;
    pendingDshCommandRef.current = null;
    setPendingDshCommand(null);
    return cmd;
  }, []);

  const setActiveWorkspaceId = useCallback((id: string) => {
    setActiveWorkspaceIdState(id);
    try {
      localStorage.setItem(WORKSPACE_KEY, id);
    } catch {
      // ignore
    }
  }, []);

  // Apply theme attribute & meta theme-color immediately (mirror legacy key on write)
  useEffect(() => {
    const root = document.documentElement;
    root.setAttribute('data-theme', theme);
    root.style.backgroundColor = theme === 'light' ? '#f6f8fa' : '#0b0e14';
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute('content', theme === 'light' ? '#f6f8fa' : '#0b0e14');
    }
    try {
      localStorage.setItem(THEME_KEY, theme);
      localStorage.setItem(THEME_LEGACY_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  // Apply scalable font size tokens (--ui-font-px and --ui-fs; mirror legacy key on write)
  const fontScale = fontPx / 14;
  useEffect(() => {
    const root = document.documentElement;
    root.style.setProperty('--ui-font-px', `${fontPx}px`);
    root.style.setProperty('--ui-fs', String(fontPx / 14));
    try {
      localStorage.setItem(FONT_PX_KEY, String(fontPx));
      localStorage.setItem(FONT_PX_LEGACY_KEY, String(fontPx));
    } catch {
      // ignore
    }
  }, [fontPx]);

  // Never force-collapse sidebar on workbench; honor user preference everywhere
  const effectiveSidebarCollapsed = sidebarCollapsed;

  // Apply effective sidebar collapse state to DOM so CSS stays accurate
  useEffect(() => {
    const root = document.documentElement;
    if (effectiveSidebarCollapsed) {
      root.setAttribute('data-sidebar-collapsed', '1');
    } else {
      root.removeAttribute('data-sidebar-collapsed');
    }
  }, [effectiveSidebarCollapsed]);

  // Persist user global sidebarCollapsed preference independently
  useEffect(() => {
    try {
      localStorage.setItem(SIDEBAR_COLLAPSED_KEY, sidebarCollapsed ? '1' : '0');
    } catch {
      // ignore
    }
  }, [sidebarCollapsed]);

  const setTheme = useCallback(
    (t: ThemeMode) => {
      setThemeState(t);
      queuePreferencePersist({ theme: t });
    },
    [queuePreferencePersist],
  );

  const toggleTheme = useCallback(() => {
    setThemeState((prev) => {
      const next: ThemeMode = prev === 'dark' ? 'light' : 'dark';
      queuePreferencePersist({ theme: next });
      return next;
    });
  }, [queuePreferencePersist]);

  const setFontPx = useCallback(
    (px: number) => {
      const clamped = clampFontPx(px);
      setFontPxState(clamped);
      queuePreferencePersist({ fontPx: clamped });
    },
    [queuePreferencePersist],
  );

  const setSidebarCollapsed = useCallback(
    (collapsed: boolean) => {
      setSidebarCollapsedState(collapsed);
      queuePreferencePersist({ sidebarCollapsed: collapsed });
    },
    [queuePreferencePersist],
  );

  const toggleSidebarCollapsed = useCallback(() => {
    setSidebarCollapsedState((prev) => {
      const next = !prev;
      queuePreferencePersist({ sidebarCollapsed: next });
      return next;
    });
  }, [queuePreferencePersist]);

  const toggleSidebar = useCallback(() => {
    toggleSidebarCollapsed();
  }, [toggleSidebarCollapsed]);

  const triggerWorkbenchReload = useCallback(() => {
    setWorkbenchReloadKey((k) => k + 1);
  }, []);

  const stopActiveWorkbench = useCallback(() => {
    setWorkbenchStopKey((k) => k + 1);
  }, []);

  const applySamplingFromPrefs = useCallback(
    (prefs: UserPreferences, fallbackUser?: DefaultSamplingConfig | null) => {
      const hasGlobal = 'globalDefaultSampling' in prefs;
      const hasUser = 'defaultSampling' in prefs;
      const nextGlobal = hasGlobal
        ? sanitizeSamplingOverlay(prefs.globalDefaultSampling)
        : globalDefaultSamplingRef.current;
      const nextUser = hasUser
        ? sanitizeSamplingOverlay(prefs.defaultSampling)
        : fallbackUser !== undefined
          ? sanitizeSamplingOverlay(fallbackUser)
          : null;
      const serverEff = sanitizeSamplingOverlay(prefs.effectiveSampling);
      const resolved =
        hasGlobal || hasUser || fallbackUser !== undefined
          ? mergeSamplingDefaults(nextGlobal, nextUser)
          : mergeSamplingDefaults(serverEff);

      globalDefaultSamplingRef.current = nextGlobal;
      setGlobalDefaultSampling(nextGlobal);
      if (hasUser || fallbackUser !== undefined) {
        setDefaultSampling(nextUser);
      }
      setEffectiveSampling(resolved);
      writeEffectiveSamplingCache(resolved);
    },
    [],
  );

  const refreshPreferences = useCallback(async () => {
    if (!authenticated) return;
    try {
      const prefs = await api.getMyPreferences();
      if (prefs.theme === 'light' || prefs.theme === 'dark') {
        setThemeState(prefs.theme);
      }
      if (typeof prefs.fontPx === 'number' && Number.isFinite(prefs.fontPx)) {
        setFontPxState(clampFontPx(prefs.fontPx));
      }
      if (typeof prefs.sidebarCollapsed === 'boolean') {
        setSidebarCollapsedState(prefs.sidebarCollapsed);
      }
      applySamplingFromPrefs(prefs);
    } catch {
      // keep localStorage values
    }
  }, [authenticated, applySamplingFromPrefs]);

  const refreshSamplingDefaults = useCallback(async () => {
    if (!authenticated) return;
    try {
      const prefs = await api.getMyPreferences();
      applySamplingFromPrefs(prefs);
    } catch {
      // keep current state
    }
  }, [authenticated, applySamplingFromPrefs]);

  const saveUserDefaultSampling = useCallback(
    async (cfg: DefaultSamplingConfig) => {
      const res = await api.putMyPreferences({ defaultSampling: cfg });
      applySamplingFromPrefs(res || {}, cfg);
    },
    [applySamplingFromPrefs],
  );

  const saveGlobalDefaultSampling = useCallback(
    async (cfg: DefaultSamplingConfig) => {
      const applyToGateway =
        typeof cfg.apply_to_gateway === 'boolean'
          ? cfg.apply_to_gateway
          : Boolean(globalDefaultSamplingRef.current?.apply_to_gateway);
      await api.updateSettings({
        defaultSampling: {
          ...cfg,
          apply_to_gateway: applyToGateway,
        },
      });
      await api.putMyPreferences({ defaultSampling: null }).catch(() => {});
      await refreshSamplingDefaults();
    },
    [refreshSamplingDefaults],
  );

  const refreshAuth = useCallback(async () => {
    try {
      const me = await api.authMe();
      setAuthenticated(me.authenticated);
      setAuthExpired(false);
      setUser(me.user);
      setAccountConfigured(me.accountConfigured);
      setAllowRegistration(me.allowRegistration);
      if (me.version) setVersion(me.version);
      setWorkspaces(me.workspaces || []);
      if (me.authenticated) {
        const fallbackDefaultWs =
          me.workspaces?.length
            ? (me.workspaces.find((w) => w.isPersonal) || me.workspaces[0]).id
            : null;
        const resolvedDefaultWs =
          me.dshDefaultWorkspaceId !== undefined
            ? me.dshDefaultWorkspaceId
            : me.dshWorkerReady
              ? fallbackDefaultWs
              : null;
        setDshDefaultWorkspaceId(resolvedDefaultWs);
        setDshWorkerReadyState(Boolean(me.dshWorkerReady));
      } else {
        setDshDefaultWorkspaceId(null);
        setDshWorkerReadyState(false);
      }
      if (me.authenticated && me.workspaces?.length) {
        setActiveWorkspaceIdState((cur) => {
          if (cur && me.workspaces.some((w) => w.id === cur)) return cur;
          const preferred =
            (me.dshDefaultWorkspaceId &&
              me.workspaces.find((w) => w.id === me.dshDefaultWorkspaceId)) ||
            me.workspaces.find((w) => w.isPersonal) ||
            me.workspaces[0];
          try {
            localStorage.setItem(WORKSPACE_KEY, preferred.id);
          } catch {
            // ignore
          }
          return preferred.id;
        });
      }
    } catch {
      setAuthenticated(false);
      setAuthExpired(false);
      setUser(null);
      setDshDefaultWorkspaceId(null);
      setDshWorkerReadyState(false);
    } finally {
      setAuthLoading(false);
    }
  }, []);

  const refreshWorkspaces = useCallback(async () => {
    if (!authenticated) return;
    try {
      const res = await api.listWorkspaces();
      setWorkspaces(res.workspaces || []);
      if (res.workspaces?.length) {
        setActiveWorkspaceIdState((cur) => {
          if (cur && res.workspaces.some((w) => w.id === cur)) return cur;
          return (res.workspaces.find((w) => w.isPersonal) || res.workspaces[0]).id;
        });
      }
    } catch {
      // ignore
    }
  }, [authenticated]);

  const refreshRuntime = useCallback(async () => {
    try {
      const snap = await api.getRuntime();
      syncServerOffset(snap.serverNowMs);
      setRuntime(snap);
    } catch {
      // ignore
    }
  }, [syncServerOffset]);

  // Unified session helpers (Direct Chat + DSH Agent)
  const refreshDirectConversations = useCallback(async () => {
    if (!authenticated || !activeWorkspaceId) {
      setDirectConversations([]);
      return;
    }
    const seq = ++directReqSeq.current;
    try {
      const res = await api.listConversations(activeWorkspaceId);
      if (seq !== directReqSeq.current) return;
      setDirectConversations(res.conversations || []);
    } catch {
      // keep existing state on transient error
    }
  }, [authenticated, activeWorkspaceId]);

  const startNewDirectConversation = useCallback(() => {
    setRoute('chat');
    setActiveDirectConvId(null);
    setDirectNewNonce((n) => n + 1);
  }, [setRoute]);

  const renameDirectConversation = useCallback(
    async (id: string, title: string) => {
      const trimmed = title.trim();
      if (!id || !trimmed) return;
      try {
        const res = await api.updateConversation(id, { title: trimmed });
        setDirectConversations((prev) => prev.map((c) => (c.id === id ? res.conversation : c)));
        toast('已重命名会话', 'ok');
      } catch (err) {
        toast(err instanceof Error ? err.message : '重命名会话失败', 'error');
      }
    },
    [toast],
  );

  const deleteDirectConversation = useCallback(
    async (id: string) => {
      if (!id) return;
      try {
        await api.deleteConversation(id);
        setDirectConversations((prev) => prev.filter((c) => c.id !== id));
        setActiveDirectConvId((cur) => (cur === id ? null : cur));
        toast('已删除会话', 'ok');
      } catch (err) {
        toast(err instanceof Error ? err.message : '删除会话失败', 'error');
      }
    },
    [toast],
  );

  const setDshSessionsFromFrame = useCallback(
    (activeSessionId: string | null, sessions: DshSessionItem[]) => {
      const safeSessions = Array.isArray(sessions) ? sessions : [];
      setDshSessions(safeSessions);
      if (activeSessionId !== null) {
        setActiveDshSessionId(activeSessionId);
      } else {
        const flagged = safeSessions.find((s) => s.active);
        setActiveDshSessionId(flagged ? flagged.id : null);
      }
    },
    [],
  );

  const refreshDshSessions = useCallback(
    async (wake = false) => {
      if (!authenticated || !activeWorkspaceId) {
        setDshSessions([]);
        return;
      }
      const seq = ++dshReqSeq.current;
      try {
        const res = await api.listDshSessions(activeWorkspaceId, wake ? { wake: true } : undefined);
        if (seq !== dshReqSeq.current) return;
        const list = Array.isArray(res.sessions) ? res.sessions : [];
        setDshSessions(list);
        setActiveDshSessionId((cur) => {
          const flagged = list.find((s) => s.active && !s.archived);
          if (flagged) return flagged.id;
          if (cur && list.some((s) => s.id === cur && !s.archived)) return cur;
          return cur;
        });
      } catch {
        // cold-safe when worker is standby
      }
    },
    [authenticated, activeWorkspaceId],
  );

  const selectDshSession = useCallback(
    (sessionId: string) => {
      if (!sessionId) return;
      setRoute('workbench');
      setActiveDshSessionId(sessionId);
      dispatchDshCommand({ action: 'selectSession', sessionId });
    },
    [setRoute, dispatchDshCommand],
  );

  const startNewDshSession = useCallback(() => {
    setRoute('workbench');
    dispatchDshCommand({ action: 'newSession' });
  }, [setRoute, dispatchDshCommand]);

  const renameDshSession = useCallback(
    async (sessionId: string, title: string) => {
      const trimmed = title.trim();
      if (!sessionId || !trimmed) return;
      try {
        await api.updateDshSession(sessionId, {
          workspaceId: activeWorkspaceId || undefined,
          title: trimmed,
        });
        setDshSessions((prev) =>
          prev.map((s) => (s.id === sessionId ? { ...s, title: trimmed } : s)),
        );
        dispatchDshCommand({ action: 'renameSession', sessionId, title: trimmed });
        toast('已重命名会话', 'ok');
      } catch (err) {
        if (err instanceof ApiError && err.status === 503 && workbenchStatus.state === 'ready') {
          setDshSessions((prev) =>
            prev.map((s) => (s.id === sessionId ? { ...s, title: trimmed } : s)),
          );
          dispatchDshCommand({ action: 'renameSession', sessionId, title: trimmed });
          toast('已同步重命名至工作台', 'ok');
          return;
        }
        toast(err instanceof Error ? err.message : '重命名会话失败', 'error');
      }
    },
    [activeWorkspaceId, workbenchStatus.state, dispatchDshCommand, toast],
  );

  const archiveDshSession = useCallback(
    async (sessionId: string) => {
      if (!sessionId) return;
      try {
        await api.updateDshSession(sessionId, {
          workspaceId: activeWorkspaceId || undefined,
          archived: true,
        });
        setDshSessions((prev) =>
          prev.map((s) => (s.id === sessionId ? { ...s, archived: true } : s)),
        );
        setActiveDshSessionId((cur) => (cur === sessionId ? null : cur));
        dispatchDshCommand({ action: 'archiveSession', sessionId });
        toast('已归档会话', 'ok');
      } catch (err) {
        toast(err instanceof Error ? err.message : '归档会话失败', 'error');
      }
    },
    [activeWorkspaceId, dispatchDshCommand, toast],
  );

  useEffect(() => {
    if (!authenticated || !activeWorkspaceId) {
      pendingDshCommandRef.current = null;
      setPendingDshCommand(null);
      setDirectConversations([]);
      setDshSessions([]);
      setActiveDirectConvId(null);
      setActiveDshSessionId(null);
      prevWorkspaceRef.current = activeWorkspaceId;
      return;
    }
    if (prevWorkspaceRef.current !== activeWorkspaceId) {
      prevWorkspaceRef.current = activeWorkspaceId;
      pendingDshCommandRef.current = null;
      setPendingDshCommand(null);
      setActiveDirectConvId(null);
      setActiveDshSessionId(null);
      setDirectConversations([]);
      setDshSessions([]);
    }
    void refreshDirectConversations();
    void refreshDshSessions(false);
  }, [authenticated, activeWorkspaceId, refreshDirectConversations, refreshDshSessions]);

  const unifiedSessions = useMemo<UnifiedSessionItem[]>(() => {
    const items: UnifiedSessionItem[] = [];
    for (const s of dshSessions) {
      if (s.archived === true) continue;
      if (
        !s.title?.trim() &&
        (s.messageCount ?? 0) === 0 &&
        !s.busy &&
        s.id !== activeDshSessionId
      ) {
        continue;
      }
      items.push({
        kind: 'agent',
        id: s.id,
        title: s.title || '未命名会话',
        updatedAt: normalizeTimestampMs(s.updatedAt ?? s.createdAt),
        createdAt: normalizeTimestampMs(s.createdAt) || undefined,
        busy: Boolean(s.busy),
        archived: Boolean(s.archived),
        active: s.id === activeDshSessionId || Boolean(s.active),
        messageCount: s.messageCount ?? null,
      });
    }
    for (const c of directConversations) {
      items.push({
        kind: 'direct',
        id: c.id,
        title: c.title || '新对话',
        updatedAt: normalizeTimestampMs(c.updatedAt ?? c.createdAt),
        createdAt: normalizeTimestampMs(c.createdAt) || undefined,
        active: c.id === activeDirectConvId,
      });
    }
    items.sort((a, b) => {
      if (b.updatedAt !== a.updatedAt) return b.updatedAt - a.updatedAt;
      const bc = b.createdAt ?? 0;
      const ac = a.createdAt ?? 0;
      if (bc !== ac) return bc - ac;
      return a.title.localeCompare(b.title);
    });
    return items;
  }, [dshSessions, directConversations, activeDshSessionId, activeDirectConvId]);

  const refreshJobs = useCallback(async () => {
    if (!authenticated || authExpired) return;
    lastJobsRefreshAtRef.current = Date.now();
    const collected: ActiveJobSummary[] = [];

    const jobsP = isAdmin
      ? api
          .listJobs()
          .then((res) => {
            for (const j of res.jobs || []) {
              const repo = typeof j.payload?.repo === 'string' ? j.payload.repo : undefined;
              const provider = typeof j.payload?.provider === 'string' ? j.payload.provider : undefined;
              const rawTail = (j.logText || '').trim().split(/\r?\n/).slice(-3).join('\n');
              const kind =
                j.kind === 'download' || j.kind === 'model_download'
                  ? 'download'
                  : j.kind === 'benchlocal'
                    ? 'benchlocal'
                    : j.kind === 'speedtest'
                      ? 'speedtest'
                      : 'other';
              collected.push({
                id: j.id,
                kind,
                title: repo || (typeof j.payload?.name === 'string' ? j.payload.name : j.kind),
                subtitle: provider ? `来源：${provider}` : j.kind,
                state: j.state,
                progressPct: typeof j.progressPct === 'number' ? j.progressPct : null,
                logTail: rawTail || undefined,
                startedAtMs: j.createdAt ? j.createdAt * (j.createdAt < 1e12 ? 1000 : 1) : null,
                finishedAtMs: j.finishedAt ? j.finishedAt * (j.finishedAt < 1e12 ? 1000 : 1) : null,
                cancellable: isActiveState(j.state),
              });
            }
          })
          .catch(() => {})
      : Promise.resolve();

    const benchP = isAdmin
      ? api
          .getBenchLocal()
          .then((res) => {
            for (const b of (res.jobs || []).slice(0, 8)) {
              const total = b.total ?? 0;
              const done = b.done ?? 0;
              const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : null;
              collected.push({
                id: b.id,
                kind: 'benchlocal',
                title: b.name || `BenchLocal ${b.id.slice(0, 8)}`,
                subtitle: b.model?.name ? `模型：${b.model.name}` : '能力评测 BenchLocal',
                state: b.state || 'unknown',
                progressPct: pct,
                done,
                total,
                startedAtMs: b.created ? b.created * (b.created < 1e12 ? 1000 : 1) : null,
                cancellable: isActiveState(b.state || ''),
              });
            }
          })
          .catch(() => {})
      : Promise.resolve();

    const speedP = isAdmin
      ? api
          .getSpeedTestStatus()
          .then((res) => {
            if (res.activeRun) {
              const r = res.activeRun;
              const total = r.totalRequests ?? r.total ?? 0;
              const done = r.completedRequests ?? r.done ?? 0;
              const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : null;
              const modelLabel = r.model || r.modelName;
              collected.push({
                id: r.id,
                kind: 'speedtest',
                title: r.notes || modelLabel || r.name || '吞吐压测任务',
                subtitle: modelLabel ? `模型：${modelLabel}` : 'SpeedTest 并发扫频',
                state: r.state,
                progressPct: pct,
                done,
                total,
                startedAtMs: r.createdAt ? r.createdAt * (r.createdAt < 1e12 ? 1000 : 1) : null,
                cancellable: isActiveState(r.state),
              });
            }
          })
          .catch(() => {})
      : Promise.resolve();

    await Promise.allSettled([jobsP, benchP, speedP]);
    // Sort active first, then newest first
    collected.sort((a, b) => {
      const aa = isActiveState(a.state) ? 1 : 0;
      const bb = isActiveState(b.state) ? 1 : 0;
      if (aa !== bb) return bb - aa;
      return (b.startedAtMs ?? 0) - (a.startedAtMs ?? 0);
    });
    setRemoteJobs(collected);
  }, [authenticated, authExpired, isAdmin]);

  const scheduleThrottledJobsRefresh = useCallback(
    (immediate = false) => {
      if (!authenticated || authExpired) return;
      if (immediate) {
        if (jobsThrottleTimerRef.current !== null) {
          window.clearTimeout(jobsThrottleTimerRef.current);
          jobsThrottleTimerRef.current = null;
        }
        void refreshJobs();
        return;
      }
      const elapsed = Date.now() - lastJobsRefreshAtRef.current;
      if (elapsed >= JOBS_REFRESH_THROTTLE_MS) {
        if (jobsThrottleTimerRef.current !== null) {
          window.clearTimeout(jobsThrottleTimerRef.current);
          jobsThrottleTimerRef.current = null;
        }
        void refreshJobs();
        return;
      }
      if (jobsThrottleTimerRef.current === null) {
        jobsThrottleTimerRef.current = window.setTimeout(() => {
          jobsThrottleTimerRef.current = null;
          void refreshJobs();
        }, Math.max(250, JOBS_REFRESH_THROTTLE_MS - elapsed));
      }
    },
    [authenticated, authExpired, refreshJobs],
  );

  useEffect(() => {
    return () => {
      if (jobsThrottleTimerRef.current !== null) {
        window.clearTimeout(jobsThrottleTimerRef.current);
        jobsThrottleTimerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    void refreshAuth();
  }, [refreshAuth]);

  useEffect(() => {
    if (!authenticated) return;
    void refreshPreferences();
    void refreshJobs();
  }, [authenticated, refreshPreferences, refreshJobs]);

  useEffect(() => {
    if (!authenticated || authExpired || !lastJobUpdate) return;
    const prevState = prevJobStatesRef.current.get(lastJobUpdate.id);
    prevJobStatesRef.current.set(lastJobUpdate.id, lastJobUpdate.state);
    const isTerminal = !isActiveState(lastJobUpdate.state);
    const stateChanged = prevState !== lastJobUpdate.state;

    // Apply lightweight in-memory progress update immediately (zero HTTP storm)
    setRemoteJobs((prev) => {
      const idx = prev.findIndex((j) => j.id === lastJobUpdate.id);
      if (idx === -1) return prev;
      const cur = prev[idx];
      const nextTail = lastJobUpdate.logTail
        ? lastJobUpdate.logTail.trim().split(/\r?\n/).slice(-3).join('\n')
        : cur.logTail;
      const updated: ActiveJobSummary = {
        ...cur,
        state: lastJobUpdate.state,
        progressPct:
          typeof lastJobUpdate.progressPct === 'number'
            ? lastJobUpdate.progressPct
            : cur.progressPct,
        logTail: nextTail || cur.logTail,
        cancellable: isActiveState(lastJobUpdate.state),
      };
      const copy = [...prev];
      copy[idx] = updated;
      return copy;
    });

    // Only fetch full job lists immediately on new job discovery or terminal transitions;
    // intermediate 1/s progress ticks are throttled to at most once every 5s.
    const immediate = stateChanged && (prevState === undefined || isTerminal);
    scheduleThrottledJobsRefresh(immediate);
  }, [authenticated, authExpired, lastJobUpdate, scheduleThrottledJobsRefresh]);

  useEffect(() => {
    if (!authenticated || authExpired || !lastBenchLocalEvent) return;
    const evType = lastBenchLocalEvent.event;
    // Never trigger full refreshJobs() HTTP calls on high-frequency case_heartbeat / case_started
    if (evType === 'case_heartbeat' || evType === 'case_started' || evType === 'suite_started') {
      return;
    }
    if (evType === 'case_done' || evType === 'suite_done') {
      if (
        typeof lastBenchLocalEvent.done === 'number' ||
        typeof lastBenchLocalEvent.total === 'number'
      ) {
        setRemoteJobs((prev) => {
          const idx = prev.findIndex((j) => j.id === lastBenchLocalEvent.runId);
          if (idx === -1) return prev;
          const cur = prev[idx];
          const done =
            typeof lastBenchLocalEvent.done === 'number' ? lastBenchLocalEvent.done : (cur.done ?? 0);
          const total =
            typeof lastBenchLocalEvent.total === 'number'
              ? lastBenchLocalEvent.total
              : (cur.total ?? 0);
          const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : cur.progressPct;
          const copy = [...prev];
          copy[idx] = { ...cur, done, total, progressPct: pct };
          return copy;
        });
      }
      return;
    }
    if (evType === 'run_started' || evType === 'run_done') {
      scheduleThrottledJobsRefresh(evType === 'run_done');
    }
  }, [authenticated, authExpired, lastBenchLocalEvent, scheduleThrottledJobsRefresh]);

  useEffect(() => {
    if (!authenticated || authExpired || !jobsDrawerOpen) return;
    void refreshJobs();
  }, [authenticated, authExpired, jobsDrawerOpen, refreshJobs]);

  // Keep hash navigation in sync (workbench & chat are peer top-level routes)
  useEffect(() => {
    const onHash = () => {
      const h = window.location.hash.replace(/^#\/?/, '');
      if (VALID_ROUTES.has(h as NavRoute)) {
        const next = h as NavRoute;
        setRouteState(next);
        if (next === 'workbench' || next === 'chat') {
          setLastChatRouteState(next);
          try {
            sessionStorage.setItem(LAST_CHAT_ROUTE_KEY, next);
          } catch {
            // ignore
          }
        }
      }
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  // Unified SINGLE SSE connection (with 401 detection & backoff to stop blind reconnect storms)
  useEffect(() => {
    if (!authenticated) {
      setSseConnected(false);
      setAuthExpired(false);
      setRuntime(null);
      setGpuTelemetry(null);
      setMetricsTick(null);
      setMetricsSeries([]);
      setRemoteJobs([]);
      setLastBenchLocalEvent(null);
      return;
    }
    if (authExpired) {
      setSseConnected(false);
      return;
    }

    let closed = false;
    let es: EventSource | null = null;
    let retryTimer: number | null = null;
    let retryStep = 0;
    let probingAuth = false;

    const connect = () => {
      if (closed) return;
      es = new EventSource('/console-api/stream', { withCredentials: true });

      es.onopen = () => {
        retryStep = 0;
        if (!closed) {
          setSseConnected(true);
          setAuthExpired(false);
        }
      };

      es.addEventListener('runtime', (ev) => {
        try {
          const data = JSON.parse((ev as MessageEvent<string>).data) as RuntimeSnapshot;
          syncServerOffset(data.serverNowMs);
          const prevPhase = prevRuntimePhaseRef.current;
          prevRuntimePhaseRef.current = data.phase || null;
          if (
            data.phase === 'failed' &&
            prevPhase !== 'failed' &&
            (prevPhase !== null || Boolean(data.error))
          ) {
            const errMsg = data.error || '推理引擎启动失败，请检查模型配置或日志';
            if (errMsg !== lastFailedToastErrRef.current || prevPhase !== null) {
              lastFailedToastErrRef.current = errMsg;
              toast(errMsg, 'error');
            }
          } else if (data.phase !== 'failed') {
            lastFailedToastErrRef.current = '';
          }
          setRuntime(data);
        } catch {
          // ignore malformed payload
        }
      });

      es.addEventListener('gpu_telemetry', (ev) => {
        try {
          const data = JSON.parse((ev as MessageEvent<string>).data) as GpuTelemetryEvent;
          syncServerOffset(data.serverNowMs);
          setGpuTelemetry(data);
        } catch {
          // ignore
        }
      });

      es.addEventListener('metrics_tick', (ev) => {
        try {
          const data = JSON.parse((ev as MessageEvent<string>).data) as MetricsTickEvent;
          syncServerOffset(data.serverNowMs);
          setMetricsTick(data);
          setMetricsSeries((prev) => {
            const next: MetricsPointLite[] = [
              ...prev,
              {
                t: data.sampledAt || Date.now(),
                prefill: data.prefill,
                decode: data.decode,
                kv: data.kv,
                running: data.running,
                waiting: data.waiting,
                cacheHit: data.cacheHit,
              },
            ];
            return next.length > MAX_SERIES_POINTS ? next.slice(-MAX_SERIES_POINTS) : next;
          });
        } catch {
          // ignore
        }
      });

      es.addEventListener('job_update', (ev) => {
        try {
          const data = JSON.parse((ev as MessageEvent<string>).data) as JobUpdateEvent;
          syncServerOffset(data.serverNowMs);
          setLastJobUpdate(data);
        } catch {
          // ignore
        }
      });

      es.addEventListener('benchlocal_event', (ev) => {
        try {
          const data = JSON.parse((ev as MessageEvent<string>).data) as BenchLocalEvent;
          syncServerOffset(data.serverNowMs);
          for (const cb of benchLocalListenersRef.current) {
            try {
              cb(data);
            } catch {
              // isolate subscriber errors
            }
          }
          setLastBenchLocalEvent(data);
        } catch {
          // ignore
        }
      });

      es.onerror = () => {
        setSseConnected(false);
        es?.close();
        es = null;
        if (closed || retryTimer !== null || probingAuth) return;
        probingAuth = true;
        void (async () => {
          let expired = false;
          try {
            const resp = await fetch('/console-api/auth/me', {
              method: 'GET',
              credentials: 'same-origin',
              headers: { Accept: 'application/json' },
            });
            if (resp.status === 401) {
              expired = true;
            } else if (resp.ok) {
              const body = (await resp.json().catch(() => null)) as {
                authenticated?: boolean;
              } | null;
              if (body && body.authenticated === false) {
                expired = true;
              }
            }
          } catch {
            // Network blip or backend restart — fall through to backoff reconnect
          } finally {
            probingAuth = false;
          }
          if (closed) return;
          if (expired) {
            closed = true;
            setAuthExpired(true);
            return;
          }
          const delayMs = SSE_RETRY_DELAYS_MS[Math.min(retryStep, SSE_RETRY_DELAYS_MS.length - 1)];
          retryStep += 1;
          retryTimer = window.setTimeout(() => {
            retryTimer = null;
            connect();
          }, delayMs);
        })();
      };
    };

    connect();

    return () => {
      closed = true;
      setSseConnected(false);
      es?.close();
      if (retryTimer !== null) window.clearTimeout(retryTimer);
    };
  }, [authenticated, authExpired, syncServerOffset]);

  // Ensure non-admin users cannot stay on admin-only plugins route or settings tabs
  useEffect(() => {
    if (authLoading || !authenticated || isAdmin) return;
    if (route === 'plugins') {
      setRoute('workbench');
    }
    if (ADMIN_SETTINGS_TABS.has(settingsTab)) {
      setSettingsTab('appearance');
    }
  }, [authLoading, authenticated, isAdmin, route, setRoute, settingsTab, setSettingsTab]);

  // Merge active model-switch transition into unified jobs list
  const loadTiming = useMemo<LoadTimingInfo>(() => {
    const tr = runtime?.transition ?? null;
    const active = isTransitionActive(runtime?.phase, Boolean(tr));
    return {
      active,
      startedAtMs: tr?.startedAtMs ?? runtime?.launch?.startedAtMs ?? null,
      currentStage: tr?.currentStage ?? runtime?.phase ?? null,
      loadSource: tr?.loadSource ?? runtime?.lastLoadSummary?.load_source ?? null,
      fromProfileId: tr?.fromProfileId ?? null,
      toProfileName: tr?.toProfileName ?? runtime?.runningProfile?.name ?? null,
      completedStages: tr?.completedStages ?? {},
      lastSummary: runtime?.lastLoadSummary ?? null,
    };
  }, [runtime]);

  const allJobs = useMemo<ActiveJobSummary[]>(() => {
    if (!loadTiming.active) return remoteJobs;
    const completedCount = Object.keys(loadTiming.completedStages).length;
    const pct = Math.min(95, Math.round((completedCount / 8) * 100));
    const switchJob: ActiveJobSummary = {
      id: `switch-${runtime?.transition?.toProfileId ?? 'engine'}`,
      kind: 'model_switch',
      title: loadTiming.fromProfileId
        ? `切换模型：${loadTiming.toProfileName || ''}`
        : `加载模型：${loadTiming.toProfileName || ''}`,
      subtitle: loadTiming.currentStage ? `阶段：${loadTiming.currentStage}` : '正在启动引擎',
      state: 'running',
      progressPct: pct > 0 ? pct : null,
      done: completedCount,
      total: 8,
      startedAtMs: loadTiming.startedAtMs,
      cancellable: Boolean(runtime?.transition?.toProfileId),
    };
    return [switchJob, ...remoteJobs];
  }, [loadTiming, remoteJobs, runtime?.transition?.toProfileId]);

  const activeJobs = useMemo(
    () => allJobs.filter((j) => isActiveState(j.state)),
    [allJobs],
  );

  const logout = useCallback(async () => {
    if (prefSaveTimer.current !== null) {
      window.clearTimeout(prefSaveTimer.current);
      prefSaveTimer.current = null;
    }
    prefDirty.current = {};
    if (jobsThrottleTimerRef.current !== null) {
      window.clearTimeout(jobsThrottleTimerRef.current);
      jobsThrottleTimerRef.current = null;
    }
    prevJobStatesRef.current.clear();
    try {
      await api.logout();
    } catch {
      // ignore
    }
    setAuthenticated(false);
    setAuthExpired(false);
    setUser(null);
    setDshWorkerReadyState(false);
    setDshDefaultWorkspaceId(null);
    setWorkspaces([]);
    setRuntime(null);
    setGpuTelemetry(null);
    setMetricsTick(null);
    setMetricsSeries([]);
    setRemoteJobs([]);
    setLastBenchLocalEvent(null);
    setDirectConversations([]);
    setActiveDirectConvId(null);
    setDshSessions([]);
    setActiveDshSessionId(null);
    setDshState(null);
    setJobsDrawerOpen(false);
    globalDefaultSamplingRef.current = null;
    setDefaultSampling(null);
    setGlobalDefaultSampling(null);
    setEffectiveSampling({ ...SYSTEM_DEFAULT_SAMPLING });
    try {
      localStorage.removeItem(EFFECTIVE_SAMPLING_KEY);
    } catch {
      // ignore
    }
  }, []);

  const value = useMemo<AppContextValue>(
    () => ({
      authLoading,
      authenticated,
      authExpired,
      user,
      accountConfigured,
      allowRegistration,
      version,
      isAdmin,
      dshWorkerReady,
      dshDefaultWorkspaceId,
      setDshWorkerReady,
      refreshAuth,
      logout,
      route,
      setRoute,
      lastChatRoute,
      workspaceMode,
      setWorkspaceMode,
      modelsTab,
      setModelsTab,
      testingTab,
      setTestingTab,
      openTesting,
      pluginsTab,
      setPluginsTab,
      settingsTab,
      setSettingsTab,
      monitorDrawerRequest,
      requestMonitorDrawer,
      theme,
      setTheme,
      toggleTheme,
      fontPx,
      setFontPx,
      fontScale,
      sidebarCollapsed,
      setSidebarCollapsed,
      toggleSidebarCollapsed,
      effectiveSidebarCollapsed,
      toggleSidebar,
      refreshPreferences,
      defaultSampling,
      globalDefaultSampling,
      effectiveSampling,
      saveUserDefaultSampling,
      saveGlobalDefaultSampling,
      refreshSamplingDefaults,
      workspaces,
      activeWorkspaceId,
      setActiveWorkspaceId,
      refreshWorkspaces,
      directConversations,
      activeDirectConvId,
      setActiveDirectConvId,
      refreshDirectConversations,
      startNewDirectConversation,
      directNewNonce,
      renameDirectConversation,
      deleteDirectConversation,
      dshSessions,
      activeDshSessionId,
      setDshSessionsFromFrame,
      refreshDshSessions,
      selectDshSession,
      startNewDshSession,
      renameDshSession,
      archiveDshSession,
      unifiedSessions,
      workbenchReloadKey,
      triggerWorkbenchReload,
      workbenchStopKey,
      stopActiveWorkbench,
      workbenchStatus,
      setWorkbenchStatus,
      dshState,
      setDshState,
      pendingDshCommand,
      dispatchDshCommand,
      consumePendingDshCommand,
      jobsDrawerOpen,
      setJobsDrawerOpen,
      activeJobs,
      allJobs,
      refreshJobs,
      sseConnected,
      serverOffsetMs,
      runtime,
      loadTiming,
      refreshRuntime,
      gpuTelemetry,
      metricsTick,
      metricsSeries,
      lastJobUpdate,
      lastBenchLocalEvent,
      subscribeBenchLocalEvents,
      toasts,
      toast,
      dismissToast,
    }),
    [
      authLoading,
      authenticated,
      authExpired,
      user,
      accountConfigured,
      allowRegistration,
      version,
      isAdmin,
      dshWorkerReady,
      dshDefaultWorkspaceId,
      setDshWorkerReady,
      refreshAuth,
      logout,
      route,
      setRoute,
      lastChatRoute,
      workspaceMode,
      setWorkspaceMode,
      modelsTab,
      setModelsTab,
      testingTab,
      setTestingTab,
      openTesting,
      pluginsTab,
      setPluginsTab,
      settingsTab,
      setSettingsTab,
      monitorDrawerRequest,
      requestMonitorDrawer,
      theme,
      setTheme,
      toggleTheme,
      fontPx,
      setFontPx,
      fontScale,
      sidebarCollapsed,
      setSidebarCollapsed,
      toggleSidebarCollapsed,
      effectiveSidebarCollapsed,
      toggleSidebar,
      refreshPreferences,
      defaultSampling,
      globalDefaultSampling,
      effectiveSampling,
      saveUserDefaultSampling,
      saveGlobalDefaultSampling,
      refreshSamplingDefaults,
      workspaces,
      activeWorkspaceId,
      setActiveWorkspaceId,
      refreshWorkspaces,
      directConversations,
      activeDirectConvId,
      setActiveDirectConvId,
      refreshDirectConversations,
      startNewDirectConversation,
      directNewNonce,
      renameDirectConversation,
      deleteDirectConversation,
      dshSessions,
      activeDshSessionId,
      setDshSessionsFromFrame,
      refreshDshSessions,
      selectDshSession,
      startNewDshSession,
      renameDshSession,
      archiveDshSession,
      unifiedSessions,
      workbenchReloadKey,
      triggerWorkbenchReload,
      workbenchStopKey,
      stopActiveWorkbench,
      workbenchStatus,
      dshState,
      pendingDshCommand,
      dispatchDshCommand,
      consumePendingDshCommand,
      jobsDrawerOpen,
      activeJobs,
      allJobs,
      refreshJobs,
      sseConnected,
      serverOffsetMs,
      runtime,
      loadTiming,
      refreshRuntime,
      gpuTelemetry,
      metricsTick,
      metricsSeries,
      lastJobUpdate,
      lastBenchLocalEvent,
      subscribeBenchLocalEvents,
      toasts,
      toast,
      dismissToast,
    ],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
};

export function useApp(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used inside AppProvider');
  return ctx;
}

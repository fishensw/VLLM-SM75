import type {
  ApiKeyRow,
  AttachmentRow,
  AuditLogRow,
  AuthMeResponse,
  BenchLocalEvent,
  BenchLocalExportFormat,
  BenchLocalImportRequest,
  BenchLocalJobDetail,
  BenchLocalPreset,
  BenchLocalStartRequest,
  BenchLocalState,
  ConsoleSettingsResponse,
  ConsoleSettingsUpdateRequest,
  ConversationRow,
  DiagnosticResult,
  DiagnosticsPlan,
  DoctorReport,
  DshMcpServer,
  DshMcpServerInput,
  DshOverview,
  DshPluginItem,
  DshSessionItem,
  DshSessionsResponse,
  DshWorkerSummary,
  EffectiveRuntimeConfig,
  EngineLogsResponse,
  HardwareSnapshot,
  JobRow,
  LiveSummary,
  LocalModelEntry,
  MessageRow,
  ModelsSearchResponse,
  MonitorSnapshot,
  MonitorWindow,
  PackCachePruneRequest,
  PackCachePruneResult,
  PackCacheSummary,
  PrefillFastPathStatus,
  PrefillStageItem,
  PrefillStageTelemetry,
  ProfileExportBundle,
  ProfileImportRequest,
  ProfileRecord,
  ProfileResolveRequest,
  ProfileResolveResponse,
  PublicUser,
  RtSchemaResponse,
  RuntimeSnapshot,
  SamplingParams,
  SecurityResponse,
  SetDefaultProfileResponse,
  Sm75WorkbenchTiming,
  SpeedTestAppStatus,
  SpeedTestImportRequest,
  SpeedTestRun,
  SpeedTestStartRequest,
  SpeedTestStatus,
  UsageQueryParams,
  UsageSummaryResponse,
  UserPreferences,
  WorkspaceMemberRow,
  WorkspaceRow,
  WorkspaceSkill,
} from './types';

export class ApiError extends Error {
  status: number;
  code?: string;

  constructor(status: number, message: string, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const resp = await fetch(path, {
    credentials: 'same-origin',
    ...init,
    headers,
  });
  const text = await resp.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }
  if (!resp.ok) {
    const obj = (parsed && typeof parsed === 'object' ? parsed : {}) as {
      error?: string | { message?: string; code?: string };
      message?: string;
      code?: string;
    };
    const msg =
      typeof obj.error === 'string'
        ? obj.error
        : obj.error?.message || obj.message || text || `HTTP ${resp.status}`;
    const code = typeof obj.error === 'object' ? obj.error?.code : obj.code;
    throw new ApiError(resp.status, msg, code);
  }
  return parsed as T;
}

const jsonBody = (body: unknown) => JSON.stringify(body);
const enc = encodeURIComponent;
const wsQuery = (workspaceId?: string) => (workspaceId ? `?workspaceId=${enc(workspaceId)}` : '');

export const api = {
  // --------------------------------------------------------------------------
  // Auth
  // --------------------------------------------------------------------------
  authMe: () => request<AuthMeResponse>('/console-api/auth/me'),
  login: (body: { username?: string; password?: string; token?: string }) =>
    request<{ ok: boolean }>('/console-api/auth/login', {
      method: 'POST',
      body: jsonBody(body),
    }),
  register: (body: { username: string; password: string; displayName?: string }) =>
    request<{ ok: boolean; pendingApproval: boolean }>('/console-api/auth/register', {
      method: 'POST',
      body: jsonBody(body),
    }),
  logout: () => request<{ ok: boolean }>('/console-api/auth/logout', { method: 'POST' }),
  changePassword: (currentPassword: string, newPassword: string) =>
    request<{ ok: boolean }>('/console-api/auth/password', {
      method: 'PUT',
      body: jsonBody({ currentPassword, newPassword }),
    }),

  // --------------------------------------------------------------------------
  // Admin Users / RBAC / Audit / Security
  // --------------------------------------------------------------------------
  listUsers: () => request<{ users: PublicUser[] }>('/console-api/admin/users'),
  createUser: (body: { username: string; password: string; displayName?: string; role: string }) =>
    request<{ user: PublicUser }>('/console-api/admin/users', {
      method: 'POST',
      body: jsonBody(body),
    }),
  updateUser: (
    id: string,
    body: { displayName?: string; role?: string; status?: string; password?: string },
  ) =>
    request<{ user: PublicUser }>(`/console-api/admin/users/${enc(id)}`, {
      method: 'PATCH',
      body: jsonBody(body),
    }),
  approveUser: (id: string, role: 'user' | 'admin' = 'user') =>
    request<{ user: PublicUser }>(`/console-api/admin/users/${enc(id)}`, {
      method: 'PATCH',
      body: jsonBody({ role, status: 'active' }),
    }),
  rejectUser: (id: string) =>
    request<{ user: PublicUser }>(`/console-api/admin/users/${enc(id)}`, {
      method: 'PATCH',
      body: jsonBody({ role: 'disabled', status: 'rejected' }),
    }),
  setUserEnabled: (id: string, enabled: boolean, role: 'user' | 'admin' = 'user') =>
    request<{ user: PublicUser }>(`/console-api/admin/users/${enc(id)}`, {
      method: 'PATCH',
      body: jsonBody({ role: enabled ? role : 'disabled', status: enabled ? 'active' : 'disabled' }),
    }),
  resetUserPassword: (id: string, password: string) =>
    request<{ user: PublicUser }>(`/console-api/admin/users/${enc(id)}`, {
      method: 'PATCH',
      body: jsonBody({ password }),
    }),
  renameUser: (id: string, displayName: string) =>
    request<{ user: PublicUser }>(`/console-api/admin/users/${enc(id)}`, {
      method: 'PATCH',
      body: jsonBody({ displayName }),
    }),
  deleteUser: (id: string) =>
    request<{ ok: boolean }>(`/console-api/admin/users/${enc(id)}`, {
      method: 'DELETE',
    }),
  listAudit: (limit = 100) =>
    request<{ logs: AuditLogRow[] }>(`/console-api/admin/audit?limit=${limit}`),
  getSecurity: () => request<SecurityResponse>('/console-api/admin/security'),
  updateSecurity: (body: {
    networks?: string[];
    allowRegistration?: boolean;
    autoApproveRegistration?: boolean;
  }) =>
    request<SecurityResponse>('/console-api/admin/security', {
      method: 'PUT',
      body: jsonBody(body),
    }),

  // --------------------------------------------------------------------------
  // Workspaces & Members (owners & admins)
  // --------------------------------------------------------------------------
  listWorkspaces: () => request<{ workspaces: WorkspaceRow[] }>('/console-api/workspaces'),
  createWorkspace: (name: string, description = '') =>
    request<{ workspace: WorkspaceRow }>('/console-api/workspaces', {
      method: 'POST',
      body: jsonBody({ name, description }),
    }),
  updateWorkspace: (id: string, body: { name?: string; description?: string }) =>
    request<{ workspace: WorkspaceRow }>(`/console-api/workspaces/${enc(id)}`, {
      method: 'PATCH',
      body: jsonBody(body),
    }),
  deleteWorkspace: (id: string) =>
    request<{ ok: boolean }>(`/console-api/workspaces/${enc(id)}`, {
      method: 'DELETE',
    }),
  listWorkspaceMembers: (id: string) =>
    request<{ members: WorkspaceMemberRow[] }>(`/console-api/workspaces/${enc(id)}/members`),
  addWorkspaceMember: (id: string, username: string, role = 'editor') =>
    request<{ ok: boolean; members: WorkspaceMemberRow[] }>(
      `/console-api/workspaces/${enc(id)}/members`,
      { method: 'POST', body: jsonBody({ username, role }) },
    ),
  upsertWorkspaceMember: (id: string, username: string, role = 'editor') =>
    request<{ ok: boolean; members: WorkspaceMemberRow[] }>(
      `/console-api/workspaces/${enc(id)}/members`,
      { method: 'POST', body: jsonBody({ username, role }) },
    ),
  removeWorkspaceMember: (id: string, userId: string) =>
    request<{ ok: boolean }>(`/console-api/workspaces/${enc(id)}/members/${enc(userId)}`, {
      method: 'DELETE',
    }),

  // --------------------------------------------------------------------------
  // Personal API Keys, Preferences, Engine Key, Usage
  // --------------------------------------------------------------------------
  listMyApiKeys: () => request<{ keys: ApiKeyRow[] }>('/console-api/me/api-keys'),
  createMyApiKey: (body: { name: string; allowedModels?: string[]; rpmLimit?: number }) =>
    request<{ key: ApiKeyRow; secret: string }>('/console-api/me/api-keys', {
      method: 'POST',
      body: jsonBody(body),
    }),
  deleteMyApiKey: (id: string) =>
    request<{ ok: boolean }>(`/console-api/me/api-keys/${enc(id)}`, {
      method: 'DELETE',
    }),
  getMyPreferences: () => request<UserPreferences>('/console-api/me/preferences'),
  putMyPreferences: (body: UserPreferences) =>
    request<UserPreferences>('/console-api/me/preferences', {
      method: 'PUT',
      body: jsonBody(body),
    }),
  getApiAccess: () =>
    request<{ configured: boolean; running: boolean; port: number; model: string | null }>(
      '/console-api/api-access',
    ),
  setApiAccess: (key: string) =>
    request<{ configured: boolean; restartRequired: boolean }>('/console-api/api-access', {
      method: 'POST',
      body: jsonBody({ key }),
    }),
  revealApiAccess: () =>
    request<{ configured: boolean; key: string }>('/console-api/api-access/reveal', {
      method: 'POST',
    }),
  getUsage: (params?: UsageQueryParams) => {
    const qs = new URLSearchParams();
    if (params?.range) qs.set('range', params.range);
    if (params?.model) qs.set('model', params.model);
    if (params?.apiKeyId) qs.set('apiKeyId', params.apiKeyId);
    if (params?.userId) qs.set('userId', params.userId);
    if (params?.source) qs.set('source', params.source);
    if (params?.search) qs.set('search', params.search);
    if (params?.page !== undefined) qs.set('page', String(params.page));
    if (params?.pageSize !== undefined) qs.set('pageSize', String(params.pageSize));
    if (params?.limit !== undefined) qs.set('limit', String(params.limit));
    const q = qs.toString();
    return request<UsageSummaryResponse>(`/console-api/usage${q ? `?${q}` : ''}`);
  },

  // --------------------------------------------------------------------------
  // Conversations & Attachments
  // --------------------------------------------------------------------------
  listConversations: (workspaceId?: string) => {
    const qs = workspaceId ? `?workspaceId=${enc(workspaceId)}` : '';
    return request<{ workspaceId: string; conversations: ConversationRow[] }>(
      `/console-api/conversations${qs}`,
    );
  },
  createConversation: (body: {
    workspaceId?: string;
    title?: string;
    profileId?: string;
    modelName?: string;
    systemPrompt?: string;
    sampling?: SamplingParams;
  }) =>
    request<{ conversation: ConversationRow }>('/console-api/conversations', {
      method: 'POST',
      body: jsonBody(body),
    }),
  updateConversation: (
    id: string,
    body: { title?: string; systemPrompt?: string; sampling?: SamplingParams },
  ) =>
    request<{ conversation: ConversationRow }>(`/console-api/conversations/${enc(id)}`, {
      method: 'PATCH',
      body: jsonBody(body),
    }),
  deleteConversation: (id: string) =>
    request<{ ok: boolean }>(`/console-api/conversations/${enc(id)}`, {
      method: 'DELETE',
    }),
  listMessages: (id: string) =>
    request<{ conversation: ConversationRow; messages: MessageRow[] }>(
      `/console-api/conversations/${enc(id)}/messages`,
    ),
  uploadAttachment: (
    file: File,
    kind: 'image' | 'video',
    workspaceId?: string,
    conversationId?: string,
  ) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('kind', kind);
    if (workspaceId) fd.append('workspaceId', workspaceId);
    if (conversationId) fd.append('conversationId', conversationId);
    return request<AttachmentRow>('/console-api/attachments', {
      method: 'POST',
      body: fd,
    });
  },
  deleteAttachment: (id: string) =>
    request<{ ok: boolean }>(`/console-api/attachments/${enc(id)}`, {
      method: 'DELETE',
    }),

  // --------------------------------------------------------------------------
  // RT Schema, Tuning Resolution, Profiles & Runtime (C-701 ~ C-703)
  // --------------------------------------------------------------------------
  getRtSchema: (arch?: string, gpuCount?: number, vramMib?: number) => {
    const qs = new URLSearchParams();
    if (arch) qs.set('arch', arch);
    if (gpuCount) qs.set('gpuCount', String(gpuCount));
    if (vramMib) qs.set('vramMib', String(vramMib));
    const q = qs.toString();
    return request<RtSchemaResponse>(`/console-api/rt-schema${q ? `?${q}` : ''}`);
  },
  getRuntime: () => request<RuntimeSnapshot>('/console-api/runtime'),
  getEffectiveRuntimeConfig: () =>
    request<EffectiveRuntimeConfig>('/console-api/runtime/config'),
  resolveProfile: (body: ProfileResolveRequest) =>
    request<ProfileResolveResponse>('/console-api/profiles/resolve', {
      method: 'POST',
      body: jsonBody(body),
    }),
  listProfiles: () => request<{ profiles: ProfileRecord[] }>('/console-api/profiles'),
  upsertProfile: (body: {
    id: string;
    name: string;
    isPersonal?: boolean;
    rtConfig: ProfileRecord['rtConfig'];
  }) =>
    request<{ profile: ProfileRecord; profiles: ProfileRecord[] }>('/console-api/profiles', {
      method: 'POST',
      body: jsonBody(body),
    }),
  validateProfile: (body: { id: string; name: string; rtConfig: ProfileRecord['rtConfig'] }) =>
    request<{
      ok: boolean;
      profile: ProfileRecord;
      displayCommand: string[];
      errors?: string[];
      warnings?: string[];
    }>('/console-api/profiles/validate', { method: 'POST', body: jsonBody(body) }),
  deleteProfile: (id: string) =>
    request<{ ok: boolean }>(`/console-api/profiles/${enc(id)}`, {
      method: 'DELETE',
    }),
  applyProfile: (id: string, opts?: { async?: boolean }) =>
    request<Record<string, unknown>>(
      `/console-api/profiles/${enc(id)}/apply${opts?.async ? '?async=1' : ''}`,
      { method: 'POST' },
    ),
  stopProfile: (id: string) =>
    request<{ ok: boolean }>(`/console-api/profiles/${enc(id)}/stop`, {
      method: 'POST',
    }),
  previewProfile: (id: string) =>
    request<{ bin: string; args: string[]; displayCommand: string[]; configJson?: unknown }>(
      `/console-api/profiles/${enc(id)}/preview`,
    ),
  getProfileLogs: (id: string, offset = 0) =>
    request<EngineLogsResponse>(`/console-api/profiles/${enc(id)}/logs?offset=${offset}`),
  setDefaultProfile: (id: string, scope: 'engine' | 'chat' | 'both' = 'engine') =>
    request<SetDefaultProfileResponse>(`/console-api/profiles/${enc(id)}/default`, {
      method: 'POST',
      body: jsonBody({ scope }),
    }),
  importProfile: (body: ProfileImportRequest) =>
    request<{ ok: boolean; imported: number; profiles: ProfileRecord[] }>(
      '/console-api/profiles/import',
      { method: 'POST', body: jsonBody(body) },
    ),
  exportProfile: (id: string) =>
    request<ProfileExportBundle>(`/console-api/profiles/${enc(id)}/export`),
  exportProfilesAll: () => request<ProfileExportBundle>('/console-api/profiles/export'),
  getProfileHistory: (id: string) =>
    request<{
      points: Array<{
        t: number;
        prefill: number | null;
        decode: number | null;
        kv: number | null;
        running: number | null;
        cacheHit: number | null;
      }>;
    }>(`/console-api/profiles/${enc(id)}/history`),
  getLogs: (profile?: string, offset = 0) => {
    const qs = new URLSearchParams({ offset: String(offset) });
    if (profile) qs.set('profile', profile);
    return request<EngineLogsResponse>(`/console-api/logs?${qs.toString()}`);
  },

  // --------------------------------------------------------------------------
  // Models & Jobs
  // --------------------------------------------------------------------------
  listModels: () => request<{ models: LocalModelEntry[] }>('/console-api/models'),
  registerModel: (path: string, name?: string) =>
    request<{ model: LocalModelEntry }>('/console-api/models', {
      method: 'POST',
      body: jsonBody({ action: 'register', path, name }),
    }),
  searchModels: (provider: 'huggingface' | 'modelscope', q: string, page = 1, limit?: number) => {
    const qs = new URLSearchParams({ provider, q, page: String(page) });
    if (limit) qs.set('limit', String(limit));
    return request<ModelsSearchResponse>(`/console-api/models/search?${qs.toString()}`);
  },
  downloadModel: (repo: string, provider: 'huggingface' | 'modelscope') =>
    request<{ id: string; state: string; repo: string; provider: string }>(
      '/console-api/models/download',
      { method: 'POST', body: jsonBody({ repo, provider }) },
    ),
  deleteModel: (id: string, deleteFiles: boolean) =>
    request<{ ok: boolean; removedFiles: boolean }>(
      `/console-api/models/${enc(id)}?deleteFiles=${deleteFiles ? 'true' : 'false'}`,
      { method: 'DELETE' },
    ),
  listJobs: () => request<{ jobs: JobRow[] }>('/console-api/jobs'),
  cancelJob: (id: string) =>
    request<{ ok: boolean; id: string }>(`/console-api/jobs/${enc(id)}/cancel`, {
      method: 'POST',
    }),

  // --------------------------------------------------------------------------
  // Monitor, Hardware, Power & Diagnostics (B2-W1A-N2)
  // --------------------------------------------------------------------------
  getMonitorSnapshot: (window: MonitorWindow = 300, profileId?: string) => {
    const qs = new URLSearchParams({ window: String(window) });
    if (profileId) qs.set('profile', profileId);
    return request<MonitorSnapshot>(`/console-api/monitor/snapshot?${qs.toString()}`);
  },
  getLiveSummary: () => request<LiveSummary>('/console-api/monitor/live'),
  getHardware: (p2p = false, fresh = false) =>
    request<HardwareSnapshot>(
      `/console-api/hardware?p2p=${p2p ? '1' : '0'}&fresh=${fresh ? '1' : '0'}`,
    ),
  getPower: () => request<{ state: Record<string, unknown> | null; nvapi: boolean }>('/console-api/power'),
  triggerP8: () => request<{ ok: boolean }>('/console-api/power/p8', { method: 'POST' }),
  getDoctor: () => request<DoctorReport>('/console-api/diagnostics/doctor'),
  getPlan: () => request<DiagnosticsPlan>('/console-api/diagnostics/plan'),
  getSettings: () => request<ConsoleSettingsResponse>('/console-api/settings'),
  updateSettings: (body: ConsoleSettingsUpdateRequest) =>
    request<ConsoleSettingsResponse>('/console-api/settings', {
      method: 'PUT',
      body: jsonBody(body),
    }),
  getPackCache: () => request<PackCacheSummary>('/console-api/storage/pack-cache'),
  prunePackCache: (body: PackCachePruneRequest) =>
    request<PackCachePruneResult>('/console-api/storage/pack-cache/prune', {
      method: 'POST',
      body: jsonBody(body),
    }),

  // --------------------------------------------------------------------------
  // BenchLocal (v0.2.2-beta3)
  // --------------------------------------------------------------------------
  getBenchLocal: () => request<BenchLocalState>('/console-api/benchlocal'),
  updateBenchLocal: (body: Record<string, unknown>) =>
    request<BenchLocalState>('/console-api/benchlocal', {
      method: 'POST',
      body: jsonBody(body),
    }),
  /** Save or overwrite a BenchLocal sampling/thinking preset via POST /console-api/benchlocal. */
  saveBenchLocalPreset: (preset: BenchLocalPreset) =>
    request<BenchLocalState>('/console-api/benchlocal', {
      method: 'POST',
      body: jsonBody({ preset }),
    }),
  /** Delete a saved BenchLocal preset by exact name via POST /console-api/benchlocal. */
  deleteBenchLocalPreset: (name: string) =>
    request<BenchLocalState>('/console-api/benchlocal', {
      method: 'POST',
      body: jsonBody({ deletePreset: name }),
    }),
  getBenchLocalPstate: () => request<Record<string, unknown>>('/console-api/benchlocal/pstate'),
  runBenchLocal: (body: BenchLocalStartRequest) =>
    request<{ id: string; state: string }>('/console-api/benchlocal/run', {
      method: 'POST',
      body: jsonBody(body),
    }),
  startBenchLocal: (body: BenchLocalStartRequest) =>
    request<{ id: string; state: string }>('/console-api/benchlocal/run', {
      method: 'POST',
      body: jsonBody(body),
    }),
  getBenchLocalResult: (id: string) =>
    request<BenchLocalJobDetail>(`/console-api/benchlocal/result?id=${enc(id)}`),
  getBenchLocalJobDetail: (id: string) =>
    request<BenchLocalJobDetail>(`/console-api/benchlocal/result?id=${enc(id)}`),
  getBenchCase: (
    id: string,
    packId: string,
    scenarioId: string,
  ): Promise<Record<string, unknown>> =>
    request<Record<string, unknown>>(
      `/console-api/benchlocal/case?id=${enc(id)}&packId=${enc(packId)}&scenarioId=${enc(scenarioId)}`,
    ),
  resumeBenchLocal: (
    id: string,
  ): Promise<{
    ok: boolean;
    id: string;
    state?: string;
    done?: number;
    total?: number;
    resumed?: boolean;
    skippedCases?: number;
    remainingCases?: number;
  }> =>
    request<{
      ok: boolean;
      id: string;
      state?: string;
      done?: number;
      total?: number;
      resumed?: boolean;
      skippedCases?: number;
      remainingCases?: number;
    }>('/console-api/benchlocal/resume', {
      method: 'POST',
      body: jsonBody({ id }),
    }),
  cancelBenchLocal: (id: string) =>
    request<{ id: string; state: string }>('/console-api/benchlocal/cancel', {
      method: 'POST',
      body: jsonBody({ id }),
    }),
  renameBenchLocal: (id: string, name: string) =>
    request<{ ok: boolean; id: string; name: string }>('/console-api/benchlocal/name', {
      method: 'POST',
      body: jsonBody({ id, name }),
    }),
  deleteBenchLocal: (id: string) =>
    request<{ ok: boolean; id: string }>(`/console-api/benchlocal/jobs/${enc(id)}`, {
      method: 'DELETE',
    }),
  importBenchLocal: (body: BenchLocalImportRequest) =>
    request<{ ok: boolean; id: string }>('/console-api/benchlocal/import', {
      method: 'POST',
      body: jsonBody(body),
    }),
  exportBenchLocal: (
    id: string,
    format: BenchLocalExportFormat = 'json',
    detailed = false,
  ) =>
    request<{ filename: string; content: unknown }>(
      `/console-api/benchlocal/export?id=${enc(id)}&format=${enc(format)}&detailed=${detailed ? '1' : '0'}`,
    ),
  benchLocalExportUrl: (
    id: string,
    format: BenchLocalExportFormat = 'json',
    detailed = false,
  ) =>
    `/console-api/benchlocal/export?id=${enc(id)}&format=${enc(format)}&detailed=${detailed ? '1' : '0'}`,

  // --------------------------------------------------------------------------
  // Native SpeedTest (v0.2.2-beta3)
  // --------------------------------------------------------------------------
  getSpeedTestStatus: () => request<SpeedTestStatus>('/console-api/speedtest/status'),
  startSpeedTest: (body: SpeedTestStartRequest) =>
    request<{ id: string; state: string; run?: SpeedTestRun }>('/console-api/speedtest/start', {
      method: 'POST',
      body: jsonBody(body),
    }),
  cancelSpeedTest: (id?: string) =>
    request<{ ok: boolean; state: string }>('/console-api/speedtest/cancel', {
      method: 'POST',
      body: jsonBody(id ? { id } : {}),
    }),
  listSpeedTestHistory: (limit = 200) =>
    request<{ runs: SpeedTestRun[]; total?: number }>(
      `/console-api/speedtest/history?limit=${limit}`,
    ),
  getSpeedTestRun: (id: string) =>
    request<SpeedTestRun>(`/console-api/speedtest/history/${enc(id)}`),
  updateSpeedTestNote: (id: string, note: string, name?: string) =>
    request<{ ok: boolean; run: SpeedTestRun }>(`/console-api/speedtest/history/${enc(id)}`, {
      method: 'PATCH',
      body: jsonBody(name !== undefined ? { note, name } : { note }),
    }),
  deleteSpeedTestRun: (id: string) =>
    request<{ ok: boolean; id: string }>(`/console-api/speedtest/history/${enc(id)}`, {
      method: 'DELETE',
    }),
  importSpeedTest: (body: SpeedTestImportRequest) =>
    request<{ ok: boolean; imported: number }>('/console-api/speedtest/import', {
      method: 'POST',
      body: jsonBody(body),
    }),
  exportSpeedTest: (id?: string, format: 'json' | 'csv' = 'json') => {
    const qs = new URLSearchParams({ format });
    if (id) qs.set('id', id);
    return request<{ filename: string; content: unknown }>(
      `/console-api/speedtest/export?${qs.toString()}`,
    );
  },
  speedTestExportUrl: (id?: string, format: 'json' | 'csv' = 'json') => {
    const qs = new URLSearchParams({ format });
    if (id) qs.set('id', id);
    return `/console-api/speedtest/export?${qs.toString()}`;
  },
  speedTestEventsUrl: (runId?: string) =>
    runId
      ? `/console-api/speedtest/events?id=${enc(runId)}`
      : '/console-api/speedtest/events',
  getSpeedTestAppStatus: () => request<SpeedTestAppStatus>('/console-api/speedtest/app-status'),
  restartSpeedTestApp: () =>
    request<SpeedTestAppStatus>('/console-api/speedtest/app-restart', {
      method: 'POST',
    }),

  // --------------------------------------------------------------------------
  // DSH On-Demand Pool (C-505 / C-601 / Pillar 5)
  // --------------------------------------------------------------------------
  prewarmDsh: async (
    workspaceId?: string,
  ): Promise<{ ok: boolean; workspaceId?: string; ready?: boolean; started?: boolean }> => {
    try {
      return await request<{
        ok: boolean;
        workspaceId?: string;
        ready?: boolean;
        started?: boolean;
      }>('/console-api/dsh/prewarm', {
        method: 'POST',
        body: jsonBody(workspaceId ? { workspaceId } : {}),
      });
    } catch {
      return { ok: false, ...(workspaceId ? { workspaceId } : {}) };
    }
  },
  ensureDsh: (workspaceId: string) =>
    request<{ ok: boolean; workspaceId: string; port: number; url: string }>(
      '/console-api/dsh/ensure',
      { method: 'POST', body: jsonBody({ workspaceId }) },
    ),
  getDshStatus: () =>
    request<{ workers: DshWorkerSummary[]; maxWorkers: number; idleSecs: number }>(
      '/console-api/dsh/status',
    ),
  stopDsh: (workspaceId: string, userId?: string) =>
    request<{ ok: boolean; stopped: boolean; workspaceId: string }>('/console-api/dsh/stop', {
      method: 'POST',
      body: jsonBody(userId ? { workspaceId, userId } : { workspaceId }),
    }),
  getDshOverview: (workspaceId?: string) =>
    request<DshOverview>(`/console-api/dsh/overview${wsQuery(workspaceId)}`),
  listDshSessions: (workspaceId?: string, opts?: { wake?: boolean }) => {
    const qs = new URLSearchParams();
    if (workspaceId) qs.set('workspaceId', workspaceId);
    if (opts?.wake) qs.set('wake', '1');
    const q = qs.toString();
    return request<DshSessionsResponse>(`/console-api/dsh/sessions${q ? `?${q}` : ''}`);
  },
  createDshSession: (workspaceId?: string, title?: string) => {
    const payload: { workspaceId?: string; title?: string } = {};
    if (workspaceId) payload.workspaceId = workspaceId;
    if (title !== undefined) payload.title = title;
    return request<{ ok?: boolean; workspaceId?: string; mode?: string; session?: DshSessionItem }>(
      '/console-api/dsh/sessions',
      { method: 'POST', body: jsonBody(payload) },
    );
  },
  updateDshSession: (
    sessionId: string,
    patch: { workspaceId?: string; title?: string; archived?: boolean },
  ) =>
    request<{ ok?: boolean; id?: string; title?: string; archived?: boolean }>(
      `/console-api/dsh/sessions/${enc(sessionId)}`,
      { method: 'PATCH', body: jsonBody(patch) },
    ),
  deleteDshSession: (sessionId: string, workspaceId?: string) =>
    request<{ ok?: boolean; id?: string; deleted?: boolean }>(
      `/console-api/dsh/sessions/${enc(sessionId)}${wsQuery(workspaceId)}`,
      { method: 'DELETE' },
    ),
  listDshMcp: (workspaceId?: string) =>
    request<{ ok: boolean; workspaceId: string; workerRunning: boolean; servers: DshMcpServer[] }>(
      `/console-api/dsh/mcp${wsQuery(workspaceId)}`,
    ),
  upsertDshMcp: (name: string, payload: DshMcpServerInput, workspaceId?: string) =>
    request<{ ok: boolean; server: DshMcpServer }>(
      `/console-api/dsh/mcp/${enc(name)}${wsQuery(workspaceId)}`,
      { method: 'PUT', body: jsonBody(payload) },
    ),
  deleteDshMcp: (name: string, workspaceId?: string) =>
    request<{ ok: boolean; deleted: boolean }>(
      `/console-api/dsh/mcp/${enc(name)}${wsQuery(workspaceId)}`,
      { method: 'DELETE' },
    ),
  listDshPlugins: (workspaceId?: string) =>
    request<{
      ok: boolean;
      workspaceId: string;
      workerRunning: boolean;
      canManage: boolean;
      plugins: DshPluginItem[];
    }>(`/console-api/plugins/dsh${wsQuery(workspaceId)}`),
  toggleDshPlugin: (id: string, enabled: boolean, workspaceId?: string) =>
    request<{ ok: boolean; id: string; enabled: boolean }>('/console-api/plugins/dsh/toggle', {
      method: 'POST',
      body: jsonBody(workspaceId ? { id, enabled, workspaceId } : { id, enabled }),
    }),
  listDshSkills: (workspaceId?: string) =>
    request<{ ok: boolean; workspaceId: string; skills: WorkspaceSkill[] }>(
      `/console-api/dsh/skills${wsQuery(workspaceId)}`,
    ),
  upsertDshSkill: (slug: string, content: string, workspaceId?: string) =>
    request<{ ok: boolean; skill: WorkspaceSkill }>(
      `/console-api/dsh/skills/${enc(slug)}${wsQuery(workspaceId)}`,
      { method: 'PUT', body: jsonBody({ content }) },
    ),
  deleteDshSkill: (slug: string, workspaceId?: string) =>
    request<{ ok: boolean; deleted: boolean }>(
      `/console-api/dsh/skills/${enc(slug)}${wsQuery(workspaceId)}`,
      { method: 'DELETE' },
    ),
};

// Re-export DiagnosticResult & prefill stage telemetry contracts so consumers importing from client or types work seamlessly
export type {
  BenchLocalEvent,
  DiagnosticResult,
  PrefillFastPathStatus,
  PrefillStageItem,
  PrefillStageTelemetry,
  Sm75WorkbenchTiming,
};

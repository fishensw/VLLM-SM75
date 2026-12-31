import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  Edit3,
  ExternalLink,
  Eye,
  KeyRound,
  Moon,
  Plus,
  RefreshCw,
  ShieldAlert,
  Square,
  Sun,
  Trash2,
  UserCheck,
  UserX,
  Users,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  ApiKeyRow,
  AuditLogRow,
  ConsoleSettingsResponse,
  DefaultSamplingConfig,
  DshWorkerSummary,
  HardwareSnapshot,
  PackCacheGroup,
  PackCacheSummary,
  ProfileRecord,
  PublicUser,
  SecurityResponse,
  WorkspaceMemberRow,
  WorkspaceRow,
} from '../api/types';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { copyTextSafe } from '../components/MarkdownRenderer';
import {
  SAMPLING_PRESETS,
  SYSTEM_DEFAULT_SAMPLING,
  useApp,
  type ResolvedSamplingConfig,
} from '../state/AppContext';
import { isTransitionActive } from '../state/useStopwatch';

type RegPolicy = 'closed' | 'approval' | 'open';

type SamplingNumericValues = Omit<ResolvedSamplingConfig, 'system_prompt'>;

interface SamplingFormState {
  temperature: string;
  top_p: string;
  top_k: string;
  min_p: string;
  max_tokens: string;
  presence_penalty: string;
  frequency_penalty: string;
  repetition_penalty: string;
  system_prompt: string;
  apply_to_gateway: boolean;
}

function samplingConfigToForm(
  cfg?: DefaultSamplingConfig | null,
  fallback: SamplingNumericValues = SYSTEM_DEFAULT_SAMPLING,
): SamplingFormState {
  const num = (v: number | null | undefined, fb: number) =>
    typeof v === 'number' && Number.isFinite(v) ? String(v) : String(fb);
  return {
    temperature: num(cfg?.temperature, fallback.temperature),
    top_p: num(cfg?.top_p, fallback.top_p),
    top_k: num(cfg?.top_k, fallback.top_k),
    min_p: num(cfg?.min_p, fallback.min_p),
    max_tokens: num(cfg?.max_tokens, fallback.max_tokens),
    presence_penalty: num(cfg?.presence_penalty, fallback.presence_penalty),
    frequency_penalty: num(cfg?.frequency_penalty, fallback.frequency_penalty),
    repetition_penalty: num(cfg?.repetition_penalty, fallback.repetition_penalty),
    system_prompt: typeof cfg?.system_prompt === 'string' ? cfg.system_prompt : '',
    apply_to_gateway: Boolean(cfg?.apply_to_gateway),
  };
}

function hasSamplingOverrides(cfg?: DefaultSamplingConfig | null): boolean {
  if (!cfg || typeof cfg !== 'object') return false;
  return (
    (cfg.temperature !== null && cfg.temperature !== undefined) ||
    (cfg.top_p !== null && cfg.top_p !== undefined) ||
    (cfg.top_k !== null && cfg.top_k !== undefined) ||
    (cfg.min_p !== null && cfg.min_p !== undefined) ||
    (cfg.max_tokens !== null && cfg.max_tokens !== undefined) ||
    (cfg.presence_penalty !== null && cfg.presence_penalty !== undefined) ||
    (cfg.frequency_penalty !== null && cfg.frequency_penalty !== undefined) ||
    (cfg.repetition_penalty !== null && cfg.repetition_penalty !== undefined) ||
    typeof cfg.system_prompt === 'string'
  );
}

function matchSamplingPresetId(form: SamplingFormState): string | null {
  const fields: Array<keyof SamplingNumericValues> = [
    'temperature',
    'top_p',
    'top_k',
    'min_p',
    'max_tokens',
    'presence_penalty',
    'frequency_penalty',
    'repetition_penalty',
  ];
  for (const preset of SAMPLING_PRESETS) {
    const ok = fields.every((k) => {
      const parsed = Number(form[k]);
      return form[k].trim() !== '' && Number.isFinite(parsed) && Math.abs(parsed - preset.params[k]) < 1e-6;
    });
    if (ok) return preset.id;
  }
  return null;
}

function formatGiB(bytes?: number | null): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return '—';
  if (bytes <= 0) return '0.00 GiB';
  const gib = bytes / 1024 ** 3;
  if (gib < 0.01) return '<0.01 GiB';
  return `${gib.toFixed(2)} GiB`;
}

function formatGroupTopo(g: PackCacheGroup): string {
  const parts: string[] = [];
  if (g.tpSize) parts.push(`TP${g.tpSize}`);
  if (g.epSize) parts.push(`EP${g.epSize}`);
  if (g.dcpSize) parts.push(`DCP${g.dcpSize}`);
  return parts.length > 0 ? parts.join(' / ') : '—';
}

function formatTimestampShort(ms?: number | null): string {
  if (!ms || !Number.isFinite(ms)) return '—';
  const d = new Date(ms < 1e12 ? ms * 1000 : ms);
  return d.toLocaleString();
}

const SNIPPET_LABELS: Record<'openai-py' | 'openai-curl' | 'anthropic' | 'claude' | 'mcp', string> = {
  'openai-py': 'OpenAI Python SDK',
  'openai-curl': 'OpenAI cURL',
  anthropic: 'Anthropic Messages API (cURL)',
  claude: 'Claude Code CLI',
  mcp: 'MCP 接入配置',
};

const ROLE_LABELS: Record<string, string> = {
  admin: '管理员',
  user: '普通用户',
  pending: '待审批',
  disabled: '已禁用',
  owner: '所有者',
  member: '成员',
  viewer: '只读',
  editor: '成员',
};

const STATUS_LABELS: Record<string, string> = {
  active: '正常',
  pending: '待审批',
  disabled: '已禁用',
  rejected: '已拒绝',
};

function fmtRole(role?: string | null): string {
  if (!role) return '—';
  return ROLE_LABELS[role] || role;
}

function fmtStatus(status?: string | null): string {
  if (!status) return '—';
  return STATUS_LABELS[status] || status;
}

function formatRelative(tsMs: number): string {
  if (!tsMs) return '—';
  const diffSec = Math.max(0, Math.round((Date.now() - tsMs) / 1000));
  if (diffSec < 60) return `${diffSec}s 前`;
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m 前`;
  return `${Math.floor(diffSec / 3600)}h 前`;
}

function downloadJson(filename: string, data: unknown) {
  const blob = new Blob([JSON.stringify(data, null, 2) + '\n'], {
    type: 'application/json;charset=utf-8',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function getP2pMatrix(hw: HardwareSnapshot | null): { labels: string[]; rows: string[][] } | null {
  if (!hw) return null;
  if (hw.p2pMatrix && hw.p2pMatrix.available && hw.p2pMatrix.matrix?.length) {
    return {
      labels: hw.p2pMatrix.labels?.length
        ? hw.p2pMatrix.labels
        : hw.p2pMatrix.matrix.map((_, idx) => `GPU${idx}`),
      rows: hw.p2pMatrix.matrix,
    };
  }
  if (hw.p2p && !Array.isArray(hw.p2p) && hw.p2p.available && hw.p2p.matrix?.length) {
    return {
      labels: hw.p2p.labels?.length ? hw.p2p.labels : hw.p2p.matrix.map((_, idx) => `GPU${idx}`),
      rows: hw.p2p.matrix,
    };
  }
  if (Array.isArray(hw.p2p) && hw.p2p.length > 0) {
    return {
      labels: hw.p2p.map((_, idx) => `GPU${idx}`),
      rows: hw.p2p,
    };
  }
  return null;
}

const p2pCellTone = (val: string): React.CSSProperties => {
  const up = val.trim().toUpperCase();
  if (up === 'X' || up === 'SELF') {
    return { color: 'var(--text-muted)', background: 'var(--bg-sidebar)' };
  }
  if (up.includes('NV')) {
    return { color: 'var(--ok)', background: 'var(--ok-soft)', fontWeight: 600 };
  }
  if (up === 'PIX' || up === 'PXB' || up === 'OK' || up === 'P2P') {
    return { color: 'var(--accent-text)', background: 'var(--accent-soft)', fontWeight: 600 };
  }
  if (up === 'PHB' || up === 'NODE' || up === 'SYS') {
    return { color: 'var(--warn)', background: 'var(--warn-soft)' };
  }
  if (up === 'NS' || up === 'NO' || up === 'CNS') {
    return { color: 'var(--danger)', background: 'var(--danger-soft)' };
  }
  return { color: 'var(--text-secondary)' };
};

const SettingsView: React.FC = () => {
  const {
    user,
    isAdmin,
    settingsTab,
    setSettingsTab,
    theme,
    setTheme,
    fontPx,
    setFontPx,
    sidebarCollapsed,
    setSidebarCollapsed,
    workspaces,
    setActiveWorkspaceId,
    setRoute,
    refreshWorkspaces,
    refreshPreferences,
    runtime,
    toast,
  } = useApp();

  // Sampling Defaults (all authenticated users)
  const [samplingForm, setSamplingForm] = useState<SamplingFormState>(() =>
    samplingConfigToForm(null, SYSTEM_DEFAULT_SAMPLING),
  );
  const [samplingSaving, setSamplingSaving] = useState(false);
  const [samplingLoaded, setSamplingLoaded] = useState(false);
  const [samplingInheritingGlobal, setSamplingInheritingGlobal] = useState(false);

  // Account & API Keys
  const [apiKeys, setApiKeys] = useState<ApiKeyRow[]>([]);
  const [newKeyName, setNewKeyName] = useState('');
  const [newKeyRpm, setNewKeyRpm] = useState(60);
  const [newKeyModels, setNewKeyModels] = useState('');
  const [revealedSecret, setRevealedSecret] = useState<string | null>(null);
  const [revokeTarget, setRevokeTarget] = useState<ApiKeyRow | null>(null);
  const [snippetTab, setSnippetTab] = useState<'openai-py' | 'openai-curl' | 'anthropic' | 'claude' | 'mcp'>('openai-py');
  const [copiedKey, setCopiedKey] = useState('');

  // Password
  const [curPw, setCurPw] = useState('');
  const [nextPw, setNextPw] = useState('');
  const [confirmPw, setConfirmPw] = useState('');

  // Workspaces
  const [newWsName, setNewWsName] = useState('');
  const [newWsDesc, setNewWsDesc] = useState('');
  const [selectedWsId, setSelectedWsId] = useState('');
  const [wsMembers, setWsMembers] = useState<WorkspaceMemberRow[]>([]);
  const [addMemberName, setAddMemberName] = useState('');
  const [addMemberRole, setAddMemberRole] = useState('member');
  const [deleteWsTarget, setDeleteWsTarget] = useState<WorkspaceRow | null>(null);
  const [removeMemberTarget, setRemoveMemberTarget] = useState<{ wsId: string; member: WorkspaceMemberRow } | null>(null);

  // Admin: Users
  const [users, setUsers] = useState<PublicUser[]>([]);
  const [newUserName, setNewUserName] = useState('');
  const [newUserDisplay, setNewUserDisplay] = useState('');
  const [newUserPw, setNewUserPw] = useState('');
  const [newUserRole, setNewUserRole] = useState('user');
  const [renameTarget, setRenameTarget] = useState<{ id: string; value: string } | null>(null);
  const [resetPwTarget, setResetPwTarget] = useState<PublicUser | null>(null);
  const [resetPwValue, setResetPwValue] = useState('');
  const [deleteUserTarget, setDeleteUserTarget] = useState<PublicUser | null>(null);

  // Admin: Security & Engine API Access
  const [engineKeySet, setEngineKeySet] = useState(false);
  const [engineKeyInput, setEngineKeyInput] = useState('');
  const [engineKeyShown, setEngineKeyShown] = useState('');
  const [security, setSecurity] = useState<SecurityResponse | null>(null);
  const [networksText, setNetworksText] = useState('');
  const [dshWorkers, setDshWorkers] = useState<DshWorkerSummary[]>([]);
  const [dshMaxWorkers, setDshMaxWorkers] = useState(0);
  const [dshIdleSecs, setDshIdleSecs] = useState(0);
  const [dshPoolLoaded, setDshPoolLoaded] = useState(false);
  const [dshPoolBusy, setDshPoolBusy] = useState(false);
  const [stopWorkerTarget, setStopWorkerTarget] = useState<DshWorkerSummary | null>(null);

  // Admin: Storage, Pack Cache & Hardware
  const [settings, setSettings] = useState<ConsoleSettingsResponse | null>(null);
  const [packCacheMaxGbDraft, setPackCacheMaxGbDraft] = useState('0');
  const [packCacheQuotaModeDraft, setPackCacheQuotaModeDraft] = useState<'auto' | 'manual' | 'unlimited'>('auto');
  const [profiles, setProfiles] = useState<ProfileRecord[]>([]);
  const [hardware, setHardware] = useState<HardwareSnapshot | null>(null);
  const [loadingHw, setLoadingHw] = useState(false);
  const [packCache, setPackCache] = useState<PackCacheSummary | null>(null);
  const [packCacheLoading, setPackCacheLoading] = useState(false);
  const [packCacheBusy, setPackCacheBusy] = useState(false);
  const [packCacheError, setPackCacheError] = useState('');
  const [pruneConfirm, setPruneConfirm] = useState<
    { kind: 'all_inactive' } | { kind: 'group'; group: PackCacheGroup } | null
  >(null);

  // Admin: Audit
  const [auditLogs, setAuditLogs] = useState<AuditLogRow[]>([]);
  const [auditFilter, setAuditFilter] = useState('');

  const handleCopy = useCallback(
    async (text: string, label = '已复制到剪贴板', markKey = '') => {
      const ok = await copyTextSafe(text);
      if (ok) {
        toast(label, 'ok');
        if (markKey) {
          setCopiedKey(markKey);
          window.setTimeout(() => setCopiedKey((cur) => (cur === markKey ? '' : cur)), 1600);
        }
      } else {
        toast('复制失败，请手动选中复制', 'warn');
      }
    },
    [toast],
  );

  const loadPackCache = useCallback(async () => {
    if (!isAdmin) return;
    setPackCacheLoading(true);
    setPackCacheError('');
    try {
      const res = await api.getPackCache();
      setPackCache(res);
    } catch (err) {
      setPackCacheError(err instanceof Error ? err.message : '读取权重缓存状态失败');
    } finally {
      setPackCacheLoading(false);
    }
  }, [isAdmin]);

  const loadTab = useCallback(async () => {
    try {
      if (settingsTab === 'sampling') {
        if (isAdmin) {
          const [st, pr] = await Promise.allSettled([api.getSettings(), api.getMyPreferences()]);
          if (st.status === 'fulfilled') {
            setSettings(st.value);
            setPackCacheMaxGbDraft(String(st.value.packCacheMaxGb ?? 0));
            const qm = st.value.packCacheQuotaMode;
            setPackCacheQuotaModeDraft(
              qm === 'manual' || qm === 'unlimited' || qm === 'auto'
                ? qm
                : (st.value.packCacheMaxGb ?? 0) > 0
                  ? 'manual'
                  : 'auto',
            );
          }
          const sourceCfg =
            (st.status === 'fulfilled' ? st.value.defaultSampling : null) ??
            (pr.status === 'fulfilled' ? pr.value.globalDefaultSampling : null) ??
            null;
          setSamplingForm(samplingConfigToForm(sourceCfg, SYSTEM_DEFAULT_SAMPLING));
          setSamplingInheritingGlobal(false);
        } else {
          const prefs = await api.getMyPreferences();
          const hasOwn = hasSamplingOverrides(prefs.defaultSampling);
          setSamplingInheritingGlobal(!hasOwn);
          const sourceCfg = hasOwn
            ? prefs.defaultSampling
            : (prefs.effectiveSampling ?? prefs.globalDefaultSampling ?? null);
          setSamplingForm(samplingConfigToForm(sourceCfg, SYSTEM_DEFAULT_SAMPLING));
        }
        setSamplingLoaded(true);
      } else if (settingsTab === 'account') {
        const res = await api.listMyApiKeys();
        setApiKeys(res.keys || []);
      } else if (settingsTab === 'workspaces') {
        await refreshWorkspaces();
      } else if (settingsTab === 'users' && isAdmin) {
        const res = await api.listUsers();
        setUsers(res.users || []);
      } else if (settingsTab === 'security' && isAdmin) {
        const [acc, sec, dsh] = await Promise.allSettled([
          api.getApiAccess(),
          api.getSecurity(),
          api.getDshStatus(),
        ]);
        if (acc.status === 'fulfilled') setEngineKeySet(acc.value.configured);
        if (sec.status === 'fulfilled') {
          setSecurity(sec.value);
          setNetworksText((sec.value.networks || []).join('\n'));
        }
        if (dsh.status === 'fulfilled') {
          setDshWorkers(dsh.value.workers || []);
          setDshMaxWorkers(dsh.value.maxWorkers ?? 0);
          setDshIdleSecs(dsh.value.idleSecs ?? 0);
          setDshPoolLoaded(true);
        }
      } else if (settingsTab === 'storage' && isAdmin) {
        setLoadingHw(true);
        setPackCacheLoading(true);
        setPackCacheError('');
        const [st, pr, hw, pc] = await Promise.allSettled([
          api.getSettings(),
          api.listProfiles(),
          api.getHardware(false, false),
          api.getPackCache(),
        ]);
        if (st.status === 'fulfilled') {
          setSettings(st.value);
          setPackCacheMaxGbDraft(String(st.value.packCacheMaxGb ?? 0));
          const qm = st.value.packCacheQuotaMode;
          setPackCacheQuotaModeDraft(
            qm === 'manual' || qm === 'unlimited' || qm === 'auto'
              ? qm
              : (st.value.packCacheMaxGb ?? 0) > 0
                ? 'manual'
                : 'auto',
          );
        }
        if (pr.status === 'fulfilled') setProfiles(pr.value.profiles || []);
        if (hw.status === 'fulfilled') setHardware(hw.value);
        if (pc.status === 'fulfilled') {
          setPackCache(pc.value);
        } else {
          setPackCacheError(pc.reason instanceof Error ? pc.reason.message : '读取权重缓存状态失败');
        }
        setLoadingHw(false);
        setPackCacheLoading(false);
      } else if (settingsTab === 'audit' && isAdmin) {
        const res = await api.listAudit(200);
        setAuditLogs(res.logs || []);
      }
    } catch (err) {
      toast(err instanceof Error ? err.message : '加载设置失败', 'error');
    }
  }, [settingsTab, isAdmin, refreshWorkspaces, toast]);

  useEffect(() => {
    void loadTab();
  }, [loadTab]);

  useEffect(() => {
    if (settingsTab === 'workspaces' && selectedWsId) {
      api
        .listWorkspaceMembers(selectedWsId)
        .then((res) => setWsMembers(res.members || []))
        .catch(() => setWsMembers([]));
    }
  }, [settingsTab, selectedWsId]);

  // If non-admin somehow holds an admin tab, return to appearance
  useEffect(() => {
    if (
      !isAdmin &&
      (settingsTab === 'users' ||
        settingsTab === 'security' ||
        settingsTab === 'storage' ||
        settingsTab === 'audit')
    ) {
      setSettingsTab('appearance');
    }
  }, [isAdmin, settingsTab, setSettingsTab]);

  const baseOrigin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:1616';
  const activeModel = runtime?.servedModelName || runtime?.runningProfile?.rtConfig.served_model_name || 'Qwen4-35B-A3B-NVFP4';
  const snippetKey = revealedSecret || 'sk-sm75-YOUR_PERSONAL_KEY';

  const snippets = useMemo(
    () => ({
      'openai-py': `from openai import OpenAI

client = OpenAI(
    base_url="${baseOrigin}/v1",
    api_key="${snippetKey}",
)

resp = client.chat.completions.create(
    model="${activeModel}",
    messages=[{"role": "user", "content": "Hello from SM75-RT!"}],
    stream=False,
)
print(resp.choices[0].message.content)`,
      'openai-curl': `curl ${baseOrigin}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${snippetKey}" \\
  -d '{
    "model": "${activeModel}",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 256
  }'`,
      anthropic: `curl ${baseOrigin}/v1/messages \\
  -H "Content-Type: application/json" \\
  -H "x-api-key: ${snippetKey}" \\
  -H "anthropic-version: 2023-06-01" \\
  -d '{
    "model": "${activeModel}",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'`,
      claude: `export ANTHROPIC_BASE_URL="${baseOrigin}"
export ANTHROPIC_AUTH_TOKEN="${snippetKey}"
export ANTHROPIC_MODEL="${activeModel}"
# 启动 Claude Code CLI
claude`,
      mcp: `# 1. 工作台 MCP / Skill 接入
#    前往「插件 → MCP 服务」添加本地 stdio 或远程 streamable-http MCP，
#    智能体工作台将按工作区自动热加载工具与 SKILL.md。
# 2. 外部 Agent / 客户端 API 网关
#    OpenAI Base URL:    ${baseOrigin}/v1
#    Anthropic Base URL: ${baseOrigin}
#    API Key:            ${snippetKey}
#    Model:              ${activeModel}`,
    }),
    [baseOrigin, snippetKey, activeModel],
  );

  // Handlers
  const handleCreateApiKey = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newKeyName.trim()) return;
    const allowedModels = newKeyModels
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      const res = await api.createMyApiKey({
        name: newKeyName.trim(),
        rpmLimit: newKeyRpm,
        allowedModels: allowedModels.length > 0 ? allowedModels : undefined,
      });
      setRevealedSecret(res.secret);
      setNewKeyName('');
      setNewKeyModels('');
      setApiKeys((prev) => [res.key, ...prev]);
      toast('已创建 API Key，请立即保存明文密钥', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '创建 API Key 失败', 'error');
    }
  };

  const handleConfirmRevokeKey = async () => {
    if (!revokeTarget) return;
    try {
      await api.deleteMyApiKey(revokeTarget.id);
      setApiKeys((prev) => prev.filter((x) => x.id !== revokeTarget.id));
      toast('已吊销密钥', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '吊销失败', 'error');
    } finally {
      setRevokeTarget(null);
    }
  };

  const handleChangePw = async (e: React.FormEvent) => {
    e.preventDefault();
    if (nextPw !== confirmPw) {
      toast('两次输入的新密码不一致', 'error');
      return;
    }
    try {
      await api.changePassword(curPw, nextPw);
      setCurPw('');
      setNextPw('');
      setConfirmPw('');
      toast('密码已更新', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '修改密码失败', 'error');
    }
  };

  const canManageWorkspace = (ws: WorkspaceRow) =>
    isAdmin || ws.ownerId === user?.userId || ws.memberRole === 'owner';

  const handleCreateWorkspace = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newWsName.trim()) return;
    try {
      await api.createWorkspace(newWsName.trim(), newWsDesc.trim());
      setNewWsName('');
      setNewWsDesc('');
      await refreshWorkspaces();
      toast('已创建工作区', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '创建工作区失败', 'error');
    }
  };

  const handleConfirmDeleteWorkspace = async () => {
    if (!deleteWsTarget) return;
    try {
      await api.deleteWorkspace(deleteWsTarget.id);
      if (selectedWsId === deleteWsTarget.id) setSelectedWsId('');
      await refreshWorkspaces();
      toast('已删除工作区', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '删除工作区失败', 'error');
    } finally {
      setDeleteWsTarget(null);
    }
  };

  const handleAddMember = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedWsId || !addMemberName.trim()) return;
    try {
      const res = await api.addWorkspaceMember(selectedWsId, addMemberName.trim(), addMemberRole);
      setWsMembers(res.members || []);
      setAddMemberName('');
      toast('已添加/更新工作区成员', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '添加成员失败', 'error');
    }
  };

  const handleChangeMemberRole = async (wsId: string, username: string, role: string) => {
    try {
      const res = await api.upsertWorkspaceMember(wsId, username, role);
      setWsMembers(res.members || []);
      toast('已更新成员角色', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '更新成员角色失败', 'error');
    }
  };

  const handleConfirmRemoveMember = async () => {
    if (!removeMemberTarget) return;
    try {
      await api.removeWorkspaceMember(removeMemberTarget.wsId, removeMemberTarget.member.userId);
      setWsMembers((prev) => prev.filter((x) => x.userId !== removeMemberTarget.member.userId));
      toast('已移除成员', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '移除成员失败', 'error');
    } finally {
      setRemoveMemberTarget(null);
    }
  };

  // Admin: User management
  const handleCreateUser = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newUserName.trim() || !newUserPw) return;
    try {
      const res = await api.createUser({
        username: newUserName.trim(),
        displayName: newUserDisplay.trim() || undefined,
        password: newUserPw,
        role: newUserRole,
      });
      setUsers((prev) => [...prev, res.user]);
      setNewUserName('');
      setNewUserDisplay('');
      setNewUserPw('');
      toast('已创建用户', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '创建用户失败', 'error');
    }
  };

  const handleApproveUser = async (id: string) => {
    try {
      const res = await api.approveUser(id, 'user');
      setUsers((prev) => prev.map((u) => (u.id === id ? res.user : u)));
      toast('已批准注册申请', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '审批失败', 'error');
    }
  };

  const handleRejectUser = async (id: string) => {
    try {
      const res = await api.rejectUser(id);
      setUsers((prev) => prev.map((u) => (u.id === id ? res.user : u)));
      toast('已拒绝注册申请', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '拒绝失败', 'error');
    }
  };

  const handleUpdateUserRole = async (id: string, role: string) => {
    try {
      const res = await api.updateUser(id, { role });
      setUsers((prev) => prev.map((u) => (u.id === id ? res.user : u)));
      toast('已更新用户角色', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '更新失败', 'error');
    }
  };

  const handleToggleUserEnabled = async (u: PublicUser) => {
    const enabled = u.role === 'disabled' || u.status === 'disabled' || u.status === 'rejected';
    try {
      const res = await api.setUserEnabled(u.id, enabled, u.role === 'admin' ? 'admin' : 'user');
      setUsers((prev) => prev.map((x) => (x.id === u.id ? res.user : x)));
      toast(enabled ? '已启用账号' : '已停用账号', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '切换状态失败', 'error');
    }
  };

  const handleSaveRename = async () => {
    if (!renameTarget || !renameTarget.value.trim()) return;
    try {
      const res = await api.renameUser(renameTarget.id, renameTarget.value.trim());
      setUsers((prev) => prev.map((u) => (u.id === renameTarget.id ? res.user : u)));
      setRenameTarget(null);
      toast('已更新显示名称', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '改名失败', 'error');
    }
  };

  const handleResetPasswordSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!resetPwTarget || !resetPwValue) return;
    try {
      await api.resetUserPassword(resetPwTarget.id, resetPwValue);
      setResetPwTarget(null);
      setResetPwValue('');
      toast('已重置用户密码', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '重置密码失败', 'error');
    }
  };

  const handleConfirmDeleteUser = async () => {
    if (!deleteUserTarget) return;
    try {
      await api.deleteUser(deleteUserTarget.id);
      setUsers((prev) => prev.filter((x) => x.id !== deleteUserTarget.id));
      toast('已删除用户', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '删除用户失败', 'error');
    } finally {
      setDeleteUserTarget(null);
    }
  };

  // Admin: Security
  const regPolicy: RegPolicy = !security?.allowRegistration
    ? 'closed'
    : security.autoApproveRegistration
      ? 'open'
      : 'approval';

  const setRegPolicy = (policy: RegPolicy) => {
    setSecurity((prev) =>
      prev
        ? {
            ...prev,
            allowRegistration: policy !== 'closed',
            autoApproveRegistration: policy === 'open',
          }
        : prev,
    );
  };

  const handleSaveEngineKey = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const res = await api.setApiAccess(engineKeyInput.trim());
      setEngineKeySet(res.configured);
      setEngineKeyInput('');
      setEngineKeyShown('');
      toast(res.restartRequired ? '已更新密钥，重启模型后生效' : '已保存引擎 API Key', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '保存失败', 'error');
    }
  };

  const handleSaveSecurity = async () => {
    if (!security) return;
    const networks = networksText
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      const res = await api.updateSecurity({
        networks,
        allowRegistration: security.allowRegistration,
        autoApproveRegistration: security.autoApproveRegistration,
      });
      setSecurity(res);
      setNetworksText((res.networks || []).join('\n'));
      toast('已保存安全与网段策略', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '保存安全策略失败', 'error');
    }
  };

  const refreshDshPool = async () => {
    setDshPoolBusy(true);
    try {
      const dsh = await api.getDshStatus();
      setDshWorkers(dsh.workers || []);
      setDshMaxWorkers(dsh.maxWorkers ?? 0);
      setDshIdleSecs(dsh.idleSecs ?? 0);
      setDshPoolLoaded(true);
    } catch (err) {
      toast(err instanceof Error ? err.message : '读取工作台实例池失败', 'error');
    } finally {
      setDshPoolBusy(false);
    }
  };

  const confirmStopWorker = async () => {
    if (!stopWorkerTarget) return;
    try {
      await api.stopDsh(stopWorkerTarget.workspaceId, stopWorkerTarget.userId);
      toast(`已停止工作区「${stopWorkerTarget.workspaceName || stopWorkerTarget.workspaceId}」的工作台实例`, 'ok');
      setStopWorkerTarget(null);
      await refreshDshPool();
    } catch (err) {
      toast(err instanceof Error ? err.message : '停止实例失败', 'error');
    }
  };

  // Sampling Defaults Handlers
  const applySamplingPreset = (values: SamplingNumericValues) => {
    setSamplingForm((prev) => ({
      ...prev,
      temperature: String(values.temperature),
      top_p: String(values.top_p),
      top_k: String(values.top_k),
      min_p: String(values.min_p),
      max_tokens: String(values.max_tokens),
      presence_penalty: String(values.presence_penalty),
      frequency_penalty: String(values.frequency_penalty),
      repetition_penalty: String(values.repetition_penalty),
    }));
  };

  const handleResetSamplingDefaults = () => {
    setSamplingForm(samplingConfigToForm(null, SYSTEM_DEFAULT_SAMPLING));
    toast('已填充系统默认值，点击「保存设置」后生效', 'info');
  };

  const handleResetToGlobalSampling = async () => {
    setSamplingSaving(true);
    try {
      await api.putMyPreferences({ defaultSampling: null });
      const prefs = await api.getMyPreferences();
      const sourceCfg = prefs.effectiveSampling ?? prefs.globalDefaultSampling ?? null;
      setSamplingForm(samplingConfigToForm(sourceCfg, SYSTEM_DEFAULT_SAMPLING));
      setSamplingInheritingGlobal(true);
      await refreshPreferences();
      toast('已恢复跟随管理员全局默认', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '恢复跟随全局默认失败', 'error');
    } finally {
      setSamplingSaving(false);
    }
  };

  const handleSaveSampling = async (e: React.FormEvent) => {
    e.preventDefault();
    const parseBound = (
      raw: string,
      label: string,
      min: number,
      max: number,
      isInt = false,
    ): number | null => {
      const s = raw.trim();
      const val = Number(s);
      if (s === '' || !Number.isFinite(val)) {
        toast(`${label} 必须是有效数值`, 'error');
        return null;
      }
      if (isInt && !Number.isInteger(val)) {
        toast(`${label} 必须是整数`, 'error');
        return null;
      }
      if (val < min || val > max) {
        toast(`${label} 取值范围需在 ${min}–${max} 之间`, 'error');
        return null;
      }
      return val;
    };

    const temperature = parseBound(samplingForm.temperature, '温度 (Temperature)', 0, 2);
    if (temperature === null) return;
    const top_p = parseBound(samplingForm.top_p, '核采样 (Top-P)', 0.01, 1);
    if (top_p === null) return;
    const top_k = parseBound(samplingForm.top_k, '候选词数 (Top-K)', -1, 1000000, true);
    if (top_k === null) return;
    const min_p = parseBound(samplingForm.min_p, '最小概率 (Min-P)', 0, 1);
    if (min_p === null) return;
    const max_tokens = parseBound(samplingForm.max_tokens, '最大输出 Token', 1, 1000000, true);
    if (max_tokens === null) return;
    const presence_penalty = parseBound(samplingForm.presence_penalty, '存在惩罚', -2, 2);
    if (presence_penalty === null) return;
    const frequency_penalty = parseBound(samplingForm.frequency_penalty, '频率惩罚', -2, 2);
    if (frequency_penalty === null) return;
    const repetition_penalty = parseBound(samplingForm.repetition_penalty, '重复惩罚', 0.01, 100);
    if (repetition_penalty === null) return;

    const systemPromptTrimmed = samplingForm.system_prompt.trim();
    const numericPayload: DefaultSamplingConfig = {
      temperature,
      top_p,
      top_k,
      min_p,
      max_tokens,
      presence_penalty,
      frequency_penalty,
      repetition_penalty,
    };

    setSamplingSaving(true);
    try {
      if (isAdmin) {
        const adminPayload: DefaultSamplingConfig = {
          ...numericPayload,
          system_prompt: systemPromptTrimmed ? systemPromptTrimmed : null,
          apply_to_gateway: Boolean(samplingForm.apply_to_gateway),
        };
        const updated = await api.updateSettings({ defaultSampling: adminPayload });
        setSettings((prev) => (prev ? { ...prev, ...updated } : updated));
        await api.putMyPreferences({ defaultSampling: null }).catch(() => {
          // global default is already persisted
        });
      } else {
        const userPayload: DefaultSamplingConfig = {
          ...numericPayload,
          system_prompt: systemPromptTrimmed,
        };
        await api.putMyPreferences({ defaultSampling: userPayload });
        setSamplingInheritingGlobal(false);
      }
      await refreshPreferences();
      toast('已保存默认采样', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '保存默认采样失败', 'error');
    } finally {
      setSamplingSaving(false);
    }
  };

  // Admin: Storage & Hardware
  const handleSaveDefaults = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!settings) return;
    const rawStr = packCacheMaxGbDraft.trim();
    const parsed = rawStr === '' ? 0 : Number(rawStr);
    if (
      packCacheQuotaModeDraft === 'manual' &&
      (!Number.isFinite(parsed) || !Number.isInteger(parsed) || parsed < 1 || parsed > 16384)
    ) {
      toast('手动配额模式下，权重缓存上限 (GiB) 必须是 1–16384 之间的整数', 'error');
      return;
    }
    const packCacheMaxGb =
      packCacheQuotaModeDraft === 'manual'
        ? Math.min(16384, Math.max(1, Math.round(parsed)))
        : 0;
    try {
      const res = await api.updateSettings({
        modelRoot: settings.modelRoot,
        cacheRoot: settings.cacheRoot,
        defaultProfile: settings.defaultProfile,
        defaultChatProfile: settings.defaultChatProfile,
        autoStart: settings.autoStart,
        source: settings.source,
        packCacheMaxGb,
        packCacheQuotaMode: packCacheQuotaModeDraft,
      });
      setSettings((prev) => (prev ? { ...prev, ...res } : res));
      setPackCacheMaxGbDraft(String(res.packCacheMaxGb ?? packCacheMaxGb));
      const qm = res.packCacheQuotaMode;
      if (qm === 'auto' || qm === 'manual' || qm === 'unlimited') {
        setPackCacheQuotaModeDraft(qm);
      }
      void loadPackCache();
      toast('已保存存储与默认启动配置', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '保存失败', 'error');
    }
  };

  const handlePruneStaleTmp = async () => {
    setPackCacheBusy(true);
    try {
      const res = await api.prunePackCache({ mode: 'stale_tmp' });
      const lockNote =
        (res.removedLocks ?? 0) > 0 ? ` 及 ${res.removedLocks} 个孤立锁文件` : '';
      toast(
        `已清理 ${res.removedFiles} 个临时残余文件${lockNote}，释放 ${formatGiB(res.freedBytes)}`,
        'ok',
      );
      await loadPackCache();
    } catch (err) {
      toast(err instanceof Error ? err.message : '清理临时残余与孤立锁失败', 'error');
    } finally {
      setPackCacheBusy(false);
    }
  };

  const handleConfirmPrune = async () => {
    if (!pruneConfirm) return;
    setPackCacheBusy(true);
    try {
      const res =
        pruneConfirm.kind === 'all_inactive'
          ? await api.prunePackCache({ mode: 'all_inactive' })
          : await api.prunePackCache({
              mode: 'fingerprints',
              fingerprints: [pruneConfirm.group.fingerprintShort],
            });
      const skipNote =
        res.skippedActive && res.skippedActive.length > 0
          ? `（已跳过使用中的缓存：${res.skippedActive.join(', ')}）`
          : '';
      toast(
        `已清理 ${res.removedGroups} 个权重缓存 / ${res.removedFiles} 个文件，释放 ${formatGiB(res.freedBytes)}${skipNote}`,
        'ok',
      );
      setPruneConfirm(null);
      await loadPackCache();
    } catch (err) {
      toast(err instanceof Error ? err.message : '清理权重缓存失败', 'error');
    } finally {
      setPackCacheBusy(false);
    }
  };

  const refreshHardware = async () => {
    setLoadingHw(true);
    try {
      const hw = await api.getHardware(true, true);
      setHardware(hw);
      toast('已刷新 GPU 与 P2P 拓扑', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '刷新硬件信息失败', 'error');
    } finally {
      setLoadingHw(false);
    }
  };

  const pendingUsers = useMemo(
    () => users.filter((u) => u.role === 'pending' || u.status === 'pending'),
    [users],
  );
  const filteredAudit = useMemo(() => {
    const q = auditFilter.trim().toLowerCase();
    if (!q) return auditLogs;
    return auditLogs.filter(
      (l) =>
        l.username.toLowerCase().includes(q) ||
        l.action.toLowerCase().includes(q) ||
        l.target.toLowerCase().includes(q) ||
        l.peerIp.toLowerCase().includes(q),
    );
  }, [auditLogs, auditFilter]);

  const p2p = useMemo(() => getP2pMatrix(hardware), [hardware]);
  const selectedWs = workspaces.find((w) => w.id === selectedWsId) || null;
  const activeSamplingPresetId = useMemo(() => matchSamplingPresetId(samplingForm), [samplingForm]);
  const tempSliderVal = useMemo(() => {
    const parsed = Number(samplingForm.temperature);
    if (!Number.isFinite(parsed)) return 0.7;
    return Math.min(2, Math.max(0, parsed));
  }, [samplingForm.temperature]);
  const engineBusy = Boolean(packCache?.engineBusy) || isTransitionActive(runtime?.phase, Boolean(runtime?.transition));
  const packGroups = packCache?.groups || [];
  const activePackGroups = useMemo(() => packGroups.filter((g) => g.inUse), [packGroups]);
  const inactivePackGroups = useMemo(() => packGroups.filter((g) => !g.inUse), [packGroups]);
  const inactiveReclaimableBytes = useMemo(
    () => inactivePackGroups.reduce((acc, g) => acc + (g.totalBytes || 0), 0),
    [inactivePackGroups],
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', minHeight: 0 }} data-testid="settings-view">
      {/* Scrollable Centered Container (sub-tabs live in App.tsx single 44px topbar) */}
      <div style={{ flex: 1, overflowY: 'auto', minHeight: 0 }}>
        <div className="settings-container">
          {/* ================= 1. 外观与偏好 ================= */}
          {settingsTab === 'appearance' && (
            <div>
            <div className="flat-section">
              <div className="flat-section-title">界面主题</div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
                <button
                  type="button"
                  onClick={() => setTheme('dark')}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 12,
                    padding: 16,
                    borderRadius: 'var(--r-md)',
                    border: `1px solid ${theme === 'dark' ? 'var(--accent)' : 'var(--border-hairline)'}`,
                    background: theme === 'dark' ? 'var(--accent-soft)' : 'var(--bg-surface)',
                    cursor: 'pointer',
                    textAlign: 'left',
                  }}
                >
                  <span
                    style={{
                      width: 38,
                      height: 38,
                      borderRadius: 'var(--r-sm)',
                      background: '#0f131a',
                      border: '1px solid rgba(255,255,255,0.16)',
                      display: 'inline-flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      color: '#eef2f7',
                      flexShrink: 0,
                    }}
                  >
                    <Moon size={18} />
                  </span>
                  <div style={{ flex: 1 }}>
                    <div style={{ fontWeight: 600, fontSize: 'var(--text-md)' }}>深色模式</div>
                    <div className="muted" style={{ fontSize: 'var(--text-xs)' }}>低眩光高对比工程主题</div>
                  </div>
                  {theme === 'dark' && <Check size={16} style={{ color: 'var(--accent-text)' }} />}
                </button>

                <button
                  type="button"
                  onClick={() => setTheme('light')}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 12,
                    padding: 16,
                    borderRadius: 'var(--r-md)',
                    border: `1px solid ${theme === 'light' ? 'var(--accent)' : 'var(--border-hairline)'}`,
                    background: theme === 'light' ? 'var(--accent-soft)' : 'var(--bg-surface)',
                    cursor: 'pointer',
                    textAlign: 'left',
                  }}
                >
                  <span
                    style={{
                      width: 38,
                      height: 38,
                      borderRadius: 'var(--r-sm)',
                      background: '#ffffff',
                      border: '1px solid rgba(15,23,42,0.18)',
                      display: 'inline-flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      color: '#0f172a',
                      flexShrink: 0,
                    }}
                  >
                    <Sun size={18} />
                  </span>
                  <div style={{ flex: 1 }}>
                    <div style={{ fontWeight: 600, fontSize: 'var(--text-md)' }}>浅色模式</div>
                    <div className="muted" style={{ fontSize: 'var(--text-xs)' }}>明亮清爽日间阅读主题</div>
                  </div>
                  {theme === 'light' && <Check size={16} style={{ color: 'var(--accent-text)' }} />}
                </button>
              </div>
            </div>

            <div className="flat-section">
              <div className="flat-section-title">全局字号与排版（全局生效，含智能体工作台）</div>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 16, marginBottom: 10 }}>
                <div>
                  <div style={{ fontSize: 'var(--text-md)', fontWeight: 500 }}>界面基础字号</div>
                  <div className="muted" style={{ fontSize: 'var(--text-xs)' }}>
                    支持 12px–17px 实时缩放，自动持久化到账号偏好（全局生效，含智能体工作台）
                  </div>
                </div>
                <span className="chip chip-accent mono tnum" style={{ fontSize: 'var(--text-sm)', height: 28, padding: '0 10px' }}>
                  {fontPx}px
                </span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                <span className="muted mono tnum" style={{ fontSize: 'var(--text-xs)' }}>12px</span>
                <input
                  type="range"
                  name="fontPx"
                  autoComplete="off"
                  min={12}
                  max={17}
                  step={1}
                  value={fontPx}
                  data-testid="settings-font-slider"
                  onChange={(e) => setFontPx(parseInt(e.target.value, 10))}
                  style={{ flex: 1, accentColor: 'var(--accent)' }}
                />
                <span className="muted mono tnum" style={{ fontSize: 'var(--text-xs)' }}>17px</span>
              </div>
              <div
                style={{
                  marginTop: 12,
                  padding: '12px 14px',
                  borderRadius: 'var(--r-md)',
                  border: '1px solid var(--border-hairline)',
                  background: 'var(--bg-surface)',
                  fontSize: 'var(--text-md)',
                }}
              >
                预览文本：VLLM-SM75-RT 在 Turing 架构上实现 100% 无损推理 · <span className="mono">TP=4 EP=4 DCP=2</span>
              </div>
            </div>

            <div className="flat-section">
              <div className="flat-section-title">导航布局</div>
              <label className="switch-row" style={{ cursor: 'pointer', maxWidth: 480 }}>
                <div>
                  <div style={{ fontSize: 'var(--text-md)', fontWeight: 500 }}>默认折叠左侧导航栏</div>
                  <div className="muted" style={{ fontSize: 'var(--text-xs)' }}>
                    收起为 54px 紧凑图标栏，为工作台与监控曲线腾出更大视野
                  </div>
                </div>
                <input
                  type="checkbox"
                  name="sidebarCollapsed"
                  autoComplete="off"
                  checked={sidebarCollapsed}
                  onChange={(e) => setSidebarCollapsed(e.target.checked)}
                />
              </label>
            </div>
          </div>
        )}

        {/* ================= 2. 默认采样（所有已登录用户） ================= */}
        {settingsTab === 'sampling' && (
          <form
            data-testid="settings-sampling-panel"
            onSubmit={handleSaveSampling}
            autoComplete="off"
            noValidate
          >
            <div className="flat-section">
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 10,
                  flexWrap: 'wrap',
                  marginBottom: 8,
                }}
              >
                <div className="flat-section-title" style={{ margin: 0 }}>
                  {isAdmin ? '全局默认采样' : '我的默认采样'}
                </div>
                {!isAdmin && samplingLoaded && (
                  <span className={`chip ${samplingInheritingGlobal ? '' : 'chip-accent'}`}>
                    {samplingInheritingGlobal ? '沿用管理员全局默认' : '已自定义个人默认'}
                  </span>
                )}
              </div>
              <div className="muted" style={{ fontSize: 'var(--text-xs)', marginBottom: 14 }}>
                {isAdmin
                  ? '所有新建直连对话与切换模型后均自动沿用此默认参数'
                  : '新建直连对话与切换模型后将自动沿用此默认参数'}
              </div>

              <div className="sampling-presets">
                <span className="muted" style={{ fontSize: 'var(--text-xs)', marginRight: 2 }}>
                  快速预设：
                </span>
                {SAMPLING_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    className={`preset-chip${activeSamplingPresetId === preset.id ? ' active' : ''}`}
                    onClick={() => applySamplingPreset(preset.params)}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>

              <div className="sampling-grid">
                <div className="field">
                  <span className="field-label">
                    <span>温度 (Temperature)</span>
                    <span className="muted mono tnum">0–2</span>
                  </span>
                  <div className="sampling-temp-control">
                    <input
                      type="range"
                      name="samplingTemperatureSlider"
                      aria-label="温度 (Temperature) 滑块"
                      min={0}
                      max={2}
                      step={0.05}
                      value={tempSliderVal}
                      onChange={(e) =>
                        setSamplingForm((prev) => ({ ...prev, temperature: e.target.value }))
                      }
                    />
                    <input
                      type="number"
                      name="samplingTemperature"
                      autoComplete="off"
                      data-testid="sampling-temp-input"
                      className="input mono tnum"
                      min={0}
                      max={2}
                      step="any"
                      value={samplingForm.temperature}
                      onChange={(e) =>
                        setSamplingForm((prev) => ({ ...prev, temperature: e.target.value }))
                      }
                    />
                  </div>
                </div>

                <label className="field">
                  <span className="field-label">
                    <span>核采样 (Top-P)</span>
                    <span className="muted mono tnum">0.01–1</span>
                  </span>
                  <input
                    type="number"
                    name="samplingTopP"
                    autoComplete="off"
                    className="input mono tnum"
                    min={0.01}
                    max={1}
                    step="any"
                    value={samplingForm.top_p}
                    onChange={(e) => setSamplingForm((prev) => ({ ...prev, top_p: e.target.value }))}
                  />
                </label>

                <label className="field">
                  <span className="field-label">
                    <span>候选词数 (Top-K)</span>
                    <span className="muted mono tnum">-1–1000000</span>
                  </span>
                  <input
                    type="number"
                    name="samplingTopK"
                    autoComplete="off"
                    className="input mono tnum"
                    min={-1}
                    max={1000000}
                    step={1}
                    value={samplingForm.top_k}
                    onChange={(e) => setSamplingForm((prev) => ({ ...prev, top_k: e.target.value }))}
                  />
                </label>

                <label className="field">
                  <span className="field-label">
                    <span>最小概率 (Min-P)</span>
                    <span className="muted mono tnum">0–1</span>
                  </span>
                  <input
                    type="number"
                    name="samplingMinP"
                    autoComplete="off"
                    className="input mono tnum"
                    min={0}
                    max={1}
                    step="any"
                    value={samplingForm.min_p}
                    onChange={(e) => setSamplingForm((prev) => ({ ...prev, min_p: e.target.value }))}
                  />
                </label>

                <label className="field">
                  <span className="field-label">
                    <span>最大输出 Token</span>
                    <span className="muted mono tnum">1–1000000</span>
                  </span>
                  <input
                    type="number"
                    name="samplingMaxTokens"
                    autoComplete="off"
                    className="input mono tnum"
                    min={1}
                    max={1000000}
                    step={1}
                    value={samplingForm.max_tokens}
                    onChange={(e) =>
                      setSamplingForm((prev) => ({ ...prev, max_tokens: e.target.value }))
                    }
                  />
                </label>

                <label className="field">
                  <span className="field-label">
                    <span>存在惩罚</span>
                    <span className="muted mono tnum">-2–2</span>
                  </span>
                  <input
                    type="number"
                    name="samplingPresencePenalty"
                    autoComplete="off"
                    className="input mono tnum"
                    min={-2}
                    max={2}
                    step="any"
                    value={samplingForm.presence_penalty}
                    onChange={(e) =>
                      setSamplingForm((prev) => ({ ...prev, presence_penalty: e.target.value }))
                    }
                  />
                </label>

                <label className="field">
                  <span className="field-label">
                    <span>频率惩罚</span>
                    <span className="muted mono tnum">-2–2</span>
                  </span>
                  <input
                    type="number"
                    name="samplingFrequencyPenalty"
                    autoComplete="off"
                    className="input mono tnum"
                    min={-2}
                    max={2}
                    step="any"
                    value={samplingForm.frequency_penalty}
                    onChange={(e) =>
                      setSamplingForm((prev) => ({ ...prev, frequency_penalty: e.target.value }))
                    }
                  />
                </label>

                <label className="field">
                  <span className="field-label">
                    <span>重复惩罚</span>
                    <span className="muted mono tnum">0.01–100</span>
                  </span>
                  <input
                    type="number"
                    name="samplingRepetitionPenalty"
                    autoComplete="off"
                    className="input mono tnum"
                    min={0.01}
                    max={100}
                    step="any"
                    value={samplingForm.repetition_penalty}
                    onChange={(e) =>
                      setSamplingForm((prev) => ({ ...prev, repetition_penalty: e.target.value }))
                    }
                  />
                </label>

                <label className="field full">
                  <span className="field-label">
                    <span>默认系统提示词</span>
                    <span className="muted">可选</span>
                  </span>
                  <textarea
                    name="samplingSystemPrompt"
                    autoComplete="off"
                    className="textarea"
                    rows={4}
                    placeholder="留空则不注入默认 System Prompt"
                    value={samplingForm.system_prompt}
                    onChange={(e) =>
                      setSamplingForm((prev) => ({ ...prev, system_prompt: e.target.value }))
                    }
                  />
                </label>
              </div>
            </div>

            {isAdmin && (
              <div className="flat-section">
                <div className="flat-section-title">网关缺省行为（可选）</div>
                <label className="switch-row" style={{ cursor: 'pointer', maxWidth: 680 }}>
                  <div>
                    <div style={{ fontSize: 'var(--text-md)', fontWeight: 500 }}>
                      同时作为 `/v1/*` API 网关缺省补齐
                    </div>
                    <div className="muted" style={{ fontSize: 'var(--text-xs)', marginTop: 2 }}>
                      仅当外部客户端请求未传对应参数时生效，不覆盖调用方显式参数；BenchLocal、LLM SpeedTest 与智能体工作台直连引擎不受影响
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    name="applyToGateway"
                    autoComplete="off"
                    checked={samplingForm.apply_to_gateway}
                    onChange={(e) =>
                      setSamplingForm((prev) => ({ ...prev, apply_to_gateway: e.target.checked }))
                    }
                  />
                </label>
              </div>
            )}

            <div className="flat-section" style={{ borderBottom: 'none', display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              <button
                type="submit"
                className="btn btn-primary"
                data-testid="sampling-save-btn"
                disabled={samplingSaving}
              >
                <Check size={14} />
                {samplingSaving ? '保存中…' : '保存设置'}
              </button>
              <button
                type="button"
                className="btn"
                disabled={samplingSaving}
                onClick={handleResetSamplingDefaults}
              >
                <RefreshCw size={13} />
                恢复系统默认
              </button>
              {!isAdmin && (
                <button
                  type="button"
                  className="btn"
                  disabled={samplingSaving || samplingInheritingGlobal}
                  onClick={() => void handleResetToGlobalSampling()}
                >
                  恢复跟随全局默认
                </button>
              )}
            </div>
          </form>
        )}

        {/* ================= 3. 账号与密钥 ================= */}
        {settingsTab === 'account' && (
          <div>
            <div className="flat-section">
              <div className="flat-section-title">当前账号资料</div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap' }}>
                <span className="user-avatar" style={{ width: 42, height: 42, fontSize: 'var(--text-lg)' }}>
                  {(user?.displayName || user?.username || 'U').charAt(0)}
                </span>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <strong style={{ fontSize: 'var(--text-lg)' }}>{user?.displayName || user?.username}</strong>
                    <span className={`chip ${isAdmin ? 'chip-accent' : ''}`}>{fmtRole(user?.role)}</span>
                  </div>
                  <div className="muted mono" style={{ fontSize: 'var(--text-xs)' }}>
                    用户名：{user?.username} · ID：{user?.userId}
                  </div>
                </div>
              </div>
            </div>

            <div className="flat-section">
              <div className="flat-section-title">个人 API Key（sk-sm75-...）</div>
              <form
                onSubmit={handleCreateApiKey}
                autoComplete="off"
                style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'flex-end', marginBottom: 14 }}
              >
                <label className="field" style={{ flex: '1 1 200px' }}>
                  <span className="field-label">密钥标签</span>
                  <input
                    type="text"
                    name="apiKeyLabel"
                    autoComplete="off"
                    className="input"
                    placeholder="如 IDE / Claude Code / 自动化脚本"
                    value={newKeyName}
                    onChange={(e) => setNewKeyName(e.target.value)}
                    required
                  />
                </label>
                <label className="field" style={{ flex: '1 1 200px' }}>
                  <span className="field-label">允许模型（逗号分隔，留空不限）</span>
                  <input
                    type="text"
                    name="apiKeyAllowedModels"
                    autoComplete="off"
                    className="input mono"
                    placeholder={activeModel}
                    value={newKeyModels}
                    onChange={(e) => setNewKeyModels(e.target.value)}
                  />
                </label>
                <label className="field" style={{ width: 110 }}>
                  <span className="field-label">RPM 限流</span>
                  <input
                    type="number"
                    name="apiKeyRpm"
                    autoComplete="off"
                    className="input mono tnum"
                    min={1}
                    max={6000}
                    value={newKeyRpm}
                    onChange={(e) => setNewKeyRpm(parseInt(e.target.value, 10) || 60)}
                  />
                </label>
                <button type="submit" className="btn btn-primary">
                  <KeyRound size={14} />
                  创建 Key
                </button>
              </form>

              {revealedSecret && (
                <div
                  style={{
                    marginBottom: 14,
                    padding: '12px 14px',
                    borderRadius: 'var(--r-md)',
                    background: 'var(--accent-soft)',
                    border: '1px solid var(--accent-border)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 12,
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: 'var(--text-xs)', color: 'var(--accent-text)', fontWeight: 600 }}>
                      请立即保存明文密钥（刷新页面后不再展示）
                    </div>
                    <div className="mono" style={{ fontSize: 'var(--text-sm)', wordBreak: 'break-all', marginTop: 2 }}>
                      {revealedSecret}
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => void handleCopy(revealedSecret, '已复制 API Key', 'revealed')}
                  >
                    {copiedKey === 'revealed' ? <Check size={13} /> : <Copy size={13} />}
                    {copiedKey === 'revealed' ? '已复制' : '复制'}
                  </button>
                </div>
              )}

              <div className="data-table-wrap">
                {apiKeys.length === 0 ? (
                  <div className="muted" style={{ fontSize: 'var(--text-sm)', padding: '14px 0' }}>
                    暂无个人 API Key。
                  </div>
                ) : (
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>名称</th>
                        <th>前缀</th>
                        <th>模型白名单</th>
                        <th className="num">RPM</th>
                        <th className="num">请求数</th>
                        <th className="num">操作</th>
                      </tr>
                    </thead>
                    <tbody>
                      {apiKeys.map((k) => (
                        <tr key={k.id}>
                          <td style={{ fontWeight: 500 }}>{k.name}</td>
                          <td className="mono secondary">{k.keyPrefix}…</td>
                          <td className="mono muted" style={{ fontSize: 'var(--text-xs)' }}>
                            {k.allowedModels?.length ? k.allowedModels.join(', ') : '全部模型'}
                          </td>
                          <td className="num tnum">{k.rpmLimit}</td>
                          <td className="num tnum">{k.totalRequests}</td>
                          <td className="num">
                            <button
                              type="button"
                              className="btn btn-xs btn-danger"
                              disabled={Boolean(k.revokedAt)}
                              onClick={() => setRevokeTarget(k)}
                            >
                              <Trash2 size={12} />
                              {k.revokedAt ? '已吊销' : '吊销'}
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </div>

            {/* Ready-to-paste API Snippets */}
            <div className="flat-section">
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap', marginBottom: 12 }}>
                <div className="flat-section-title" style={{ margin: 0 }}>快速接入示例</div>
                <div className="seg-tabs">
                  {([
                    ['openai-py', 'OpenAI Python'],
                    ['openai-curl', 'OpenAI curl'],
                    ['anthropic', 'Anthropic curl'],
                    ['claude', 'Claude Code'],
                    ['mcp', 'MCP / Agent 接入'],
                  ] as Array<[typeof snippetTab, string]>).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      className={`seg-tab${snippetTab === id ? ' active' : ''}`}
                      onClick={() => setSnippetTab(id)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <div
                style={{
                  border: '1px solid var(--border-strong)',
                  borderRadius: 'var(--r-md)',
                  overflow: 'hidden',
                  background: 'var(--bg-code)',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '6px 12px',
                    background: 'var(--bg-sidebar)',
                    borderBottom: '1px solid var(--border-hairline)',
                    fontSize: 'var(--text-xs)',
                    color: 'var(--text-secondary)',
                  }}
                >
                  <span>{SNIPPET_LABELS[snippetTab]}</span>
                  <button
                    type="button"
                    className="btn btn-ghost btn-xs"
                    style={{ height: 24 }}
                    onClick={() => void handleCopy(snippets[snippetTab], '已复制接入代码', snippetTab)}
                  >
                    {copiedKey === snippetTab ? <Check size={12} style={{ color: 'var(--ok)' }} /> : <Copy size={12} />}
                    <span>{copiedKey === snippetTab ? '已复制' : '一键复制'}</span>
                  </button>
                </div>
                <pre
                  className="mono"
                  style={{
                    margin: 0,
                    padding: '12px 14px',
                    overflowX: 'auto',
                    fontSize: 'var(--text-sm)',
                    lineHeight: 1.55,
                    color: 'var(--text-primary)',
                  }}
                >
                  {snippets[snippetTab]}
                </pre>
              </div>
            </div>

            {/* Change Password */}
            <div className="flat-section">
              <div className="flat-section-title">修改登录密码</div>
              <form
                onSubmit={handleChangePw}
                style={{ maxWidth: 420, display: 'flex', flexDirection: 'column', gap: 12 }}
              >
                <label className="field">
                  <span className="field-label">当前密码</span>
                  <input
                    type="password"
                    name="currentPassword"
                    autoComplete="current-password"
                    className="input"
                    value={curPw}
                    onChange={(e) => setCurPw(e.target.value)}
                    required
                  />
                </label>
                <label className="field">
                  <span className="field-label">新密码</span>
                  <input
                    type="password"
                    name="newPassword"
                    autoComplete="new-password"
                    className="input"
                    value={nextPw}
                    onChange={(e) => setNextPw(e.target.value)}
                    required
                  />
                </label>
                <label className="field">
                  <span className="field-label">确认新密码</span>
                  <input
                    type="password"
                    name="confirmNewPassword"
                    autoComplete="new-password"
                    className="input"
                    value={confirmPw}
                    onChange={(e) => setConfirmPw(e.target.value)}
                    required
                  />
                </label>
                <button type="submit" className="btn btn-primary" style={{ alignSelf: 'flex-start' }}>
                  更新密码
                </button>
              </form>
            </div>
          </div>
        )}

        {/* ================= 3. 工作区（拥有者 & 管理员均可管理成员） ================= */}
        {settingsTab === 'workspaces' && (
          <div>
            <form className="section-bar" onSubmit={handleCreateWorkspace} autoComplete="off">
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', flex: 1 }}>
                <input
                  type="text"
                  name="newWorkspaceName"
                  autoComplete="off"
                  className="input"
                  style={{ width: 220 }}
                  placeholder="新工作区名称"
                  value={newWsName}
                  onChange={(e) => setNewWsName(e.target.value)}
                  required
                />
                <input
                  type="text"
                  name="newWorkspaceDesc"
                  autoComplete="off"
                  className="input"
                  style={{ flex: '1 1 220px' }}
                  placeholder="描述说明（可选）"
                  value={newWsDesc}
                  onChange={(e) => setNewWsDesc(e.target.value)}
                />
                <button type="submit" className="btn btn-primary">
                  <Plus size={14} />
                  创建工作区
                </button>
              </div>
            </form>

            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>工作区</th>
                    <th>ID</th>
                    <th>类型</th>
                    <th>我的角色</th>
                    <th className="num">操作</th>
                  </tr>
                </thead>
                <tbody>
                  {workspaces.map((ws) => {
                    const canManage = canManageWorkspace(ws);
                    return (
                      <tr key={ws.id}>
                        <td>
                          <div style={{ fontWeight: 550 }}>{ws.name}</div>
                          {ws.description && (
                            <div className="muted" style={{ fontSize: 'var(--text-xs)' }}>
                              {ws.description}
                            </div>
                          )}
                        </td>
                        <td className="mono secondary" style={{ fontSize: 'var(--text-xs)' }}>
                          {ws.id}
                        </td>
                        <td>
                          <span className="chip">{ws.isPersonal ? '个人' : '共享'}</span>
                        </td>
                        <td>
                          <span className={`chip ${canManage ? 'chip-accent' : ''}`}>
                            {fmtRole(
                              ws.ownerId === user?.userId
                                ? 'owner'
                                : ws.memberRole || (isAdmin ? 'admin' : 'member'),
                            )}
                          </span>
                        </td>
                        <td className="num">
                          <div style={{ display: 'inline-flex', gap: 6 }}>
                            <button
                              type="button"
                              className="btn btn-xs btn-primary"
                              data-testid={`ws-enter-workbench-${ws.id}`}
                              onClick={() => {
                                setActiveWorkspaceId(ws.id);
                                setRoute('workbench');
                              }}
                            >
                              <ExternalLink size={12} />
                              进入工作台
                            </button>
                            <button
                              type="button"
                              className={`btn btn-xs${selectedWsId === ws.id ? ' btn-primary' : ''}`}
                              onClick={() => setSelectedWsId(ws.id === selectedWsId ? '' : ws.id)}
                            >
                              <Users size={12} />
                              成员
                            </button>
                            {!ws.isPersonal && canManage && (
                              <button
                                type="button"
                                className="btn btn-xs btn-danger"
                                onClick={() => setDeleteWsTarget(ws)}
                              >
                                <Trash2 size={12} />
                                删除
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {selectedWs && (
              <div className="flat-section" style={{ background: 'var(--bg-sidebar)' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
                  <div className="flat-section-title" style={{ margin: 0 }}>
                    成员管理 · {selectedWs.name}（{selectedWs.id}）
                  </div>
                  <span className="chip muted">{canManageWorkspace(selectedWs) ? '可管理成员' : '只读查看'}</span>
                </div>

                {canManageWorkspace(selectedWs) && (
                  <form
                    onSubmit={handleAddMember}
                    autoComplete="off"
                    style={{ display: 'flex', gap: 8, marginBottom: 14, flexWrap: 'wrap' }}
                  >
                    <input
                      type="text"
                      name="workspaceMemberUsername"
                      autoComplete="off"
                      className="input"
                      style={{ width: 220 }}
                      placeholder="输入用户名添加成员"
                      value={addMemberName}
                      onChange={(e) => setAddMemberName(e.target.value)}
                      required
                    />
                    <select
                      name="workspaceMemberRole"
                      autoComplete="off"
                      className="select"
                      value={addMemberRole}
                      onChange={(e) => setAddMemberRole(e.target.value)}
                    >
                      <option value="owner">所有者</option>
                      <option value="member">成员</option>
                      <option value="viewer">只读</option>
                    </select>
                    <button type="submit" className="btn btn-primary">
                      添加 / 更新
                    </button>
                  </form>
                )}

                {wsMembers.length === 0 ? (
                  <div className="muted" style={{ fontSize: 'var(--text-sm)' }}>暂无其他成员。</div>
                ) : (
                  <div className="data-table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>用户名</th>
                          <th>显示名</th>
                          <th>角色</th>
                          {canManageWorkspace(selectedWs) && <th className="num">操作</th>}
                        </tr>
                      </thead>
                      <tbody>
                        {wsMembers.map((m) => (
                          <tr key={m.userId}>
                            <td className="mono">{m.username}</td>
                            <td>{m.displayName}</td>
                            <td>
                              {canManageWorkspace(selectedWs) ? (
                                <select
                                  name={`memberRole-${m.userId}`}
                                  autoComplete="off"
                                  className="select select-compact"
                                  value={m.role === 'editor' ? 'member' : m.role}
                                  onChange={(e) =>
                                    void handleChangeMemberRole(selectedWs.id, m.username, e.target.value)
                                  }
                                >
                                  <option value="owner">所有者</option>
                                  <option value="member">成员</option>
                                  <option value="viewer">只读</option>
                                </select>
                              ) : (
                                <span className="chip">{fmtRole(m.role)}</span>
                              )}
                            </td>
                            {canManageWorkspace(selectedWs) && (
                              <td className="num">
                                <button
                                  type="button"
                                  className="btn btn-xs btn-danger"
                                  onClick={() => setRemoveMemberTarget({ wsId: selectedWs.id, member: m })}
                                >
                                  移除
                                </button>
                              </td>
                            )}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* ================= 4. 用户管理（Admin） ================= */}
        {settingsTab === 'users' && isAdmin && (
          <div>
            {pendingUsers.length > 0 && (
              <div className="flat-section" style={{ background: 'var(--warn-soft)' }}>
                <div className="flat-section-title" style={{ color: 'var(--warn)' }}>
                  待审批注册队列（{pendingUsers.length}）
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {pendingUsers.map((pu) => (
                    <div
                      key={pu.id}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: 12,
                        padding: '10px 14px',
                        borderRadius: 'var(--r-sm)',
                        background: 'var(--bg-surface)',
                        border: '1px solid var(--warn-border)',
                      }}
                    >
                      <div>
                        <strong className="mono">{pu.username}</strong>{' '}
                        <span className="secondary">({pu.displayName})</span>
                      </div>
                      <div style={{ display: 'flex', gap: 8 }}>
                        <button type="button" className="btn btn-xs btn-primary" onClick={() => void handleApproveUser(pu.id)}>
                          <UserCheck size={12} />
                          批准
                        </button>
                        <button type="button" className="btn btn-xs btn-danger" onClick={() => void handleRejectUser(pu.id)}>
                          <UserX size={12} />
                          拒绝
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <form className="section-bar" onSubmit={handleCreateUser} autoComplete="off">
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                <input
                  type="text"
                  name="createUserUsername"
                  autoComplete="off"
                  className="input"
                  style={{ width: 160 }}
                  placeholder="新用户名"
                  value={newUserName}
                  onChange={(e) => setNewUserName(e.target.value)}
                  required
                />
                <input
                  type="text"
                  name="createUserDisplayName"
                  autoComplete="off"
                  className="input"
                  style={{ width: 160 }}
                  placeholder="显示名称（可选）"
                  value={newUserDisplay}
                  onChange={(e) => setNewUserDisplay(e.target.value)}
                />
                <input
                  type="password"
                  name="createUserInitialPassword"
                  autoComplete="new-password"
                  className="input"
                  style={{ width: 170 }}
                  placeholder="初始密码"
                  value={newUserPw}
                  onChange={(e) => setNewUserPw(e.target.value)}
                  required
                />
                <select
                  name="createUserRole"
                  autoComplete="off"
                  className="select"
                  value={newUserRole}
                  onChange={(e) => setNewUserRole(e.target.value)}
                >
                  <option value="user">普通用户</option>
                  <option value="admin">管理员</option>
                </select>
                <button type="submit" className="btn btn-primary">
                  <Plus size={14} />
                  创建用户
                </button>
              </div>
            </form>

            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>用户名</th>
                    <th>显示名称</th>
                    <th>角色</th>
                    <th>状态</th>
                    <th className="num">操作</th>
                  </tr>
                </thead>
                <tbody>
                  {users.map((u) => {
                    const isDisabled = u.role === 'disabled' || u.status === 'disabled' || u.status === 'rejected';
                    const isEditingName = renameTarget?.id === u.id;
                    return (
                      <tr key={u.id}>
                        <td className="mono">{u.username}</td>
                        <td>
                          {isEditingName ? (
                            <div style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}>
                              <input
                                type="text"
                                name={`rename-${u.id}`}
                                autoComplete="off"
                                className="input"
                                style={{ height: 28, width: 150 }}
                                value={renameTarget.value}
                                onChange={(e) => setRenameTarget({ id: u.id, value: e.target.value })}
                                onKeyDown={(e) => {
                                  if (e.key === 'Enter') void handleSaveRename();
                                  if (e.key === 'Escape') setRenameTarget(null);
                                }}
                                autoFocus
                              />
                              <button type="button" className="btn btn-xs btn-primary" onClick={() => void handleSaveRename()}>
                                保存
                              </button>
                              <button type="button" className="btn btn-xs" onClick={() => setRenameTarget(null)}>
                                取消
                              </button>
                            </div>
                          ) : (
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                              <span>{u.displayName}</span>
                              <button
                                type="button"
                                className="btn btn-ghost btn-icon xs"
                                style={{ width: 24, height: 24 }}
                                title="修改显示名称"
                                onClick={() => setRenameTarget({ id: u.id, value: u.displayName })}
                              >
                                <Edit3 size={12} />
                              </button>
                            </span>
                          )}
                        </td>
                        <td>
                          <select
                            name={`role-${u.id}`}
                            autoComplete="off"
                            className="select select-compact"
                            value={u.role}
                            onChange={(e) => void handleUpdateUserRole(u.id, e.target.value)}
                          >
                            <option value="admin">管理员</option>
                            <option value="user">普通用户</option>
                            <option value="pending">待审批</option>
                            <option value="disabled">已禁用</option>
                          </select>
                        </td>
                        <td>
                          <span className={`chip ${u.status === 'active' ? 'chip-ok' : u.status === 'pending' ? 'chip-warn' : 'chip-danger'}`}>
                            {fmtStatus(u.status)}
                          </span>
                        </td>
                        <td className="num">
                          <div style={{ display: 'inline-flex', gap: 6 }}>
                            <button
                              type="button"
                              className="btn btn-xs"
                              onClick={() => void handleToggleUserEnabled(u)}
                            >
                              {isDisabled ? '启用' : '停用'}
                            </button>
                            <button
                              type="button"
                              className="btn btn-xs"
                              onClick={() => {
                                setResetPwTarget(u);
                                setResetPwValue('');
                              }}
                            >
                              重置密码
                            </button>
                            <button
                              type="button"
                              className="btn btn-xs btn-danger"
                              disabled={u.id === user?.userId}
                              onClick={() => setDeleteUserTarget(u)}
                            >
                              <Trash2 size={12} />
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* ================= 5. 接入与安全（Admin） ================= */}
        {settingsTab === 'security' && isAdmin && (
          <div>
            {security && (
              <div
                className="flat-section"
                style={{
                  background: 'var(--info-soft)',
                  borderBottom: '1px solid var(--info-border)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 12,
                  flexWrap: 'wrap',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <ShieldAlert size={18} style={{ color: 'var(--info)', flexShrink: 0 }} />
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 'var(--text-md)', color: 'var(--text-primary)' }}>
                      当前客户端来源 IP：<span className="mono">{security.peer || 'unknown'}</span>
                    </div>
                    <div className="secondary" style={{ fontSize: 'var(--text-xs)' }}>
                      修改 IP / CIDR 白名单前请务必确认包含此地址（或对应网段），避免将自己锁出控制台。
                    </div>
                  </div>
                </div>
                {security.peer && (
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() => {
                      const entry = security.peer.includes(':') ? `${security.peer}/128` : `${security.peer}/32`;
                      if (!networksText.split(/\r?\n/).map((s) => s.trim()).includes(entry)) {
                        setNetworksText((prev) => (prev.trim() ? `${prev.trim()}\n${entry}` : entry));
                      }
                      toast(`已将 ${entry} 加入草稿列表`, 'ok');
                    }}
                  >
                    加入当前 IP
                  </button>
                )}
              </div>
            )}

            <form className="flat-section" onSubmit={handleSaveEngineKey} autoComplete="off">
              <div className="flat-section-title">全局引擎 API Key（/v1 管理密钥）</div>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 10, flexWrap: 'wrap' }}>
                <span className={`chip ${engineKeySet ? 'chip-ok' : 'chip-warn'}`}>
                  {engineKeySet ? '已配置' : '未配置'}
                </span>
                {engineKeySet && (
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() =>
                      void api
                        .revealApiAccess()
                        .then((r) => setEngineKeyShown(r.key))
                        .catch((err) => toast(err instanceof Error ? err.message : '读取失败', 'error'))
                    }
                  >
                    <Eye size={12} />
                    查看明文
                  </button>
                )}
                {engineKeyShown && (
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() => void handleCopy(engineKeyShown, '已复制引擎密钥')}
                  >
                    <Copy size={12} />
                    复制
                  </button>
                )}
              </div>
              {engineKeyShown && (
                <div
                  className="mono"
                  style={{
                    fontSize: 'var(--text-sm)',
                    marginBottom: 10,
                    padding: '8px 10px',
                    borderRadius: 'var(--r-sm)',
                    background: 'var(--bg-code)',
                    border: '1px solid var(--border-hairline)',
                    wordBreak: 'break-all',
                  }}
                >
                  {engineKeyShown}
                </div>
              )}
              <div style={{ display: 'flex', gap: 8, maxWidth: 520 }}>
                <input
                  type="password"
                  name="globalEngineApiKey"
                  autoComplete="new-password"
                  className="input mono"
                  style={{ flex: 1 }}
                  placeholder="设置新的引擎密钥（8–512 字符）"
                  value={engineKeyInput}
                  onChange={(e) => setEngineKeyInput(e.target.value)}
                  required
                />
                <button type="submit" className="btn btn-primary">
                  保存
                </button>
              </div>
            </form>

            {security && (
              <div className="flat-section" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                <div className="flat-section-title" style={{ margin: 0 }}>IP / CIDR 白名单与注册策略</div>
                <label className="field">
                  <span className="field-label">允许访问的 IP / CIDR（每行一条，留空允许全部）</span>
                  <textarea
                    name="allowedNetworks"
                    autoComplete="off"
                    className="textarea mono"
                    rows={4}
                    value={networksText}
                    onChange={(e) => setNetworksText(e.target.value)}
                    placeholder="127.0.0.1/32"
                  />
                </label>

                <div className="field">
                  <span className="field-label">新用户注册策略</span>
                  <div className="seg-tabs" style={{ alignSelf: 'flex-start' }}>
                    {([
                      ['closed', '关闭注册'],
                      ['approval', '需管理员审批'],
                      ['open', '开放自动通过'],
                    ] as Array<[RegPolicy, string]>).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        className={`seg-tab${regPolicy === mode ? ' active' : ''}`}
                        onClick={() => setRegPolicy(mode)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <button
                  type="button"
                  className="btn btn-primary"
                  style={{ alignSelf: 'flex-start' }}
                  onClick={() => void handleSaveSecurity()}
                >
                  保存安全策略
                </button>
              </div>
            )}

            {dshPoolLoaded && (
              <div className="flat-section" data-testid="admin-dsh-pool-section">
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 12,
                    marginBottom: 12,
                    flexWrap: 'wrap',
                  }}
                >
                  <div className="flat-section-title" style={{ margin: 0 }}>
                    工作台实例池（管理员）
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <span className="chip mono tnum">活跃 {dshWorkers.length} / {dshMaxWorkers}</span>
                    <span className="chip muted tnum">空闲回收 {dshIdleSecs}s</span>
                    <button
                      type="button"
                      className="btn btn-xs"
                      disabled={dshPoolBusy}
                      onClick={() => void refreshDshPool()}
                    >
                      <RefreshCw size={12} className={dshPoolBusy ? 'spin' : ''} />
                      刷新
                    </button>
                  </div>
                </div>

                {dshWorkers.length === 0 ? (
                  <div className="muted" style={{ fontSize: 'var(--text-sm)', padding: '12px 0' }}>
                    当前没有运行中的工作台实例（按工作区按需启动，登录不预拉起）。
                  </div>
                ) : (
                  <div className="data-table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>工作区</th>
                          <th>用户</th>
                          <th>权限</th>
                          <th className="num">端口</th>
                          <th>状态</th>
                          <th>启动 / 活跃</th>
                          <th className="num">操作</th>
                        </tr>
                      </thead>
                      <tbody>
                        {dshWorkers.map((w) => {
                          const wsLabel = w.workspaceName || w.workspaceId;
                          const showSubId = Boolean(w.workspaceName && w.workspaceName !== w.workspaceId);
                          const userLabel = w.displayName || w.username || w.userId;
                          return (
                            <tr key={`${w.userId}:${w.workspaceId}`}>
                              <td>
                                <div style={{ fontWeight: 550 }}>{wsLabel}</div>
                                {showSubId && (
                                  <div className="mono muted" style={{ fontSize: 'var(--text-xs)' }}>
                                    {w.workspaceId}
                                  </div>
                                )}
                              </td>
                              <td className="secondary" title={w.userId}>
                                {userLabel}
                              </td>
                              <td>
                                <span className={`chip ${w.role === 'admin' ? 'chip-accent' : ''}`}>
                                  {fmtRole(w.role)}
                                </span>
                              </td>
                              <td className="num tnum mono">{w.port ?? '—'}</td>
                              <td>
                                <span className={`chip ${w.ready ? 'chip-ok' : 'chip-warn'}`}>
                                  {w.ready ? '就绪' : '启动中'}
                                </span>
                              </td>
                              <td className="tnum secondary" style={{ fontSize: 'var(--text-xs)' }}>
                                {formatRelative(w.startedAtMs)} / {formatRelative(w.lastActiveMs)}
                              </td>
                              <td className="num">
                                <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                                  <button
                                    type="button"
                                    className="btn btn-xs"
                                    onClick={() => {
                                      setActiveWorkspaceId(w.workspaceId);
                                      setRoute('workbench');
                                    }}
                                  >
                                    <ExternalLink size={11} />
                                    打开工作台
                                  </button>
                                  <button
                                    type="button"
                                    className="btn btn-xs btn-danger"
                                    onClick={() => setStopWorkerTarget(w)}
                                  >
                                    <Square size={10} />
                                    停止
                                  </button>
                                </div>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* ================= 6. 存储与硬件（Admin） ================= */}
        {settingsTab === 'storage' && isAdmin && (
          <div>
            {settings && (
              <form className="flat-section" style={{ display: 'flex', flexDirection: 'column', gap: 12 }} onSubmit={handleSaveDefaults} autoComplete="off">
                <div className="flat-section-title" style={{ margin: 0 }}>模型存储与默认启动</div>
                <div className="field-grid">
                  <label className="field">
                    <span className="field-label">模型根目录</span>
                    <input
                      type="text"
                      name="modelRoot"
                      autoComplete="off"
                      className="input mono"
                      value={settings.modelRoot || ''}
                      onChange={(e) => setSettings((p) => (p ? { ...p, modelRoot: e.target.value } : p))}
                    />
                  </label>
                  <label className="field">
                    <span className="field-label">缓存根目录</span>
                    <input
                      type="text"
                      name="cacheRoot"
                      autoComplete="off"
                      className="input mono"
                      value={settings.cacheRoot || ''}
                      onChange={(e) => setSettings((p) => (p ? { ...p, cacheRoot: e.target.value } : p))}
                    />
                  </label>
                  <label className="field">
                    <span className="field-label">默认下载源</span>
                    <select
                      name="downloadSource"
                      autoComplete="off"
                      className="select"
                      value={settings.source || 'modelscope'}
                      onChange={(e) => setSettings((p) => (p ? { ...p, source: e.target.value } : p))}
                    >
                      <option value="modelscope">ModelScope（默认）</option>
                      <option value="huggingface">Hugging Face</option>
                    </select>
                  </label>
                  <label className="field">
                    <span className="field-label">默认启动配置</span>
                    <select
                      name="defaultProfile"
                      autoComplete="off"
                      className="select mono"
                      value={settings.defaultProfile || ''}
                      onChange={(e) =>
                        setSettings((p) => (p ? { ...p, defaultProfile: e.target.value } : p))
                      }
                    >
                      <option value="">不自动选择</option>
                      {profiles.map((pr) => (
                        <option key={pr.id} value={pr.id}>
                          {pr.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="field">
                    <span className="field-label">
                      <span>权重缓存配额策略</span>
                      <span className="muted mono">auto / manual / unlimited</span>
                    </span>
                    <select
                      name="packCacheQuotaMode"
                      autoComplete="off"
                      className="select"
                      data-testid="pack-cache-quota-mode"
                      value={packCacheQuotaModeDraft}
                      onChange={(e) => {
                        const v = e.target.value as 'auto' | 'manual' | 'unlimited';
                        setPackCacheQuotaModeDraft(v);
                        if (v === 'manual' && (!Number(packCacheMaxGbDraft) || Number(packCacheMaxGbDraft) <= 0)) {
                          setPackCacheMaxGbDraft('80');
                        }
                      }}
                    >
                      <option value="auto">智能配额（默认 · min(80 GiB, 55% 可用盘空间) 自动回收）</option>
                      <option value="manual">手动指定上限 (GiB)</option>
                      <option value="unlimited">不限制（不自动回收旧权重缓存）</option>
                    </select>
                  </label>
                  {packCacheQuotaModeDraft === 'manual' && (
                    <label className="field">
                      <span className="field-label">
                        <span>手动上限 (GiB)</span>
                        <span className="muted mono tnum">1–16384</span>
                      </span>
                      <input
                        type="number"
                        name="packCacheMaxGb"
                        autoComplete="off"
                        className="input mono tnum"
                        min={1}
                        max={16384}
                        step={1}
                        value={packCacheMaxGbDraft}
                        onChange={(e) => setPackCacheMaxGbDraft(e.target.value)}
                      />
                    </label>
                  )}
                </div>

                {settings.resolvedRoots && (
                  <div className="resolved-roots-bar" aria-label="解析后的存储目录">
                    <div className="resolved-root-item">
                      <span className="muted">ModelScope 下载目录</span>
                      <span className="mono ellipsis" title={settings.resolvedRoots.modelscopeModelsDir}>
                        {settings.resolvedRoots.modelscopeModelsDir || '—'}
                      </span>
                    </div>
                    <div className="resolved-root-item">
                      <span className="muted">HuggingFace 下载目录</span>
                      <span className="mono ellipsis" title={settings.resolvedRoots.huggingfaceModelsDir}>
                        {settings.resolvedRoots.huggingfaceModelsDir || '—'}
                      </span>
                    </div>
                    <div className="resolved-root-item">
                      <span className="muted">权重缓存目录</span>
                      <span className="mono ellipsis" title={settings.resolvedRoots.packCacheDir}>
                        {settings.resolvedRoots.packCacheDir || '—'}
                      </span>
                    </div>
                  </div>
                )}

                <label className="switch-row" style={{ cursor: 'pointer', maxWidth: 420 }}>
                  <span style={{ fontSize: 'var(--text-sm)' }}>控制台启动时自动拉起默认配置</span>
                  <input
                    type="checkbox"
                    name="autoStart"
                    autoComplete="off"
                    checked={Boolean(settings.autoStart)}
                    onChange={(e) =>
                      setSettings((p) => (p ? { ...p, autoStart: e.target.checked } : p))
                    }
                  />
                </label>
                <button type="submit" className="btn btn-primary" style={{ alignSelf: 'flex-start' }}>
                  保存存储与默认设置
                </button>
              </form>
            )}

            <div className="flat-section" data-testid="pack-cache-section">
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  marginBottom: 12,
                  gap: 10,
                  flexWrap: 'wrap',
                }}
              >
                <div className="flat-section-title" style={{ margin: 0 }}>
                  权重缓存管理与清理
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn btn-xs"
                    disabled={packCacheLoading || packCacheBusy}
                    onClick={() => void loadPackCache()}
                  >
                    <RefreshCw size={12} className={packCacheLoading ? 'spin' : ''} />
                    刷新
                  </button>
                  <button
                    type="button"
                    className="btn btn-xs"
                    data-testid="pack-cache-prune-residuals-btn"
                    disabled={
                      packCacheBusy ||
                      !packCache ||
                      (!packCache.staleTemps.some((t) => !t.locked) &&
                        (packCache.orphanLockCount ?? 0) === 0)
                    }
                    title={
                      !packCache || (!packCache.staleTemps.length && !(packCache.orphanLockCount ?? 0))
                        ? '当前无残余 .tmp 或孤立 .lock 文件'
                        : !packCache.staleTemps.some((t) => !t.locked) &&
                            (packCache.orphanLockCount ?? 0) === 0
                          ? '临时残余文件正被占用锁定，暂不可清理'
                          : [
                              ...packCache.staleTemps.map((t) => t.name),
                              (packCache.orphanLockCount ?? 0) > 0
                                ? `孤立锁文件 ${packCache.orphanLockCount} 个`
                                : null,
                            ]
                              .filter(Boolean)
                              .join('\n')
                    }
                    onClick={() => void handlePruneStaleTmp()}
                  >
                    <Trash2 size={12} />
                    清理残余 (.tmp/.lock)
                  </button>
                  <button
                    type="button"
                    className="btn btn-xs btn-danger"
                    disabled={packCacheBusy || engineBusy || inactivePackGroups.length === 0}
                    title={engineBusy ? '引擎运行转换中，暂不可清理' : undefined}
                    onClick={() => setPruneConfirm({ kind: 'all_inactive' })}
                  >
                    <Trash2 size={12} />
                    一键清理闲置缓存
                  </button>
                </div>
              </div>

              {packCacheError && (
                <div className="muted" style={{ fontSize: 'var(--text-sm)', marginBottom: 10, color: 'var(--danger)' }}>
                  {packCacheError}
                </div>
              )}

              {packCache ? (
                <>
                  <div className="pack-cache-summary">
                    <span className="chip mono" title={packCache.cacheDir}>
                      目录 {packCache.cacheDir || '—'}
                    </span>
                    <span className="chip mono tnum">总占用 {formatGiB(packCache.totalBytes)}</span>
                    <span className="chip mono tnum">
                      使用中 / 总数 {activePackGroups.length} / {packGroups.length}
                    </span>
                    <span className="chip mono tnum">
                      配额策略{' '}
                      {packCache.quotaMode === 'unlimited'
                        ? '不限制'
                        : packCache.effectiveQuotaBytes && packCache.effectiveQuotaBytes > 0
                          ? `${packCache.quotaMode === 'manual' ? '手动' : '智能'} ${formatGiB(packCache.effectiveQuotaBytes)}`
                          : packCache.maxGb > 0
                            ? `手动 ${packCache.maxGb} GiB`
                            : '智能'}
                    </span>
                    <span
                      className={`chip mono tnum${packCache.staleTmpBytes > 0 ? ' chip-warn' : ''}`}
                      title={`${packCache.staleTemps.length} 个临时残余文件 · ${(packCache.staleTmpBytes / 1024 ** 2).toFixed(1)} MiB`}
                    >
                      临时残余 {formatGiB(packCache.staleTmpBytes)}
                    </span>
                    <span
                      className={`chip mono tnum${(packCache.orphanLockCount ?? 0) > 0 ? ' chip-warn' : ''}`}
                      data-testid="pack-cache-orphan-locks"
                    >
                      孤立锁 {packCache.orphanLockCount ?? 0}
                    </span>
                    <span className="chip mono tnum">
                      挂载盘可用 {formatGiB(packCache.availableDiskBytes)}
                    </span>
                    {engineBusy && <span className="chip chip-warn">引擎忙，清理已锁定</span>}
                  </div>

                  {packCache.effectiveQuotaBytes && packCache.effectiveQuotaBytes > 0 ? (
                    <div
                      className="cache-progress-wrap"
                      data-testid="pack-cache-quota-bar"
                      style={{ marginBottom: 12 }}
                    >
                      <div className="cache-progress-head">
                        <span className="secondary">配额使用进度</span>
                        <span className="mono tnum" style={{ fontWeight: 600 }}>
                          {Math.min(
                            100,
                            (packCache.totalBytes / packCache.effectiveQuotaBytes) * 100,
                          ).toFixed(1)}
                          % · {formatGiB(packCache.totalBytes)} /{' '}
                          {formatGiB(packCache.effectiveQuotaBytes)}
                        </span>
                      </div>
                      <div className="kv-bar-track" style={{ height: 6 }}>
                        <div
                          className="kv-bar-fill"
                          style={{
                            width: `${Math.min(
                              100,
                              (packCache.totalBytes / packCache.effectiveQuotaBytes) * 100,
                            )}%`,
                          }}
                        />
                      </div>
                    </div>
                  ) : null}

                  {packGroups.length === 0 ? (
                    <div className="muted" style={{ fontSize: 'var(--text-sm)', padding: '8px 0' }}>
                      暂无已缓存的模型权重。
                    </div>
                  ) : (
                    <div className="data-table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>模型 / 缓存标识</th>
                            <th>精度与拓扑</th>
                            <th className="num">分片数</th>
                            <th className="num">占用</th>
                            <th>最近使用</th>
                            <th>状态</th>
                            <th className="num">操作</th>
                          </tr>
                        </thead>
                        <tbody>
                          {packGroups.map((g) => (
                            <tr key={g.fingerprintShort}>
                              <td title={g.files?.join('\n')}>
                                <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                                  {g.modelName && (
                                    <span style={{ fontWeight: 600, fontSize: 'var(--text-xs)' }}>
                                      {g.modelName}
                                    </span>
                                  )}
                                  <span className="mono muted" style={{ fontSize: 'var(--text-xs)' }}>
                                    {g.fingerprintShort}
                                  </span>
                                </div>
                              </td>
                              <td>
                                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, alignItems: 'center' }}>
                                  <span className="chip mono tnum" style={{ height: 20, padding: '0 6px' }}>
                                    {formatGroupTopo(g)}
                                  </span>
                                  {(g.arch || g.quant) && (
                                    <span className="chip mono" style={{ height: 20, padding: '0 6px' }}>
                                      {[g.arch, g.quant].filter(Boolean).join(' · ')}
                                    </span>
                                  )}
                                  {g.precisionMode && (
                                    <span
                                      className={`chip ${g.precisionMode === 'int8_speed' ? 'chip-accent' : ''}`}
                                      style={{ height: 20, padding: '0 6px' }}
                                    >
                                      {g.precisionMode === 'int8_speed' ? '极速 INT8' : g.precisionMode === 'fp16_quality' ? '质量 FP16' : g.precisionMode}
                                    </span>
                                  )}
                                  {g.hasMtpSidecar && (
                                    <span className="chip chip-info" style={{ height: 20, padding: '0 6px' }}>
                                      含 MTP 侧载
                                    </span>
                                  )}
                                </div>
                              </td>
                              <td className="num mono tnum">{g.rankCount}</td>
                              <td className="num mono tnum">{formatGiB(g.totalBytes)}</td>
                              <td className="tnum secondary" style={{ fontSize: 'var(--text-xs)' }}>
                                {formatTimestampShort(g.mtimeMs)}
                              </td>
                              <td>
                                <span className={`chip ${g.inUse ? 'chip-ok' : ''}`}>
                                  {g.inUse ? '活跃运行中' : '闲置'}
                                </span>
                              </td>
                              <td className="num">
                                <button
                                  type="button"
                                  className="btn btn-xs btn-danger"
                                  disabled={g.inUse || engineBusy || packCacheBusy}
                                  title={
                                    g.inUse
                                      ? '活跃运行中，受保护'
                                      : engineBusy
                                        ? '引擎忙，暂不可清理'
                                        : `清理 ${g.fingerprintShort}`
                                  }
                                  onClick={() => setPruneConfirm({ kind: 'group', group: g })}
                                >
                                  <Trash2 size={12} />
                                  清理
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </>
              ) : (
                !packCacheError && (
                  <div className="muted" style={{ fontSize: 'var(--text-sm)' }}>
                    {packCacheLoading ? '正在扫描权重缓存目录…' : '暂无缓存统计数据。'}
                  </div>
                )
              )}
            </div>

            <div className="flat-section">
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12, gap: 10, flexWrap: 'wrap' }}>
                <div className="flat-section-title" style={{ margin: 0 }}>宿主 GPU 概览与 P2P 拓扑矩阵</div>
                <button type="button" className="btn btn-xs" disabled={loadingHw} onClick={() => void refreshHardware()}>
                  <RefreshCw size={12} className={loadingHw ? 'spin' : ''} />
                  探测 P2P 拓扑 / 刷新硬件
                </button>
              </div>

              {hardware && (
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 12 }}>
                  <span className="chip mono">{hardware.gpus?.length ?? 0} GPU</span>
                  {hardware.hostRamGiB && <span className="chip mono tnum">主机 RAM {hardware.hostRamGiB.toFixed(0)} GiB</span>}
                  {hardware.cpuCores && <span className="chip mono tnum">{hardware.cpuCores} 核</span>}
                  {hardware.driverVersion && <span className="chip mono">Driver {hardware.driverVersion}</span>}
                  {hardware.cudaVersion && <span className="chip mono">CUDA {hardware.cudaVersion}</span>}
                  {typeof hardware.switchFullMesh === 'boolean' && (
                    <span className={`chip ${hardware.switchFullMesh ? 'chip-ok' : ''}`}>
                      {hardware.switchFullMesh ? 'Switch 全互联' : '非全互联 / PCIe 拓扑'}
                    </span>
                  )}
                </div>
              )}

              {hardware?.gpus?.length ? (
                <div className="data-table-wrap" style={{ marginBottom: 16 }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>卡号</th>
                        <th>型号</th>
                        <th className="num">显存</th>
                        <th className="num">温度 / 功耗</th>
                        <th>PCIe 链路</th>
                        <th>P-State</th>
                      </tr>
                    </thead>
                    <tbody>
                      {hardware.gpus.map((g) => (
                        <tr key={g.index}>
                          <td className="mono">GPU {g.index}</td>
                          <td>{g.name || '—'}</td>
                          <td className="num mono tnum">
                            {g.usedMiB !== null && g.usedMiB !== undefined
                              ? (g.usedMiB / 1024).toFixed(1)
                              : '—'}{' '}
                            /{' '}
                            {g.totalMiB !== null && g.totalMiB !== undefined
                              ? (g.totalMiB / 1024).toFixed(1)
                              : '—'}{' '}
                            GiB
                          </td>
                          <td className="num mono tnum">
                            {g.temp ?? '—'}°C · {g.power ?? '—'}W
                          </td>
                          <td className="mono tnum secondary">
                            {g.pcieGen ? `Gen${g.pcieGen} ×${g.pcieWidth ?? '?'}` : '—'}
                          </td>
                          <td>
                            <span className={`chip mono ${g.pstate === 'P8' ? 'chip-ok' : ''}`}>
                              {g.pstate || '—'}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="muted" style={{ fontSize: 'var(--text-sm)', marginBottom: 12 }}>
                  未获取到 GPU 实时列表。
                </div>
              )}

              {p2p ? (
                <>
                  <div className="data-table-wrap">
                    <table className="data-table" style={{ maxWidth: 720 }}>
                      <thead>
                        <tr>
                          <th>P2P 矩阵</th>
                          {p2p.labels.map((lb) => (
                            <th key={lb} className="mono" style={{ textAlign: 'center' }}>
                              {lb}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {p2p.rows.map((row, ri) => (
                          <tr key={ri}>
                            <th className="mono">{p2p.labels[ri] || `GPU${ri}`}</th>
                            {row.map((cell, ci) => (
                              <td
                                key={ci}
                                className="mono"
                                style={{ textAlign: 'center', ...p2pCellTone(cell) }}
                              >
                                {cell}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <div className="p2p-legend" data-testid="p2p-legend">
                    <span className="p2p-legend-item">
                      <span className="chip mono" style={p2pCellTone('NV4')}>NV#</span>
                      <span>NVLink</span>
                    </span>
                    <span className="p2p-legend-item">
                      <span className="chip mono" style={p2pCellTone('PIX')}>PIX</span>
                      <span>同 PCIe Switch</span>
                    </span>
                    <span className="p2p-legend-item">
                      <span className="chip mono" style={p2pCellTone('PXB')}>PXB</span>
                      <span>跨同根 Switch</span>
                    </span>
                    <span className="p2p-legend-item">
                      <span className="chip mono" style={p2pCellTone('PHB')}>PHB</span>
                      <span>同 Host Bridge</span>
                    </span>
                    <span className="p2p-legend-item">
                      <span className="chip mono" style={p2pCellTone('NODE')}>NODE</span>
                      <span>同 NUMA</span>
                    </span>
                    <span className="p2p-legend-item">
                      <span className="chip mono" style={p2pCellTone('SYS')}>SYS</span>
                      <span>跨 NUMA/QPI</span>
                    </span>
                    <span className="p2p-legend-item">
                      <span className="chip mono" style={p2pCellTone('OK')}>OK</span>
                      <span>/</span>
                      <span className="chip mono" style={p2pCellTone('NS')}>NS</span>
                      <span>P2P 读写支持</span>
                    </span>
                  </div>
                </>
              ) : (
                <div className="muted" style={{ fontSize: 'var(--text-sm)' }}>
                  暂无 P2P 矩阵数据（单卡环境，或点击上方「探测 P2P 拓扑 / 刷新硬件」主动探测）。
                </div>
              )}
            </div>
          </div>
        )}

        {/* ================= 7. 审计日志（Admin） ================= */}
        {settingsTab === 'audit' && isAdmin && (
          <div>
            <div className="section-bar">
              <input
                type="search"
                name="auditSearch"
                autoComplete="off"
                className="input"
                style={{ width: 280 }}
                placeholder="筛选用户 / 动作 / 目标 / IP"
                value={auditFilter}
                onChange={(e) => setAuditFilter(e.target.value)}
              />
              <div style={{ display: 'flex', gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-xs"
                  disabled={filteredAudit.length === 0}
                  onClick={() =>
                    downloadJson(`sm75-audit-${new Date().toISOString().slice(0, 10)}.json`, filteredAudit)
                  }
                >
                  <Download size={12} />
                  导出 JSON
                </button>
                <button type="button" className="btn btn-xs" onClick={() => void loadTab()}>
                  <RefreshCw size={12} />
                  刷新
                </button>
              </div>
            </div>
            <div className="data-table-wrap">
              {filteredAudit.length === 0 ? (
                <div className="empty-state">暂无匹配的审计记录。</div>
              ) : (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>时间</th>
                      <th>用户</th>
                      <th>动作</th>
                      <th>目标</th>
                      <th>来源 IP</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredAudit.map((l) => (
                      <tr key={l.id}>
                        <td className="tnum secondary" style={{ fontSize: 'var(--text-xs)' }}>
                          {new Date(l.createdAt < 1e12 ? l.createdAt * 1000 : l.createdAt).toLocaleString()}
                        </td>
                        <td className="mono">{l.username}</td>
                        <td className="mono">
                          <span className="chip">{l.action}</span>
                        </td>
                        <td className="mono secondary">{l.target}</td>
                        <td className="mono muted">{l.peerIp}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        )}
        </div>
      </div>

      {/* Reset Password Modal */}
      {resetPwTarget && (
        <div className="modal-backdrop" onClick={() => setResetPwTarget(null)}>
          <form
            className="modal-card"
            onSubmit={handleResetPasswordSubmit}
            onClick={(e) => e.stopPropagation()}
            autoComplete="off"
          >
            <div className="modal-header">
              <h2 className="modal-title">重置用户密码 · {resetPwTarget.username}</h2>
            </div>
            <div className="modal-body">
              <label className="field">
                <span className="field-label">新密码</span>
                <input
                  type="password"
                  name="resetUserNewPassword"
                  autoComplete="new-password"
                  className="input"
                  value={resetPwValue}
                  onChange={(e) => setResetPwValue(e.target.value)}
                  required
                  autoFocus
                />
              </label>
            </div>
            <div className="modal-footer">
              <button type="button" className="btn" onClick={() => setResetPwTarget(null)}>
                取消
              </button>
              <button type="submit" className="btn btn-primary">
                确认重置
              </button>
            </div>
          </form>
        </div>
      )}

      <ConfirmDialog
        open={Boolean(revokeTarget)}
        title="吊销 API Key"
        message={`确认吊销密钥「${revokeTarget?.name || ''}」（${revokeTarget?.keyPrefix || ''}…）？吊销后立即失效。`}
        confirmLabel="吊销"
        danger
        onCancel={() => setRevokeTarget(null)}
        onConfirm={() => void handleConfirmRevokeKey()}
      />

      <ConfirmDialog
        open={Boolean(deleteWsTarget)}
        title="删除共享工作区"
        message={`确认删除工作区「${deleteWsTarget?.name || ''}」？其下会话与配置关联将被移除。`}
        confirmLabel="删除"
        danger
        onCancel={() => setDeleteWsTarget(null)}
        onConfirm={() => void handleConfirmDeleteWorkspace()}
      />

      <ConfirmDialog
        open={Boolean(removeMemberTarget)}
        title="移除工作区成员"
        message={`确认将「${removeMemberTarget?.member.username || ''}」移出工作区？`}
        confirmLabel="移除"
        danger
        onCancel={() => setRemoveMemberTarget(null)}
        onConfirm={() => void handleConfirmRemoveMember()}
      />

      <ConfirmDialog
        open={Boolean(deleteUserTarget)}
        title="删除用户"
        message={`确认永久删除用户「${deleteUserTarget?.username || ''}」？此操作不可撤销。`}
        confirmLabel="删除"
        danger
        onCancel={() => setDeleteUserTarget(null)}
        onConfirm={() => void handleConfirmDeleteUser()}
      />

      <ConfirmDialog
        open={Boolean(stopWorkerTarget)}
        title="停止工作台实例"
        message={`确认停止工作区「${stopWorkerTarget?.workspaceName || stopWorkerTarget?.workspaceId || ''}」（用户 ${stopWorkerTarget?.displayName || stopWorkerTarget?.username || stopWorkerTarget?.userId || ''}）的工作台实例？未保存的前端会话状态可能中断。`}
        confirmLabel="停止实例"
        danger
        onCancel={() => setStopWorkerTarget(null)}
        onConfirm={() => void confirmStopWorker()}
      />

      <ConfirmDialog
        open={Boolean(pruneConfirm)}
        title={pruneConfirm?.kind === 'all_inactive' ? '一键清理闲置权重缓存' : '清理权重缓存'}
        message={
          pruneConfirm?.kind === 'all_inactive'
            ? `确认清理 ${inactivePackGroups.length} 个闲置权重缓存，预计可释放 ${formatGiB(inactiveReclaimableBytes)}？活跃运行中的模型权重缓存将自动受到保护。`
            : pruneConfirm?.kind === 'group'
              ? `确认清理权重缓存「${pruneConfirm.group.fingerprintShort}」（${pruneConfirm.group.rankCount} 个分片，预计释放 ${formatGiB(pruneConfirm.group.totalBytes)}）？`
              : ''
        }
        confirmLabel="确认清理"
        danger
        busy={packCacheBusy}
        onCancel={() => setPruneConfirm(null)}
        onConfirm={() => void handleConfirmPrune()}
      />
    </div>
  );
};

export default SettingsView;

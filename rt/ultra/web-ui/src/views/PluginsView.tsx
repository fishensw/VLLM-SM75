import React, { useCallback, useEffect, useState } from 'react';
import {
  Edit3,
  FlaskConical,
  Gauge,
  Layers,
  Plus,
  RefreshCw,
  Square,
  Trash2,
  Wrench,
  Zap,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  BenchLocalState,
  DshMcpServer,
  DshMcpServerInput,
  DshPluginItem,
  SpeedTestAppStatus,
  SpeedTestStatus,
  WorkspaceSkill,
} from '../api/types';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { useApp } from '../state/AppContext';

const INTERNAL_PLUGIN_RE =
  /^(?:llm-|agent-|session-|auxiliary-|workspace-|ui-brand|ui-settings|system-prompt|sm75-|mcp-manager)/;

function filterUserPlugins(list: DshPluginItem[]): DshPluginItem[] {
  return (list || []).filter((p) => !INTERNAL_PLUGIN_RE.test(p.id || ''));
}

function fmtPluginSource(source?: string | null): string {
  if (!source) return '已安装';
  const s = source.trim().toLowerCase();
  if (s === 'official' || s === '官方' || s === '官方扩展') return '官方扩展';
  if (s === 'builtin' || s === 'bundled' || s === 'core' || s === '内置') return '内置';
  if (s === 'installed' || s === 'local' || s === 'user' || s === 'workspace' || s === '已安装') {
    return '已安装';
  }
  return source;
}

type SpeedTestRunExt = {
  id: string;
  name?: string;
  notes?: string;
  model?: string | null;
  modelName?: string | null;
  done?: number;
  total?: number;
  completedRequests?: number;
  totalRequests?: number;
  summary?: {
    completed?: number;
    total?: number;
    completedCells?: number;
    totalCells?: number;
    totalRequests?: number;
    okRequests?: number;
  } | null;
  config?: { note?: string };
};

type SpeedTestStatusExt = Omit<SpeedTestStatus, 'activeRun' | 'latestRun'> & {
  busy?: boolean;
  activeRun?: SpeedTestRunExt | null;
  latestRun?: SpeedTestRunExt | null;
};

function getRunProgress(run: {
  completedRequests?: number;
  totalRequests?: number;
  done?: number;
  total?: number;
  summary?: { completed?: number; total?: number } | null;
}): { completed: number; total: number } {
  return {
    completed: run.completedRequests ?? run.summary?.completed ?? run.done ?? 0,
    total: run.totalRequests ?? run.summary?.total ?? run.total ?? 0,
  };
}

function getRunLabel(run: {
  id: string;
  notes?: string | null;
  model?: string | null;
  name?: string | null;
  config?: { note?: string };
}): string {
  return run.notes || run.config?.note || run.model || run.name || run.id;
}

function parseArgsInput(raw: string): string[] {
  const trimmed = raw.trim();
  if (!trimmed) return [];
  if (trimmed.includes('\n')) {
    return trimmed
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
  }
  return trimmed
    .split(/\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function parseEnvInput(raw: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const eq = trimmed.indexOf('=');
    if (eq <= 0) continue;
    const key = trimmed.slice(0, eq).trim();
    const val = trimmed.slice(eq + 1).trim();
    if (key) out[key] = val;
  }
  return out;
}

function parseHeadersInput(raw: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const colon = trimmed.indexOf(':');
    const eq = trimmed.indexOf('=');
    const sep = colon > 0 ? colon : eq;
    if (sep <= 0) continue;
    const key = trimmed.slice(0, sep).trim();
    const val = trimmed.slice(sep + 1).trim();
    if (key) out[key] = val;
  }
  return out;
}

interface McpFormState {
  isEdit: boolean;
  id: string;
  transport: 'stdio' | 'streamable-http';
  command: string;
  argsText: string;
  cwd: string;
  url: string;
  envText: string;
  headersText: string;
  enabled: boolean;
  toolLoading: 'eager' | 'on-demand';
  existingEnvKeys: string[];
  existingHeaderKeys: string[];
}

const DEFAULT_MCP_FORM: McpFormState = {
  isEdit: false,
  id: '',
  transport: 'stdio',
  command: '',
  argsText: '',
  cwd: '',
  url: '',
  envText: '',
  headersText: '',
  enabled: true,
  toolLoading: 'eager',
  existingEnvKeys: [],
  existingHeaderKeys: [],
};

const NEW_SKILL_TEMPLATE = `---
name: my-skill
description: 简要描述该技能的用途与触发条件
---

# 技能说明

在此编写工作台智能体应遵循的操作步骤、工具使用规范与输出要求。
`;

const PluginsView: React.FC = () => {
  const {
    toast,
    pluginsTab,
    openTesting,
    workspaces,
    activeWorkspaceId,
    setActiveWorkspaceId,
    runtime,
  } = useApp();

  const [busy, setBusy] = useState(false);

  // MCP State
  const [mcpServers, setMcpServers] = useState<DshMcpServer[]>([]);
  const [mcpWorkerRunning, setMcpWorkerRunning] = useState(false);
  const [mcpFormOpen, setMcpFormOpen] = useState(false);
  const [mcpForm, setMcpForm] = useState<McpFormState>(DEFAULT_MCP_FORM);
  const [mcpSaving, setMcpSaving] = useState(false);
  const [togglingMcpId, setTogglingMcpId] = useState('');
  const [deleteMcpTarget, setDeleteMcpTarget] = useState<DshMcpServer | null>(null);

  // Skills & Plugins State
  const [skills, setSkills] = useState<WorkspaceSkill[]>([]);
  const [skillModalOpen, setSkillModalOpen] = useState(false);
  const [skillIsEdit, setSkillIsEdit] = useState(false);
  const [skillEditable, setSkillEditable] = useState(true);
  const [skillSlug, setSkillSlug] = useState('');
  const [skillContent, setSkillContent] = useState('');
  const [skillSaving, setSkillSaving] = useState(false);
  const [deleteSkillTarget, setDeleteSkillTarget] = useState<WorkspaceSkill | null>(null);

  const [plugins, setPlugins] = useState<DshPluginItem[]>([]);
  const [workerRunning, setWorkerRunning] = useState(false);
  const [canManagePlugins, setCanManagePlugins] = useState(false);
  const [togglingPluginId, setTogglingPluginId] = useState('');
  const [wakingDsh, setWakingDsh] = useState(false);

  // Evaluation Suite State
  const [benchState, setBenchState] = useState<BenchLocalState | null>(null);
  const [speedState, setSpeedState] = useState<SpeedTestStatusExt | null>(null);
  const [speedAppState, setSpeedAppState] = useState<SpeedTestAppStatus | null>(null);
  const [speedTotalRuns, setSpeedTotalRuns] = useState<number>(0);
  const [togglingBench, setTogglingBench] = useState(false);

  const wsArg = activeWorkspaceId || undefined;

  const load = useCallback(async () => {
    setBusy(true);
    try {
      const [mcpRes, skillRes, pluginRes, bl, sp, spApp, spHist] = await Promise.allSettled([
        api.listDshMcp(wsArg),
        api.listDshSkills(wsArg),
        api.listDshPlugins(wsArg),
        api.getBenchLocal(),
        api.getSpeedTestStatus(),
        api.getSpeedTestAppStatus(),
        api.listSpeedTestHistory(200),
      ]);

      if (mcpRes.status === 'fulfilled') {
        setMcpServers(mcpRes.value.servers || []);
        setMcpWorkerRunning(Boolean(mcpRes.value.workerRunning));
      }
      if (skillRes.status === 'fulfilled') {
        setSkills(skillRes.value.skills || []);
      }
      if (pluginRes.status === 'fulfilled') {
        setPlugins(filterUserPlugins(pluginRes.value.plugins || []));
        setWorkerRunning(Boolean(pluginRes.value.workerRunning));
        setCanManagePlugins(Boolean(pluginRes.value.canManage));
      }
      if (bl.status === 'fulfilled') setBenchState(bl.value);
      if (sp.status === 'fulfilled') setSpeedState(sp.value);
      if (spApp.status === 'fulfilled') setSpeedAppState(spApp.value);
      if (spHist.status === 'fulfilled') {
        setSpeedTotalRuns(spHist.value.total ?? spHist.value.runs?.length ?? 0);
      }
    } catch (err) {
      toast(err instanceof Error ? err.message : '读取扩展与技能状态失败', 'error');
    } finally {
      setBusy(false);
    }
  }, [wsArg, toast]);

  useEffect(() => {
    void load();
  }, [load]);

  // MCP Handlers
  const openCreateMcp = () => {
    setMcpForm({ ...DEFAULT_MCP_FORM });
    setMcpFormOpen(true);
  };

  const openEditMcp = (s: DshMcpServer) => {
    setMcpForm({
      isEdit: true,
      id: s.id,
      transport: s.transport,
      command: s.command || '',
      argsText: (s.args || []).join(' '),
      cwd: s.cwd || '',
      url: s.url || '',
      envText: '',
      headersText: '',
      enabled: s.enabled,
      toolLoading: s.toolLoading === 'on-demand' ? 'on-demand' : 'eager',
      existingEnvKeys: s.envKeys || [],
      existingHeaderKeys: s.headerKeys || [],
    });
    setMcpFormOpen(true);
  };

  const handleSaveMcp = async (e: React.FormEvent) => {
    e.preventDefault();
    const id = mcpForm.id.trim();
    if (!id) {
      toast('请填写 MCP 服务 ID', 'warn');
      return;
    }
    const payload: DshMcpServerInput = {
      transport: mcpForm.transport,
      enabled: mcpForm.enabled,
      toolLoading: mcpForm.toolLoading,
    };
    if (mcpForm.transport === 'stdio') {
      const cmd = mcpForm.command.trim();
      if (!cmd) {
        toast('stdio 模式必须填写启动命令', 'warn');
        return;
      }
      payload.command = cmd;
      const args = parseArgsInput(mcpForm.argsText);
      if (args.length > 0) payload.args = args;
      const cwd = mcpForm.cwd.trim();
      if (cwd) payload.cwd = cwd;
      const env = parseEnvInput(mcpForm.envText);
      if (Object.keys(env).length > 0) payload.env = env;
    } else {
      const url = mcpForm.url.trim();
      if (!url) {
        toast('streamable-http 模式必须填写 URL', 'warn');
        return;
      }
      payload.url = url;
      const headers = parseHeadersInput(mcpForm.headersText);
      if (Object.keys(headers).length > 0) payload.headers = headers;
    }

    setMcpSaving(true);
    try {
      await api.upsertDshMcp(id, payload, wsArg);
      setMcpFormOpen(false);
      toast(mcpForm.isEdit ? `已更新 MCP 服务「${id}」` : `已添加 MCP 服务「${id}」`, 'ok');
      const res = await api.listDshMcp(wsArg);
      setMcpServers(res.servers || []);
      setMcpWorkerRunning(Boolean(res.workerRunning));
    } catch (err) {
      toast(err instanceof Error ? err.message : '保存 MCP 服务失败', 'error');
    } finally {
      setMcpSaving(false);
    }
  };

  const handleToggleMcp = async (s: DshMcpServer) => {
    setTogglingMcpId(s.id);
    try {
      const payload: DshMcpServerInput = {
        transport: s.transport,
        enabled: !s.enabled,
        toolLoading: s.toolLoading === 'on-demand' ? 'on-demand' : 'eager',
      };
      if (s.transport === 'stdio') {
        if (s.command) payload.command = s.command;
        if (s.args?.length) payload.args = s.args;
        if (s.cwd) payload.cwd = s.cwd;
      } else if (s.url) {
        payload.url = s.url;
      }
      await api.upsertDshMcp(s.id, payload, wsArg);
      toast(!s.enabled ? `已启用 MCP 服务「${s.id}」` : `已停用 MCP 服务「${s.id}」`, 'ok');
      const res = await api.listDshMcp(wsArg);
      setMcpServers(res.servers || []);
      setMcpWorkerRunning(Boolean(res.workerRunning));
    } catch (err) {
      toast(err instanceof Error ? err.message : '切换 MCP 状态失败', 'error');
    } finally {
      setTogglingMcpId('');
    }
  };

  const confirmDeleteMcp = async () => {
    if (!deleteMcpTarget) return;
    try {
      await api.deleteDshMcp(deleteMcpTarget.id, wsArg);
      toast(`已删除 MCP 服务「${deleteMcpTarget.id}」`, 'ok');
      setDeleteMcpTarget(null);
      const res = await api.listDshMcp(wsArg);
      setMcpServers(res.servers || []);
      setMcpWorkerRunning(Boolean(res.workerRunning));
    } catch (err) {
      toast(err instanceof Error ? err.message : '删除 MCP 服务失败', 'error');
    }
  };

  // Skill Handlers
  const openCreateSkill = () => {
    setSkillIsEdit(false);
    setSkillEditable(true);
    setSkillSlug('');
    setSkillContent(NEW_SKILL_TEMPLATE);
    setSkillModalOpen(true);
  };

  const openEditSkill = (skill: WorkspaceSkill) => {
    setSkillIsEdit(true);
    setSkillEditable(Boolean(skill.editable));
    setSkillSlug(skill.slug);
    setSkillContent(skill.content || '');
    setSkillModalOpen(true);
  };

  const handleSaveSkill = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!skillEditable) {
      setSkillModalOpen(false);
      return;
    }
    const slug = skillSlug.trim();
    if (!slug) {
      toast('请填写技能标识（slug）', 'warn');
      return;
    }
    setSkillSaving(true);
    try {
      await api.upsertDshSkill(slug, skillContent, wsArg);
      setSkillModalOpen(false);
      toast(skillIsEdit ? `已保存技能「${slug}」` : `已创建技能「${slug}」`, 'ok');
      const res = await api.listDshSkills(wsArg);
      setSkills(res.skills || []);
    } catch (err) {
      toast(err instanceof Error ? err.message : '保存技能失败', 'error');
    } finally {
      setSkillSaving(false);
    }
  };

  const confirmDeleteSkill = async () => {
    if (!deleteSkillTarget) return;
    try {
      await api.deleteDshSkill(deleteSkillTarget.slug, wsArg);
      toast(`已删除技能「${deleteSkillTarget.name || deleteSkillTarget.slug}」`, 'ok');
      setDeleteSkillTarget(null);
      const res = await api.listDshSkills(wsArg);
      setSkills(res.skills || []);
    } catch (err) {
      toast(err instanceof Error ? err.message : '删除技能失败', 'error');
    }
  };

  // Plugin Handlers
  const handleTogglePlugin = async (p: DshPluginItem) => {
    setTogglingPluginId(p.id);
    try {
      await api.toggleDshPlugin(p.id, !p.enabled, wsArg);
      toast(!p.enabled ? `已启用插件「${p.name}」` : `已停用插件「${p.name}」`, 'ok');
      const res = await api.listDshPlugins(wsArg);
      setPlugins(filterUserPlugins(res.plugins || []));
      setWorkerRunning(Boolean(res.workerRunning));
      setCanManagePlugins(Boolean(res.canManage));
    } catch (err) {
      toast(err instanceof Error ? err.message : '切换插件状态失败', 'error');
    } finally {
      setTogglingPluginId('');
    }
  };

  const handleWakeAndSync = async () => {
    const targetWsId = activeWorkspaceId || workspaces[0]?.id || '';
    if (!targetWsId) {
      toast('请先选择工作区', 'warn');
      return;
    }
    setWakingDsh(true);
    try {
      await api.ensureDsh(targetWsId);
      await load();
      toast('已唤醒工作台并同步 MCP 与插件列表', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '唤醒工作台失败', 'error');
    } finally {
      setWakingDsh(false);
    }
  };

  // Evaluation Handlers
  const toggleBench = async (enabled: boolean) => {
    setTogglingBench(true);
    try {
      const updated = await api.updateBenchLocal({ enabled });
      setBenchState(updated);
      toast(enabled ? '已启用 BenchLocal 评测扩展' : '已停用 BenchLocal 评测扩展', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '切换 BenchLocal 失败', 'error');
    } finally {
      setTogglingBench(false);
    }
  };

  const stopSpeedTest = async () => {
    try {
      await api.cancelSpeedTest(speedState?.activeId || speedState?.activeRun?.id || undefined);
      toast('已发送停止吞吐压测指令', 'ok');
      void load();
    } catch (err) {
      toast(err instanceof Error ? err.message : '停止压测失败', 'error');
    }
  };

  const speedBusy = Boolean(speedState?.busy ?? speedState?.running ?? speedState?.activeRun);
  const speedModelName =
    speedAppState?.activeModel ||
    speedState?.currentModel?.modelName ||
    speedState?.activeRun?.model ||
    speedState?.activeRun?.modelName ||
    speedState?.latestRun?.model ||
    runtime?.servedModelName ||
    '';
  const speedActiveProg = speedState?.activeRun ? getRunProgress(speedState.activeRun) : null;

  const readinessEntries = Object.entries(benchState?.readiness || {});
  const readyCount = readinessEntries.filter(([, r]) => r.ready).length;
  const hasAnyPluginVersion = plugins.some((p) => Boolean(p.version && p.version.trim()));
  const hasAnyPluginDesc = plugins.some((p) => Boolean(p.description && p.description.trim()));

  return (
    <div data-testid="plugins-view">
      {/* Compact Workspace & Action Toolbar (sub-tabs live in App.tsx topbar) */}
      <div className="section-bar" style={{ justifyContent: 'flex-end' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <select
            className="select select-compact"
            data-testid="plugins-workspace-select"
            aria-label="选择工作区"
            value={activeWorkspaceId}
            onChange={(e) => setActiveWorkspaceId(e.target.value)}
            style={{ maxWidth: 220 }}
          >
            {workspaces.length === 0 ? (
              <option value="">默认工作区</option>
            ) : (
              workspaces.map((ws) => (
                <option key={ws.id} value={ws.id}>
                  {ws.name || ws.id}
                </option>
              ))
            )}
          </select>
          <span className="chip mono tnum" data-testid="plugins-summary-chip">
            MCP {mcpServers.length} · 技能 {skills.length}
          </span>
          <button type="button" className="btn btn-xs" disabled={busy} onClick={() => void load()}>
            <RefreshCw size={12} className={busy ? 'spin' : ''} />
            刷新
          </button>
        </div>
      </div>

      {/* Tab 1: MCP 服务 */}
      {pluginsTab === 'mcp' && (
        <div className="flat-section" data-testid="plugins-mcp-panel">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 12,
              marginBottom: 14,
              flexWrap: 'wrap',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Wrench size={15} style={{ color: 'var(--accent-text)' }} />
              <span className="flat-section-title" style={{ margin: 0 }}>
                MCP 工具服务
              </span>
              <span className="chip mono tnum">{mcpServers.length}</span>
            </div>
            <button
              type="button"
              className="btn btn-xs btn-primary"
              data-testid="plugins-mcp-add-btn"
              onClick={openCreateMcp}
            >
              <Plus size={12} />
              新增 MCP 服务
            </button>
          </div>

          {mcpServers.length === 0 ? (
            !mcpWorkerRunning ? (
              <div
                className="empty-state"
                data-testid="plugins-mcp-standby"
                style={{
                  border: '1px dashed var(--border-strong)',
                  borderRadius: 'var(--r-md)',
                  padding: '32px 20px',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: 12,
                  lineHeight: 1.6,
                }}
              >
                <span>工作台待机中，首次打开工作台或点击「唤醒同步」即可读取已配置的 MCP 服务</span>
                <button
                  type="button"
                  className="btn btn-xs btn-primary"
                  data-testid="plugins-mcp-wake-btn"
                  disabled={wakingDsh}
                  onClick={() => void handleWakeAndSync()}
                >
                  <RefreshCw size={12} className={wakingDsh ? 'spin' : ''} />
                  {wakingDsh ? '唤醒中…' : '唤醒同步'}
                </button>
              </div>
            ) : (
              <div
                className="empty-state"
                data-testid="plugins-mcp-empty"
                style={{
                  border: '1px dashed var(--border-strong)',
                  borderRadius: 'var(--r-md)',
                  padding: '36px 20px',
                  lineHeight: 1.6,
                }}
              >
                当前工作区尚未配置 MCP 服务，点击「新增 MCP 服务」即可接入本地工具或远程 HTTP MCP，工作台将自动热加载。
              </div>
            )
          ) : (
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th style={{ width: '16%' }}>服务 ID</th>
                    <th style={{ width: '14%' }}>传输 / 加载</th>
                    <th style={{ width: '32%' }}>端点与参数</th>
                    <th style={{ width: '18%' }}>环境变量 / Header 键</th>
                    <th style={{ width: '8%' }}>启用</th>
                    <th className="num" style={{ width: '12%' }}>操作</th>
                  </tr>
                </thead>
                <tbody>
                  {mcpServers.map((s) => {
                    const endpoint =
                      s.transport === 'streamable-http'
                        ? s.url || '—'
                        : [s.command || '', ...(s.args || [])].filter(Boolean).join(' ') || '—';
                    const envKeys = s.envKeys || [];
                    const headerKeys = s.headerKeys || [];
                    return (
                      <tr key={s.id} data-testid={`plugins-mcp-row-${s.id}`}>
                        <td>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                            <span className="mono" style={{ fontWeight: 550 }}>
                              {s.id}
                            </span>
                            {(s.toolCount ?? 0) > 0 && (
                              <span className="chip chip-ok mono tnum">{s.toolCount} 工具</span>
                            )}
                          </div>
                        </td>
                        <td>
                          <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
                            <span className="chip chip-accent mono">{s.transport}</span>
                            {s.toolLoading && (
                              <span className="chip muted">
                                {s.toolLoading === 'on-demand' ? '按需' : '立即'}
                              </span>
                            )}
                          </div>
                        </td>
                        <td>
                          <div
                            className="mono secondary ellipsis"
                            style={{ fontSize: 'var(--text-xs)', maxWidth: 360 }}
                            title={endpoint}
                          >
                            {endpoint}
                          </div>
                          {s.cwd && (
                            <div
                              className="mono muted ellipsis"
                              style={{ fontSize: 'var(--text-xs)', maxWidth: 360 }}
                              title={s.cwd}
                            >
                              cwd: {s.cwd}
                            </div>
                          )}
                        </td>
                        <td>
                          {envKeys.length === 0 && headerKeys.length === 0 ? (
                            <span className="muted" style={{ fontSize: 'var(--text-xs)' }}>
                              —
                            </span>
                          ) : (
                            <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                              {envKeys.map((k) => (
                                <span key={`env-${k}`} className="chip mono muted" title="已脱敏环境变量键">
                                  env:{k}
                                </span>
                              ))}
                              {headerKeys.map((k) => (
                                <span key={`hdr-${k}`} className="chip mono muted" title="已脱敏请求头键">
                                  hdr:{k}
                                </span>
                              ))}
                            </div>
                          )}
                        </td>
                        <td>
                          <label style={{ display: 'inline-flex', alignItems: 'center', cursor: 'pointer' }}>
                            <input
                              type="checkbox"
                              checked={Boolean(s.enabled)}
                              disabled={togglingMcpId === s.id}
                              aria-label={`启用 ${s.id}`}
                              onChange={() => void handleToggleMcp(s)}
                            />
                          </label>
                        </td>
                        <td className="num">
                          <div style={{ display: 'inline-flex', gap: 4 }}>
                            <button
                              type="button"
                              className="btn btn-xs"
                              title="编辑"
                              onClick={() => openEditMcp(s)}
                            >
                              <Edit3 size={12} />
                            </button>
                            <button
                              type="button"
                              className="btn btn-xs btn-danger"
                              title="删除"
                              onClick={() => setDeleteMcpTarget(s)}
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
          )}
        </div>
      )}

      {/* Tab 2: 技能与插件 */}
      {pluginsTab === 'skills' && (
        <div data-testid="plugins-skills-panel">
          {/* 工作区技能 (SKILL.md) */}
          <div className="flat-section">
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 12,
                marginBottom: 14,
                flexWrap: 'wrap',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Layers size={15} style={{ color: 'var(--accent-text)' }} />
                <span className="flat-section-title" style={{ margin: 0 }}>
                  工作区技能（SKILL.md）
                </span>
                <span className="chip mono tnum">{skills.length}</span>
              </div>
              <button
                type="button"
                className="btn btn-xs btn-primary"
                data-testid="plugins-skill-add-btn"
                onClick={openCreateSkill}
              >
                <Plus size={12} />
                新建技能
              </button>
            </div>

            {skills.length === 0 ? (
              <div className="empty-state" style={{ padding: '24px 16px' }}>
                当前工作区暂无自定义技能，点击「新建技能」即可编写 SKILL.md 并同步给工作台智能体。
              </div>
            ) : (
              <div className="model-grid" style={{ padding: 0 }}>
                {skills.map((skill) => (
                  <div
                    key={`${skill.source}:${skill.slug}`}
                    className="model-card"
                    data-testid={`plugins-skill-card-${skill.slug}`}
                  >
                    <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8 }}>
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 600, fontSize: 'var(--text-md)' }} className="ellipsis">
                          {skill.name || skill.slug}
                        </div>
                        <div className="mono muted" style={{ fontSize: 'var(--text-xs)', marginTop: 2 }}>
                          {skill.slug}
                        </div>
                      </div>
                      <span className={`chip ${skill.source === 'workspace' ? 'chip-accent' : 'muted'}`}>
                        {skill.source === 'workspace' ? '工作区' : '内置'}
                      </span>
                    </div>

                    <div className="secondary" style={{ fontSize: 'var(--text-xs)', lineHeight: 1.5 }}>
                      {skill.description || '暂无描述说明。'}
                    </div>

                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'flex-end',
                        gap: 6,
                        marginTop: 'auto',
                        paddingTop: 8,
                        borderTop: '1px solid var(--border-hairline)',
                      }}
                    >
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => openEditSkill(skill)}
                      >
                        <Edit3 size={12} />
                        {skill.editable ? '编辑' : '查看'}
                      </button>
                      {skill.editable && (
                        <button
                          type="button"
                          className="btn btn-xs btn-danger"
                          onClick={() => setDeleteSkillTarget(skill)}
                        >
                          <Trash2 size={12} />
                          删除
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* 工作台内置与扩展插件 */}
          <div className="flat-section" style={{ borderTop: '1px solid var(--border-hairline)' }}>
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
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Zap size={15} style={{ color: 'var(--ok)' }} />
                <span className="flat-section-title" style={{ margin: 0 }}>
                  工作台内置与扩展插件
                </span>
                <span className="chip mono tnum">{plugins.length}</span>
              </div>
              {!workerRunning && (
                <button
                  type="button"
                  className="btn btn-xs"
                  data-testid="plugins-wake-dsh-btn"
                  disabled={wakingDsh}
                  onClick={() => void handleWakeAndSync()}
                >
                  <RefreshCw size={12} className={wakingDsh ? 'spin' : ''} />
                  {wakingDsh ? '唤醒中…' : '唤醒同步'}
                </button>
              )}
            </div>

            {!workerRunning && (
              <div
                className="muted"
                style={{
                  fontSize: 'var(--text-xs)',
                  padding: '8px 12px',
                  marginBottom: 12,
                  borderRadius: 'var(--r-sm)',
                  background: 'var(--bg-sidebar)',
                  border: '1px solid var(--border-hairline)',
                }}
              >
                工作台待机中，首次打开工作台或点击刷新即可同步完整插件列表
              </div>
            )}

            {plugins.length === 0 ? (
              <div className="empty-state" style={{ padding: '20px 16px' }}>
                {workerRunning
                  ? '暂无已安装的工作台扩展'
                  : '暂无已安装的工作台扩展，点击右上角「唤醒同步」即可加载最新扩展清单。'}
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>扩展名称</th>
                      <th>来源</th>
                      {hasAnyPluginVersion && <th>版本</th>}
                      {hasAnyPluginDesc && <th>说明</th>}
                      <th>状态</th>
                      {canManagePlugins && <th className="num">开关</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {plugins.map((p) => {
                      const srcLabel = fmtPluginSource(p.source);
                      return (
                        <tr key={p.id}>
                          <td>
                            <div style={{ fontWeight: 550 }}>{p.name}</div>
                            {p.id && p.id !== p.name && (
                              <div className="mono muted" style={{ fontSize: 'var(--text-xs)' }}>
                                {p.id}
                              </div>
                            )}
                          </td>
                          <td>
                            <span
                              className={`chip ${
                                srcLabel === '官方扩展'
                                  ? 'chip-accent'
                                  : srcLabel === '内置'
                                    ? 'muted'
                                    : 'chip-info'
                              }`}
                            >
                              {srcLabel}
                            </span>
                          </td>
                          {hasAnyPluginVersion && (
                            <td className="mono secondary" style={{ fontSize: 'var(--text-xs)' }}>
                              {p.version ? (
                                <span className="chip muted mono">
                                  {p.version.startsWith('v') ? p.version : `v${p.version}`}
                                </span>
                              ) : null}
                            </td>
                          )}
                          {hasAnyPluginDesc && (
                            <td className="secondary" style={{ fontSize: 'var(--text-xs)', lineHeight: 1.45 }}>
                              {p.description || ''}
                            </td>
                          )}
                          <td>
                            <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
                              <span className={`chip ${p.enabled ? 'chip-ok' : 'chip-warn'}`}>
                                {p.enabled ? '已启用' : '已停用'}
                              </span>
                              {p.protected && <span className="chip muted">核心</span>}
                            </div>
                          </td>
                          {canManagePlugins && (
                            <td className="num">
                              {p.protected ? (
                                <span className="muted" style={{ fontSize: 'var(--text-xs)' }}>
                                  锁定
                                </span>
                              ) : (
                                <label style={{ display: 'inline-flex', alignItems: 'center', cursor: 'pointer' }}>
                                  <input
                                    type="checkbox"
                                    checked={Boolean(p.enabled)}
                                    disabled={togglingPluginId === p.id}
                                    aria-label={`切换扩展 ${p.name}`}
                                    onChange={() => void handleTogglePlugin(p)}
                                  />
                                </label>
                              )}
                            </td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Tab 3: 评测扩展 */}
      {pluginsTab === 'eval' && (
        <div data-testid="plugins-eval-panel">
          <div className="flat-section" style={{ paddingBottom: 4 }}>
            <div className="flat-section-title">内置评测扩展套件</div>
          </div>
          <div className="model-grid plugin-ext-grid" style={{ paddingTop: 12 }}>
            {/* BenchLocal */}
            <div className={`model-card plugin-ext-card${benchState?.enabled ? ' running' : ''}`}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <FlaskConical size={16} style={{ color: 'var(--accent-text)' }} />
                  <strong style={{ fontSize: 'var(--text-md)' }}>BenchLocal 能力评测</strong>
                </div>
                <span className={`chip ${benchState?.enabled ? 'chip-ok' : 'chip-warn'}`}>
                  {benchState?.enabled ? '已启用' : '已停用'}
                </span>
              </div>
              <div className="secondary" style={{ fontSize: 'var(--text-xs)', lineHeight: 1.5 }}>
                通过 Go host-broker 按需调度能力评测套件，支持 9 类题包、3 路对比、雷达图与逐题轨迹回放。
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <span className="chip mono tnum">
                  就绪 {readyCount}/{readinessEntries.length || 0}
                </span>
                <span className="chip mono tnum">
                  历史 {benchState?.jobs?.length ?? 0} 条
                </span>
                {benchState?.activeId && <span className="chip chip-accent">运行中</span>}
              </div>
              {readinessEntries.length > 0 && (
                <details className="plugin-readiness-details">
                  <summary className="muted" style={{ fontSize: 'var(--text-xs)', cursor: 'pointer' }}>
                    查看 {readinessEntries.length} 项题包环境就绪明细
                  </summary>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 8 }}>
                    {readinessEntries.map(([key, info]) => (
                      <div key={key} className="kv-line" style={{ padding: '2px 0', fontSize: 'var(--text-xs)' }}>
                        <span className="mono secondary">{key}</span>
                        <span className={`chip ${info.ready ? 'chip-ok' : 'chip-warn'}`} title={info.reason}>
                          {info.ready ? info.mode || '就绪' : info.reason || '未就绪'}
                        </span>
                      </div>
                    ))}
                  </div>
                </details>
              )}
              <div className="plugin-ext-footer">
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: 'var(--text-xs)', cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={Boolean(benchState?.enabled)}
                    disabled={togglingBench || !benchState}
                    onChange={(e) => void toggleBench(e.target.checked)}
                  />
                  <span>启用扩展</span>
                </label>
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => openTesting('benchlocal')}
                >
                  打开评测
                </button>
              </div>
            </div>

            {/* LLM SpeedTest */}
            <div className={`model-card plugin-ext-card${speedBusy || speedAppState?.running ? ' running' : ''}`}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <Gauge size={16} style={{ color: 'var(--ok)' }} />
                  <strong style={{ fontSize: 'var(--text-md)' }}>LLM SpeedTest</strong>
                </div>
                <span
                  className={`chip ${
                    speedBusy
                      ? 'chip-accent'
                      : speedAppState && !speedAppState.installed
                        ? 'chip-warn'
                        : 'chip-ok'
                  }`}
                >
                  {speedBusy
                    ? '压测中'
                    : speedAppState && !speedAppState.installed
                      ? '未部署'
                      : speedAppState?.running
                        ? '运行中'
                        : '已就绪'}
                </span>
              </div>
              <div className="secondary" style={{ fontSize: 'var(--text-xs)', lineHeight: 1.5 }}>
                集成原版 gengchaogit/llm_speedtest v3.5 评测前端，配备高并发测速后端、性能图表导出与天梯榜上传能力。
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <span className="chip mono">{speedAppState?.version || 'v3.5'}</span>
                {speedTotalRuns > 0 && <span className="chip mono tnum">历史 {speedTotalRuns} 条</span>}
                {speedModelName && (
                  <span className="chip mono ellipsis" style={{ maxWidth: 180 }}>
                    {speedModelName}
                  </span>
                )}
              </div>
              {speedState?.activeRun && speedActiveProg && (
                <div style={{ fontSize: 'var(--text-xs)', color: 'var(--accent-text)', borderTop: '1px solid var(--border-hairline)', paddingTop: 8 }}>
                  当前任务：{getRunLabel(speedState.activeRun)}（{speedActiveProg.completed}/{speedActiveProg.total}）
                </div>
              )}
              <div className="plugin-ext-footer" style={{ justifyContent: 'flex-end', gap: 8 }}>
                {speedBusy && (
                  <button type="button" className="btn btn-xs btn-danger" onClick={() => void stopSpeedTest()}>
                    <Square size={10} />
                    停止压测
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => openTesting('speedtest')}
                >
                  打开压测
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* MCP Create / Edit Modal */}
      {mcpFormOpen && (
        <div className="modal-backdrop" onClick={() => setMcpFormOpen(false)}>
          <form
            className="modal-card"
            data-testid="plugins-mcp-modal"
            style={{ width: 'min(560px, 94vw)' }}
            onSubmit={handleSaveMcp}
            onClick={(e) => e.stopPropagation()}
            autoComplete="off"
          >
            <div className="modal-header">
              <h2 className="modal-title">{mcpForm.isEdit ? `编辑 MCP 服务 · ${mcpForm.id}` : '新增 MCP 服务'}</h2>
            </div>
            <div className="modal-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className="field-grid">
                <label className="field">
                  <span className="field-label">服务 ID</span>
                  <input
                    type="text"
                    className="input mono"
                    placeholder="如 filesystem / fetch"
                    value={mcpForm.id}
                    disabled={mcpForm.isEdit}
                    onChange={(e) => setMcpForm((p) => ({ ...p, id: e.target.value }))}
                    required
                  />
                </label>
                <label className="field">
                  <span className="field-label">传输方式</span>
                  <select
                    className="select mono"
                    value={mcpForm.transport}
                    onChange={(e) =>
                      setMcpForm((p) => ({
                        ...p,
                        transport: e.target.value as 'stdio' | 'streamable-http',
                      }))
                    }
                  >
                    <option value="stdio">stdio（本地进程）</option>
                    <option value="streamable-http">streamable-http（远程 HTTP）</option>
                  </select>
                </label>
              </div>

              {mcpForm.transport === 'stdio' ? (
                <>
                  <label className="field">
                    <span className="field-label">启动命令（command）</span>
                    <input
                      type="text"
                      className="input mono"
                      placeholder="如 npx / uvx / python3"
                      value={mcpForm.command}
                      onChange={(e) => setMcpForm((p) => ({ ...p, command: e.target.value }))}
                      required
                    />
                  </label>
                  <label className="field">
                    <span className="field-label">参数（args，空格或换行分隔）</span>
                    <textarea
                      className="textarea mono"
                      rows={2}
                      placeholder="-y @modelcontextprotocol/server-filesystem /workspace"
                      value={mcpForm.argsText}
                      onChange={(e) => setMcpForm((p) => ({ ...p, argsText: e.target.value }))}
                    />
                  </label>
                  <label className="field">
                    <span className="field-label">工作目录（cwd，可选）</span>
                    <input
                      type="text"
                      className="input mono"
                      placeholder="默认使用当前工作区目录"
                      value={mcpForm.cwd}
                      onChange={(e) => setMcpForm((p) => ({ ...p, cwd: e.target.value }))}
                    />
                  </label>
                  <label className="field">
                    <span className="field-label">
                      环境变量（env，每行 KEY=VALUE
                      {mcpForm.isEdit && mcpForm.existingEnvKeys.length > 0
                        ? `；留空保留现有键: ${mcpForm.existingEnvKeys.join(', ')}`
                        : '，可选'}
                      ）
                    </span>
                    <textarea
                      className="textarea mono"
                      rows={3}
                      placeholder="API_KEY=your-secret"
                      value={mcpForm.envText}
                      onChange={(e) => setMcpForm((p) => ({ ...p, envText: e.target.value }))}
                    />
                  </label>
                </>
              ) : (
                <>
                  <label className="field">
                    <span className="field-label">服务 URL（streamable-http）</span>
                    <input
                      type="url"
                      className="input mono"
                      placeholder="https://example.com/mcp"
                      value={mcpForm.url}
                      onChange={(e) => setMcpForm((p) => ({ ...p, url: e.target.value }))}
                      required
                    />
                  </label>
                  <label className="field">
                    <span className="field-label">
                      请求头（headers，每行 KEY: VALUE
                      {mcpForm.isEdit && mcpForm.existingHeaderKeys.length > 0
                        ? `；留空保留现有键: ${mcpForm.existingHeaderKeys.join(', ')}`
                        : '，可选'}
                      ）
                    </span>
                    <textarea
                      className="textarea mono"
                      rows={3}
                      placeholder="Authorization: Bearer sk-..."
                      value={mcpForm.headersText}
                      onChange={(e) => setMcpForm((p) => ({ ...p, headersText: e.target.value }))}
                    />
                  </label>
                </>
              )}

              <div className="field-grid" style={{ alignItems: 'center' }}>
                <label className="field">
                  <span className="field-label">工具加载策略</span>
                  <select
                    className="select"
                    value={mcpForm.toolLoading}
                    onChange={(e) =>
                      setMcpForm((p) => ({
                        ...p,
                        toolLoading: e.target.value as 'eager' | 'on-demand',
                      }))
                    }
                  >
                    <option value="eager">立即加载（eager）</option>
                    <option value="on-demand">按需加载（on-demand）</option>
                  </select>
                </label>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, cursor: 'pointer', marginTop: 18 }}>
                  <input
                    type="checkbox"
                    checked={mcpForm.enabled}
                    onChange={(e) => setMcpForm((p) => ({ ...p, enabled: e.target.checked }))}
                  />
                  <span style={{ fontSize: 'var(--text-sm)' }}>启用此服务并自动热加载</span>
                </label>
              </div>
            </div>
            <div className="modal-footer">
              <button type="button" className="btn" onClick={() => setMcpFormOpen(false)}>
                取消
              </button>
              <button type="submit" className="btn btn-primary" disabled={mcpSaving}>
                {mcpSaving ? '保存中…' : '保存'}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Skill Create / Edit Modal */}
      {skillModalOpen && (
        <div className="modal-backdrop" onClick={() => setSkillModalOpen(false)}>
          <form
            className="modal-card"
            data-testid="plugins-skill-modal"
            style={{ width: 'min(640px, 94vw)' }}
            onSubmit={handleSaveSkill}
            onClick={(e) => e.stopPropagation()}
            autoComplete="off"
          >
            <div className="modal-header">
              <h2 className="modal-title">{skillIsEdit ? `技能 · ${skillSlug}` : '新建工作区技能'}</h2>
            </div>
            <div className="modal-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <label className="field">
                <span className="field-label">技能标识（slug，仅限字母、数字、连字符或下划线）</span>
                <input
                  type="text"
                  className="input mono"
                  placeholder="如 code-review"
                  value={skillSlug}
                  disabled={skillIsEdit}
                  onChange={(e) => setSkillSlug(e.target.value)}
                  required
                />
              </label>
              <label className="field">
                <span className="field-label">SKILL.md 内容{!skillEditable ? '（内置只读）' : ''}</span>
                {!skillEditable && !skillContent.trim() ? (
                  <div
                    className="secondary"
                    data-testid="plugins-skill-readonly-note"
                    style={{
                      padding: '14px 16px',
                      borderRadius: 'var(--r-md)',
                      background: 'var(--bg-sidebar)',
                      border: '1px solid var(--border-hairline)',
                      fontSize: 'var(--text-sm)',
                      lineHeight: 1.6,
                    }}
                  >
                    此技能为工作台内置只读技能，无法直接查看或修改原文；如需自定义可新建同名工作区技能覆盖。
                  </div>
                ) : (
                  <textarea
                    className="textarea mono"
                    rows={14}
                    style={{ fontSize: 'var(--text-xs)', lineHeight: 1.55 }}
                    value={skillContent}
                    readOnly={!skillEditable}
                    onChange={(e) => setSkillContent(e.target.value)}
                    required={skillEditable}
                  />
                )}
              </label>
            </div>
            <div className="modal-footer">
              <button type="button" className="btn" onClick={() => setSkillModalOpen(false)}>
                {skillEditable ? '取消' : '关闭'}
              </button>
              {skillEditable && (
                <button type="submit" className="btn btn-primary" disabled={skillSaving}>
                  {skillSaving ? '保存中…' : '保存技能'}
                </button>
              )}
            </div>
          </form>
        </div>
      )}

      <ConfirmDialog
        open={Boolean(deleteMcpTarget)}
        title="删除 MCP 服务"
        message={`确认删除当前工作区的 MCP 服务「${deleteMcpTarget?.id || ''}」？工作台将同步卸载该服务提供的工具。`}
        confirmLabel="删除"
        danger
        onCancel={() => setDeleteMcpTarget(null)}
        onConfirm={() => void confirmDeleteMcp()}
      />

      <ConfirmDialog
        open={Boolean(deleteSkillTarget)}
        title="删除工作区技能"
        message={`确认删除技能「${deleteSkillTarget?.name || deleteSkillTarget?.slug || ''}」？此操作不可撤销。`}
        confirmLabel="删除"
        danger
        onCancel={() => setDeleteSkillTarget(null)}
        onConfirm={() => void confirmDeleteSkill()}
      />
    </div>
  );
};

export default PluginsView;

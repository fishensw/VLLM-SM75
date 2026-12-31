import React, { useEffect, useState } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  FlaskConical,
  RefreshCw,
  Square,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import type { ActiveJobKind, ActiveJobSummary } from '../api/types';
import { useApp } from '../state/AppContext';

function kindLabel(kind: ActiveJobKind): string {
  switch (kind) {
    case 'download':
      return '模型下载';
    case 'benchlocal':
      return 'BenchLocal';
    case 'speedtest':
      return '吞吐压测';
    case 'model_switch':
      return '模型切换';
    default:
      return '后台任务';
  }
}

function stateBadge(state: string): { label: string; cls: string } {
  switch (state) {
    case 'running':
    case 'downloading':
      return { label: '运行中', cls: 'chip-accent' };
    case 'queued':
    case 'pending':
      return { label: '排队中', cls: 'chip-info' };
    case 'complete':
    case 'completed':
    case 'done':
    case 'ok':
      return { label: '已完成', cls: 'chip-ok' };
    case 'cancelled':
    case 'canceled':
      return { label: '已取消', cls: 'chip-warn' };
    case 'failed':
    case 'error':
      return { label: '失败', cls: 'chip-danger' };
    default:
      return { label: state || '未知', cls: '' };
  }
}

function KindIcon({ kind }: { kind: ActiveJobKind }) {
  switch (kind) {
    case 'download':
      return <Download size={14} />;
    case 'benchlocal':
      return <FlaskConical size={14} />;
    case 'speedtest':
      return <Activity size={14} />;
    case 'model_switch':
      return <Cpu size={14} />;
    default:
      return <Activity size={14} />;
  }
}

function formatStartedAt(ms: number | null | undefined): string {
  if (!ms || !Number.isFinite(ms)) return '';
  try {
    return new Date(ms).toLocaleTimeString('zh-CN', { hour12: false });
  } catch {
    return '';
  }
}

export const TopbarJobsDrawer: React.FC = () => {
  const { jobsDrawerOpen, setJobsDrawerOpen, allJobs, activeJobs, refreshJobs, runtime, toast } =
    useApp();
  const [busyId, setBusyId] = useState<string | null>(null);
  const [expandedLogs, setExpandedLogs] = useState<Record<string, boolean>>({});
  const [refreshing, setRefreshing] = useState(false);

  useEffect(() => {
    if (!jobsDrawerOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setJobsDrawerOpen(false);
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [jobsDrawerOpen, setJobsDrawerOpen]);

  if (!jobsDrawerOpen) return null;

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await refreshJobs();
    } finally {
      setRefreshing(false);
    }
  };

  const handleCancel = async (job: ActiveJobSummary) => {
    setBusyId(job.id);
    try {
      if (job.kind === 'benchlocal') {
        await api.cancelBenchLocal(job.id);
      } else if (job.kind === 'speedtest') {
        await api.cancelSpeedTest(job.id);
      } else if (job.kind === 'model_switch') {
        const targetId = runtime?.transition?.toProfileId;
        if (targetId) await api.stopProfile(targetId);
      } else {
        await api.cancelJob(job.id);
      }
      toast(`已发送取消指令：${job.title}`, 'ok');
      await refreshJobs();
    } catch (err) {
      toast(err instanceof Error ? err.message : '取消任务失败', 'error');
    } finally {
      setBusyId(null);
    }
  };

  const toggleLog = (id: string) => {
    setExpandedLogs((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <div className="slide-drawer-backdrop" onClick={() => setJobsDrawerOpen(false)}>
      <aside
        className="slide-drawer"
        role="dialog"
        aria-modal="true"
        aria-label="后台任务中心"
        data-testid="topbar-jobs-drawer"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="slide-drawer-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
            <strong style={{ fontSize: 'var(--text-lg)', fontWeight: 600 }}>后台任务</strong>
            <span className={`chip tnum ${activeJobs.length > 0 ? 'chip-accent' : ''}`}>
              {activeJobs.length} 进行中
            </span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <button
              type="button"
              className="btn btn-sm"
              disabled={refreshing}
              onClick={() => void handleRefresh()}
            >
              <RefreshCw size={13} className={refreshing ? 'spin' : ''} />
              刷新
            </button>
            <button
              type="button"
              className="btn btn-ghost btn-icon xs"
              onClick={() => setJobsDrawerOpen(false)}
              aria-label="关闭任务抽屉"
            >
              <X size={16} />
            </button>
          </div>
        </div>

        <div
          className="slide-drawer-body"
          style={{ padding: '14px 16px', display: 'flex', flexDirection: 'column', gap: 10 }}
        >
          {allJobs.length === 0 ? (
            <div className="empty-state" style={{ flex: 1 }}>
              <Activity size={28} className="muted" />
              <div>当前没有正在运行或近期的后台任务</div>
              <div className="muted" style={{ fontSize: 'var(--text-xs)' }}>
                模型下载、切换、BenchLocal 与吞吐压测任务都会在此统一展示。
              </div>
            </div>
          ) : (
            allJobs.map((job) => {
              const badge = stateBadge(job.state);
              const isRunning = job.state === 'running' || job.state === 'downloading' || job.state === 'queued';
              const isFailed = job.state === 'failed' || job.state === 'error';
              const isDone = job.state === 'complete' || job.state === 'completed' || job.state === 'done' || job.state === 'ok';
              const pct =
                job.progressPct !== null && Number.isFinite(job.progressPct)
                  ? Math.min(100, Math.max(0, job.progressPct))
                  : null;
              const logOpen = Boolean(expandedLogs[job.id]);

              return (
                <div
                  key={`${job.kind}-${job.id}`}
                  className={`job-card${isRunning ? ' running' : ''}${isFailed ? ' failed' : ''}`}
                >
                  <div className="job-card-head">
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0, flex: 1 }}>
                      <span
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          width: 26,
                          height: 26,
                          borderRadius: 'var(--r-sm)',
                          background: isRunning ? 'var(--accent-soft)' : 'var(--bg-surface)',
                          color: isRunning ? 'var(--accent-text)' : 'var(--text-secondary)',
                          flexShrink: 0,
                        }}
                      >
                        <KindIcon kind={job.kind} />
                      </span>
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div className="ellipsis" style={{ fontWeight: 600, fontSize: 'var(--text-sm)' }}>
                          {job.title}
                        </div>
                        <div
                          className="muted ellipsis"
                          style={{ fontSize: 'var(--text-xs)', display: 'flex', gap: 8 }}
                        >
                          <span>{kindLabel(job.kind)}</span>
                          {job.subtitle && <span>· {job.subtitle}</span>}
                          {job.startedAtMs && <span className="tnum">· {formatStartedAt(job.startedAtMs)}</span>}
                        </div>
                      </div>
                    </div>
                    <span className={`chip ${badge.cls}`}>{badge.label}</span>
                  </div>

                  {(pct !== null || (job.total ?? 0) > 0) && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                      <div className="job-progress">
                        <div
                          className={`job-progress-bar${isDone ? ' ok' : isFailed ? ' danger' : ''}`}
                          style={{ width: `${pct ?? 0}%` }}
                        />
                      </div>
                      <div
                        className="tnum muted"
                        style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)' }}
                      >
                        <span>
                          {job.total && job.total > 0 ? `${job.done ?? 0} / ${job.total}` : '进行中'}
                        </span>
                        <span className="mono">{pct !== null ? `${pct}%` : '—'}</span>
                      </div>
                    </div>
                  )}

                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                    {job.logTail ? (
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        style={{ padding: '0 6px', height: 24 }}
                        onClick={() => toggleLog(job.id)}
                      >
                        {logOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                        日志尾部
                      </button>
                    ) : (
                      <span />
                    )}

                    {job.cancellable && (
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        disabled={busyId === job.id}
                        onClick={() => void handleCancel(job)}
                      >
                        <Square size={11} />
                        {busyId === job.id ? '取消中…' : '取消'}
                      </button>
                    )}
                  </div>

                  {job.logTail && logOpen && (
                    <pre
                      className="log-pre"
                      style={{
                        maxHeight: 140,
                        borderRadius: 'var(--r-sm)',
                        border: '1px solid var(--border-hairline)',
                        padding: '8px 10px',
                      }}
                    >
                      {job.logTail}
                    </pre>
                  )}
                </div>
              );
            })
          )}
        </div>

        <div className="slide-drawer-footer">
          <span className="muted tnum" style={{ fontSize: 'var(--text-xs)' }}>
            共记录 {allJobs.length} 条任务（{activeJobs.length} 条活动）
          </span>
          <button type="button" className="btn btn-sm" onClick={() => setJobsDrawerOpen(false)}>
            关闭
          </button>
        </div>
      </aside>
    </div>
  );
};

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  Edit3,
  Lock,
  Play,
  Plus,
  RefreshCw,
  Rocket,
  Search,
  Sliders,
  Square,
  Star,
  Terminal,
  Trash2,
  Upload,
  X,
  Zap,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  DetectedDraftModelInfo,
  JobRow,
  LocalModelEntry,
  ProfileExportBundle,
  ProfileRecord,
  RemoteModelItem,
  ResolvedModelRoots,
  RtConfig,
} from '../api/types';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { RtParamDrawer } from '../components/RtParamDrawer';
import { StageStepper } from '../components/StageStepper';
import { useApp } from '../state/AppContext';
import {
  formatSeconds,
  isTransitionActive,
  loadSourceLabel,
} from '../state/useStopwatch';

import '../styles/drawer-b8.css';

const BUILTIN_ORDER = [
  'qwen4-35b-a3b-long',
  'qwen4-35b-a3b-multi',
  'qwen38-27b-long',
  'qwen38-27b-multi',
  'muse-glimmer-1.5-30b-long',
  'muse-glimmer-1.5-30b-multi',
  'qwen4-long',
  'qwen4-multi',
  'qwen38-long',
  'qwen38-multi',
  'muse-long',
  'muse-multi',
];

const ARCH_LABELS: Record<string, string> = {
  qwen4: 'Qwen4',
  qwen38: 'Qwen3.8',
  muse_glimmer: 'Muse Glimmer',
};

const QUANT_LABELS: Record<string, string> = {
  nvfp4: 'NVFP4',
  fp8: 'FP8',
  fp16: 'FP16',
};

const PRESET_BADGE_LABELS: Record<string, string> = {
  '4xt10-peak': '4 卡长上下文',
  '2xt10': '2 卡 TP2',
  '4xt10-dp2tp2': '4 卡多并发平衡',
  '8xt10-tp8': '8 卡 TP8',
  '8xt10-dp2tp4': '8 卡 DP2×TP4',
  '24g': '24G 显存',
  '11g': '低显存省流 (11G)',
};

const JOB_STATE_LABELS: Record<string, string> = {
  queued: '排队中',
  running: '进行中',
  downloading: '下载中',
  complete: '已完成',
  completed: '已完成',
  failed: '失败',
  cancelled: '已取消',
};

function fmtArchLabel(arch: string): string {
  return ARCH_LABELS[arch] || arch;
}

function fmtQuantLabel(quant: string): string {
  return QUANT_LABELS[quant] || quant;
}

function fmtPresetBadge(preset: string): string {
  return PRESET_BADGE_LABELS[preset] || preset;
}

function cleanLoadModeTitle(src: string | undefined | null): string {
  const norm = (src || '').trim().toLowerCase();
  if (norm.includes('pack')) {
    return '权重缓存快速加载';
  }
  if (norm.includes('safetensor') || norm === 'cold') {
    return '原始权重冷启动 (Safetensors)';
  }
  const fallback = loadSourceLabel(src);
  if (fallback.toLowerCase().includes('pack')) {
    return '权重缓存快速加载';
  }
  return fallback;
}

function builtinRank(id: string): number {
  const idx = BUILTIN_ORDER.indexOf(id);
  return idx === -1 ? BUILTIN_ORDER.length : idx;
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

function isVisionModel(m: LocalModelEntry): boolean {
  const s = `${m.name} ${m.modelType || ''} ${m.path}`.toLowerCase();
  return /vl|vision|qwen3\.5|qwen3\.8|qwen4|muse|glimmer|multimodal|omni/.test(s);
}

export type PrecisionMode = 'fp16_quality' | 'int8_speed' | 'custom';
export type SelectablePrecisionMode = 'fp16_quality' | 'int8_speed';

export function isMuseArch(arch: string | undefined | null): boolean {
  return arch === 'muse_glimmer';
}

export function inferPrecisionMode(
  cfg: RtConfig | Partial<RtConfig> | null | undefined,
): PrecisionMode {
  if (!cfg || isMuseArch(cfg.arch)) return 'fp16_quality';
  const rawDense = typeof cfg.dense_quant === 'string' ? cfg.dense_quant.trim().toLowerCase() : '';
  const rawLmHead =
    typeof cfg.lm_head_quant === 'string' ? cfg.lm_head_quant.trim().toLowerCase() : '';
  const rawAr =
    typeof cfg.prefill_ar_dtype === 'string' ? cfg.prefill_ar_dtype.trim().toLowerCase() : '';
  const rawIdx =
    typeof cfg.qsa_indexer_dtype === 'string' ? cfg.qsa_indexer_dtype.trim().toLowerCase() : '';
  const rawAccum =
    typeof cfg.moe_prefill_accum === 'string' ? cfg.moe_prefill_accum.trim().toLowerCase() : '';
  if (!rawDense && !rawLmHead && !rawAr && !rawIdx) {
    const rawMode = (cfg as unknown as Record<string, unknown>).precision_mode;
    if (rawMode === 'fp16_quality' || rawMode === 'int8_speed' || rawMode === 'custom') {
      return rawMode;
    }
  }
  const dense = rawDense || 'fp16';
  const lmHead = rawLmHead || 'fp16';
  const ar = rawAr || 'fp16';
  const idx = rawIdx || 'fp16';
  const accum = rawAccum || 'auto';
  const isQwen38 = cfg.arch === 'qwen38';
  const isFp8 = String(cfg.quant || '').toLowerCase() === 'fp8';

  if (isQwen38) {
    if (dense === 'fp16' && lmHead === 'fp16' && ar === 'fp16') return 'fp16_quality';
    if (dense === 'int8-group128' && lmHead === 'w8a16' && ar === 'int8') return 'int8_speed';
    return 'custom';
  }
  if (
    dense === 'fp16' &&
    lmHead === 'fp16' &&
    ar === 'fp16' &&
    idx === 'fp16' &&
    (accum === 'auto' || accum === 'fp32')
  ) {
    return 'fp16_quality';
  }
  if (
    dense === 'int8-group128' &&
    lmHead === 'w8a16' &&
    ar === 'int8' &&
    idx === 'int8' &&
    (accum === 'auto' ||
      (isFp8 && accum === 'fp16_prescaled') ||
      (!isFp8 && accum === 'fp32'))
  ) {
    return 'int8_speed';
  }
  return 'custom';
}

function fmtPrecisionLabel(mode: PrecisionMode): string {
  if (mode === 'int8_speed') return '极速 INT8';
  if (mode === 'fp16_quality') return '原生精度';
  return '自定义精度';
}

function buildPrecisionRtConfig(base: RtConfig, target: SelectablePrecisionMode): RtConfig {
  const isQwen4 = base.arch === 'qwen4';
  const dense_quant = target === 'int8_speed' ? 'int8-group128' : 'fp16';
  const lm_head_quant = target === 'int8_speed' ? 'w8a16' : 'fp16';
  const prefill_ar_dtype = target === 'int8_speed' ? 'int8' : 'fp16';
  const qsa_indexer_dtype = isQwen4 && target === 'int8_speed' ? 'int8' : 'fp16';
  const moe_prefill_accum = isQwen4 ? 'auto' : 'fp32';
  const next = {
    ...base,
    precision_mode: target,
    dense_quant,
    lm_head_quant,
    prefill_ar_dtype,
    qsa_indexer_dtype,
    moe_prefill_accum,
  };
  return next as RtConfig;
}

const INT8_SPEED_TOGGLE_TOOLTIP =
  '默认关闭（保持模型原生无损精度，如原生 FP8 / NVFP4）；点击开启全量 SM75 极速 INT8（稠密/HC IMMA + 输出头 W8A16 + INT8 预填通信 + Qwen4 INT8 稀疏索引与 FP8 MoE 预缩放），再次点击已激活按钮可关闭并恢复原生精度；INT8 与原生缓存独立共存（运行中切换需重载生效）';
const MUSE_LOCKED_TOOLTIP = 'Muse-Glimmer 全层原生 NVFP4 权重，无需 INT8 量化加速';
const MUSE_MTP_DISABLED_TOOLTIP = 'Muse-Glimmer 仅支持 DFlash2 投机解码（无原生 MTP 头）';
const DFLASH2_TOGGLE_TOOLTIP =
  'DFlash2 外部草稿模型加速（默认 7 步，严格无损验证）；再次点击已激活按钮可关闭投机解码';
const MTP_TOGGLE_TOOLTIP =
  '原生多词元预测头加速（默认 4 步，无需外部草稿模型，严格无损验证）；再次点击已激活按钮可关闭投机解码';

export type QuickSpecTarget = 'dflash2' | 'mtp' | 'off';

function fmtQuickSpecDesc(method: string, steps: number): string {
  if (method === 'dflash2') return `DFlash2 (${steps || 7}步)`;
  if (method === 'mtp') return `MTP (${steps || 4}步)`;
  if (method === 'dspark') return `DSpark (${steps || 7}步)`;
  return '关闭投机解码';
}

function isSpecMismatch(cfg: RtConfig, runningCfg: RtConfig | null): boolean {
  if (!runningCfg) return false;
  if (cfg.spec_method !== runningCfg.spec_method) return true;
  if (cfg.spec_method !== 'off') {
    if (cfg.num_speculative_tokens !== runningCfg.num_speculative_tokens) return true;
    if (
      (cfg.spec_method === 'dflash2' || cfg.spec_method === 'dspark') &&
      cfg.draft_model.trim() !== runningCfg.draft_model.trim()
    ) {
      return true;
    }
  }
  return false;
}

const ModelsView: React.FC = () => {
  const {
    isAdmin,
    version,
    modelsTab,
    setModelsTab,
    setRoute,
    setSettingsTab,
    runtime,
    lastJobUpdate,
    refreshRuntime,
    refreshJobs,
    setJobsDrawerOpen,
    toast,
  } = useApp();

  const [profiles, setProfiles] = useState<ProfileRecord[]>([]);
  const [defaultProfileId, setDefaultProfileId] = useState<string>('');
  const [resolvedRoots, setResolvedRoots] = useState<ResolvedModelRoots | null>(null);
  const [modelRoot, setModelRoot] = useState<string>('');
  const [localModels, setLocalModels] = useState<LocalModelEntry[]>([]);
  const [detectedDraftsByArch, setDetectedDraftsByArch] = useState<
    Record<string, DetectedDraftModelInfo[]>
  >({});
  const [jobs, setJobs] = useState<JobRow[]>([]);

  const [editingProfile, setEditingProfile] = useState<ProfileRecord | null>(null);
  const [drawerFocusKey, setDrawerFocusKey] = useState<string | null>(null);
  const [drawerInitialSpec, setDrawerInitialSpec] = useState<'dflash2' | null>(null);
  const [busyId, setBusyId] = useState<string>('');
  const specStepMemoryRef = useRef<Record<string, { dflash2?: number; mtp?: number }>>({});
  const [quickConfirmTarget, setQuickConfirmTarget] = useState<
    | {
        kind: 'precision';
        profile: ProfileRecord;
        targetMode: SelectablePrecisionMode;
      }
    | {
        kind: 'spec';
        profile: ProfileRecord;
        nextRtConfig: RtConfig;
        targetSpec: QuickSpecTarget;
        autoLinkedDraftName?: string | null;
      }
    | null
  >(null);
  const [precisionConfirmBusy, setPrecisionConfirmBusy] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<{
    kind: 'profile' | 'model';
    id: string;
    name: string;
  } | null>(null);
  const [renameTarget, setRenameTarget] = useState<{ profile: ProfileRecord; name: string } | null>(null);
  const [launchModelTarget, setLaunchModelTarget] = useState<LocalModelEntry | null>(null);
  const [launchTemplateId, setLaunchTemplateId] = useState<string>('');

  // Register local path
  const [regPath, setRegPath] = useState('');
  const [regName, setRegName] = useState('');

  // Remote search with real pagination
  const [provider, setProvider] = useState<'huggingface' | 'modelscope'>('modelscope');
  const providerHydratedRef = useRef(false);
  const [query, setQuery] = useState('');
  const [activeQuery, setActiveQuery] = useState('');
  const [page, setPage] = useState(1);
  const [hasMore, setHasMore] = useState(false);
  const [totalHits, setTotalHits] = useState<number | null>(null);
  const [searching, setSearching] = useState(false);
  const [results, setResults] = useState<RemoteModelItem[]>([]);

  const importInputRef = useRef<HTMLInputElement>(null);

  const transition = runtime?.transition ?? null;
  const active = isTransitionActive(runtime?.phase, Boolean(transition));

  const loadProfiles = useCallback(async () => {
    if (!isAdmin) return;
    try {
      const [pr, st, sch] = await Promise.allSettled([
        api.listProfiles(),
        api.getSettings(),
        api.getRtSchema(),
      ]);
      if (pr.status === 'fulfilled') setProfiles(pr.value.profiles || []);
      if (sch.status === 'fulfilled' && sch.value?.detectedDraftModelsByArch) {
        setDetectedDraftsByArch(sch.value.detectedDraftModelsByArch);
      }
      if (st.status === 'fulfilled') {
        setDefaultProfileId(st.value.defaultProfile || '');
        setResolvedRoots(st.value.resolvedRoots || null);
        setModelRoot(st.value.modelRoot || '');
        if (!providerHydratedRef.current) {
          providerHydratedRef.current = true;
          const src = st.value.source;
          setProvider(src === 'huggingface' || src === 'modelscope' ? src : 'modelscope');
        }
      }
    } catch (err) {
      toast(err instanceof Error ? err.message : '读取运行配置失败', 'error');
    }
  }, [isAdmin, toast]);

  const loadLocal = useCallback(async () => {
    if (!isAdmin) return;
    try {
      const [m, j] = await Promise.all([api.listModels(), api.listJobs()]);
      setLocalModels(m.models || []);
      setJobs(j.jobs || []);
    } catch (err) {
      toast(err instanceof Error ? err.message : '读取本地模型失败', 'error');
    }
  }, [isAdmin, toast]);

  useEffect(() => {
    void loadProfiles();
  }, [loadProfiles]);

  useEffect(() => {
    if (modelsTab === 'local' || modelsTab === 'search') {
      void loadLocal();
    }
  }, [modelsTab, loadLocal, lastJobUpdate]);

  const handleApply = async (id: string, isReload = false) => {
    setBusyId(id);
    try {
      await api.applyProfile(id, { async: true });
      toast(isReload ? '已下发重载生效指令' : '已下发切换并启动指令', 'ok');
      void refreshRuntime();
    } catch (err) {
      toast(err instanceof Error ? err.message : isReload ? '重载失败' : '启动失败', 'error');
    } finally {
      setBusyId('');
    }
  };

  const persistProfileRtConfig = useCallback(
    async (p: ProfileRecord, nextRtConfig: RtConfig) => {
      const res = await api.upsertProfile({
        id: p.id,
        name: p.name,
        isPersonal: p.isPersonal,
        rtConfig: nextRtConfig,
      });
      if (Array.isArray(res?.profiles)) {
        setProfiles(res.profiles);
      } else if (res?.profile) {
        setProfiles((prev) => prev.map((item) => (item.id === p.id ? res.profile : item)));
      } else {
        setProfiles((prev) =>
          prev.map((item) => (item.id === p.id ? { ...item, rtConfig: nextRtConfig } : item)),
        );
      }
      return nextRtConfig;
    },
    [],
  );

  const persistProfilePrecision = useCallback(
    async (p: ProfileRecord, target: SelectablePrecisionMode) => {
      const nextRtConfig = buildPrecisionRtConfig(p.rtConfig, target);
      return persistProfileRtConfig(p, nextRtConfig);
    },
    [persistProfileRtConfig],
  );

  const handleInt8SpeedToggle = async (p: ProfileRecord, isRunning: boolean) => {
    if (isMuseArch(p.rtConfig.arch)) return;
    if (busyId === p.id || active) return;
    const target: SelectablePrecisionMode =
      inferPrecisionMode(p.rtConfig) === 'int8_speed' ? 'fp16_quality' : 'int8_speed';

    if (isRunning) {
      setQuickConfirmTarget({ kind: 'precision', profile: p, targetMode: target });
      return;
    }

    setBusyId(p.id);
    try {
      await persistProfilePrecision(p, target);
      if (target === 'int8_speed') {
        toast(`已开启「${p.name}」极速 INT8（启动后生效）`, 'ok');
      } else {
        toast(`已关闭「${p.name}」极速 INT8，恢复原生精度（启动后生效）`, 'ok');
      }
    } catch (err) {
      toast(err instanceof Error ? err.message : '切换极速 INT8 失败', 'error');
    } finally {
      setBusyId('');
    }
  };

  const handleSpecQuickToggle = async (
    p: ProfileRecord,
    clicked: 'dflash2' | 'mtp',
    isRunning: boolean,
  ) => {
    const cfg = p.rtConfig;
    if (isMuseArch(cfg.arch) && clicked === 'mtp') return;
    if (busyId === p.id || active) return;

    const current = cfg.spec_method;
    // Clicking the currently active option turns BOTH OFF; clicking the other switches mutually exclusively.
    const target: QuickSpecTarget = current === clicked ? 'off' : clicked;
    const mem = specStepMemoryRef.current[p.id] ?? {};
    if (current === 'dflash2' && cfg.num_speculative_tokens > 0) {
      mem.dflash2 = cfg.num_speculative_tokens;
    } else if (current === 'mtp' && cfg.num_speculative_tokens > 0) {
      mem.mtp = cfg.num_speculative_tokens;
    }
    specStepMemoryRef.current[p.id] = mem;

    let draftModel = cfg.draft_model || '';
    let autoLinkedDraftName: string | null = null;

    if (target === 'dflash2' && !draftModel.trim()) {
      const archKey = isMuseArch(cfg.arch) ? 'muse_glimmer' : cfg.arch;
      const detected = detectedDraftsByArch[archKey] || [];
      if (detected.length === 1) {
        draftModel = detected[0].path;
        autoLinkedDraftName = detected[0].name;
      } else {
        // Fail closed: never save/launch DFlash2 without a valid draft_model directory.
        toast(
          detected.length > 1
            ? '检测到多个可用 DFlash2 草稿模型，请在调参抽屉中选择草稿模型目录'
            : '未检测到本地 DFlash2 草稿模型，请在调参抽屉指定草稿目录或改用 MTP',
          'warn',
        );
        setDrawerFocusKey('draft_model');
        setDrawerInitialSpec('dflash2');
        setEditingProfile(p);
        return;
      }
    }

    let nextSteps = cfg.num_speculative_tokens;
    if (target === 'dflash2') {
      nextSteps = mem.dflash2 ?? (current === 'mtp' && cfg.num_speculative_tokens === 4 ? 7 : cfg.num_speculative_tokens || 7);
    } else if (target === 'mtp') {
      nextSteps = mem.mtp ?? (current === 'dflash2' && cfg.num_speculative_tokens === 7 ? 4 : cfg.num_speculative_tokens || 4);
    }

    // Strictly preserve `draft_model` and user step count across off/on toggles!
    const nextRtConfig: RtConfig = {
      ...cfg,
      spec_method: target,
      draft_model: draftModel,
      num_speculative_tokens: nextSteps,
    };

    if (isRunning) {
      setQuickConfirmTarget({
        kind: 'spec',
        profile: p,
        nextRtConfig,
        targetSpec: target,
        autoLinkedDraftName,
      });
      return;
    }

    setBusyId(p.id);
    try {
      await persistProfileRtConfig(p, nextRtConfig);
      const desc = fmtQuickSpecDesc(target, nextSteps);
      const autoNote = autoLinkedDraftName ? `（已自动关联草稿：${autoLinkedDraftName}）` : '';
      toast(`已切换「${p.name}」投机解码为 ${desc}${autoNote}（启动后生效）`, 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '切换投机解码模式失败', 'error');
    } finally {
      setBusyId('');
    }
  };

  const handleConfirmRunningQuickToggle = async (reloadNow: boolean) => {
    if (!quickConfirmTarget) return;
    const p = quickConfirmTarget.profile;
    setPrecisionConfirmBusy(true);
    setBusyId(p.id);
    try {
      if (quickConfirmTarget.kind === 'precision') {
        const target = quickConfirmTarget.targetMode;
        await persistProfilePrecision(p, target);
        if (reloadNow) {
          await api.applyProfile(p.id, { async: true });
          setQuickConfirmTarget(null);
          toast(
            target === 'int8_speed'
              ? `已开启「${p.name}」极速 INT8 并开始热重载`
              : `已关闭「${p.name}」极速 INT8（恢复原生精度）并开始热重载`,
            'ok',
          );
          void refreshRuntime();
        } else {
          setQuickConfirmTarget(null);
          toast(
            target === 'int8_speed'
              ? `已保存「${p.name}」极速 INT8（待重载生效）`
              : `已保存「${p.name}」原生精度（待重载生效）`,
            'ok',
          );
        }
      } else {
        const { nextRtConfig, targetSpec, autoLinkedDraftName } = quickConfirmTarget;
        await persistProfileRtConfig(p, nextRtConfig);
        const desc = fmtQuickSpecDesc(targetSpec, nextRtConfig.num_speculative_tokens);
        const autoNote = autoLinkedDraftName ? `（已自动关联草稿：${autoLinkedDraftName}）` : '';
        if (reloadNow) {
          await api.applyProfile(p.id, { async: true });
          setQuickConfirmTarget(null);
          toast(`已保存「${p.name}」投机解码为 ${desc}${autoNote}并开始热重载`, 'ok');
          void refreshRuntime();
        } else {
          setQuickConfirmTarget(null);
          toast(`已保存「${p.name}」投机解码为 ${desc}${autoNote}（待重载生效）`, 'ok');
        }
      }
    } catch (err) {
      toast(err instanceof Error ? err.message : reloadNow ? '保存并重载失败' : '保存配置失败', 'error');
    } finally {
      setPrecisionConfirmBusy(false);
      setBusyId('');
    }
  };

  useEffect(() => {
    if (!quickConfirmTarget) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !precisionConfirmBusy) {
        setQuickConfirmTarget(null);
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [quickConfirmTarget, precisionConfirmBusy]);

  const handleStop = async (id: string) => {
    setBusyId(id);
    try {
      await api.stopProfile(id);
      toast('已停止模型', 'ok');
      void refreshRuntime();
    } catch (err) {
      toast(err instanceof Error ? err.message : '停止失败', 'error');
    } finally {
      setBusyId('');
    }
  };

  const handleSetDefault = async (p: ProfileRecord) => {
    try {
      const res = await api.setDefaultProfile(p.id, 'engine');
      setDefaultProfileId(res.defaultProfile);
      toast(`已将「${p.name}」设为开机默认`, 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '设置开机默认失败', 'error');
    }
  };

  const handleCloneProfile = (base: ProfileRecord) => {
    setEditingProfile({
      ...base,
      id: `custom-${Date.now().toString(36)}`,
      name: `${base.name} 副本`,
      isBuiltin: false,
      isPersonal: true,
      rtConfig: structuredClone(base.rtConfig),
    });
  };

  const handleNewTemplate = () => {
    const base = profiles.find((p) => p.isBuiltin) || profiles[0];
    if (!base) {
      toast('暂无基础模板可复制', 'warn');
      return;
    }
    setEditingProfile({
      ...base,
      id: `tpl-${Date.now().toString(36)}`,
      name: '新建运行模板',
      isBuiltin: false,
      isPersonal: true,
      rtConfig: structuredClone(base.rtConfig),
    });
  };

  const handleRenameConfirm = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!renameTarget || !renameTarget.name.trim()) return;
    try {
      const res = await api.upsertProfile({
        id: renameTarget.profile.id,
        name: renameTarget.name.trim(),
        isPersonal: renameTarget.profile.isPersonal,
        rtConfig: renameTarget.profile.rtConfig,
      });
      setProfiles(res.profiles);
      setRenameTarget(null);
      toast('已重命名模板', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '重命名失败', 'error');
    }
  };

  const handleExportOne = async (p: ProfileRecord) => {
    try {
      const bundle = await api.exportProfile(p.id);
      downloadJson(`sm75-profile-${p.id}.json`, bundle);
      toast(`已导出 ${p.name}`, 'ok');
    } catch {
      downloadJson(`sm75-profile-${p.id}.json`, { schemaVersion: version || 'v0.2.2', profiles: [p] });
      toast(`已本地导出 ${p.name}`, 'ok');
    }
  };

  const handleExportAll = async () => {
    try {
      const bundle = await api.exportProfilesAll();
      downloadJson(`sm75-profiles-all-${new Date().toISOString().slice(0, 10)}.json`, bundle);
      toast('已导出全部配置模板', 'ok');
    } catch {
      downloadJson(`sm75-profiles-all-${new Date().toISOString().slice(0, 10)}.json`, {
        schemaVersion: version || 'v0.2.2',
        profiles,
      });
      toast('已本地导出全部配置模板', 'ok');
    }
  };

  const handleImportFile = async (file: File | null) => {
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as ProfileExportBundle | ProfileRecord;
      const list = Array.isArray((parsed as ProfileExportBundle).profiles)
        ? (parsed as ProfileExportBundle).profiles
        : [parsed as ProfileRecord];
      const valid = list.filter((x) => x && x.rtConfig);
      if (valid.length === 0) {
        toast('JSON 中未找到有效的 rtConfig 模板', 'error');
        return;
      }
      const res = await api.importProfile({ profiles: valid, overwrite: false });
      setProfiles(res.profiles);
      toast(`已导入 ${res.imported} 个模板`, 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '导入 JSON 失败', 'error');
    } finally {
      if (importInputRef.current) importInputRef.current.value = '';
    }
  };

  const handleRegisterLocal = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!regPath.trim()) return;
    try {
      await api.registerModel(regPath.trim(), regName.trim() || undefined);
      setRegPath('');
      setRegName('');
      toast('已登记本地模型目录', 'ok');
      void loadLocal();
    } catch (err) {
      toast(err instanceof Error ? err.message : '登记失败', 'error');
    }
  };

  const handleOpenLaunchForModel = (m: LocalModelEntry) => {
    setLaunchModelTarget(m);
    const preferred =
      profiles.find((p) => m.modelType && p.rtConfig.arch && m.modelType.toLowerCase().includes(p.rtConfig.arch)) ||
      profiles.find((p) => p.isBuiltin) ||
      profiles[0];
    setLaunchTemplateId(preferred?.id || '');
  };

  const handleLaunchFromModel = async (openDrawerOnly: boolean) => {
    if (!launchModelTarget) return;
    const base = profiles.find((p) => p.id === launchTemplateId) || profiles[0];
    if (!base) {
      toast('请先选择基础模板', 'warn');
      return;
    }
    const slug = launchModelTarget.name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-|-$/g, '')
      .slice(0, 28);
    const nextCfg = structuredClone(base.rtConfig);
    nextCfg.model_path = launchModelTarget.path;
    nextCfg.served_model_name = launchModelTarget.name;
    const nextProf: ProfileRecord = {
      ...base,
      id: `local-${slug || 'model'}-${Date.now().toString(36).slice(-4)}`,
      name: `${launchModelTarget.name} (${base.rtConfig.tp}×GPU)`,
      isBuiltin: false,
      isPersonal: true,
      rtConfig: nextCfg,
    };
    setLaunchModelTarget(null);
    if (openDrawerOnly) {
      setEditingProfile(nextProf);
      return;
    }
    try {
      const saved = await api.upsertProfile({
        id: nextProf.id,
        name: nextProf.name,
        isPersonal: true,
        rtConfig: nextProf.rtConfig,
      });
      setProfiles(saved.profiles);
      setModelsTab('configs');
      await api.applyProfile(saved.profile.id, { async: true });
      toast(`已基于模板创建并启动 ${saved.profile.name}`, 'ok');
      void refreshRuntime();
    } catch (err) {
      toast(err instanceof Error ? err.message : '一键启动失败', 'error');
    }
  };

  const runSearch = async (targetQuery: string, targetPage: number, targetProvider = provider) => {
    const q = targetQuery.trim();
    if (!q) return;
    setSearching(true);
    try {
      const res = await api.searchModels(targetProvider, q, targetPage, 20);
      setResults(res.items || []);
      setActiveQuery(q);
      setPage(res.page || targetPage);
      setHasMore(Boolean(res.more));
      setTotalHits(typeof res.total === 'number' ? res.total : null);
    } catch (err) {
      toast(err instanceof Error ? err.message : '搜索失败', 'error');
    } finally {
      setSearching(false);
    }
  };

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void runSearch(query, 1, provider);
  };

  const handleDownload = async (repo: string) => {
    try {
      await api.downloadModel(repo, provider);
      toast(`已加入后台下载任务：${repo}`, 'ok');
      void loadLocal();
      void refreshJobs();
      setJobsDrawerOpen(true);
    } catch (err) {
      toast(err instanceof Error ? err.message : '创建下载任务失败', 'error');
    }
  };

  const handleConfirmDelete = async (checked?: boolean) => {
    if (!deleteTarget) return;
    try {
      if (deleteTarget.kind === 'profile') {
        await api.deleteProfile(deleteTarget.id);
        toast('已删除模板', 'ok');
        void loadProfiles();
      } else {
        const removeFiles = Boolean(checked);
        await api.deleteModel(deleteTarget.id, removeFiles);
        toast(removeFiles ? '已移除模型并删除磁盘文件' : '已移除模型登记', 'ok');
        void loadLocal();
      }
    } catch (err) {
      toast(err instanceof Error ? err.message : '删除失败', 'error');
    } finally {
      setDeleteTarget(null);
    }
  };

  // Deterministic builtin display order: qwen4-long, qwen4-multi, qwen38-long, qwen38-multi, muse-long, muse-multi, then others
  const builtinProfiles = useMemo(
    () =>
      profiles
        .filter((p) => p.isBuiltin)
        .slice()
        .sort((a, b) => {
          const ra = builtinRank(a.id);
          const rb = builtinRank(b.id);
          if (ra !== rb) return ra - rb;
          return a.id.localeCompare(b.id);
        }),
    [profiles],
  );
  const customProfiles = useMemo(
    () =>
      profiles
        .filter((p) => !p.isBuiltin)
        .slice()
        .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0) || a.name.localeCompare(b.name)),
    [profiles],
  );
  const summary = runtime?.lastLoadSummary ?? null;
  const destRootBase = useMemo(() => {
    const raw =
      provider === 'modelscope'
        ? resolvedRoots?.modelscopeModelsDir || modelRoot
        : resolvedRoots?.huggingfaceModelsDir || modelRoot;
    return (raw || '').replace(/\/+$/, '');
  }, [provider, resolvedRoots, modelRoot]);

  if (!isAdmin) {
    return (
      <div>
        <div className="runtime-bar" data-testid="models-runtime-bar">
          <div className="runtime-bar-main">
            <span
              className={`status-dot ${active ? 'loading' : runtime?.phase === 'ready' ? 'ready' : runtime?.phase === 'failed' ? 'failed' : ''}`}
            />
            {active ? (
              <StageStepper transition={transition} phase={runtime?.phase || ''} />
            ) : (
              <>
                <strong className="ellipsis runtime-bar-model-name">
                  {runtime?.servedModelName || '未运行模型'}
                </strong>
                {runtime?.maxModelLen && (
                  <span className="chip mono tnum">ctx {runtime.maxModelLen.toLocaleString()}</span>
                )}
              </>
            )}
          </div>
          {summary && summary.total_load_ms > 0 && !active && (
            <div className="runtime-bar-actions">
              <span
                className="chip muted tnum"
                title={`上次加载耗时 ${formatSeconds(summary.total_load_ms)} · ${cleanLoadModeTitle(summary.load_source)}`}
              >
                上次加载 {formatSeconds(summary.total_load_ms)}
              </span>
            </div>
          )}
        </div>
        <div className="empty-state">当前账号为只读成员，联系管理员可切换或调优模型运行配置。</div>
      </div>
    );
  }

  const renderCard = (p: ProfileRecord, isCustom: boolean) => {
    const isRunning = runtime?.profile === p.id && runtime?.phase === 'ready';
    const isLoadingThis =
      active && (transition?.toProfileId === p.id || (!transition && runtime?.profile === p.id));
    const isDefault = defaultProfileId === p.id;
    const cfg = p.rtConfig;

    const topoText = [
      `TP${cfg.tp}`,
      cfg.dp > 1 ? `DP${cfg.dp}` : null,
      cfg.arch === 'qwen4' && cfg.ep > 0 ? `EP${cfg.ep}` : null,
      cfg.dcp > 1 ? `DCP${cfg.dcp}` : null,
    ]
      .filter(Boolean)
      .join('·');
    const ctxText = cfg.max_model_len > 0 ? `${Math.round(cfg.max_model_len / 1024)}k` : 'auto';
    const l2Tag =
      cfg.kv_offload_mode === 'auto'
        ? '+L2自动'
        : cfg.kv_offload_mode === 'off'
          ? ''
          : cfg.kv_cpu_offload_gb > 0
            ? `+${cfg.kv_cpu_offload_gb}G`
            : '';
    const kvText = `KV ${cfg.kv_cache_dtype.toUpperCase()}${l2Tag} · ${ctxText}`;
    const isMuse = isMuseArch(cfg.arch);
    const precisionMode = inferPrecisionMode(cfg);
    const isInt8Speed = precisionMode === 'int8_speed';
    const runningCfg = runtime?.runningProfile?.rtConfig ?? null;
    const runningPrecisionMismatch =
      !isMuse &&
      isRunning &&
      Boolean(runningCfg) &&
      precisionMode !== inferPrecisionMode(runningCfg);
    const runningSpecMismatch = isRunning && isSpecMismatch(cfg, runningCfg);
    const runningPendingReload = runningPrecisionMismatch || runningSpecMismatch;
    const precisionDisabled = busyId === p.id || active;
    const dflashActive = cfg.spec_method === 'dflash2';
    const mtpActive = cfg.spec_method === 'mtp';
    const dflashSteps = cfg.num_speculative_tokens || 7;
    const mtpSteps = cfg.num_speculative_tokens || 4;
    const reloadSummaryParts: string[] = [];
    if (runningPrecisionMismatch) reloadSummaryParts.push(`精度：${fmtPrecisionLabel(precisionMode)}`);
    if (runningSpecMismatch) {
      reloadSummaryParts.push(
        `投机：${fmtQuickSpecDesc(cfg.spec_method, cfg.num_speculative_tokens)}`,
      );
    }

    return (
      <div
        key={p.id}
        className={`model-card${isRunning ? ' running' : ''}`}
        data-testid={`preset-row-${p.id}`}
      >
        <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8 }}>
          <div style={{ minWidth: 0 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
              <strong style={{ fontSize: 'var(--text-md)' }} className="ellipsis">
                {p.name}
              </strong>
              {isRunning && <span className="chip chip-ok">运行中</span>}
              {isLoadingThis && <span className="chip chip-accent">加载中</span>}
            </div>
            <div className="mono muted" style={{ fontSize: 'var(--text-xs)', marginTop: 2 }}>
              {cfg.served_model_name || p.id}
            </div>
          </div>

          <button
            type="button"
            className="btn btn-ghost btn-icon xs"
            style={{
              width: 28,
              height: 28,
              color: isDefault ? 'var(--brand-gold)' : 'var(--text-muted)',
            }}
            onClick={() => void handleSetDefault(p)}
            title={isDefault ? '当前开机默认' : '设为开机默认'}
            aria-label={isDefault ? '当前开机默认' : '设为开机默认'}
          >
            <Star size={15} fill={isDefault ? 'currentColor' : 'none'} />
          </button>
        </div>

        {/* Concise summary chips (spec status lives in dedicated interactive row below) */}
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          <span className="chip" title={`${cfg.arch} · ${cfg.quant}`}>
            {fmtArchLabel(cfg.arch)} · {fmtQuantLabel(cfg.quant)}
          </span>
          <span className="chip mono tnum">{topoText}</span>
          <span className="chip mono tnum">{kvText}</span>
          {cfg.preset ? <span className="chip chip-info">{fmtPresetBadge(cfg.preset)}</span> : null}
        </div>

        {/* Compact 28px 1-Click Precision Mode Row (aligned horizontally across 2/3-col grids) */}
        <div className="precision-row" data-testid={`precision-row-${p.id}`}>
          <div className="precision-row-left">
            <span className="precision-label">精度</span>
            {runningPrecisionMismatch ? (
              <span
                className="precision-badge-reload"
                data-testid={`precision-reload-badge-${p.id}`}
                title={`当前运行引擎仍为「${fmtPrecisionLabel(inferPrecisionMode(runningCfg))}」，点击下方「重载生效」立即应用「${fmtPrecisionLabel(precisionMode)}」`}
              >
                待重载
              </span>
            ) : !isMuse && precisionMode === 'custom' ? (
              <span
                className="precision-badge-custom"
                data-testid={`precision-custom-badge-${p.id}`}
                title={`当前为自定义精度组合（稠密层 ${cfg.dense_quant} · 输出头 ${cfg.lm_head_quant}），点击右侧可一键切换标准预设`}
              >
                自定义
              </span>
            ) : null}
          </div>

          {isMuse ? (
            <span
              className="precision-lock-chip"
              data-precision-locked="true"
              data-testid={`precision-locked-${p.id}`}
              title={MUSE_LOCKED_TOOLTIP}
            >
              <Lock size={11} />
              原生 NVFP4
            </span>
          ) : (
            <div className="precision-seg" role="group" aria-label="极速 INT8 加速开关">
              <button
                type="button"
                className={`precision-seg-btn speed precision-toggle-btn${isInt8Speed ? ' active' : ''}`}
                data-precision-mode="int8_speed"
                data-testid={`precision-btn-${p.id}-int8_speed`}
                aria-pressed={isInt8Speed}
                disabled={precisionDisabled}
                title={INT8_SPEED_TOGGLE_TOOLTIP}
                onClick={() => void handleInt8SpeedToggle(p, isRunning)}
              >
                <Zap size={11} />
                {isInt8Speed ? '极速 INT8 · 开' : '极速 INT8'}
              </button>
            </div>
          )}
        </div>

        {/* Compact 28px Mutually-Exclusive [ DFlash2 | MTP ] Speculative Decoding Row */}
        <div className="spec-row" data-testid={`spec-row-${p.id}`}>
          <div className="precision-row-left">
            <span className="precision-label">投机</span>
            {runningSpecMismatch ? (
              <span
                className="precision-badge-reload"
                data-testid={`spec-reload-badge-${p.id}`}
                title={`当前运行引擎仍为「${fmtQuickSpecDesc(runningCfg?.spec_method || 'off', runningCfg?.num_speculative_tokens || 0)}」，点击下方「重载生效」立即应用`}
              >
                待重载
              </span>
            ) : cfg.spec_method === 'dspark' ? (
              <span
                className="precision-badge-custom"
                data-testid={`spec-dspark-badge-${p.id}`}
                title={`当前使用 DSpark (${cfg.num_speculative_tokens || 7}步)`}
              >
                DSpark
              </span>
            ) : null}
          </div>

          <div className="precision-seg" role="group" aria-label="投机解码快速切换">
            <button
              type="button"
              className={`precision-seg-btn spec-seg-btn${dflashActive ? ' active' : ''}`}
              data-spec-method="dflash2"
              data-testid={`spec-btn-${p.id}-dflash2`}
              aria-pressed={dflashActive}
              disabled={precisionDisabled}
              title={
                cfg.draft_model.trim()
                  ? `${DFLASH2_TOGGLE_TOOLTIP}\n草稿目录：${cfg.draft_model}`
                  : DFLASH2_TOGGLE_TOOLTIP
              }
              onClick={() => void handleSpecQuickToggle(p, 'dflash2', isRunning)}
            >
              {dflashActive ? `DFlash2 · ${dflashSteps}步` : 'DFlash2'}
            </button>
            <button
              type="button"
              className={`precision-seg-btn spec-seg-btn${mtpActive ? ' active' : ''}`}
              data-spec-method="mtp"
              data-testid={`spec-btn-${p.id}-mtp`}
              aria-pressed={mtpActive}
              disabled={precisionDisabled || isMuse}
              title={isMuse ? MUSE_MTP_DISABLED_TOOLTIP : MTP_TOGGLE_TOOLTIP}
              onClick={() => void handleSpecQuickToggle(p, 'mtp', isRunning)}
            >
              {mtpActive ? `MTP · ${mtpSteps}步` : 'MTP'}
            </button>
          </div>
        </div>

        {/* Actions */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 6,
            paddingTop: 6,
            borderTop: '1px solid var(--border-hairline)',
            flexWrap: 'wrap',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            {isRunning ? (
              <>
                <button
                  type="button"
                  className="btn btn-xs btn-danger"
                  disabled={busyId === p.id}
                  onClick={() => void handleStop(p.id)}
                >
                  <Square size={11} />
                  停止
                </button>
                {runningPendingReload && (
                  <button
                    type="button"
                    className="btn btn-xs precision-reload-btn"
                    data-testid={`reload-precision-btn-${p.id}`}
                    data-reload-profile={p.id}
                    disabled={busyId === p.id || active}
                    title={`重载推理引擎以应用已保存变更（${reloadSummaryParts.join('；')}）`}
                    onClick={() => void handleApply(p.id, true)}
                  >
                    <RefreshCw size={11} />
                    重载生效
                  </button>
                )}
              </>
            ) : (
              <button
                type="button"
                className="btn btn-xs btn-primary"
                disabled={busyId === p.id || active}
                onClick={() => void handleApply(p.id)}
              >
                <Play size={11} />
                切换并启动
              </button>
            )}
            <button
              type="button"
              className="btn btn-xs"
              data-testid={`tune-btn-${p.id}`}
              onClick={() => setEditingProfile(p)}
            >
              <Sliders size={12} />
              调参
            </button>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 2 }}>
            <button
              type="button"
              className="btn btn-ghost btn-icon xs"
              style={{ width: 26, height: 26 }}
              title="复制为新模板"
              onClick={() => handleCloneProfile(p)}
            >
              <Copy size={13} />
            </button>
            {isCustom && (
              <button
                type="button"
                className="btn btn-ghost btn-icon xs"
                style={{ width: 26, height: 26 }}
                title="重命名模板"
                onClick={() => setRenameTarget({ profile: p, name: p.name })}
              >
                <Edit3 size={13} />
              </button>
            )}
            <button
              type="button"
              className="btn btn-ghost btn-icon xs"
              style={{ width: 26, height: 26 }}
              title="导出 JSON"
              onClick={() => void handleExportOne(p)}
            >
              <Download size={13} />
            </button>
            {isCustom && (
              <button
                type="button"
                className="btn btn-ghost btn-icon xs"
                style={{ width: 26, height: 26, color: 'var(--danger)' }}
                disabled={isRunning}
                title="删除模板"
                onClick={() => setDeleteTarget({ kind: 'profile', id: p.id, name: p.name })}
              >
                <Trash2 size={13} />
              </button>
            )}
          </div>
        </div>
      </div>
    );
  };

  return (
    <div data-testid="models-view">
      {/* Single-Row Runtime Status & View Action Toolbar (StatusPill in topbar owns 切换中/加载中 text) */}
      <div className="runtime-bar" data-testid="models-runtime-bar">
        <div className="runtime-bar-main">
          <span
            className={`status-dot ${active ? 'loading' : runtime?.phase === 'ready' ? 'ready' : runtime?.phase === 'failed' ? 'failed' : ''}`}
          />
          {active ? (
            <StageStepper transition={transition} phase={runtime?.phase || ''} />
          ) : runtime?.phase === 'ready' ? (
            <>
              <strong className="ellipsis runtime-bar-model-name">
                {runtime.servedModelName || runtime.runningProfile?.name}
              </strong>
              {runtime.maxModelLen && (
                <span className="chip mono tnum">上下文 {runtime.maxModelLen.toLocaleString()}</span>
              )}
              {runtime.kvPoolTokens && (
                <span className="chip mono tnum">KV 池 {Math.round(runtime.kvPoolTokens / 1024)}k</span>
              )}
            </>
          ) : runtime?.phase === 'failed' ? (
            <strong style={{ fontSize: 'var(--text-sm)', color: 'var(--danger)' }}>
              引擎启动失败
              {runtime.failedProfileName ? ` · ${runtime.failedProfileName}` : ''}
            </strong>
          ) : (
            <span className="secondary" style={{ fontSize: 'var(--text-sm)' }}>
              未运行推理引擎
            </span>
          )}
          {!active && summary && summary.total_load_ms > 0 && (
            <span
              className="chip muted tnum"
              title={`上次加载耗时 ${formatSeconds(summary.total_load_ms)} · ${cleanLoadModeTitle(summary.load_source)}`}
            >
              上次加载 {formatSeconds(summary.total_load_ms)}
            </span>
          )}
        </div>

        <div className="runtime-bar-actions">
          {!active && runtime?.phase === 'ready' && runtime.profile && (
            <button
              type="button"
              className="btn btn-xs btn-danger"
              onClick={() => void handleStop(runtime.profile!)}
            >
              <Square size={11} />
              停止当前
            </button>
          )}
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => {
              void refreshRuntime();
              if (modelsTab === 'configs') void loadProfiles();
              else void loadLocal();
            }}
          >
            <RefreshCw size={12} />
            刷新
          </button>
          {modelsTab === 'configs' && (
            <button type="button" className="btn btn-xs btn-primary" onClick={handleNewTemplate}>
              <Plus size={12} />
              新建配置
            </button>
          )}
        </div>
      </div>

      {/* Inline Startup Failure Banner with Stderr Tail & Quick Actions (B12) */}
      {!active && runtime?.phase === 'failed' && (
        <div
          className="models-startup-error-banner diag-banner err"
          data-testid="models-startup-error-banner"
          role="alert"
        >
          <div className="models-startup-error-head">
            <div className="models-startup-error-main">
              <AlertTriangle size={15} style={{ color: 'var(--danger)', flexShrink: 0, marginTop: 2 }} />
              <div style={{ minWidth: 0 }}>
                <div style={{ fontWeight: 600, fontSize: 'var(--text-sm)' }}>
                  {runtime.failedProfileName
                    ? `模型「${runtime.failedProfileName}」启动失败`
                    : '推理引擎启动失败'}
                </div>
                <div
                  className="mono"
                  style={{ fontSize: 'var(--text-xs)', marginTop: 3, wordBreak: 'break-word' }}
                >
                  {runtime.error || 'sm75-rt 在就绪前退出，请查看引擎完整日志。'}
                </div>
              </div>
            </div>
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
              {runtime.failedProfileId && (
                <button
                  type="button"
                  className="btn btn-xs"
                  data-testid="models-error-edit-btn"
                  onClick={() => {
                    const target = profiles.find((x) => x.id === runtime.failedProfileId);
                    if (target) {
                      setDrawerFocusKey(null);
                      setDrawerInitialSpec(null);
                      setEditingProfile(target);
                    }
                  }}
                >
                  <Sliders size={12} />
                  编辑配置
                </button>
              )}
              <button
                type="button"
                className="btn btn-xs"
                data-testid="models-error-logs-btn"
                onClick={() => setRoute('monitor')}
              >
                <Terminal size={12} />
                查看完整日志
              </button>
            </div>
          </div>

          {Array.isArray(runtime.errorTail) && runtime.errorTail.length > 0 && (
            <details>
              <summary style={{ cursor: 'pointer', fontSize: 'var(--text-xs)', color: 'var(--text-secondary)' }}>
                展开引擎错误日志尾部（最近 {runtime.errorTail.length} 行）
              </summary>
              <pre className="models-startup-error-tail mono" style={{ marginTop: 6 }}>
                {runtime.errorTail.join('\n')}
              </pre>
            </details>
          )}
        </div>
      )}

      {/* Tab 1: 运行配置（3-column compact cards + 我的模板 bar） */}
      {modelsTab === 'configs' && (
        <div>
          <div className="flat-section" style={{ padding: '12px 20px', borderBottom: 'none', paddingBottom: 0 }}>
            <div className="flat-section-title" style={{ margin: 0 }}>
              内置场景预设（{builtinProfiles.length}）· 点击 ★ 设开机默认
            </div>
          </div>
          {builtinProfiles.length === 0 ? (
            <div className="empty-state">暂无内置场景预设。</div>
          ) : (
            <div className="model-grid">{builtinProfiles.map((p) => renderCard(p, false))}</div>
          )}

          {/* 我的模板 Bar */}
          <div className="section-bar" style={{ borderTop: '1px solid var(--border-hairline)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <strong style={{ fontSize: 'var(--text-sm)' }}>我的模板</strong>
              <span className="chip muted tnum">{customProfiles.length} 个</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <input
                ref={importInputRef}
                type="file"
                accept="application/json,.json"
                hidden
                onChange={(e) => void handleImportFile(e.target.files?.[0] || null)}
              />
              <button type="button" className="btn btn-xs" onClick={() => importInputRef.current?.click()}>
                <Upload size={12} />
                导入 JSON
              </button>
              <button type="button" className="btn btn-xs" onClick={() => void handleExportAll()}>
                <Download size={12} />
                导出全部
              </button>
              <button type="button" className="btn btn-xs btn-primary" onClick={handleNewTemplate}>
                <Plus size={12} />
                新建
              </button>
            </div>
          </div>
          {customProfiles.length === 0 ? (
            <div className="empty-state" style={{ padding: '32px 24px' }}>
              暂无自定义模板，可点击任意卡片复制图标或右上角「新建」创建。
            </div>
          ) : (
            <div className="model-grid">{customProfiles.map((p) => renderCard(p, true))}</div>
          )}
        </div>
      )}

      {/* Tab 2: 本地模型 */}
      {modelsTab === 'local' && (
        <div>
          <form className="section-bar" onSubmit={handleRegisterLocal} autoComplete="off">
            <div style={{ display: 'flex', gap: 8, flex: 1, flexWrap: 'wrap' }}>
              <input
                type="text"
                name="localModelPath"
                autoComplete="off"
                className="input mono"
                style={{ flex: '1 1 280px' }}
                placeholder="登记本地模型目录（含 config.json）"
                value={regPath}
                onChange={(e) => setRegPath(e.target.value)}
              />
              <input
                type="text"
                name="localModelName"
                autoComplete="off"
                className="input"
                style={{ width: 180 }}
                placeholder="显示名（可选）"
                value={regName}
                onChange={(e) => setRegName(e.target.value)}
              />
              <button type="submit" className="btn btn-primary">
                登记本地模型
              </button>
            </div>
            {(resolvedRoots?.scannedRoots?.length || resolvedRoots?.modelscopeModelsDir || modelRoot) && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                {resolvedRoots?.scannedRoots?.length ? (
                  <span
                    className="chip mono tnum"
                    title={resolvedRoots.scannedRoots.join('\n')}
                  >
                    已扫描 {resolvedRoots.scannedRoots.length} 个目录
                  </span>
                ) : null}
                {(resolvedRoots?.modelscopeModelsDir || modelRoot) && (
                  <span
                    className="chip mono ellipsis"
                    style={{ maxWidth: 340 }}
                    title={resolvedRoots?.modelscopeModelsDir || modelRoot}
                  >
                    ModelScope: {resolvedRoots?.modelscopeModelsDir || modelRoot}
                  </span>
                )}
              </div>
            )}
          </form>

          {localModels.length === 0 ? (
            <div className="empty-state">未扫描到本地模型目录。</div>
          ) : (
            <div style={{ padding: '14px 18px' }}>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th style={{ width: '40%' }}>模型名称 / 路径</th>
                      <th style={{ width: '18%' }}>架构 / 模态</th>
                      <th style={{ width: '16%' }}>格式 / 角色</th>
                      <th className="num" style={{ width: '10%' }}>体积</th>
                      <th className="num" style={{ width: '16%' }}>操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {localModels.map((m) => (
                      <tr key={m.id}>
                        <td>
                          <div style={{ fontWeight: 550 }}>{m.name}</div>
                          <div className="mono muted ellipsis" style={{ fontSize: 'var(--text-xs)', maxWidth: 520 }} title={m.path}>
                            {m.path}
                          </div>
                        </td>
                        <td>
                          <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
                            <span className="chip mono">{m.modelType || 'auto'}</span>
                            {isVisionModel(m) && <span className="chip chip-info">多模态视觉</span>}
                          </div>
                        </td>
                        <td>
                          <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
                            <span className="chip mono">{m.format}</span>
                            <span className="chip">{m.role === 'draft' ? '草稿' : '主模型'}</span>
                          </div>
                        </td>
                        <td className="num mono tnum secondary">
                          {m.weightGiB ? `${m.weightGiB.toFixed(1)} GiB` : '—'}
                        </td>
                        <td className="num">
                          <div style={{ display: 'inline-flex', gap: 6 }}>
                            {m.role !== 'draft' && (
                              <button
                                type="button"
                                className="btn btn-xs btn-primary"
                                onClick={() => handleOpenLaunchForModel(m)}
                              >
                                <Rocket size={12} />
                                按模板一键启动
                              </button>
                            )}
                            <button
                              type="button"
                              className="btn btn-xs btn-danger"
                              onClick={() => setDeleteTarget({ kind: 'model', id: m.id, name: m.name })}
                            >
                              <Trash2 size={12} />
                              删除
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Tab 3: 模型搜索下载（真实分页） */}
      {modelsTab === 'search' && (
        <div>
          <form className="section-bar" onSubmit={handleSearchSubmit} autoComplete="off">
            <div style={{ display: 'flex', gap: 8, flex: 1, flexWrap: 'wrap' }}>
              <select
                name="modelProvider"
                autoComplete="off"
                className="select"
                value={provider}
                onChange={(e) => {
                  const next = e.target.value as 'huggingface' | 'modelscope';
                  setProvider(next);
                  setPage(1);
                }}
              >
                <option value="modelscope">ModelScope（默认）</option>
                <option value="huggingface">Hugging Face</option>
              </select>
              <input
                type="search"
                name="modelSearchQuery"
                autoComplete="off"
                className="input"
                style={{ flex: '1 1 260px' }}
                placeholder="输入模型仓库或关键词（如 Qwen4 / NVFP4）"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              <button type="submit" className="btn btn-primary" disabled={searching}>
                <Search size={14} />
                {searching ? '搜索中…' : '搜索'}
              </button>
            </div>
          </form>

          <div className="models-dest-banner" data-testid="models-download-dest">
            <div className="models-dest-path">
              <span style={{ flexShrink: 0 }}>
                {provider === 'modelscope' ? 'ModelScope' : 'Hugging Face'} 下载目录：
              </span>
              <span
                className="mono"
                title={destRootBase ? `${destRootBase}/<owner>/<repo>` : undefined}
              >
                {destRootBase ? `${destRootBase}/<owner>/<repo>` : '（跟随控制台存储根目录）'}
              </span>
            </div>
            <button
              type="button"
              className="btn btn-ghost btn-xs"
              style={{ color: 'var(--accent-text)', height: 24, padding: '0 8px' }}
              onClick={() => {
                setSettingsTab('storage');
                setRoute('settings');
              }}
            >
              存储设置
            </button>
          </div>

          {results.length > 0 ? (
            <div style={{ padding: '14px 18px' }}>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th style={{ width: '50%' }}>仓库</th>
                      <th style={{ width: '20%' }}>任务</th>
                      <th className="num" style={{ width: '16%' }}>下载量</th>
                      <th className="num" style={{ width: '14%' }}>操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {results.map((item) => {
                      const targetPath = destRootBase ? `${destRootBase}/${item.id}` : item.id;
                      return (
                        <tr key={item.id}>
                          <td>
                            <div className="mono ellipsis" style={{ fontWeight: 550, maxWidth: 620 }} title={item.id}>
                              {item.id}
                            </div>
                            {destRootBase && (
                              <div
                                className="mono muted ellipsis"
                                style={{ fontSize: 'var(--text-xs)', maxWidth: 620, marginTop: 2 }}
                                title={`下载目标：${targetPath}`}
                              >
                                目标：{targetPath}
                              </div>
                            )}
                            {item.tags?.length > 0 && (
                              <div style={{ display: 'flex', gap: 4, marginTop: 4, flexWrap: 'wrap' }}>
                                {item.tags.slice(0, 4).map((tag) => (
                                  <span key={tag} className="chip muted" style={{ height: 20 }}>
                                    {tag}
                                  </span>
                                ))}
                              </div>
                            )}
                          </td>
                          <td className="secondary">{item.task || '—'}</td>
                          <td className="num tnum secondary">
                            {item.downloads ? item.downloads.toLocaleString() : '—'}
                          </td>
                          <td className="num">
                            <button
                              type="button"
                              className="btn btn-xs btn-primary"
                              title={`下载至 ${targetPath}`}
                              onClick={() => void handleDownload(item.id)}
                            >
                              <Download size={12} />
                              下载
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Real Pagination Controls */}
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  paddingTop: 12,
                  gap: 10,
                  flexWrap: 'wrap',
                }}
              >
                <span className="muted tnum" style={{ fontSize: 'var(--text-xs)' }}>
                  关键词「{activeQuery}」· 第 {page} 页
                  {totalHits !== null ? ` · 共约 ${totalHits.toLocaleString()} 条` : ''}
                </span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <button
                    type="button"
                    className="btn btn-xs"
                    disabled={searching || page <= 1}
                    onClick={() => void runSearch(activeQuery, page - 1)}
                  >
                    <ChevronLeft size={13} />
                    上一页
                  </button>
                  <span className="chip mono tnum">第 {page} 页</span>
                  <button
                    type="button"
                    className="btn btn-xs"
                    disabled={searching || !hasMore}
                    onClick={() => void runSearch(activeQuery, page + 1)}
                  >
                    下一页
                    <ChevronRight size={13} />
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="empty-state">
              {activeQuery ? '未找到匹配模型仓库。' : '选择下载源并输入关键词搜索远程模型，支持一键下载并同步至右上角任务抽屉。'}
            </div>
          )}

          {jobs.length > 0 && (
            <div className="flat-section">
              <div className="flat-section-title">近期下载任务</div>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>仓库</th>
                      <th>来源</th>
                      <th>状态</th>
                    </tr>
                  </thead>
                  <tbody>
                    {jobs.slice(0, 8).map((j) => (
                      <tr key={j.id}>
                        <td className="mono">{String(j.payload.repo || j.id)}</td>
                        <td className="secondary">{String(j.payload.provider || '—')}</td>
                        <td>
                          <span
                            className={`chip ${
                              j.state === 'complete'
                                ? 'chip-ok'
                                : j.state === 'failed'
                                  ? 'chip-danger'
                                  : 'chip-accent'
                            }`}
                          >
                            {JOB_STATE_LABELS[j.state] || j.state}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Launch From Local Model Modal */}
      {launchModelTarget && (
        <div className="modal-backdrop" onClick={() => setLaunchModelTarget(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h2 className="modal-title">按模板一键启动</h2>
            </div>
            <div className="modal-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div>
                目标模型：<strong className="mono">{launchModelTarget.name}</strong>
              </div>
              <label className="field">
                <span className="field-label">选择参数模板</span>
                <select
                  className="select"
                  value={launchTemplateId}
                  onChange={(e) => setLaunchTemplateId(e.target.value)}
                >
                  {profiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name} ({fmtArchLabel(p.rtConfig.arch)} · TP{p.rtConfig.tp})
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="modal-footer">
              <button type="button" className="btn" onClick={() => setLaunchModelTarget(null)}>
                取消
              </button>
              <button type="button" className="btn" onClick={() => void handleLaunchFromModel(true)}>
                打开调参
              </button>
              <button type="button" className="btn btn-primary" onClick={() => void handleLaunchFromModel(false)}>
                创建并启动
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Rename Template Modal */}
      {renameTarget && (
        <div className="modal-backdrop" onClick={() => setRenameTarget(null)}>
          <form className="modal-card" onSubmit={handleRenameConfirm} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h2 className="modal-title">重命名模板</h2>
            </div>
            <div className="modal-body">
              <label className="field">
                <span className="field-label">模板名称</span>
                <input
                  type="text"
                  autoComplete="off"
                  className="input"
                  value={renameTarget.name}
                  onChange={(e) => setRenameTarget({ ...renameTarget, name: e.target.value })}
                  required
                  autoFocus
                />
              </label>
            </div>
            <div className="modal-footer">
              <button type="button" className="btn" onClick={() => setRenameTarget(null)}>
                取消
              </button>
              <button type="submit" className="btn btn-primary">
                保存
              </button>
            </div>
          </form>
        </div>
      )}

      <RtParamDrawer
        profile={editingProfile}
        baselineProfile={runtime?.runningProfile ?? editingProfile}
        initialFocusKey={drawerFocusKey}
        initialSpecMethod={drawerInitialSpec}
        onClose={() => {
          setEditingProfile(null);
          setDrawerFocusKey(null);
          setDrawerInitialSpec(null);
        }}
        onSaved={(nextProfiles, started) => {
          setProfiles(nextProfiles);
          if (started) void refreshRuntime();
        }}
      />

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title={deleteTarget?.kind === 'profile' ? '删除模板' : '删除本地模型'}
        message={
          deleteTarget?.kind === 'profile'
            ? `确认删除自定义模板「${deleteTarget?.name || ''}」？`
            : `确认移除模型登记「${deleteTarget?.name || ''}」？`
        }
        checkboxLabel={deleteTarget?.kind === 'model' ? '同时删除磁盘上的模型文件' : undefined}
        checkboxDefaultChecked={false}
        confirmLabel="确认删除"
        danger
        onCancel={() => setDeleteTarget(null)}
        onConfirm={(checked) => void handleConfirmDelete(checked)}
      />

      {/* Reload-Aware Running Model Quick-Toggle Confirmation Dialog (Precision & Spec) */}
      {quickConfirmTarget && (
        <div
          className="modal-backdrop"
          onClick={() => {
            if (!precisionConfirmBusy) setQuickConfirmTarget(null);
          }}
        >
          <div
            className="modal-card"
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="precision-confirm-title"
            aria-describedby="precision-confirm-desc"
            data-testid="precision-confirm-dialog"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <h2 id="precision-confirm-title" className="modal-title ellipsis">
                {quickConfirmTarget.kind === 'precision' ? '切换运行中模型精度' : '切换运行中模型投机解码'}
              </h2>
              <button
                type="button"
                className="btn btn-ghost btn-icon xs"
                disabled={precisionConfirmBusy}
                onClick={() => setQuickConfirmTarget(null)}
                aria-label="关闭对话框"
              >
                <X size={16} />
              </button>
            </div>

            <div
              id="precision-confirm-desc"
              className="modal-body"
              style={{ display: 'flex', flexDirection: 'column', gap: 10 }}
            >
              {quickConfirmTarget.kind === 'precision' ? (
                <div>
                  「{quickConfirmTarget.profile.name}」当前正在运行。
                  {quickConfirmTarget.targetMode === 'int8_speed'
                    ? '开启「极速 INT8」（dense=int8-group128, lm_head=w8a16）'
                    : '关闭极速 INT8，恢复「原生精度」（默认原生无损）'}
                  需重载推理引擎后生效。
                </div>
              ) : (
                <div>
                  「{quickConfirmTarget.profile.name}」当前正在运行。将投机解码切换为「
                  {fmtQuickSpecDesc(
                    quickConfirmTarget.targetSpec,
                    quickConfirmTarget.nextRtConfig.num_speculative_tokens,
                  )}
                  」
                  {quickConfirmTarget.autoLinkedDraftName
                    ? `（已自动关联草稿：${quickConfirmTarget.autoLinkedDraftName}）`
                    : ''}
                  需重载推理引擎后生效。
                </div>
              )}
            </div>

            <div className="modal-footer">
              <button
                type="button"
                className="btn"
                disabled={precisionConfirmBusy}
                data-testid="precision-confirm-cancel"
                onClick={() => setQuickConfirmTarget(null)}
              >
                取消
              </button>
              <button
                type="button"
                className="btn"
                disabled={precisionConfirmBusy}
                data-testid="precision-confirm-save-only"
                onClick={() => void handleConfirmRunningQuickToggle(false)}
              >
                仅保存配置
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={precisionConfirmBusy}
                data-testid="precision-confirm-reload"
                onClick={() => void handleConfirmRunningQuickToggle(true)}
                autoFocus
              >
                {precisionConfirmBusy ? '处理中…' : '保存并重载'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default ModelsView;

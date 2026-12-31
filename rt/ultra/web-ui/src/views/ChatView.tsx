import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUp,
  Check,
  Copy,
  Download,
  Edit3,
  Image as ImageIcon,
  Paperclip,
  Play,
  RotateCcw,
  RotateCw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Video as VideoIcon,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  AttachmentRow,
  MessageContent,
  MessageContentPart,
  MessageRow,
  SamplingParams,
} from '../api/types';
import { MarkdownRenderer, copyTextSafe } from '../components/MarkdownRenderer';
import {
  SAMPLING_PRESETS,
  useApp,
  type ResolvedSamplingConfig,
} from '../state/AppContext';
import '../styles/chat-bench-b8.css';
import {
  THINKING_TIER_ORDER,
  formatThinkingTierLabel,
  isCanonicalThinkingTier,
  type CanonicalThinkingTier,
} from '../utils/thinking';

type ThinkingLevel = CanonicalThinkingTier;

const CONTINUE_GENERATION_PROMPT = '请从上次中断处继续完整输出剩余内容，不要重复已输出部分';

type StreamFinishReason =
  | 'stop'
  | 'length'
  | 'tool_calls'
  | 'interrupted'
  | 'upstream_error'
  | 'client_disconnected'
  | string;

interface MessageStats {
  ttftMs?: number;
  decodeTokPerS?: number;
  promptTokens?: number;
  completionTokens?: number;
  cachedTokens?: number;
  thinkingSec?: number;
}

type MessageExt = MessageRow & {
  reasoning?: string | null;
  stats?: MessageStats;
  finishReason?: StreamFinishReason;
  streamError?: string | null;
};

type NumericSamplingField =
  | 'top_p'
  | 'top_k'
  | 'min_p'
  | 'max_tokens'
  | 'presence_penalty'
  | 'frequency_penalty'
  | 'repetition_penalty';

const NUMERIC_SAMPLING_KEYS: NumericSamplingField[] = [
  'top_p',
  'top_k',
  'min_p',
  'max_tokens',
  'presence_penalty',
  'frequency_penalty',
  'repetition_penalty',
];

const NUMERIC_FIELD_META: Record<
  NumericSamplingField,
  { integer?: boolean; min: number; max: number }
> = {
  top_p: { min: 0.01, max: 1 },
  top_k: { integer: true, min: -1, max: 1000000 },
  min_p: { min: 0, max: 1 },
  max_tokens: { integer: true, min: 0, max: 1000000 },
  presence_penalty: { min: -2, max: 2 },
  frequency_penalty: { min: -2, max: 2 },
  repetition_penalty: { min: 0.01, max: 100 },
};

function toSamplingParams(cfg: ResolvedSamplingConfig): SamplingParams {
  return {
    temperature: cfg.temperature,
    top_p: cfg.top_p,
    top_k: cfg.top_k,
    min_p: cfg.min_p,
    max_tokens: cfg.max_tokens,
    presence_penalty: cfg.presence_penalty,
    frequency_penalty: cfg.frequency_penalty,
    repetition_penalty: cfg.repetition_penalty,
  };
}

function buildNumericDrafts(
  params: SamplingParams,
  fallback: ResolvedSamplingConfig,
): Record<NumericSamplingField, string> {
  return {
    top_p: String(params.top_p ?? fallback.top_p),
    top_k: String(params.top_k ?? fallback.top_k),
    min_p: String(params.min_p ?? fallback.min_p),
    max_tokens: String(params.max_tokens ?? fallback.max_tokens),
    presence_penalty: String(params.presence_penalty ?? fallback.presence_penalty),
    frequency_penalty: String(params.frequency_penalty ?? fallback.frequency_penalty),
    repetition_penalty: String(params.repetition_penalty ?? fallback.repetition_penalty),
  };
}

function normalizeNumericValue(field: NumericSamplingField, raw: number): number {
  const meta = NUMERIC_FIELD_META[field];
  const clamped = Math.min(meta.max, Math.max(meta.min, raw));
  return meta.integer ? Math.round(clamped) : clamped;
}

const STARTER_PROMPTS = [
  '用简洁的表格对比 KV Cache FP8 与 NVFP4 的显存与精度权衡',
  '帮我写一段 Python 脚本，并发压测 OpenAI 兼容接口的 TTFT 与 TPS',
  '解释一下投机解码（Speculative Decoding）的接受率如何影响解码速度',
];

function parseStreamErrorMessage(raw: string, status: number): string {
  const text = raw.trim();
  if (!text) return `HTTP ${status}`;
  try {
    const obj = JSON.parse(text) as {
      error?: string | { message?: string };
      message?: string;
    };
    if (typeof obj.error === 'string' && obj.error) return obj.error;
    if (typeof obj.error === 'object' && obj.error?.message) return obj.error.message;
    if (typeof obj.message === 'string' && obj.message) return obj.message;
  } catch {
    // plain text
  }
  return text;
}

function renderMessageText(content: MessageContent): string {
  if (typeof content === 'string') return content;
  return content
    .filter((p): p is { type: 'text'; text: string } => p.type === 'text')
    .map((p) => p.text)
    .join('\n');
}

function extractMediaParts(
  content: MessageContent,
): Array<{ type: 'image' | 'video'; attachmentId: string; filename?: string }> {
  if (typeof content === 'string') return [];
  return content.filter(
    (p): p is { type: 'image' | 'video'; attachmentId: string; filename?: string } =>
      p.type === 'image' || p.type === 'video',
  );
}

function getReasoning(m: MessageExt): string {
  return m.reasoningContent || m.reasoning || '';
}

function downloadBlob(filename: string, text: string, mime: string) {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

/** Sample video frames client-side using HTML5 <video> + <canvas> honoring profile fps/maxFrames */
async function extractVideoFramePreviews(
  file: File,
  fps: number,
  maxFrames: number,
): Promise<string[]> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const video = document.createElement('video');
    video.preload = 'metadata';
    video.muted = true;
    video.playsInline = true;
    video.src = url;

    const cleanup = () => {
      video.src = '';
      URL.revokeObjectURL(url);
    };

    const failTimer = window.setTimeout(() => {
      cleanup();
      resolve([]);
    }, 6000);

    video.onerror = () => {
      window.clearTimeout(failTimer);
      cleanup();
      resolve([]);
    };

    video.onloadedmetadata = async () => {
      try {
        const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
        if (!duration) {
          window.clearTimeout(failTimer);
          cleanup();
          resolve([]);
          return;
        }
        const safeFps = Math.max(0.2, Math.min(4, fps || 1));
        const targetCount = Math.min(Math.max(1, Math.floor(duration * safeFps)), Math.min(6, maxFrames || 6));
        const canvas = document.createElement('canvas');
        const ratio = video.videoWidth > 0 ? Math.min(1, 140 / video.videoWidth) : 1;
        canvas.width = Math.max(64, Math.round((video.videoWidth || 128) * ratio));
        canvas.height = Math.max(48, Math.round((video.videoHeight || 96) * ratio));
        const ctx = canvas.getContext('2d');
        const frames: string[] = [];

        for (let i = 0; i < targetCount; i++) {
          const t = Math.min(duration - 0.05, Math.max(0, (i + 0.5) * (duration / targetCount)));
          await new Promise<void>((resSeek) => {
            video.onseeked = () => resSeek();
            video.currentTime = t;
          });
          if (ctx) {
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            frames.push(canvas.toDataURL('image/jpeg', 0.65));
          }
        }
        window.clearTimeout(failTimer);
        cleanup();
        resolve(frames);
      } catch {
        window.clearTimeout(failTimer);
        cleanup();
        resolve([]);
      }
    };
  });
}

const ChatView: React.FC = () => {
  const {
    isAdmin,
    route,
    setRoute,
    setSettingsTab,
    activeWorkspaceId,
    directConversations,
    activeDirectConvId,
    setActiveDirectConvId,
    refreshDirectConversations,
    directNewNonce,
    effectiveSampling,
    saveUserDefaultSampling,
    saveGlobalDefaultSampling,
    runtime,
    toast,
  } = useApp();

  const availableEfforts = useMemo<ThinkingLevel[]>(() => {
    if (runtime?.thinkingConfig && runtime.thinkingConfig.supported === false) {
      return ['off'];
    }
    const raw = runtime?.thinkingConfig?.efforts;
    if (raw && raw.length > 0) {
      const filtered = THINKING_TIER_ORDER.filter((tier) => raw.includes(tier));
      if (filtered.length > 0) {
        return filtered.includes('off') ? filtered : ['off', ...filtered];
      }
    }
    return [...THINKING_TIER_ORDER];
  }, [runtime?.thinkingConfig]);

  const recommendedEffort = useMemo<ThinkingLevel>(() => {
    const raw = runtime?.thinkingConfig?.defaultEffort;
    if (raw && isCanonicalThinkingTier(raw) && availableEfforts.includes(raw)) {
      return raw;
    }
    for (const candidate of ['high', 'xhigh', 'medium', 'low', 'off'] as const) {
      if (availableEfforts.includes(candidate)) return candidate;
    }
    return 'off';
  }, [runtime?.thinkingConfig?.defaultEffort, availableEfforts]);

  const selectEffortOptions = useMemo<ThinkingLevel[]>(() => {
    return availableEfforts;
  }, [availableEfforts]);

  const [messages, setMessages] = useState<MessageExt[]>([]);

  const [draftText, setDraftText] = useState('');
  const [pendingAttachments, setPendingAttachments] = useState<AttachmentRow[]>([]);
  const [videoPreviews, setVideoPreviews] = useState<Record<string, string[]>>({});
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);

  const [selectedModel, setSelectedModel] = useState('');
  const [thinking, setThinking] = useState<ThinkingLevel>(() => {
    const raw = runtime?.thinkingConfig?.defaultEffort;
    return raw && isCanonicalThinkingTier(raw) ? raw : 'high';
  });
  const [sampling, setSampling] = useState<SamplingParams>(() =>
    toSamplingParams(effectiveSampling),
  );
  const [numericDrafts, setNumericDrafts] = useState<Record<NumericSamplingField, string>>(() =>
    buildNumericDrafts(toSamplingParams(effectiveSampling), effectiveSampling),
  );
  const [systemPrompt, setSystemPrompt] = useState(() => effectiveSampling.system_prompt);
  const [savingDefaultSampling, setSavingDefaultSampling] = useState(false);

  const thinkingTouchedRef = useRef(false);
  const draftSamplingDirtyRef = useRef(false);
  const effectiveSamplingRef = useRef<ResolvedSamplingConfig>(effectiveSampling);
  effectiveSamplingRef.current = effectiveSampling;
  const prevActiveConvIdRef = useRef<string>(activeDirectConvId || '');
  const prevModelKeyRef = useRef<string>('');
  const availableEffortsRef = useRef<ThinkingLevel[]>(availableEfforts);
  const recommendedEffortRef = useRef<ThinkingLevel>(recommendedEffort);
  availableEffortsRef.current = availableEfforts;
  recommendedEffortRef.current = recommendedEffort;

  const [attachOpen, setAttachOpen] = useState(false);
  const [paramsOpen, setParamsOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [hoveredMsgId, setHoveredMsgId] = useState<string>('');
  const [copiedMsgId, setCopiedMsgId] = useState<string>('');
  const [editingMsgId, setEditingMsgId] = useState<string>('');
  const [editingMsgText, setEditingMsgText] = useState<string>('');

  const [streaming, setStreaming] = useState(false);
  const [streamContent, setStreamContent] = useState('');
  const [streamReasoning, setStreamReasoning] = useState('');
  const [streamErrorBanner, setStreamErrorBanner] = useState<string | null>(null);
  const [thinkingElapsedSec, setThinkingElapsedSec] = useState(0);

  const abortRef = useRef<AbortController | null>(null);
  const userAbortedRef = useRef(false);
  const rafRef = useRef<number | null>(null);
  const thinkRafRef = useRef<number | null>(null);
  const accContentRef = useRef('');
  const accReasoningRef = useRef('');
  const dirtyStreamRef = useRef(false);
  const skipFetchConvIdRef = useRef<string | null>(null);
  const prevNewNonceRef = useRef<number>(directNewNonce);
  const prevChatWsRef = useRef<string>(activeWorkspaceId);
  const scrollEndRef = useRef<HTMLDivElement>(null);
  const messagesScrollRef = useRef<HTMLDivElement>(null);
  const savedScrollTopRef = useRef(0);
  const atBottomRef = useRef(true);
  const routeRef = useRef(route);
  routeRef.current = route;
  const imgInputRef = useRef<HTMLInputElement>(null);
  const vidInputRef = useRef<HTMLInputElement>(null);
  const composerInputRef = useRef<HTMLTextAreaElement>(null);
  const attachAnchorRef = useRef<HTMLDivElement>(null);
  const paramsAnchorRef = useRef<HTMLDivElement>(null);
  const exportAnchorRef = useRef<HTMLDivElement>(null);

  const activeConvId = activeDirectConvId || '';
  const activeConvIdRef = useRef(activeConvId);
  activeConvIdRef.current = activeConvId;

  const handleMessagesScroll = useCallback(() => {
    if (routeRef.current !== 'chat') return;
    const el = messagesScrollRef.current;
    if (!el || el.clientHeight === 0) return;
    savedScrollTopRef.current = el.scrollTop;
    atBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight <= 48;
  }, []);

  const isSamplingCustom = useMemo(() => {
    if (systemPrompt !== effectiveSampling.system_prompt) return true;
    const keys: Array<keyof Omit<ResolvedSamplingConfig, 'system_prompt'>> = [
      'temperature',
      'top_p',
      'top_k',
      'min_p',
      'max_tokens',
      'presence_penalty',
      'frequency_penalty',
      'repetition_penalty',
    ];
    return keys.some((k) => {
      const cur = sampling[k] ?? effectiveSampling[k];
      return Math.abs(cur - effectiveSampling[k]) > 1e-9;
    });
  }, [sampling, systemPrompt, effectiveSampling]);

  const applySamplingDrafts = useCallback(
    (nextParams: SamplingParams, nextPrompt?: string) => {
      setSampling(nextParams);
      setNumericDrafts(buildNumericDrafts(nextParams, effectiveSamplingRef.current));
      if (nextPrompt !== undefined) {
        setSystemPrompt(nextPrompt);
      }
    },
    [],
  );

  const handleNumericSamplingChange = useCallback(
    (field: NumericSamplingField, raw: string) => {
      if (!activeConvId) {
        draftSamplingDirtyRef.current = true;
      }
      setNumericDrafts((prev) => ({ ...prev, [field]: raw }));
      const trimmed = raw.trim();
      if (trimmed === '' || trimmed === '-' || trimmed.endsWith('.')) {
        return;
      }
      const parsed = Number(trimmed);
      if (!Number.isFinite(parsed)) return;
      const meta = NUMERIC_FIELD_META[field];
      const nextVal = meta.integer ? Math.round(parsed) : parsed;
      setSampling((prev) => ({ ...prev, [field]: nextVal }));
    },
    [activeConvId],
  );

  const numericDraftsRef = useRef<Record<NumericSamplingField, string>>(numericDrafts);
  numericDraftsRef.current = numericDrafts;

  const handleNumericSamplingBlur = useCallback(
    (field: NumericSamplingField) => {
      const fallback = effectiveSamplingRef.current;
      const raw = numericDraftsRef.current[field].trim();
      if (field === 'max_tokens' && raw === '') {
        setSampling((prev) => ({ ...prev, max_tokens: 0 }));
        setNumericDrafts((prevDrafts) => ({ ...prevDrafts, max_tokens: '0' }));
        return;
      }
      const parsed = raw === '' || raw === '-' ? Number.NaN : Number(raw);
      if (!Number.isFinite(parsed)) {
        const revertVal = sampling[field] ?? fallback[field];
        setNumericDrafts((prevDrafts) => ({ ...prevDrafts, [field]: String(revertVal) }));
        return;
      }
      const normalized = normalizeNumericValue(field, parsed);
      setSampling((prev) => ({ ...prev, [field]: normalized }));
      setNumericDrafts((prevDrafts) => ({ ...prevDrafts, [field]: String(normalized) }));
    },
    [sampling],
  );

  const resolvePendingSampling = useCallback((): SamplingParams => {
    const fallback = effectiveSamplingRef.current;
    const next: SamplingParams = {
      ...toSamplingParams(fallback),
      ...sampling,
    };
    const nextDrafts = { ...numericDrafts };
    for (const field of NUMERIC_SAMPLING_KEYS) {
      const raw = numericDrafts[field].trim();
      if (field === 'max_tokens' && raw === '') {
        next.max_tokens = 0;
      } else if (raw !== '' && raw !== '-') {
        const parsed = Number(raw);
        if (Number.isFinite(parsed)) {
          next[field] = normalizeNumericValue(field, parsed);
        } else {
          next[field] = normalizeNumericValue(field, next[field] ?? fallback[field]);
        }
      } else {
        next[field] = normalizeNumericValue(field, next[field] ?? fallback[field]);
      }
      nextDrafts[field] = String(next[field]);
    }
    setSampling(next);
    setNumericDrafts(nextDrafts);
    return next;
  }, [sampling, numericDrafts]);

  const limits = runtime?.mediaLimits ?? {
    maxImages: 32,
    maxVideos: 2,
    videoFps: 2,
    videoMaxFrames: 32,
    allowImage: true,
    allowVideo: true,
    allowAudio: false,
  };

  const activeModelName = useMemo(() => {
    return (
      selectedModel ||
      runtime?.servedModelName ||
      runtime?.runningProfile?.rtConfig.served_model_name ||
      ''
    );
  }, [selectedModel, runtime]);

  const modelOptions = useMemo(() => {
    const set = new Set<string>();
    if (runtime?.servedModelName) set.add(runtime.servedModelName);
    if (runtime?.runningProfile?.rtConfig.served_model_name) {
      set.add(runtime.runningProfile.rtConfig.served_model_name);
    }
    if (selectedModel) set.add(selectedModel);
    return Array.from(set);
  }, [runtime, selectedModel]);

  useEffect(() => {
    if (!selectedModel && runtime?.servedModelName) {
      setSelectedModel(runtime.servedModelName);
    }
  }, [runtime?.servedModelName, selectedModel]);

  useEffect(() => {
    const modelKey = runtime?.servedModelName || runtime?.profile || '';
    const modelChanged = prevModelKeyRef.current !== '' && modelKey !== '' && prevModelKeyRef.current !== modelKey;
    if (modelChanged) {
      thinkingTouchedRef.current = false;
    }
    if (modelKey) {
      prevModelKeyRef.current = modelKey;
    }
    setThinking((cur) => {
      if (!thinkingTouchedRef.current) return recommendedEffort;
      return availableEfforts.includes(cur) ? cur : recommendedEffort;
    });
  }, [runtime?.servedModelName, runtime?.profile, recommendedEffort, availableEfforts]);

  useEffect(() => {
    if (!attachOpen && !paramsOpen && !exportOpen) return;
    const onDown = (e: MouseEvent) => {
      if (attachOpen && attachAnchorRef.current && !attachAnchorRef.current.contains(e.target as Node)) {
        setAttachOpen(false);
      }
      if (paramsOpen && paramsAnchorRef.current && !paramsAnchorRef.current.contains(e.target as Node)) {
        setParamsOpen(false);
      }
      if (exportOpen && exportAnchorRef.current && !exportAnchorRef.current.contains(e.target as Node)) {
        setExportOpen(false);
      }
    };
    document.addEventListener('mousedown', onDown);
    return () => document.removeEventListener('mousedown', onDown);
  }, [attachOpen, paramsOpen, exportOpen]);

  useEffect(() => {
    if (!lightboxUrl) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setLightboxUrl(null);
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [lightboxUrl]);

  // Abort any in-flight stream and clear staged attachments on workspace switch
  useEffect(() => {
    if (prevChatWsRef.current === activeWorkspaceId) return;
    prevChatWsRef.current = activeWorkspaceId;
    if (abortRef.current) {
      userAbortedRef.current = true;
      abortRef.current.abort();
    }
    setStreamErrorBanner(null);
    setPendingAttachments([]);
    setVideoPreviews({});
    setEditingMsgId('');
    setEditingMsgText('');
  }, [activeWorkspaceId]);

  // Reset draft cleanly when user clicks "+ 新对话" in the outer sidebar
  useEffect(() => {
    if (directNewNonce === prevNewNonceRef.current) return;
    prevNewNonceRef.current = directNewNonce;
    if (abortRef.current) {
      userAbortedRef.current = true;
      abortRef.current.abort();
    }
    setStreamErrorBanner(null);
    thinkingTouchedRef.current = false;
    draftSamplingDirtyRef.current = false;
    setThinking(recommendedEffortRef.current);
    applySamplingDrafts(
      toSamplingParams(effectiveSamplingRef.current),
      effectiveSamplingRef.current.system_prompt,
    );
    setMessages([]);
    setDraftText('');
    setPendingAttachments([]);
    setVideoPreviews({});
    setEditingMsgId('');
    setEditingMsgText('');
    window.requestAnimationFrame(() => composerInputRef.current?.focus());
  }, [directNewNonce, applySamplingDrafts]);

  // Keep draft sampling synced with global/user effectiveSampling when user hasn't overridden it
  useEffect(() => {
    if (activeConvId) return;
    if (draftSamplingDirtyRef.current) return;
    applySamplingDrafts(toSamplingParams(effectiveSampling), effectiveSampling.system_prompt);
  }, [activeConvId, effectiveSampling, applySamplingDrafts]);

  useEffect(() => {
    const prevId = prevActiveConvIdRef.current;
    prevActiveConvIdRef.current = activeConvId;
    if (prevId !== activeConvId) {
      savedScrollTopRef.current = 0;
      atBottomRef.current = true;
    }
    // Only abort an active stream if the user explicitly switched or deleted the active conversation
    if (prevId && prevId !== activeConvId && abortRef.current) {
      userAbortedRef.current = true;
      abortRef.current.abort();
    }
    if (!activeConvId) {
      setMessages([]);
      setStreamErrorBanner(null);
      if (prevId) {
        draftSamplingDirtyRef.current = false;
        applySamplingDrafts(
          toSamplingParams(effectiveSamplingRef.current),
          effectiveSamplingRef.current.system_prompt,
        );
      }
      return;
    }
    if (skipFetchConvIdRef.current === activeConvId) {
      skipFetchConvIdRef.current = null;
      return;
    }
    setStreamErrorBanner(null);
    let cancelled = false;
    api
      .listMessages(activeConvId)
      .then((res) => {
        if (cancelled) return;
        setMessages((res.messages || []) as MessageExt[]);
        const eff = effectiveSamplingRef.current;
        setSystemPrompt(res.conversation.systemPrompt ?? eff.system_prompt);
        const mergedSampling: SamplingParams = {
          ...toSamplingParams(eff),
          ...(res.conversation.sampling || {}),
        };
        applySamplingDrafts(mergedSampling);
        if (res.conversation.sampling) {
          const effort = res.conversation.sampling.reasoning_effort;
          if (effort && isCanonicalThinkingTier(effort)) {
            if (availableEffortsRef.current.includes(effort)) {
              thinkingTouchedRef.current = true;
              setThinking(effort);
            } else {
              thinkingTouchedRef.current = false;
              setThinking(recommendedEffortRef.current);
            }
          } else {
            thinkingTouchedRef.current = false;
            setThinking(recommendedEffortRef.current);
          }
        } else {
          thinkingTouchedRef.current = false;
          setThinking(recommendedEffortRef.current);
        }
        if (res.conversation.modelName) {
          setSelectedModel(res.conversation.modelName);
        }
      })
      .catch((err) => {
        if (!cancelled) toast(err instanceof Error ? err.message : '读取消息失败', 'error');
      });
    return () => {
      cancelled = true;
    };
  }, [activeConvId, applySamplingDrafts, toast]);

  useEffect(() => {
    if (routeRef.current !== 'chat') return;
    scrollEndRef.current?.scrollIntoView({ behavior: 'auto' });
  }, [messages.length, streamContent]);

  useEffect(() => {
    if (route !== 'chat') return;
    const rafId = window.requestAnimationFrame(() => {
      const el = messagesScrollRef.current;
      if (!el) return;
      el.scrollTop = atBottomRef.current ? el.scrollHeight : savedScrollTopRef.current;
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [route]);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      if (thinkRafRef.current !== null) cancelAnimationFrame(thinkRafRef.current);
      abortRef.current?.abort();
    };
  }, []);

  const createNewConversation = useCallback(
    async (samplingOverride?: SamplingParams, promptOverride?: string) => {
      try {
        const nextEffort = thinkingTouchedRef.current ? thinking : recommendedEffort;
        const resolvedSampling = samplingOverride ?? sampling;
        const resolvedPrompt = promptOverride ?? systemPrompt;
        const res = await api.createConversation({
          workspaceId: activeWorkspaceId || undefined,
          title: '新对话',
          modelName: activeModelName || undefined,
          systemPrompt: resolvedPrompt,
          sampling: { ...resolvedSampling, reasoning_effort: nextEffort },
        });
        skipFetchConvIdRef.current = res.conversation.id;
        draftSamplingDirtyRef.current = false;
        activeConvIdRef.current = res.conversation.id;
        setActiveDirectConvId(res.conversation.id);
        void refreshDirectConversations();
        return res.conversation;
      } catch (err) {
        toast(err instanceof Error ? err.message : '新建会话失败', 'error');
        return null;
      }
    },
    [
      activeWorkspaceId,
      activeModelName,
      systemPrompt,
      sampling,
      thinking,
      recommendedEffort,
      setActiveDirectConvId,
      refreshDirectConversations,
      toast,
    ],
  );

  const handleExportConv = (format: 'json' | 'md') => {
    setExportOpen(false);
    const conv = directConversations.find((c) => c.id === activeConvId);
    if (!conv || messages.length === 0) return;
    const slug = (conv.title || 'chat').replace(/[^a-zA-Z0-9\u4e00-\u9fa5_-]+/g, '_').slice(0, 32);
    if (format === 'json') {
      downloadBlob(
        `${slug}.json`,
        JSON.stringify({ conversation: conv, messages }, null, 2) + '\n',
        'application/json;charset=utf-8',
      );
    } else {
      const md = [
        `# ${conv.title}`,
        '',
        ...messages.flatMap((m) => {
          const roleLabel = m.role === 'user' ? 'User' : m.role === 'assistant' ? 'Assistant' : 'System';
          const r = getReasoning(m);
          const body = renderMessageText(m.content);
          return [
            `## ${roleLabel}`,
            ...(r ? [`<details><summary>Thinking</summary>\n\n${r}\n\n</details>`, ''] : []),
            body,
            '',
          ];
        }),
      ].join('\n');
      downloadBlob(`${slug}.md`, md, 'text/markdown;charset=utf-8');
    }
    toast(`已导出 ${format.toUpperCase()}`, 'ok');
  };

  const handleUploadFiles = async (files: File[] | FileList | null, kind: 'image' | 'video') => {
    if (!files) return;
    const list = Array.from(files);
    if (list.length === 0) return;
    setAttachOpen(false);
    if (kind === 'image' && !limits.allowImage) {
      toast('当前模型未启用图片输入', 'warn');
      return;
    }
    if (kind === 'video' && !limits.allowVideo) {
      toast('当前模型未启用视频输入', 'warn');
      return;
    }
    const existingCount = pendingAttachments.filter((a) => a.kind === kind).length;
    const maxCount = kind === 'image' ? limits.maxImages : limits.maxVideos;
    if (existingCount + list.length > maxCount) {
      toast(
        kind === 'image'
          ? `超出上限：单条消息最多 ${maxCount} 张图片`
          : `超出上限：单条消息最多 ${maxCount} 段视频`,
        'warn',
      );
      return;
    }

    setUploading(true);
    try {
      const uploaded: AttachmentRow[] = [];
      for (const file of list) {
        const row = await api.uploadAttachment(
          file,
          kind,
          activeWorkspaceId || undefined,
          activeConvId || undefined,
        );
        uploaded.push(row);
        if (kind === 'video') {
          void extractVideoFramePreviews(file, limits.videoFps, limits.videoMaxFrames).then((frames) => {
            if (frames.length > 0) {
              setVideoPreviews((prev) => ({ ...prev, [row.id]: frames }));
            }
          });
        }
      }
      setPendingAttachments((prev) => [...prev, ...uploaded]);
    } catch (err) {
      toast(err instanceof Error ? err.message : '上传附件失败', 'error');
    } finally {
      setUploading(false);
      if (imgInputRef.current) imgInputRef.current.value = '';
      if (vidInputRef.current) vidInputRef.current.value = '';
    }
  };

  const handleRemovePending = async (attId: string) => {
    setPendingAttachments((prev) => prev.filter((a) => a.id !== attId));
    setVideoPreviews((prev) => {
      if (!(attId in prev)) return prev;
      const next = { ...prev };
      delete next[attId];
      return next;
    });
    try {
      await api.deleteAttachment(attId);
    } catch {
      // ignore cleanup error
    }
  };

  const handlePaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = Array.from(e.clipboardData?.items || []);
    const images: File[] = [];
    const videos: File[] = [];
    for (const item of items) {
      if (item.kind !== 'file') continue;
      const file = item.getAsFile();
      if (!file) continue;
      if (file.type.startsWith('image/')) images.push(file);
      else if (file.type.startsWith('video/')) videos.push(file);
    }
    if (images.length > 0) {
      e.preventDefault();
      void handleUploadFiles(images, 'image');
    } else if (videos.length > 0) {
      e.preventDefault();
      void handleUploadFiles(videos, 'video');
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const files = Array.from(e.dataTransfer?.files || []);
    const images = files.filter((f) => f.type.startsWith('image/'));
    const videos = files.filter((f) => f.type.startsWith('video/'));
    if (images.length > 0) void handleUploadFiles(images, 'image');
    if (videos.length > 0) void handleUploadFiles(videos, 'video');
  };

  const scheduleFlush = () => {
    dirtyStreamRef.current = true;
    if (rafRef.current !== null) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null;
      if (dirtyStreamRef.current) {
        dirtyStreamRef.current = false;
        setStreamContent(accContentRef.current);
        setStreamReasoning(accReasoningRef.current);
      }
    });
  };

  const sendMessageContent = async (
    content: MessageContent,
    titleHint: string,
    opts?: {
      appendUserOptimistic?: boolean;
      existingConvId?: string;
      messagesOverride?: Array<{ role: 'system' | 'user' | 'assistant'; content: MessageContent }>;
    },
  ) => {
    const activeSampling = resolvePendingSampling();
    let convId = opts?.existingConvId || activeConvId;
    if (!convId) {
      const created = await createNewConversation(activeSampling, systemPrompt);
      if (!created) return;
      convId = created.id;
    }

    const optimisticId = `tmp-${Date.now()}`;
    if (opts?.appendUserOptimistic !== false) {
      const optimisticUser: MessageExt = {
        id: optimisticId,
        conversationId: convId,
        role: 'user',
        content,
        createdAt: Date.now(),
      };
      setMessages((prev) => [...prev, optimisticUser]);
    }

    const convObj = directConversations.find((c) => c.id === convId);
    if ((!convObj || convObj.title === '新对话') && titleHint) {
      const title = titleHint.slice(0, 28);
      void api
        .updateConversation(convId, { title })
        .then(() => {
          void refreshDirectConversations();
        })
        .catch(() => {});
    }

    const payload: Record<string, unknown> = opts?.messagesOverride
      ? {
          messages: opts.messagesOverride,
          model: activeModelName || undefined,
          temperature: activeSampling.temperature,
          top_p: activeSampling.top_p,
        }
      : {
          content,
          model: activeModelName || undefined,
          temperature: activeSampling.temperature,
          top_p: activeSampling.top_p,
        };
    // Support max_tokens: 0 meaning "model auto" (send 0 explicitly so gateway.rs strips max_tokens upstream)
    if (
      typeof activeSampling.max_tokens === 'number' &&
      Number.isFinite(activeSampling.max_tokens) &&
      activeSampling.max_tokens >= 0
    ) {
      payload.max_tokens = Math.round(activeSampling.max_tokens);
    }
    if (typeof activeSampling.top_k === 'number' && Number.isFinite(activeSampling.top_k)) {
      payload.top_k = activeSampling.top_k;
    }
    if (typeof activeSampling.min_p === 'number' && Number.isFinite(activeSampling.min_p)) {
      payload.min_p = activeSampling.min_p;
    }
    if (
      typeof activeSampling.presence_penalty === 'number' &&
      Number.isFinite(activeSampling.presence_penalty)
    ) {
      payload.presence_penalty = activeSampling.presence_penalty;
    }
    if (
      typeof activeSampling.frequency_penalty === 'number' &&
      Number.isFinite(activeSampling.frequency_penalty)
    ) {
      payload.frequency_penalty = activeSampling.frequency_penalty;
    }
    if (
      typeof activeSampling.repetition_penalty === 'number' &&
      Number.isFinite(activeSampling.repetition_penalty)
    ) {
      payload.repetition_penalty = activeSampling.repetition_penalty;
    }
    if (thinking === 'off') {
      payload.chat_template_kwargs = { enable_thinking: false };
      delete payload.reasoning_effort;
    } else {
      payload.reasoning_effort = thinking;
      payload.chat_template_kwargs = {
        enable_thinking: true,
        reasoning_effort: thinking,
      };
      const budget =
        runtime?.thinkingConfig?.supportsBudget &&
        runtime.thinkingConfig.thinkingBudgets?.[thinking];
      if (typeof budget === 'number' && budget > 0) {
        payload.thinking_token_budget = budget;
      }
    }

    accContentRef.current = '';
    accReasoningRef.current = '';
    userAbortedRef.current = false;
    setStreamContent('');
    setStreamReasoning('');
    setStreamErrorBanner(null);
    setThinkingElapsedSec(0);
    setStreaming(true);

    const startPerf = performance.now();
    const streamMeta: {
      firstTokenPerf: number | null;
      firstReasoningPerf: number | null;
      reasoningEndPerf: number | null;
      usageObj: MessageRow['usage'];
      finishReason: StreamFinishReason | null;
      sawDone: boolean;
      sseErrorMsg: string | null;
    } = {
      firstTokenPerf: null,
      firstReasoningPerf: null,
      reasoningEndPerf: null,
      usageObj: null,
      finishReason: null,
      sawDone: false,
      sseErrorMsg: null,
    };
    let currentSseEvent = '';

    const controller = new AbortController();
    abortRef.current = controller;

    // Smooth thinking timer via rAF (zero setInterval)
    const tickThinkTimer = () => {
      if (abortRef.current !== controller) return;
      if (streamMeta.firstReasoningPerf !== null && streamMeta.reasoningEndPerf === null) {
        setThinkingElapsedSec((performance.now() - streamMeta.firstReasoningPerf) / 1000);
      }
      thinkRafRef.current = requestAnimationFrame(tickThinkTimer);
    };
    if (thinkRafRef.current !== null) {
      cancelAnimationFrame(thinkRafRef.current);
    }
    thinkRafRef.current = requestAnimationFrame(tickThinkTimer);

    const processSseLine = (rawLine: string) => {
      const line = rawLine.trim();
      if (!line) {
        currentSseEvent = '';
        return;
      }
      if (line.startsWith('event:')) {
        currentSseEvent = line.slice(6).trim().toLowerCase();
        return;
      }
      if (!line.startsWith('data:')) {
        return;
      }
      const raw = line.slice(5).trim();
      if (!raw) return;
      if (raw === '[DONE]') {
        streamMeta.sawDone = true;
        return;
      }
      try {
        const parsed = JSON.parse(raw) as {
          error?: string | { type?: string; code?: string; message?: string };
          message?: string;
          finish_reason?: string | null;
          usage?: {
            prompt_tokens?: number;
            completion_tokens?: number;
            total_tokens?: number;
            cached_tokens?: number;
            prompt_tokens_details?: { cached_tokens?: number };
          };
          choices?: Array<{
            finish_reason?: string | null;
            delta?: { content?: string; reasoning_content?: string; reasoning?: string };
          }>;
        };

        // Explicit SSE `event: error` or JSON error envelope from gateway/engine
        if (currentSseEvent === 'error' || parsed.error) {
          const errObj = parsed.error;
          const errType =
            typeof errObj === 'object' && errObj?.type ? String(errObj.type) : 'upstream_error';
          const errCode =
            typeof errObj === 'object' && errObj?.code ? String(errObj.code) : '';
          const errText =
            typeof errObj === 'string'
              ? errObj
              : typeof errObj === 'object' && errObj?.message
                ? String(errObj.message)
                : typeof parsed.message === 'string'
                  ? parsed.message
                  : '上游流式返回异常错误';
          if (!streamMeta.sseErrorMsg) {
            streamMeta.sseErrorMsg = errCode && errCode !== errType ? `[${errCode}] ${errText}` : errText;
            streamMeta.finishReason =
              errType === 'client_disconnected' || errCode === 'client_disconnected'
                ? 'client_disconnected'
                : 'upstream_error';
          }
          return;
        }

        if (parsed.usage) {
          streamMeta.usageObj = {
            prompt_tokens: parsed.usage.prompt_tokens,
            completion_tokens: parsed.usage.completion_tokens,
            total_tokens: parsed.usage.total_tokens,
            cached_tokens:
              parsed.usage.cached_tokens ??
              parsed.usage.prompt_tokens_details?.cached_tokens,
          };
        }
        const choice0 = parsed.choices?.[0];
        if (typeof choice0?.finish_reason === 'string' && choice0.finish_reason) {
          streamMeta.finishReason = choice0.finish_reason;
        } else if (typeof parsed.finish_reason === 'string' && parsed.finish_reason) {
          streamMeta.finishReason = parsed.finish_reason;
        }
        const delta = choice0?.delta;
        const rChunk = delta?.reasoning_content ?? delta?.reasoning;
        if (rChunk) {
          if (streamMeta.firstTokenPerf === null) streamMeta.firstTokenPerf = performance.now();
          if (streamMeta.firstReasoningPerf === null) streamMeta.firstReasoningPerf = performance.now();
          accReasoningRef.current += rChunk;
          scheduleFlush();
        }
        if (delta?.content) {
          if (streamMeta.firstTokenPerf === null) streamMeta.firstTokenPerf = performance.now();
          if (streamMeta.firstReasoningPerf !== null && streamMeta.reasoningEndPerf === null) {
            streamMeta.reasoningEndPerf = performance.now();
            setThinkingElapsedSec((streamMeta.reasoningEndPerf - streamMeta.firstReasoningPerf) / 1000);
          }
          accContentRef.current += delta.content;
          scheduleFlush();
        }
      } catch {
        // ignore keepalive / non-JSON comment lines
      }
    };

    try {
      const resp = await fetch(`/console-api/conversations/${encodeURIComponent(convId)}/chat`, {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!resp.ok || !resp.body) {
        const errText = await resp.text();
        throw new Error(parseStreamErrorMessage(errText, resp.status));
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let nlIdx = buf.indexOf('\n');
        while (nlIdx !== -1) {
          const line = buf.slice(0, nlIdx);
          buf = buf.slice(nlIdx + 1);
          processSseLine(line);
          nlIdx = buf.indexOf('\n');
        }
      }

      // Flush remaining incomplete decoder bytes and buffered SSE tail line on EOF
      buf += decoder.decode();
      if (buf.length > 0) {
        for (const tailLine of buf.split('\n')) {
          processSseLine(tailLine);
        }
      }

      if (abortRef.current === controller && rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }

      const endPerf = performance.now();
      const {
        firstTokenPerf,
        firstReasoningPerf,
        reasoningEndPerf,
        usageObj,
        finishReason,
        sawDone,
        sseErrorMsg,
      } = streamMeta;
      const ttftMs = firstTokenPerf !== null ? Math.max(0, Math.round(firstTokenPerf - startPerf)) : undefined;
      const decodeMs = firstTokenPerf !== null ? Math.max(1, endPerf - firstTokenPerf) : Math.max(1, endPerf - startPerf);
      const estOutTokens =
        usageObj?.completion_tokens ??
        Math.max(1, Math.round((accContentRef.current.length + accReasoningRef.current.length) / 3.2));
      const decodeTokPerS = accContentRef.current || accReasoningRef.current ? estOutTokens / (decodeMs / 1000) : undefined;
      const thinkingSec =
        firstReasoningPerf !== null
          ? ((reasoningEndPerf ?? endPerf) - firstReasoningPerf) / 1000
          : undefined;

      const resolvedFinishReason: StreamFinishReason = sseErrorMsg
        ? finishReason || 'upstream_error'
        : finishReason || (sawDone ? 'stop' : 'interrupted');

      if (sseErrorMsg) {
        if (activeConvIdRef.current === convId) {
          setStreamErrorBanner(sseErrorMsg);
          toast(sseErrorMsg, 'error');
        }
      }

      if (
        activeConvIdRef.current === convId &&
        (accContentRef.current || accReasoningRef.current || sseErrorMsg)
      ) {
        setMessages((prev) => [
          ...prev,
          {
            id: `asst-${Date.now()}`,
            conversationId: convId,
            role: 'assistant',
            content: accContentRef.current,
            reasoningContent: accReasoningRef.current || null,
            usage: usageObj,
            finishReason: resolvedFinishReason,
            streamError: sseErrorMsg,
            stats: {
              ttftMs,
              decodeTokPerS,
              promptTokens: usageObj?.prompt_tokens,
              completionTokens: usageObj?.completion_tokens ?? estOutTokens,
              cachedTokens: usageObj?.cached_tokens,
              thinkingSec,
            },
            createdAt: Date.now(),
          },
        ]);
      }
    } catch (err) {
      if (abortRef.current === controller && rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      const isAbort = (err as Error).name === 'AbortError';
      if (isAbort && (userAbortedRef.current || activeConvIdRef.current !== convId)) {
        if (
          activeConvIdRef.current === convId &&
          (accContentRef.current || accReasoningRef.current)
        ) {
          setMessages((prev) => [
            ...prev,
            {
              id: `asst-${Date.now()}`,
              conversationId: convId,
              role: 'assistant',
              content: accContentRef.current,
              reasoningContent: accReasoningRef.current || null,
              usage: streamMeta.usageObj,
              finishReason: 'client_disconnected',
              createdAt: Date.now(),
            },
          ]);
        }
      } else {
        const msg = err instanceof Error ? err.message : '流式连接异常中断';
        if (activeConvIdRef.current === convId) {
          setStreamErrorBanner(msg);
          toast(msg, 'error');
          if (accContentRef.current || accReasoningRef.current) {
            setMessages((prev) => [
              ...prev,
              {
                id: `asst-${Date.now()}`,
                conversationId: convId,
                role: 'assistant',
                content: accContentRef.current,
                reasoningContent: accReasoningRef.current || null,
                usage: streamMeta.usageObj,
                finishReason: 'interrupted',
                streamError: msg,
                createdAt: Date.now(),
              },
            ]);
          } else if (opts?.appendUserOptimistic !== false) {
            setMessages((prev) => prev.filter((m) => m.id !== optimisticId));
            setDraftText((cur) => cur || titleHint);
          }
        }
      }
    } finally {
      if (abortRef.current === controller) {
        if (thinkRafRef.current !== null) {
          cancelAnimationFrame(thinkRafRef.current);
          thinkRafRef.current = null;
        }
        setStreaming(false);
        setStreamContent('');
        setStreamReasoning('');
        abortRef.current = null;
      }
    }
  };

  const handleSend = async () => {
    const text = draftText.trim();
    if ((!text && pendingAttachments.length === 0) || streaming) return;

    const content: MessageContent =
      pendingAttachments.length > 0
        ? [
            ...pendingAttachments.map<MessageContentPart>((a) => ({
              type: a.kind,
              attachmentId: a.id,
              filename: a.filename,
              mime: a.mime,
            })),
            ...(text ? [{ type: 'text' as const, text }] : []),
          ]
        : text;

    setDraftText('');
    setPendingAttachments([]);
    setVideoPreviews({});
    await sendMessageContent(content, text);
  };

  const handleRegenerate = async (assistantIndex: number) => {
    if (streaming) return;
    let prevUserIdx = -1;
    for (let i = assistantIndex - 1; i >= 0; i--) {
      if (messages[i].role === 'user') {
        prevUserIdx = i;
        break;
      }
    }
    if (prevUserIdx < 0) return;
    const prevUser = messages[prevUserIdx];
    const kept = messages.slice(0, prevUserIdx + 1);
    const messagesOverride: Array<{ role: 'system' | 'user' | 'assistant'; content: MessageContent }> = [
      ...(systemPrompt.trim() ? [{ role: 'system' as const, content: systemPrompt }] : []),
      ...kept.map((m) => ({ role: m.role, content: m.content })),
    ];
    setMessages(kept);
    await sendMessageContent(prevUser.content, renderMessageText(prevUser.content), {
      appendUserOptimistic: false,
      existingConvId: activeConvId,
      messagesOverride,
    });
  };

  const handleEditResend = async (msgIndex: number) => {
    if (streaming || !editingMsgText.trim()) return;
    const newText = editingMsgText.trim();
    const kept = messages.slice(0, msgIndex);
    const messagesOverride: Array<{ role: 'system' | 'user' | 'assistant'; content: MessageContent }> = [
      ...(systemPrompt.trim() ? [{ role: 'system' as const, content: systemPrompt }] : []),
      ...kept.map((m) => ({ role: m.role, content: m.content })),
      { role: 'user', content: newText },
    ];
    setEditingMsgId('');
    setEditingMsgText('');
    setMessages(kept);
    await sendMessageContent(newText, newText, {
      existingConvId: activeConvId,
      messagesOverride,
    });
  };

  const handleCopyMsg = async (id: string, text: string) => {
    const ok = await copyTextSafe(text);
    if (ok) {
      setCopiedMsgId(id);
      toast('已复制消息内容', 'ok');
      window.setTimeout(() => setCopiedMsgId((cur) => (cur === id ? '' : cur)), 1500);
    }
  };

  const handleStopStream = () => {
    userAbortedRef.current = true;
    abortRef.current?.abort();
  };

  const handleContinueGeneration = async () => {
    if (streaming) return;
    await sendMessageContent(CONTINUE_GENERATION_PROMPT, CONTINUE_GENERATION_PROMPT, {
      existingConvId: activeConvId,
    });
  };

  const handleResetSampling = () => {
    draftSamplingDirtyRef.current = false;
    applySamplingDrafts(
      toSamplingParams(effectiveSamplingRef.current),
      effectiveSamplingRef.current.system_prompt,
    );
  };

  const handleSaveAsDefault = async () => {
    const resolved = resolvePendingSampling();
    const numericPayload = {
      temperature: resolved.temperature,
      top_p: resolved.top_p,
      top_k: resolved.top_k,
      min_p: resolved.min_p,
      max_tokens: resolved.max_tokens,
      presence_penalty: resolved.presence_penalty,
      frequency_penalty: resolved.frequency_penalty,
      repetition_penalty: resolved.repetition_penalty,
    };
    const trimmedPrompt = systemPrompt.trim();
    setSavingDefaultSampling(true);
    try {
      if (isAdmin) {
        await saveGlobalDefaultSampling({
          ...numericPayload,
          system_prompt: trimmedPrompt ? trimmedPrompt : null,
        });
        draftSamplingDirtyRef.current = false;
        toast('已保存为全局默认采样', 'ok');
      } else {
        await saveUserDefaultSampling({
          ...numericPayload,
          system_prompt: trimmedPrompt,
        });
        draftSamplingDirtyRef.current = false;
        toast('已保存为我的默认采样', 'ok');
      }
    } catch (err) {
      toast(err instanceof Error ? err.message : '保存默认采样失败', 'error');
    } finally {
      setSavingDefaultSampling(false);
    }
  };

  const handleStarterPrompt = (prompt: string) => {
    if (runtime?.phase === 'ready' && !streaming) {
      void sendMessageContent(prompt, prompt);
      return;
    }
    setDraftText(prompt);
    window.requestAnimationFrame(() => composerInputRef.current?.focus());
  };

  const handleSaveSystemPrompt = async () => {
    const resolved = resolvePendingSampling();
    setParamsOpen(false);
    if (!activeConvId) {
      draftSamplingDirtyRef.current = true;
      toast('已应用到当前草稿', 'ok');
      return;
    }
    try {
      await api.updateConversation(activeConvId, {
        systemPrompt,
        sampling: { ...resolved, reasoning_effort: thinking },
      });
      toast('已更新会话采样参数', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '更新参数失败', 'error');
    }
  };

  const onComposerKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void handleSend();
    }
  };

  const renderStatsLine = (m: MessageExt) => {
    const st = m.stats;
    const u = m.usage;
    const pTok = st?.promptTokens ?? u?.prompt_tokens;
    const cTok = st?.completionTokens ?? u?.completion_tokens;
    const cached = st?.cachedTokens ?? u?.cached_tokens;
    const hitPct =
      typeof pTok === 'number' && pTok > 0 && typeof cached === 'number' && cached > 0
        ? ((cached / pTok) * 100).toFixed(0)
        : null;
    const parts: string[] = [];
    if (typeof st?.ttftMs === 'number') parts.push(`TTFT ${st.ttftMs}ms`);
    if (typeof st?.decodeTokPerS === 'number') parts.push(`${st.decodeTokPerS.toFixed(1)} tok/s`);
    if (typeof pTok === 'number' || typeof cTok === 'number') {
      parts.push(`输入 ${pTok ?? '—'} / 输出 ${cTok ?? '—'} tok`);
    }
    if (hitPct !== null) parts.push(`缓存命中 ${hitPct}%`);
    if (m.finishReason) {
      const frLabel =
        m.finishReason === 'stop'
          ? 'stop'
          : m.finishReason === 'length'
            ? 'length (达到上限)'
            : m.finishReason === 'tool_calls'
              ? 'tool_calls'
              : m.finishReason === 'interrupted'
                ? 'interrupted (连接中断)'
                : m.finishReason === 'upstream_error'
                  ? 'upstream_error (引擎异常)'
                  : m.finishReason === 'client_disconnected'
                    ? '已停止 (client_disconnected)'
                    : m.finishReason;
      parts.push(frLabel);
    }
    if (parts.length === 0) return null;
    return (
      <div
        id="chatStats"
        className="muted mono tnum"
        style={{ fontSize: 'var(--text-xs)', marginTop: 2 }}
      >
        {parts.join(' · ')}
      </div>
    );
  };

  const renderTruncationNotice = (m: MessageExt) => {
    if (m.role !== 'assistant') return null;
    const isTruncated = m.finishReason === 'length';
    const isAbnormal =
      m.finishReason === 'interrupted' ||
      m.finishReason === 'upstream_error' ||
      (Boolean(m.interrupted) && m.finishReason !== 'client_disconnected');
    if (!isTruncated && !isAbnormal) return null;

    const noticeText = isTruncated
      ? '已达到最大输出上限 (max_tokens) 被截断'
      : m.finishReason === 'upstream_error'
        ? m.streamError
          ? `上游流式返回错误：${m.streamError}`
          : '上游流式返回错误'
        : m.streamError
          ? `流式连接异常中断：${m.streamError}`
          : '流式连接异常中断';

    return (
      <div
        data-testid="chat-truncation-notice"
        style={{
          marginTop: 6,
          padding: '6px 10px',
          borderRadius: 'var(--r-sm)',
          border: `1px solid ${isTruncated ? 'var(--warn-border)' : 'var(--danger-border)'}`,
          background: isTruncated ? 'var(--warn-soft)' : 'var(--danger-soft)',
          color: isTruncated ? 'var(--warn)' : 'var(--danger)',
          display: 'inline-flex',
          alignItems: 'center',
          gap: 10,
          fontSize: 'var(--text-xs)',
          flexWrap: 'wrap',
        }}
      >
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <AlertTriangle size={13} />
          <span>{noticeText}</span>
        </span>
        <button
          type="button"
          className="btn btn-xs btn-primary"
          data-testid="chat-continue-btn"
          disabled={streaming}
          style={{ height: 24, padding: '0 9px', gap: 4 }}
          onClick={() => void handleContinueGeneration()}
        >
          <Play size={11} />
          <span>继续生成</span>
        </button>
      </div>
    );
  };

  return (
    <div
      className="chat-layout"
      style={{ gridTemplateColumns: 'minmax(0, 1fr)' }}
    >
      {/* Single-Layer Full-Bleed Direct Chat Canvas (zero inner sidebar, zero duplicate header) */}
      <section
        className="chat-pane"
        onDragOver={(e) => {
          e.preventDefault();
          if (!dragOver) setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
        style={{
          outline: dragOver ? '2px dashed var(--accent)' : 'none',
          outlineOffset: -6,
        }}
      >
        <div
          className="chat-messages"
          data-testid="chat-messages"
          ref={messagesScrollRef}
          onScroll={handleMessagesScroll}
        >
          {messages.length === 0 && !streaming && (
            <div className="chat-welcome" data-testid="chat-welcome">
              <div className="chat-welcome-icon">
                <Sparkles size={20} />
              </div>
              <h2 className="chat-welcome-title">直连对话</h2>
              <div className="chat-welcome-meta">
                <span className={`chip ${runtime?.phase === 'ready' ? 'chip-ok' : 'chip-warn'}`}>
                  {runtime?.phase === 'ready'
                    ? activeModelName || '本地模型已就绪'
                    : '引擎未就绪 · 可前往「模型与运行」启动'}
                </span>
                <span className="chip mono tnum">
                  图像 ≤ {limits.allowImage ? limits.maxImages : 0} · 视频 ≤{' '}
                  {limits.allowVideo ? limits.maxVideos : 0}
                </span>
              </div>
              <div className="chat-starter-chips">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="chat-starter-chip"
                    onClick={() => handleStarterPrompt(prompt)}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m, idx) => {
            const media = extractMediaParts(m.content);
            const text = renderMessageText(m.content);
            const reasoning = getReasoning(m);
            const isHovered = hoveredMsgId === m.id;
            const isEditing = editingMsgId === m.id;

            return (
              <div
                key={m.id}
                className={`msg-row ${m.role}`}
                onMouseEnter={() => setHoveredMsgId(m.id)}
                onMouseLeave={() => setHoveredMsgId((cur) => (cur === m.id ? '' : cur))}
              >
                {reasoning && (
                  <details className="msg-reasoning" style={{ maxWidth: '100%' }}>
                    <summary>
                      思考过程
                      {typeof m.stats?.thinkingSec === 'number'
                        ? `（${m.stats.thinkingSec.toFixed(1)}s）`
                        : ''}
                    </summary>
                    <div style={{ marginTop: 6 }}>{reasoning}</div>
                  </details>
                )}

                {media.length > 0 && (
                  <div className="msg-att-strip">
                    {media.map((part) => {
                      const src = `/console-api/attachments/${encodeURIComponent(part.attachmentId)}`;
                      return part.type === 'image' ? (
                        <button
                          key={part.attachmentId}
                          type="button"
                          onClick={() => setLightboxUrl(src)}
                          style={{
                            padding: 0,
                            border: '1px solid var(--border-strong)',
                            borderRadius: 'var(--r-md)',
                            overflow: 'hidden',
                            background: 'var(--bg-surface)',
                            cursor: 'zoom-in',
                            width: 88,
                            height: 88,
                            flexShrink: 0,
                          }}
                          title="点击查看大图"
                        >
                          <img
                            src={src}
                            alt={part.filename || 'image'}
                            style={{ width: 88, height: 88, objectFit: 'cover', display: 'block' }}
                          />
                        </button>
                      ) : (
                        <video
                          key={part.attachmentId}
                          src={src}
                          controls
                          preload="metadata"
                          style={{
                            maxWidth: 260,
                            maxHeight: 160,
                            borderRadius: 'var(--r-md)',
                            border: '1px solid var(--border-strong)',
                            background: '#000',
                          }}
                        />
                      );
                    })}
                  </div>
                )}

                {isEditing ? (
                  <div
                    style={{
                      width: 'min(640px, 100%)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 8,
                      padding: 10,
                      borderRadius: 'var(--r-md)',
                      border: '1px solid var(--accent-border)',
                      background: 'var(--bg-elevated)',
                    }}
                  >
                    <textarea
                      className="textarea"
                      rows={3}
                      value={editingMsgText}
                      onChange={(e) => setEditingMsgText(e.target.value)}
                      autoFocus
                    />
                    <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 6 }}>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => {
                          setEditingMsgId('');
                          setEditingMsgText('');
                        }}
                      >
                        取消
                      </button>
                      <button
                        type="button"
                        className="btn btn-xs btn-primary"
                        onClick={() => void handleEditResend(idx)}
                      >
                        保存并重发
                      </button>
                    </div>
                  </div>
                ) : (
                  text && (
                    <div className="msg-bubble" style={m.role === 'assistant' ? { whiteSpace: 'normal' } : undefined}>
                      {m.role === 'assistant' ? <MarkdownRenderer content={text} /> : text}
                    </div>
                  )
                )}

                {m.role === 'assistant' && renderTruncationNotice(m)}

                {m.role === 'assistant' && renderStatsLine(m)}

                {/* Zero-Height Hover Message Action Bar (persisted actions only) */}
                {!isEditing && (
                  <div
                    className={`msg-actions${isHovered ? ' visible' : ''}`}
                    aria-hidden={!isHovered}
                  >
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      style={{ height: 22, padding: '0 6px' }}
                      onClick={() => void handleCopyMsg(m.id, text)}
                      title="复制"
                    >
                      {copiedMsgId === m.id ? <Check size={12} style={{ color: 'var(--ok)' }} /> : <Copy size={12} />}
                    </button>
                    {m.role === 'assistant' && (
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        style={{ height: 22, padding: '0 6px' }}
                        disabled={streaming}
                        onClick={() => void handleRegenerate(idx)}
                        title="从本轮重新生成"
                      >
                        <RotateCw size={12} />
                      </button>
                    )}
                    {m.role === 'user' && (
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        style={{ height: 22, padding: '0 6px' }}
                        disabled={streaming}
                        onClick={() => {
                          setEditingMsgId(m.id);
                          setEditingMsgText(text);
                        }}
                        title="编辑并重发"
                      >
                        <Edit3 size={12} />
                      </button>
                    )}
                  </div>
                )}
              </div>
            );
          })}

          {streaming && (
            <div className="msg-row assistant">
              {streamReasoning && (
                <details className="msg-reasoning" open={!streamContent}>
                  <summary className="tnum">
                    {streamContent
                      ? `思考过程（${thinkingElapsedSec.toFixed(1)}s）`
                      : `正在思考… ${thinkingElapsedSec.toFixed(1)}s`}
                  </summary>
                  <div style={{ marginTop: 6 }}>{streamReasoning}</div>
                </details>
              )}
              <div className="msg-bubble" style={{ whiteSpace: 'normal' }}>
                {streamContent ? (
                  <MarkdownRenderer content={streamContent} isStreaming={true} />
                ) : (
                  '…'
                )}
              </div>
            </div>
          )}

          {streamErrorBanner && !streaming && (
            <div
              role="alert"
              data-testid="chat-stream-error-banner"
              style={{
                margin: '8px 0',
                padding: '8px 12px',
                borderRadius: 'var(--r-md)',
                border: '1px solid var(--danger-border)',
                background: 'var(--danger-soft)',
                color: 'var(--danger)',
                fontSize: 'var(--text-xs)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 8,
              }}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <AlertTriangle size={14} />
                <span>{streamErrorBanner}</span>
              </span>
              <button
                type="button"
                className="btn btn-ghost btn-icon xs"
                style={{ width: 22, height: 22 }}
                onClick={() => setStreamErrorBanner(null)}
                aria-label="关闭错误提示"
              >
                <X size={12} />
              </button>
            </div>
          )}
          <div ref={scrollEndRef} />
        </div>

        {/* Clean Single-Row Bottom Composer (zero clutter banners) */}
        <div className="chat-composer-wrap">
          <div className="chat-composer" data-testid="chat-composer">
            {pendingAttachments.length > 0 && (
              <div className="composer-attachments">
                {pendingAttachments.map((a) => {
                  const frames = videoPreviews[a.id] || [];
                  return (
                    <div key={a.id} className="msg-att-chip" style={{ flexDirection: frames.length ? 'column' : 'row', alignItems: 'flex-start' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        {a.kind === 'image' ? (
                          <img
                            src={`/console-api/attachments/${encodeURIComponent(a.id)}`}
                            alt=""
                            style={{ width: 44, height: 44, objectFit: 'cover', borderRadius: 4, cursor: 'zoom-in' }}
                            onClick={() => setLightboxUrl(`/console-api/attachments/${encodeURIComponent(a.id)}`)}
                          />
                        ) : (
                          <VideoIcon size={14} />
                        )}
                        <span className="ellipsis" style={{ maxWidth: 140 }}>
                          {a.filename}
                        </span>
                        <button
                          type="button"
                          className="btn btn-ghost btn-icon xs"
                          style={{ width: 20, height: 20 }}
                          onClick={() => void handleRemovePending(a.id)}
                          aria-label="移除附件"
                        >
                          <X size={12} />
                        </button>
                      </div>
                      {frames.length > 0 && (
                        <div style={{ display: 'flex', gap: 4, marginTop: 4 }}>
                          {frames.map((src, fi) => (
                            <img
                              key={fi}
                              src={src}
                              alt={`frame-${fi + 1}`}
                              style={{ width: 44, height: 32, objectFit: 'cover', borderRadius: 3, border: '1px solid var(--border-hairline)' }}
                            />
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            <textarea
              ref={composerInputRef}
              className="composer-input"
              rows={2}
              value={draftText}
              onChange={(e) => setDraftText(e.target.value)}
              onKeyDown={onComposerKeyDown}
              onPaste={handlePaste}
              placeholder="输入消息，Enter 发送，Shift+Enter 换行（支持粘贴或拖拽图片/视频）"
            />

            <div className="composer-footer" data-testid="chat-composer-footer">
              <div className="composer-footer-left">
                <input
                  ref={imgInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp,image/gif"
                  multiple
                  hidden
                  onChange={(e) => void handleUploadFiles(e.target.files, 'image')}
                />
                <input
                  ref={vidInputRef}
                  type="file"
                  accept="video/mp4,video/webm,video/quicktime"
                  multiple
                  hidden
                  onChange={(e) => void handleUploadFiles(e.target.files, 'video')}
                />

                <div className="popover-anchor" ref={attachAnchorRef}>
                  <button
                    type="button"
                    className="btn btn-ghost btn-xs"
                    data-testid="chat-attach-btn"
                    disabled={uploading}
                    onClick={() => {
                      setParamsOpen(false);
                      setAttachOpen((v) => !v);
                    }}
                  >
                    <Paperclip size={13} />
                    <span>{uploading ? '上传中…' : '附件'}</span>
                  </button>
                  {attachOpen && (
                    <div
                      className="popover-panel align-left pos-above"
                      data-testid="chat-attach-popover"
                      style={{ minWidth: 176 }}
                    >
                      <button
                        type="button"
                        className="menu-item"
                        disabled={!limits.allowImage}
                        title={limits.allowImage ? `最多 ${limits.maxImages} 张图片` : '当前模型未启用图片输入'}
                        onClick={() => imgInputRef.current?.click()}
                      >
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                          <ImageIcon size={14} />
                          图片
                        </span>
                        <span className="muted tnum" style={{ fontSize: 'var(--text-xs)' }}>
                          ≤{limits.maxImages}
                        </span>
                      </button>
                      <button
                        type="button"
                        className="menu-item"
                        disabled={!limits.allowVideo}
                        title={limits.allowVideo ? `最多 ${limits.maxVideos} 段视频` : '当前模型未启用视频输入'}
                        onClick={() => vidInputRef.current?.click()}
                      >
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                          <VideoIcon size={14} />
                          视频
                        </span>
                        <span className="muted tnum" style={{ fontSize: 'var(--text-xs)' }}>
                          ≤{limits.maxVideos}
                        </span>
                      </button>
                    </div>
                  )}
                </div>

                {/* Sampling Popover */}
                <div className="popover-anchor" ref={paramsAnchorRef}>
                  <button
                    type="button"
                    className="btn btn-ghost btn-xs"
                    data-testid="chat-params-btn"
                    style={{ position: 'relative' }}
                    onClick={() => {
                      setAttachOpen(false);
                      setParamsOpen((v) => !v);
                    }}
                  >
                    <SlidersHorizontal size={13} />
                    <span>采样</span>
                    {isSamplingCustom && (
                      <span
                        className="sampling-active-dot"
                        title="已自定义采样参数或系统提示词"
                        aria-label="已自定义采样参数"
                      />
                    )}
                  </button>
                  {paramsOpen && (
                    <div
                      className="popover-panel align-left pos-above"
                      style={{
                        width: 340,
                        maxHeight: 'min(68vh, 560px)',
                        overflowY: 'auto',
                        padding: 14,
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 10,
                      }}
                    >
                      <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
                        {SAMPLING_PRESETS.map((sp) => (
                          <button
                            key={sp.id}
                            type="button"
                            className="preset-chip"
                            style={{ height: 26, padding: '0 9px' }}
                            onClick={() => {
                              if (!activeConvId) {
                                draftSamplingDirtyRef.current = true;
                              }
                              applySamplingDrafts({ ...sp.params });
                            }}
                          >
                            {sp.label}
                          </button>
                        ))}
                      </div>

                      <label className="field">
                        <span className="field-label tnum">
                          <span>温度 (Temperature)</span>
                          <span className="mono">{sampling.temperature ?? effectiveSampling.temperature}</span>
                        </span>
                        <input
                          type="range"
                          min={0}
                          max={2}
                          step={0.05}
                          value={sampling.temperature ?? effectiveSampling.temperature}
                          onChange={(e) => {
                            if (!activeConvId) {
                              draftSamplingDirtyRef.current = true;
                            }
                            const val = parseFloat(e.target.value);
                            if (Number.isFinite(val)) {
                              setSampling((prev) => ({ ...prev, temperature: val }));
                            }
                          }}
                        />
                      </label>

                      <div className="field-grid" style={{ gap: '8px 10px' }}>
                        <label className="field">
                          <span className="field-label">核采样 (Top-P)</span>
                          <input
                            type="number"
                            className="input mono tnum"
                            style={{ height: 30 }}
                            min={0.01}
                            max={1}
                            step={0.05}
                            value={numericDrafts.top_p}
                            onChange={(e) => handleNumericSamplingChange('top_p', e.target.value)}
                            onBlur={() => handleNumericSamplingBlur('top_p')}
                          />
                        </label>
                        <label className="field">
                          <span className="field-label">候选词数 (Top-K)</span>
                          <input
                            type="number"
                            className="input mono tnum"
                            style={{ height: 30 }}
                            min={-1}
                            max={1000000}
                            step={1}
                            value={numericDrafts.top_k}
                            onChange={(e) => handleNumericSamplingChange('top_k', e.target.value)}
                            onBlur={() => handleNumericSamplingBlur('top_k')}
                          />
                        </label>
                        <label className="field">
                          <span className="field-label">最小概率 (Min-P)</span>
                          <input
                            type="number"
                            className="input mono tnum"
                            style={{ height: 30 }}
                            min={0}
                            max={1}
                            step={0.01}
                            value={numericDrafts.min_p}
                            onChange={(e) => handleNumericSamplingChange('min_p', e.target.value)}
                            onBlur={() => handleNumericSamplingBlur('min_p')}
                          />
                        </label>
                        <label className="field">
                          <span className="field-label">最大输出 Token (0=自动)</span>
                          <input
                            type="number"
                            className="input mono tnum"
                            style={{ height: 30 }}
                            min={0}
                            max={1000000}
                            step={256}
                            placeholder="0 = 自动"
                            value={numericDrafts.max_tokens}
                            onChange={(e) => handleNumericSamplingChange('max_tokens', e.target.value)}
                            onBlur={() => handleNumericSamplingBlur('max_tokens')}
                          />
                        </label>
                        <label className="field">
                          <span className="field-label">存在惩罚</span>
                          <input
                            type="number"
                            className="input mono tnum"
                            style={{ height: 30 }}
                            min={-2}
                            max={2}
                            step={0.1}
                            value={numericDrafts.presence_penalty}
                            onChange={(e) =>
                              handleNumericSamplingChange('presence_penalty', e.target.value)
                            }
                            onBlur={() => handleNumericSamplingBlur('presence_penalty')}
                          />
                        </label>
                        <label className="field">
                          <span className="field-label">频率惩罚</span>
                          <input
                            type="number"
                            className="input mono tnum"
                            style={{ height: 30 }}
                            min={-2}
                            max={2}
                            step={0.1}
                            value={numericDrafts.frequency_penalty}
                            onChange={(e) =>
                              handleNumericSamplingChange('frequency_penalty', e.target.value)
                            }
                            onBlur={() => handleNumericSamplingBlur('frequency_penalty')}
                          />
                        </label>
                      </div>

                      <label className="field">
                        <span className="field-label">重复惩罚</span>
                        <input
                          type="number"
                          className="input mono tnum"
                          style={{ height: 30 }}
                          min={0.01}
                          max={100}
                          step="any"
                          value={numericDrafts.repetition_penalty}
                          onChange={(e) =>
                            handleNumericSamplingChange('repetition_penalty', e.target.value)
                          }
                          onBlur={() => handleNumericSamplingBlur('repetition_penalty')}
                        />
                      </label>

                      <label className="field">
                        <span className="field-label">系统提示词</span>
                        <textarea
                          className="textarea"
                          rows={2}
                          value={systemPrompt}
                          onChange={(e) => {
                            if (!activeConvId) {
                              draftSamplingDirtyRef.current = true;
                            }
                            setSystemPrompt(e.target.value);
                          }}
                          placeholder="可选系统提示词"
                        />
                      </label>

                      <div
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          gap: 6,
                          flexWrap: 'wrap',
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                          <button
                            type="button"
                            className="btn btn-ghost btn-xs"
                            disabled={!isSamplingCustom}
                            onClick={handleResetSampling}
                          >
                            <RotateCcw size={12} />
                            恢复全局默认
                          </button>
                          <button
                            type="button"
                            className="btn btn-ghost btn-xs"
                            disabled={savingDefaultSampling}
                            onClick={() => void handleSaveAsDefault()}
                          >
                            {savingDefaultSampling
                              ? '保存中…'
                              : isAdmin
                                ? '保存为全局默认'
                                : '保存为我的默认'}
                          </button>
                        </div>
                        <button
                          type="button"
                          className="btn btn-primary btn-xs"
                          onClick={() => void handleSaveSystemPrompt()}
                        >
                          应用
                        </button>
                      </div>
                      {isAdmin && (
                        <div
                          style={{
                            borderTop: '1px solid var(--border-hairline)',
                            paddingTop: 6,
                            display: 'flex',
                            justifyContent: 'flex-end',
                          }}
                        >
                          <button
                            type="button"
                            className="btn btn-ghost btn-xs"
                            style={{ height: 22, padding: '0 6px' }}
                            onClick={() => {
                              setParamsOpen(false);
                              setSettingsTab('sampling');
                              setRoute('settings');
                            }}
                          >
                            管理全局默认（设置 → 采样）
                          </button>
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {activeConvId && messages.length > 0 && (
                  <div className="popover-anchor" ref={exportAnchorRef}>
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      onClick={() => {
                        setAttachOpen(false);
                        setParamsOpen(false);
                        setExportOpen((v) => !v);
                      }}
                      title="导出当前会话"
                    >
                      <Download size={13} />
                      <span>导出</span>
                    </button>
                    {exportOpen && (
                      <div className="popover-panel align-left pos-above" style={{ minWidth: 148 }}>
                        <button
                          type="button"
                          className="menu-item"
                          onClick={() => handleExportConv('md')}
                        >
                          <span>导出 Markdown</span>
                        </button>
                        <button
                          type="button"
                          className="menu-item"
                          onClick={() => handleExportConv('json')}
                        >
                          <span>导出 JSON</span>
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>

              <div className="composer-footer-right">
                <select
                  className="select select-compact mono"
                  data-testid="chat-model-select"
                  value={activeModelName}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  style={{ maxWidth: 196 }}
                >
                  {modelOptions.length === 0 ? (
                    <option value="">无运行模型</option>
                  ) : (
                    modelOptions.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))
                  )}
                </select>

                <select
                  className="select select-compact"
                  data-testid="chat-thinking-select"
                  value={thinking}
                  onChange={(e) => {
                    thinkingTouchedRef.current = true;
                    setThinking(e.target.value as ThinkingLevel);
                  }}
                  title="思考强度"
                >
                  {selectEffortOptions.map((lvl) => (
                    <option key={lvl} value={lvl}>
                      {formatThinkingTierLabel(lvl, recommendedEffort, '思考：')}
                    </option>
                  ))}
                </select>

                {streaming ? (
                  <button
                    type="button"
                    className="btn btn-danger btn-xs"
                    data-testid="chat-stop-btn"
                    onClick={handleStopStream}
                  >
                    <Square size={12} />
                    停止
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-primary btn-xs"
                    data-testid="chat-send-btn"
                    disabled={!draftText.trim() && pendingAttachments.length === 0}
                    onClick={() => void handleSend()}
                  >
                    <ArrowUp size={13} />
                    发送
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Lightbox Modal for Image Preview */}
      {lightboxUrl && (
        <div
          className="modal-backdrop"
          onClick={() => setLightboxUrl(null)}
          style={{ cursor: 'zoom-out' }}
        >
          <div style={{ position: 'relative', maxWidth: '92vw', maxHeight: '90vh' }} onClick={(e) => e.stopPropagation()}>
            <img
              src={lightboxUrl}
              alt="preview"
              style={{
                maxWidth: '92vw',
                maxHeight: '88vh',
                display: 'block',
                borderRadius: 'var(--r-lg)',
                boxShadow: 'var(--shadow-modal)',
              }}
            />
            <button
              type="button"
              className="btn btn-icon xs"
              onClick={() => setLightboxUrl(null)}
              style={{ position: 'absolute', top: 10, right: 10 }}
              aria-label="关闭大图"
            >
              <X size={16} />
            </button>
          </div>
        </div>
      )}

    </div>
  );
};

export default ChatView;

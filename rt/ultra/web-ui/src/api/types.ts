// Exact TypeScript types mirroring sm75-console Rust structs (v0.2.2 contract)
// Strictly additive & backward-compatible across v0.2.2 contract updates.

export type NavRoute =
  | 'workbench'
  | 'chat'
  | 'models'
  | 'monitor'
  | 'testing'
  | 'usage'
  | 'plugins'
  | 'settings';

export type WorkspaceMode = 'agent' | 'direct';

export type ModelsTab = 'configs' | 'local' | 'search';

export type PluginsTab = 'mcp' | 'skills' | 'eval';

export type SettingsTab =
  | 'appearance'
  | 'sampling'
  | 'account'
  | 'workspaces'
  | 'users'
  | 'security'
  | 'storage'
  | 'audit';

export type TestTab = 'benchlocal' | 'speedtest';

export type ThemeMode = 'dark' | 'light';

// ============================================================================
// Auth, RBAC, Preferences & Workspaces
// ============================================================================

export interface AuthPrincipal {
  userId: string;
  username: string;
  displayName: string;
  role: 'admin' | 'user' | 'pending' | 'disabled';
  status: string;
  ownsHost: boolean;
  method: string;
  expiresAt: number | null;
}

export interface PublicUser {
  id: string;
  username: string;
  displayName: string;
  role: 'admin' | 'user' | 'pending' | 'disabled';
  status: string;
  ownsHost: boolean;
  createdAt: number;
  updatedAt: number;
  lastLoginAt: number | null;
}

export interface WorkspaceRow {
  id: string;
  name: string;
  description: string;
  ownerId: string;
  isPersonal: boolean;
  memberRole: string | null;
  createdAt: number;
  updatedAt: number;
}

export interface WorkspaceMemberRow {
  workspaceId: string;
  userId: string;
  username: string;
  displayName: string;
  role: string;
  createdAt: number;
}

export interface AuthMeResponse {
  authenticated: boolean;
  user: AuthPrincipal | null;
  accountConfigured: boolean;
  allowRegistration: boolean;
  workspaces: WorkspaceRow[];
  version: string;
  dshWorkerReady?: boolean;
  dshDefaultWorkspaceId?: string | null;
}

export interface DefaultSamplingConfig {
  temperature?: number | null;
  top_p?: number | null;
  top_k?: number | null;
  min_p?: number | null;
  max_tokens?: number | null;
  presence_penalty?: number | null;
  frequency_penalty?: number | null;
  repetition_penalty?: number | null;
  system_prompt?: string | null;
  apply_to_gateway?: boolean;
}

export interface ResolvedModelRoots {
  modelscopeModelsDir: string;
  huggingfaceModelsDir: string;
  scannedRoots: string[];
  packCacheDir: string;
}

export interface UserPreferences {
  theme?: ThemeMode | string;
  fontPx?: number;
  sidebarCollapsed?: boolean;
  defaultRoute?: NavRoute;
  samplingPresets?: unknown[];
  defaultSampling?: DefaultSamplingConfig | null;
  effectiveSampling?: DefaultSamplingConfig | null;
  globalDefaultSampling?: DefaultSamplingConfig | null;
  [key: string]: unknown;
}

export interface ApiKeyRow {
  id: string;
  userId: string;
  name: string;
  keyPrefix: string;
  allowedModels: string[];
  rpmLimit: number;
  revokedAt: number | null;
  lastUsedAt: number | null;
  totalRequests: number;
  totalPromptTokens: number;
  totalCompletionTokens: number;
  createdAt: number;
}

export interface AuditLogRow {
  id: number;
  userId: string | null;
  username: string;
  action: string;
  target: string;
  detail: Record<string, unknown>;
  peerIp: string;
  createdAt: number;
}

export interface ConsoleSettingsResponse {
  modelRoot?: string;
  cacheRoot?: string;
  defaultProfile?: string;
  defaultChatProfile?: string;
  autoStart?: boolean;
  source?: 'huggingface' | 'modelscope' | string;
  allowRegistration?: boolean;
  autoApproveRegistration?: boolean;
  defaultSampling?: DefaultSamplingConfig | null;
  packCacheMaxGb?: number;
  packCacheQuotaMode?: 'auto' | 'manual' | 'unlimited' | string;
  resolvedRoots?: ResolvedModelRoots;
  hostGpuCount?: number;
  hostGpuTotalMiB?: number | null;
  version: string;
}

export type ConsoleSettings = ConsoleSettingsResponse;

export interface ConsoleSettingsUpdateRequest {
  modelRoot?: string;
  cacheRoot?: string;
  defaultProfile?: string;
  defaultChatProfile?: string;
  autoStart?: boolean;
  source?: 'huggingface' | 'modelscope' | string;
  allowRegistration?: boolean;
  autoApproveRegistration?: boolean;
  defaultSampling?: DefaultSamplingConfig | null;
  packCacheMaxGb?: number;
  packCacheQuotaMode?: 'auto' | 'manual' | 'unlimited' | string;
  [key: string]: unknown;
}

// ============================================================================
// .sm75pack Cache Governance (v0.2.2-beta6..beta12)
// ============================================================================

export interface PackCacheGroup {
  fingerprintShort: string;
  tpSize?: number | null;
  epSize?: number | null;
  dcpSize?: number | null;
  arch?: string | null;
  quant?: string | null;
  modelName?: string | null;
  precisionMode?: string | null;
  hasMtpSidecar?: boolean;
  rankCount: number;
  totalBytes: number;
  mtimeMs: number;
  inUse: boolean;
  files: string[];
}

export interface PackCacheTempFile {
  name: string;
  sizeBytes: number;
  mtimeMs: number;
  locked: boolean;
}

export interface PackCacheSummary {
  cacheDir: string;
  maxGb: number;
  quotaMode?: 'auto' | 'manual' | 'unlimited' | string;
  effectiveQuotaBytes?: number;
  orphanLockCount?: number;
  totalBytes: number;
  totalPackBytes: number;
  staleTmpBytes: number;
  availableDiskBytes?: number | null;
  activeFingerprint?: string | null;
  engineBusy?: boolean;
  groups: PackCacheGroup[];
  staleTemps: PackCacheTempFile[];
}

export interface PackCachePruneRequest {
  mode: 'stale_tmp' | 'all_inactive' | 'fingerprints' | 'quota' | 'orphan_locks';
  fingerprints?: string[];
  maxGb?: number;
}

export interface PackCachePruneResult {
  ok: boolean;
  removedFiles: number;
  removedGroups: number;
  removedLocks?: number;
  freedBytes: number;
  remainingBytes: number;
  skippedActive?: string[];
}

export interface SecurityResponse {
  accountConfigured: boolean;
  username: string;
  networks: string[];
  allowRegistration: boolean;
  autoApproveRegistration: boolean;
  peer: string;
}

// ============================================================================
// Chat, Conversations & Attachments
// ============================================================================

export interface ConversationRow {
  id: string;
  workspaceId: string;
  userId: string;
  title: string;
  profileId: string;
  modelName: string;
  systemPrompt: string;
  sampling: SamplingParams;
  createdAt: number;
  updatedAt: number;
}

export interface SamplingParams {
  temperature?: number;
  top_p?: number;
  top_k?: number;
  min_p?: number;
  presence_penalty?: number;
  frequency_penalty?: number;
  repetition_penalty?: number;
  max_tokens?: number;
  seed?: number;
  reasoning_effort?: 'off' | 'low' | 'medium' | 'high' | 'xhigh';
}

export interface MessageContentPartText {
  type: 'text';
  text: string;
}

export interface MessageContentPartMedia {
  type: 'image' | 'video';
  attachmentId: string;
  filename?: string;
  mime?: string;
}

export type MessageContentPart = MessageContentPartText | MessageContentPartMedia;
export type MessageContent = string | MessageContentPart[];

export interface MessageRow {
  id: string;
  conversationId: string;
  role: 'user' | 'assistant' | 'system';
  content: MessageContent;
  reasoningContent?: string | null;
  usage?: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
    cached_tokens?: number;
  } | null;
  finishReason?: string;
  interrupted?: boolean;
  createdAt: number;
}

export interface AttachmentRow {
  id: string;
  userId: string;
  workspaceId: string | null;
  conversationId: string | null;
  kind: 'image' | 'video';
  mime: string;
  filename: string;
  sizeBytes: number;
  width: number | null;
  height: number | null;
  format: string | null;
  createdAt: number;
}

// ============================================================================
// Engine Config, Single-Source Tuning & Profile Resolution (C-701 ~ C-703)
// ============================================================================

export type PrecisionMode = 'fp16_quality' | 'int8_speed' | 'custom';

export interface RtConfig {
  model_path: string;
  served_model_name: string;
  arch: 'qwen4' | 'qwen38' | 'muse_glimmer' | string;
  quant: 'nvfp4' | 'fp8' | string;
  tp: number;
  dp: number;
  ep: number;
  dcp: number;
  cuda_visible_devices: string;
  max_model_len: number;
  max_num_seqs: number;
  gpu_memory_utilization: number;
  spec_method: 'off' | 'dflash2' | 'mtp' | 'dspark' | string;
  draft_model: string;
  num_speculative_tokens: number;
  spec_adaptive: boolean;
  kv_cache_dtype: 'fp8' | 'nvfp4' | 'fp16' | string;
  prefix_caching: boolean;
  muse_radix_slots?: number;
  kv_cpu_offload_gb: number;
  kv_offload_mode?: 'auto' | 'manual' | 'off' | string;
  dp_kv_p2p?: 'auto' | 'off' | 'on' | string;
  ssd_cache_enabled?: boolean;
  ssd_cache_dir: string;
  ssd_cache_max_gb: number;
  ssd_cache_interval_tokens: number;
  vision_mode: 'ephemeral' | 'resident' | 'off' | string;
  max_images_per_prompt: number;
  max_videos_per_prompt: number;
  video_fps: number;
  video_max_frames: number;
  image_embed_cache_mb: number;
  image_decode_concurrency: number;
  pack_cache_mode: 'auto' | 'readonly' | 'off' | 'rebuild' | string;
  pack_cache_dir: string;
  pack_cache_max_gb?: number;
  pack_read_threads: number;
  pack_async_commit: boolean;
  load_prefetch_budget_gb: number;
  ple_ram_mode: 'auto' | 'ram' | 'mmap' | string;
  host_malloc_trim_secs: number;
  precision_mode?: PrecisionMode | string;
  dense_quant: 'fp16' | 'int8-group128' | 'w8a16' | string;
  lm_head_quant: 'fp16' | 'w8a16' | 'int8-group128' | string;
  prefill_ar_dtype?: 'fp16' | 'int8' | string;
  qsa_indexer_dtype?: 'fp16' | 'int8' | string;
  moe_prefill_accum?: 'auto' | 'fp32' | 'fp16_prescaled' | string;
  int8_sqnr_min_db: number;
  prefill_chunk_mode: 'auto' | '12288' | '5120' | 'locked_2048' | string;
  max_num_batched_tokens: number | null;
  long_prefill_token_threshold: number;
  prefill_ws_mb: string;
  dual_fp16_cache: 'auto' | 'on' | 'off' | string;
  disable_cuda_graph: boolean;
  p2p_dma_mode: 'auto' | 'on' | 'off' | 'pinned' | 'direct' | string;
  prefill_ar_route: 'auto' | 'nccl' | 'direct_p2p' | 'hier_p2p' | 'host_pinned_async' | 'host_pinned_pipelined' | string;
  prefill_hc_sp: 'auto' | 'on' | 'off' | string;
  request_timeout_secs: number;
  max_body_bytes: number;
  worker_spin_us: number;
  power_mode: 'pstate' | 'off' | string;
  pstate_idle_secs: number;
  extra_args: string[];
  extra_env: Record<string, string>;
  // v0.2.2-beta2..beta8 additive parametric fields (optional for full compat)
  preset?: string;
  skinny_moe_nvfp4?: 'auto' | 'on' | 'off' | string;
  prefill_pingpong?: 'auto' | 'on' | 'off' | string;
  pool3_max_slots?: number | null;
  pool3_host_spill_slots?: number | null;
  enable_premix_l2?: boolean;
  l2_state_max_slots?: number | null;
  cuda_graph_capture_sizes?: string;
  idle_coalesce_ms?: number | null;
  qsa_bq2_min_vis?: number | null;
  moe_nvfp4_2cta?: 'auto' | 'on' | 'off' | string;
  moe_top_k?: number | null;
  pix_group_size?: number | null;
  packed_prefill_enabled?: 'auto' | 'on' | 'off' | string;
  packed_prefill_wait_ms?: number;
  packed_prefill_min_decode?: number;
  packed_prefill_max_batch?: number;
  packed_prefill_max_tokens?: number;
  packed_prefill_min_len?: number;
  dp_max_queued_token_imbalance?: number | null;
  image_allowed_hosts?: string;
  toolcall_parser?: string;
  toolcall_forward_unknown?: boolean;
  toolcall_compat_mode?: boolean;
  aot_lib_path?: string;
  humming_lib_path?: string;
  profile_layers?: boolean;
  fp8_half_ring?: 'auto' | 'on' | 'off' | string;
}

export interface ProfileRecord {
  id: string;
  name: string;
  isBuiltin: boolean;
  isPersonal: boolean;
  ownerId: string | null;
  modelFamily: string;
  format: string;
  engineRuntime: string;
  rtConfig: RtConfig;
  updatedAt: number;
}

export type ParamSource =
  | 'cli'
  | 'config_json'
  | 'preset'
  | 'env'
  | 'hw_auto'
  | 'default'
  | 'locked';

export interface ResolvedParamEntry {
  key: string;
  cliFlag?: string;
  requested: unknown;
  effective: unknown;
  source: ParamSource | string;
  reason: string;
  isAuto?: boolean;
  locked?: boolean;
  warning?: string | null;
}

export interface CapacityEstimate {
  perGpuVramMiB?: number | null;
  totalVramMiB?: number | null;
  weightsMiB?: number | null;
  kvBudgetMiB?: number | null;
  kvTokensPerGpu?: number | null;
  kvPoolTokensTotal?: number | null;
  cpuOffloadGiB?: number | null;
  prefillWsMiB?: number | null;
  maxSafeCtxTokens?: number | null;
  estimatedConcurrency?: number | null;
  notes?: string[];
  [key: string]: unknown;
}

export interface ActiveDebugOverride {
  name: string;
  value: string;
  defaultValue?: string;
  reason?: string;
}

export interface CascadeSuggestion {
  key: keyof RtConfig | string;
  currentValue: unknown;
  suggestedValue: unknown;
  reason: string;
}

export interface ProfileResolveRequest {
  profileId?: string;
  arch?: string;
  preset?: string;
  rtConfig: Partial<RtConfig>;
  hardwareOverride?: {
    gpuCount?: number;
    perGpuMiB?: number;
    hostRamGiB?: number;
    switchFullMesh?: boolean;
  };
}

export interface ProfileResolveResponse {
  ok: boolean;
  schemaHash?: string;
  configFingerprint?: string;
  resolved: Record<string, ResolvedParamEntry>;
  reproducibleCliMinimal: string;
  reproducibleCliFull: string;
  cliArgsMinimal?: string[];
  cliArgsFull?: string[];
  configJson?: Record<string, unknown>;
  capacityEstimate: CapacityEstimate | null;
  validationErrors: string[];
  validationWarnings?: string[];
  suggestedCascade: CascadeSuggestion[];
  activeDebugOverrides?: ActiveDebugOverride[];
}

export interface EffectiveRuntimeConfig {
  available: boolean;
  schemaHash?: string;
  configFingerprint?: string;
  preset?: string | null;
  servedModelName?: string | null;
  arch?: string | null;
  tp?: number | null;
  dp?: number | null;
  ep?: number | null;
  dcp?: number | null;
  hardware?: Record<string, unknown> | null;
  resolved?: Record<string, ResolvedParamEntry | unknown>;
  effective?: Record<string, unknown>;
  capacityEstimate?: CapacityEstimate | null;
  reproducibleCliMinimal?: string | null;
  reproducibleCliFull?: string | null;
  activeDebugOverrides?: ActiveDebugOverride[];
  debugOverridesActive?: boolean;
  beta9_fast_paths?: Record<string, boolean>;
  beta9FastPaths?: Record<string, boolean>;
  fetchedAtMs?: number;
  error?: string | null;
}

export interface ProfileExportBundle {
  schemaVersion?: string;
  exportedAt?: number;
  profiles: ProfileRecord[];
}

export interface ProfileImportRequest {
  profiles?: Array<Partial<ProfileRecord> & { rtConfig: RtConfig }>;
  profile?: Partial<ProfileRecord> & { rtConfig: RtConfig };
  overwrite?: boolean;
}

export interface SetDefaultProfileResponse {
  ok: boolean;
  defaultProfile: string;
  defaultChatProfile?: string;
}

// ============================================================================
// Runtime, Load Timing & Telemetry Events
// ============================================================================

export interface MediaLimits {
  maxImages: number;
  maxVideos: number;
  videoFps: number;
  videoMaxFrames: number;
  allowImage: boolean;
  allowVideo: boolean;
  allowAudio: boolean;
}

export interface TransitionState {
  fromProfileId: string | null;
  toProfileId: string;
  toProfileName: string;
  startedAtMs: number;
  stageStartedAtMs: number;
  currentStage: string;
  loadSource: string | null;
  completedStages: Record<string, number>;
  stopOldMs: number | null;
}

export interface LoadSummary {
  profile_id: string;
  profile_name: string;
  stop_old_ms: number;
  ple_ram_ms: number;
  pack_or_io_ms: number;
  h2d_quant_ms: number;
  kv_alloc_ms: number;
  cudagraph_warmup_ms: number;
  vision_load_ms: number;
  total_load_ms: number;
  load_source: string;
  ready_at_ms: number;
}

export interface LoadTimingInfo {
  active: boolean;
  startedAtMs: number | null;
  currentStage: string | null;
  loadSource: string | null;
  fromProfileId: string | null;
  toProfileName: string | null;
  completedStages: Record<string, number>;
  lastSummary: LoadSummary | null;
}

export interface RuntimeThinkingConfig {
  supported: boolean;
  defaultEffort: 'off' | 'low' | 'medium' | 'high' | 'xhigh' | string;
  efforts: Array<'off' | 'low' | 'medium' | 'high' | 'xhigh' | string>;
  supportsBudget?: boolean;
  thinkingBudgets?: Record<string, number>;
}

export interface RuntimeSnapshot {
  phase: string;
  profile: string | null;
  runningProfile: ProfileRecord | null;
  servedModelName: string | null;
  engineRuntime: string;
  transition: TransitionState | null;
  lastLoadSummary: LoadSummary | null;
  launch: {
    startedAtMs: number;
    pid: number | null;
    engineRuntime: string;
    command: string[];
  } | null;
  maxModelLen: number | null;
  kvPoolTokens: number | null;
  modalities: {
    text: boolean;
    image: boolean;
    video: boolean;
    audio: boolean;
  } | null;
  mediaLimits: MediaLimits | null;
  thinkingConfig?: RuntimeThinkingConfig | null;
  error: string | null;
  errorTail?: string[] | null;
  failedProfileId?: string | null;
  failedProfileName?: string | null;
  configFingerprint?: string | null;
  debugOverridesActive?: boolean;
  serverNowMs?: number;
}

export interface GpuInfo {
  index: number;
  uuid: string | null;
  name: string | null;
  usedMiB: number | null;
  totalMiB: number | null;
  util: number | null;
  temp: number | null;
  power: number | null;
  pstate: string | null;
  bdf: string | null;
  coreMHz: number | null;
  memoryMHz: number | null;
  pcieGen: number | null;
  pcieMaxGen: number | null;
  pcieWidth: number | null;
  pcieMaxWidth: number | null;
  rxKBps: number | null;
  txKBps: number | null;
  sparkline?: number[];
  utilSparkline?: number[];
  powerSparkline?: number[];
  tempSparkline?: number[];
  memSparkline?: number[];
}

export interface GpuTelemetryEvent {
  available: boolean;
  time: number;
  gpus: GpuInfo[];
  pcieSampling: string;
  powerState?: Record<string, unknown> | null;
  serverNowMs?: number;
}

export interface SpecPerPosEntry {
  pos: number;
  proposed?: number;
  accepted?: number;
  accept_rate: number | null;
}

export interface SpecAccountingSummary {
  proposed: number;
  accepted: number;
  delivered: number;
  verified: number;
  accept_rate: number | null;
  per_pos?: SpecPerPosEntry[];
  draft_tps?: number | null;
  mean_accepted_len?: number | null;
}

export interface SsdKvSummary {
  active: boolean;
  used_bytes: number;
  quota_bytes: number;
  restore_bytes_total: number;
  restore_mib_per_s: number;
  hit_tokens_total: number;
  skipped_quota_total: number;
  d2_defer_timeouts_total: number;
  usage_pct: number | null;
}

export interface L2StateSummary {
  capacity: number | null;
  used: number | null;
  demote: number;
  zero_copy_demote: number;
  promote: number;
  hit: number;
  evict: number;
}

export interface CpuOffloadSummary {
  active?: boolean;
  enabled?: boolean;
  capacity_bytes?: number;
  used_bytes?: number;
  usage_pct?: number | null;
  promote_total?: number;
  demote_total?: number;
  hit_tokens_total?: number;
  inversion_events?: number;
  inversion_ratio?: number | null;
  inversion_warning?: boolean;
  cpuBytes?: number | null;
  cpuTokens?: number | null;
  cpuChunks?: number | null;
  gpuTokens?: number | null;
  gpuUsagePct?: number | null;
  cpuUsagePct?: number | null;
  cpuWriteUsagePct?: number | null;
  cpuReadUsagePct?: number | null;
  loadBytes?: number | null;
  storeBytes?: number | null;
  loadTimeS?: number | null;
  storeTimeS?: number | null;
  loadBps?: number | null;
  storeBps?: number | null;
  deviceHits?: number | null;
  hostHits?: number | null;
  allocFailures?: number | null;
  evictions?: number | null;
  l1HotMirroredEvictions?: number | null;
  invertedCapacity?: boolean;
  diagTone?: string;
  diagText?: string;
  [key: string]: unknown;
}

export interface DpSharingSnapshot {
  dpCount: number;
  healthyIslands: number;
  routedRequests: number;
  prefixAffinityHits: number;
  overloadRedirects: number;
  unhealthyFailovers: number;
  affinityHitPct?: number | null;
  sharedL2CrossIslandTokens: number;
  peerP2pTokens: number;
  peerP2pBytesTx: number;
  peerP2pBytesRx: number;
  peerP2pThrottled: number;
  peerP2pActive: boolean;
}

export interface SpecPositionBar {
  position: number;
  count: number;
  ratePct: number | null;
}

export interface SpecDecodeSnapshot {
  available?: boolean;
  drafts?: number | null;
  draftTokens?: number | null;
  acceptedTokens?: number | null;
  acceptRatePct?: number | null;
  meanAcceptLength?: number | null;
  positions?: SpecPositionBar[];
}

export interface MonitorTotals {
  promptTokens?: number | null;
  generationTokens?: number | null;
  totalTokens?: number | null;
  cachedPromptTokens?: number | null;
  prefixHitPct?: number | null;
  deviceCachedTokens?: number | null;
  hostCachedTokens?: number | null;
  requestSuccess?: number | null;
  requestSuccessStop?: number | null;
  requestSuccessLength?: number | null;
  requestSuccessAbort?: number | null;
  preemptions?: number | null;
}

export interface MetricsTickEvent {
  profileId: string;
  sampledAt: number;
  fresh: boolean;
  gap: boolean;
  prefill: number | null;
  decode: number | null;
  kv: number | null;
  running: number;
  waiting: number;
  cacheHit: number | null;
  l2_state: L2StateSummary | null;
  pack_cache: {
    hit: boolean;
    load_seconds: number | null;
    bytes: number | null;
  } | null;
  spec_accounting: SpecAccountingSummary | null;
  ssd_kv: SsdKvSummary | null;
  cpu_offload?: CpuOffloadSummary | null;
  dp_sharing?: DpSharingSnapshot | null;
  serverNowMs?: number;
}

export interface JobUpdateEvent {
  id: string;
  kind: string;
  state: string;
  repo?: string;
  provider?: string;
  exitCode?: number | null;
  logTail?: string;
  progressPct?: number | null;
  updatedAt?: number;
  serverNowMs?: number;
}

// ============================================================================
// Monitor Snapshot, Histograms, Hardware P2P & Diagnostics (B2-W1A-N2)
// ============================================================================

export type MonitorWindow = 60 | 300 | 900 | 'all' | '60' | '300' | '900';

export interface HistogramBucket {
  le: number | string;
  count: number;
  delta?: number;
  pct?: number;
}

export interface LatencyHistogram {
  key: string;
  label: string;
  unit: string;
  count: number;
  sum: number;
  mean: number | null;
  p50: number | null;
  p90: number | null;
  p99: number | null;
  buckets: HistogramBucket[];
}

export interface LengthHistogram {
  key: string;
  label: string;
  unit: string;
  count: number;
  sum: number;
  mean: number | null;
  p50: number | null;
  p90: number | null;
  p99: number | null;
  buckets: HistogramBucket[];
}

export interface RuntimeConfigInfoSummary {
  schemaHash?: string;
  configFingerprint?: string;
  preset?: string;
  arch?: string;
  quant?: string;
  tp?: number | string;
  dp?: number | string;
  ep?: number | string;
  dcp?: number | string;
  kvCacheDtype?: string;
  kv_cache_dtype?: string;
  spec_method?: string;
  spec_adaptive?: string;
  max_model_len?: string;
  prefillArRoute?: string;
  p2pDmaMode?: string;
  prefillChunk?: number | string;
  prefillWsMb?: number | string;
  debugOverrides?: boolean;
  labels?: Record<string, string>;
  [key: string]: unknown;
}

export interface MonitorSeriesPoint {
  t: number;
  ts?: number;
  prefill: number | null;
  decode: number | null;
  kv: number | null;
  running: number;
  waiting: number;
  cacheHit: number | null;
  prefillTps?: number | null;
  decodeTps?: number | null;
  kvPct?: number | null;
  prefixHitPct?: number | null;
  specAcceptPct?: number | null;
  specAcceptLen?: number | null;
  ttftMs?: number | null;
  ttftP50Ms?: number | null;
  itlP50Ms?: number | null;
  tpotMs?: number | null;
  tpotP50Ms?: number | null;
  gpuPowerW?: number | null;
  gpuTempC?: number | null;
  gap?: boolean;
}

export interface MonitorGpuKvSummary {
  totalTokens?: number | null;
  usedTokens?: number | null;
  usagePct?: number | null;
  blockSize?: number | null;
  numGpuBlocks?: number | null;
  numCpuBlocks?: number | null;
  prefixHitPct?: number | null;
  preemptionsTotal?: number | null;
}

export interface PrefillStageItem {
  stage: string;
  label: string;
  windowSecs: number;
  windowPct: number;
  lastStepMs: number;
  lastStepPct: number;
}

export interface PrefillFastPathStatus {
  hcFp16Fused: boolean;
  qsaRev32k: boolean;
  splitIndexQk: boolean;
  moeGdnStrided: boolean;
  asyncAgI32: boolean;
  fp8HalfRing: boolean;
  sp4L0Ple: boolean;
  hcInt8Imma?: boolean;
  prefillArI8?: boolean;
  qsaIndexerI8?: boolean;
  moeFp16Prescaled?: boolean;
}

export interface PrefillStageTelemetry {
  lastStepTokens: number;
  lastStepMaxVis: number;
  lastStepTotalMs: number;
  lastStepTokPerS: number;
  windowTotalSecs: number;
  fastPaths: PrefillFastPathStatus;
  stages: PrefillStageItem[];
}

export interface MonitorSnapshot {
  ok?: boolean;
  available?: boolean;
  fresh?: boolean;
  profileId: string | null;
  modelName?: string | null;
  window: MonitorWindow;
  windowSecs?: number | null;
  windowLabel?: string;
  scheme?: 'A' | string;
  sampledAt: number;
  sampleCount: number;
  pointCount?: number;
  coverageSecs?: number;
  persistedPoints?: number;
  counterResetAt?: number | null;
  engineSleepState?: string;
  pstateMode?: string;
  stale?: boolean;
  hostRamGiB?: number | null;
  hostRamFreeGiB?: number | null;
  cpuCores?: number | null;
  startupStagesSecs?: Record<string, number>;
  totals?: MonitorTotals | null;
  specDecode?: SpecDecodeSnapshot | null;
  prefillStages?: PrefillStageTelemetry | null;
  summary: {
    prefillTokPerS: number | null;
    decodeTokPerS: number | null;
    kvPct: number | null;
    cacheHitPct: number | null;
    running: number;
    waiting: number;
    ttftP50Ms?: number | null;
    ttftP99Ms?: number | null;
    tpotP50Ms?: number | null;
    tpotP99Ms?: number | null;
    requestsTotal?: number;
    requestsSuccess?: number;
    requestsError?: number;
    [key: string]: unknown;
  };
  kpis?: Record<string, unknown> | null;
  kvCapacity?: Record<string, unknown> | null;
  series: MonitorSeriesPoint[];
  latencyHistograms: LatencyHistogram[];
  lengthHistograms: LengthHistogram[];
  gpuKv: MonitorGpuKvSummary | null;
  l2State: L2StateSummary | null;
  cpuOffload: CpuOffloadSummary | null;
  ssdKv: SsdKvSummary | null;
  dpSharing?: DpSharingSnapshot | null;
  packCache: {
    hit: boolean;
    load_seconds: number | null;
    bytes: number | null;
    mode?: string | null;
    path?: string | null;
  } | null;
  specAccounting: SpecAccountingSummary | null;
  runtimeInfo?: Record<string, string> | null;
  runtimeConfigInfo: RuntimeConfigInfoSummary | null;
  serverNowMs?: number;
  [key: string]: unknown;
}

export interface LiveSummary {
  profileId: string | null;
  phase: string;
  prefill: number | null;
  decode: number | null;
  kv: number | null;
  cacheHit: number | null;
  running: number;
  waiting: number;
  gpuCount: number;
  maxTempC: number | null;
  totalPowerW: number | null;
  vramUsedMiB: number | null;
  vramTotalMiB: number | null;
  allP8: boolean;
  pstateLabel: string | null;
  pstateIdleSecsLeft?: number | null;
  serverNowMs?: number;
}

export interface HardwareP2pMatrix {
  available: boolean;
  labels: string[];
  matrix: string[][];
  legend?: Record<string, string>;
  raw?: string;
  sampledAt?: number;
}

export interface HardwarePcieLinkInfo {
  gen?: number | null;
  maxGen?: number | null;
  width?: number | null;
  maxWidth?: number | null;
  bdf?: string | null;
}

export interface HardwareGpuHistoryPoint {
  ts?: number;
  t?: number;
  time?: number;
  tempC?: number | null;
  powerW?: number | null;
  utilPct?: number | null;
  vramPct?: number | null;
  pcieRxKbps?: number | null;
  pcieTxKbps?: number | null;
}

export interface HardwareGpuDetail extends GpuInfo {
  sparkline?: number[];
  utilSparkline?: number[];
  powerSparkline?: number[];
  tempSparkline?: number[];
  memSparkline?: number[];
  pcieLink?: HardwarePcieLinkInfo | null;
  driverVersion?: string | null;
  computeCap?: string | null;
  memoryType?: string | null;
}

export interface HardwareSnapshot {
  available: boolean;
  fresh?: boolean;
  time?: number;
  gpus: HardwareGpuDetail[];
  pcieSampling?: string;
  unavailableReason?: string | null;
  driverVersion?: string | null;
  cudaVersion?: string | null;
  hostRamGiB?: number | null;
  hostRamFreeGiB?: number | null;
  cpuCores?: number | null;
  coverageSecs?: number;
  pointCount?: number;
  counterResetAt?: number | null;
  engineSleepState?: string;
  pstateMode?: string;
  startupStagesSecs?: Record<string, number>;
  p2p?: HardwareP2pMatrix | string[][] | null;
  p2pMatrix?: HardwareP2pMatrix | null;
  p2pMeaning?: string | null;
  topology?: unknown;
  switchFullMesh?: boolean | null;
  history?: Record<string | number, HardwareGpuHistoryPoint[]> | null;
  runtimeConfigInfo?: RuntimeConfigInfoSummary | null;
  powerState?: Record<string, unknown> | null;
  serverNowMs?: number;
  [key: string]: unknown;
}

export interface DiagnosticResult {
  ok: boolean;
  available: boolean;
  status: string;
  command: string;
  data?: unknown;
  raw?: string;
  error?: string;
  exitCode?: number | null;
}

export type DoctorReport = DiagnosticResult & {
  checks?: Array<{
    name: string;
    status: 'ok' | 'warn' | 'fail' | string;
    detail?: string;
    value?: unknown;
  }>;
};

export type DiagnosticsPlan = DiagnosticResult & {
  profileId?: string | null;
  effectiveArgs?: string[];
  capacityEstimate?: CapacityEstimate | null;
};

export interface EngineLogsResponse {
  profileId?: string;
  text: string;
  offset: number;
  size: number;
  reset: boolean;
}

// ============================================================================
// RT Schema
// ============================================================================

export interface RtSchemaParam {
  key: keyof RtConfig;
  tier: 1 | 2 | 3;
  group: string;
  label: string;
  type: 'string' | 'enum' | 'enum_int' | 'int' | 'int_optional' | 'float' | 'bool' | 'string_array' | 'string_map';
  cli: string;
  env: string;
  default: unknown;
  models: string[];
  constraints: {
    required?: boolean;
    options?: Array<string | number>;
    optionLabels?: Record<string, string>;
    presets?: number[];
    hint?: string;
    description?: string;
    museOptions?: string[];
    qwen38Options?: string[];
    museLocked?: string | number;
    museMax?: number;
    autoValue?: number;
    min?: number;
    max?: number;
    step?: number;
    dflash2Default?: number;
    dependsOn?: Record<string, string[]>;
    placeholder?: string;
    defaultOff?: boolean;
    losslessOnly?: boolean;
    losslessArGuard?: boolean;
    forbiddenFlags?: string[];
  };
}

export interface DetectedDraftModelInfo {
  id: string;
  name: string;
  path: string;
  archHint?: string | null;
  source?: string;
}

export interface RtSchemaResponse {
  schemaVersion: string;
  schemaHash?: string;
  arch: string;
  detectedDraftModelsByArch?: Record<string, DetectedDraftModelInfo[]>;
  hardware: {
    gpuCount: number;
    perGpuMiB: number | null;
    vramTier: string;
    hostRamGiB?: number | null;
    switchFullMesh?: boolean | null;
  };
  presets: {
    '4xT10': RtConfig;
    '2xT10': RtConfig;
    '8xT10': RtConfig;
    '24G': RtConfig;
    recommendedLong: RtConfig;
    recommendedMulti: RtConfig;
    [key: string]: RtConfig;
  };
  tiers: Array<{
    tier: 1 | 2 | 3;
    id: string;
    title: string;
    defaultExpanded: boolean;
  }>;
  parameters: RtSchemaParam[];
}

// ============================================================================
// Models, Downloads & Unified Active Jobs
// ============================================================================

export interface LocalModelEntry {
  id: string;
  name: string;
  path: string;
  format: string;
  modelType: string | null;
  context: number | null;
  weightGiB: number | null;
  role: string;
  source: string;
}

export interface RemoteModelItem {
  id: string;
  name: string;
  downloads: number | null;
  likes: number | null;
  task: string;
  tags: string[];
}

export interface ModelsSearchResponse {
  provider: string;
  page: number;
  pageSize?: number;
  total?: number | null;
  more: boolean;
  items: RemoteModelItem[];
}

export interface JobRow {
  id: string;
  kind: string;
  state: string;
  payload: Record<string, unknown>;
  logText: string;
  exitCode: number | null;
  createdAt: number;
  finishedAt: number | null;
  progressPct?: number | null;
}

export type ActiveJobKind = 'download' | 'benchlocal' | 'speedtest' | 'model_switch' | 'other';

export interface ActiveJobSummary {
  id: string;
  kind: ActiveJobKind;
  title: string;
  subtitle?: string;
  state: 'queued' | 'running' | 'complete' | 'failed' | 'cancelled' | string;
  progressPct: number | null;
  done?: number;
  total?: number;
  logTail?: string;
  startedAtMs?: number | null;
  finishedAtMs?: number | null;
  cancellable: boolean;
}

export type UsageRange = 'today' | '7d' | '30d' | 'all';

export type UsageSource = 'all' | 'workbench' | 'chat' | 'api';

export type UsageRowSource = 'workbench' | 'chat' | 'api' | string;

export interface UsageQueryParams {
  range?: UsageRange;
  model?: string;
  apiKeyId?: string;
  userId?: string;
  source?: UsageSource;
  search?: string;
  page?: number;
  pageSize?: number;
  limit?: number;
}

export interface UsageRow {
  id: number;
  userId: string | null;
  apiKeyId: string | null;
  model: string;
  source?: UsageRowSource;
  workspaceId?: string;
  conversationId?: string;
  promptTokens: number;
  completionTokens: number;
  cachedTokens?: number;
  reasoningTokens?: number;
  statusCode: number;
  durationMs: number;
  ttftMs?: number;
  decodeTps?: number;
  toolCalls?: number;
  toolErrors?: number;
  toolMs?: number;
  retries?: number;
  createdAt: number;
}

export interface UsageKpis {
  totalRequests: number;
  errorRequests: number;
  totalTokens: number;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  reasoningTokens: number;
  /** Cache hit percentage 0..100 */
  cacheHitRate: number;
  cacheHealthGrade: 'A' | 'B' | 'C' | 'D' | 'N/A' | string;
  /** Distinct active clock hours within the selected range */
  activeHours: number;
  avgTtftMs: number;
  avgLatencyMs: number;
  avgDecodeTps: number;
  toolCalls: number;
  toolErrors: number;
  totalToolMs: number;
  retries: number;
  trackedConversations: number;
}

export interface UsageModelBreakdown {
  model: string;
  requests: number;
  errorRequests: number;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  reasoningTokens: number;
  totalTokens: number;
  /** Share of total tokens 0..100 */
  sharePct: number;
  avgTtftMs: number;
  avgLatencyMs: number;
  avgDecodeTps: number;
  /** Cache hit percentage 0..100 */
  cacheHitRate: number;
  /** Reasoning tokens / completion tokens percentage 0..100 */
  reasoningRatio: number;
  toolCalls: number;
  toolErrors: number;
  retries: number;
}

export interface UsageDailyByModelItem {
  date: string;
  totalTokens: number;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  requests: number;
  models: Record<string, number>;
}

export interface UsageSourceBreakdown {
  source: UsageRowSource;
  requests: number;
  totalTokens: number;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  avgTtftMs: number;
}

export interface UsageKeyBreakdown {
  apiKeyId: string;
  name: string;
  keyPrefix: string;
  requests: number;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  totalTokens: number;
  avgTtftMs: number;
}

export interface UsageUserBreakdown {
  userId: string;
  username: string;
  displayName: string;
  requests: number;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  totalTokens: number;
  avgTtftMs: number;
}

export interface UsageConversationBreakdown {
  id: string;
  title: string;
  source: UsageRowSource;
  workspaceId: string;
  model: string;
  requests: number;
  totalTokens: number;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  reasoningTokens: number;
  totalDurationMs: number;
  modelMs: number;
  toolMs: number;
  avgTtftMs: number;
  toolCalls: number;
  toolErrors: number;
  retries: number;
  lastAt: number;
}

export interface UsageSummaryResponse {
  range?: UsageRange | string;
  totalRequests: number;
  totalPromptTokens: number;
  totalCompletionTokens: number;
  totalCachedTokens?: number;
  summary?: {
    totalRequests: number;
    totalPromptTokens: number;
    totalCompletionTokens: number;
    totalCachedTokens: number;
    totalTokens: number;
    totalReasoningTokens: number;
  };
  kpis: UsageKpis;
  byModel: UsageModelBreakdown[];
  dailyByModel: UsageDailyByModelItem[];
  bySource: UsageSourceBreakdown[];
  byKey: UsageKeyBreakdown[];
  byUser: UsageUserBreakdown[];
  conversations: UsageConversationBreakdown[];
  recent: UsageRow[];
  totalRecentCount: number;
  page: number;
  pageSize: number;
}

export type UsageSummary = UsageSummaryResponse;

export interface DshWorkerSummary {
  userId: string;
  username?: string;
  displayName?: string;
  workspaceId: string;
  workspaceName?: string | null;
  workspaceDescription?: string | null;
  isPersonal?: boolean;
  port?: number | null;
  role: string;
  ownsHost?: boolean;
  ready: boolean;
  startedAtMs: number;
  lastActiveMs: number;
}

// ============================================================================
// DSH Deep-Fusion Capabilities (v0.2.2-beta4)
// ============================================================================

export interface DshOverview {
  ok: boolean;
  workspaceId: string;
  workspaceName: string;
  workerState: 'running' | 'standby';
  busy: boolean;
  harnessVersion: string;
  activeModel?: string | null;
  defaultThinkingEffort?: string | null;
  mcpCount: number;
  enabledMcpCount: number;
  pluginCount: number;
  skillCount: number;
  sessionCount: number;
}

export interface DshMcpServer {
  id: string;
  transport: 'stdio' | 'streamable-http';
  command?: string;
  args?: string[];
  envKeys?: string[];
  envRedacted?: Record<string, string>;
  cwd?: string;
  url?: string;
  headerKeys?: string[];
  enabled: boolean;
  toolLoading?: 'eager' | 'on-demand';
  toolCount?: number;
  connected?: boolean;
}

export interface DshMcpServerInput {
  transport: 'stdio' | 'streamable-http';
  command?: string;
  args?: string[];
  env?: Record<string, string>;
  cwd?: string;
  url?: string;
  headers?: Record<string, string>;
  enabled?: boolean;
  toolLoading?: 'eager' | 'on-demand';
}

export interface DshPluginItem {
  id: string;
  name: string;
  description?: string | null;
  version?: string | null;
  enabled: boolean;
  protected?: boolean;
  source?: string | null;
  installed?: boolean;
  category?: string;
}

export interface DshSessionItem {
  id: string;
  title: string;
  createdAt?: number | null;
  updatedAt?: number | null;
  archived?: boolean;
  busy?: boolean;
  active?: boolean;
  messageCount?: number | null;
}

export interface DshSessionsResponse {
  ok?: boolean;
  workspaceId?: string;
  workerRunning?: boolean;
  sessions: DshSessionItem[];
}

export interface UnifiedSessionItem {
  kind: WorkspaceMode;
  id: string;
  title: string;
  updatedAt: number;
  createdAt?: number;
  busy?: boolean;
  archived?: boolean;
  active?: boolean;
  messageCount?: number | null;
}

export interface WorkspaceSkill {
  slug: string;
  name: string;
  description?: string | null;
  source: 'workspace' | 'bundled' | string;
  editable: boolean;
  content?: string | null;
  path?: string | null;
}

// ============================================================================
// BenchLocal Full Contract (v0.2.2-beta3)
// ============================================================================

export type BenchLocalEffort =
  | 'off'
  | 'low'
  | 'medium'
  | 'high'
  | 'xhigh'
  | 'default'
  | 'budget'
  | '';

export interface BenchLocalDetailCard {
  /** Field emitted by catalog.json */
  title?: string;
  /** Field emitted by catalog.json */
  content?: string;
  /** Alias supported for normalized display cards */
  label?: string;
  /** Alias supported for normalized display cards */
  text?: string;
}

export interface BenchLocalPackScenario {
  id: string;
  name?: string;
  title?: string;
  category?: string;
  difficulty?: string;
  description?: string;
  promptText?: string;
  detailCards?: BenchLocalDetailCard[];
}

export interface BenchLocalPack {
  id: string;
  name?: string;
  label?: string;
  description?: string;
  version?: string;
  defaultSelected?: boolean;
  count?: number;
  scenarioCount?: number;
  requiresExecution?: boolean;
  executionRole?: string;
  samplingDefaults?: Record<string, number | boolean | string | null>;
  capabilities?: Record<string, unknown>;
  verifier?: string;
  sourceDigest?: string;
  scorerVersion?: string;
  repository?: string;
  scenarios?: BenchLocalPackScenario[];
}

export interface BenchLocalSampling {
  samplingSource?: 'model' | 'pack' | 'auto' | 'custom' | string;
  request_timeout_seconds?: number | null;
  effort?: BenchLocalEffort;
  thinking?: boolean | 'on' | 'off' | 'default' | 'low' | 'medium' | 'high' | 'xhigh' | '';
  thinking_token_budget?: number | null;
  temperature?: number | null;
  top_p?: number | null;
  top_k?: number | null;
  min_p?: number | null;
  presence_penalty?: number | null;
  frequency_penalty?: number | null;
  repetition_penalty?: number | null;
  max_tokens?: number | null;
  seed?: number | null;
}

export interface BenchLocalPreset {
  id?: string;
  name: string;
  options?: (BenchLocalSampling & Record<string, unknown>) | Record<string, unknown>;
  sampling?: BenchLocalSampling;
  [k: string]: unknown;
}

export interface BenchLocalThinkingCapabilities {
  toggle?: boolean;
  budget?: boolean;
  effort?: string[];
  defaultEffort?: string;
  maxEffort?: string;
  parser?: string | null;
  reason?: string;
  [k: string]: unknown;
}

export interface BenchLocalScenarioResult {
  scenarioId: string;
  packId?: string;
  title?: string;
  status: string;
  score?: number | null;
  maxScore?: number | null;
  points?: number;
  maxPoints?: number;
  ttftMs?: number | null;
  elapsedMs?: number | null;
  durationMs?: number | null;
  promptTokens?: number | null;
  completionTokens?: number | null;
  prompt?: string;
  response?: string;
  reasoning?: string;
  output?: unknown;
  trace?: unknown;
  evaluation?: unknown;
  upstreamSummary?: string;
  note?: string;
  checks?: Array<{ name: string; pass: boolean; detail?: string }>;
  error?: string | null;
}

export interface BenchLocalJobSummary {
  id: string;
  name?: string;
  label?: string;
  state?: string;
  source?: string;
  protocol?: string;
  created?: number;
  createdAt?: number;
  completed?: number;
  finishedAt?: number;
  updated?: number;
  done?: number;
  total?: number;
  score?: number | null;
  overallScore?: number | null;
  packScores?: Record<string, number | null>;
  totalCases?: number;
  passedCases?: number;
  partialTest?: boolean;
  replayOf?: string | null;
  model?: { id?: string; name?: string; profileName?: string };
  selection?: string[];
  sampling?: BenchLocalSampling;
  options?: Record<string, unknown>;
  thinking?: boolean | string;
  suites?: Array<{
    id?: string;
    name?: string;
    label?: string;
    score?: number | null;
    done?: number;
    passed?: number;
    total?: number;
    results?: Array<{ scenarioId?: string; status?: string; score?: number }>;
  }>;
}

export interface BenchLocalJobDetail extends BenchLocalJobSummary {
  results?: BenchLocalScenarioResult[];
  traces?: Record<string, unknown>;
  config?: Record<string, unknown>;
  error?: string | null;
}

export interface BenchLocalStartRequest {
  name: string;
  packIds: string[];
  replayId?: string;
  scenarioSelection?: Record<string, string[]> | string[];
  samplingSource?: 'model' | 'pack' | 'auto' | 'custom' | string;
  request_timeout_seconds?: number | null;
  effort?: BenchLocalEffort;
  thinking_token_budget?: number | null;
  sampling?: BenchLocalSampling;
  thinking?: boolean | 'on' | 'off' | 'default' | 'low' | 'medium' | 'high' | 'xhigh' | '';
  options?: Record<string, unknown>;
}

export type BenchLocalRunPayload = BenchLocalStartRequest;

export type BenchLocalExportFormat = 'json' | 'csv' | 'markdown' | 'md';

export interface BenchLocalImportRequest {
  format?: string;
  report: unknown;
  name?: string;
}

export interface BenchLocalState {
  catalog: { packs?: BenchLocalPack[]; [k: string]: unknown };
  enabled: boolean;
  protocol?: string;
  reportKind?: string;
  packs?: BenchLocalPack[];
  packCount?: number;
  totalCases?: number;
  presets: BenchLocalPreset[];
  defaultPresets?: BenchLocalPreset[];
  thinkingBudgets?: Record<string, Record<string, number>>;
  capabilities?: BenchLocalThinkingCapabilities;
  currentModel: {
    running: boolean;
    loading: boolean;
    modelName: string | null;
    profileId?: string | null;
    profileName: string | null;
    arch?: string | null;
    quant?: string | null;
    maxModelLen?: number | null;
    capabilities?: BenchLocalThinkingCapabilities;
  };
  readiness: Record<string, { ready: boolean; reason: string; mode: string }>;
  readinessSummary?: Record<string, unknown>;
  jobs: BenchLocalJobSummary[];
  activeId: string | null;
}

export interface BenchLocalEvent {
  event:
    | 'run_started'
    | 'suite_started'
    | 'case_started'
    | 'case_heartbeat'
    | 'case_done'
    | 'suite_done'
    | 'run_done'
    | string;
  runId: string;
  state?: string;
  packId?: string;
  scenarioId?: string;
  status?: string;
  score?: number | null;
  scoringScore?: number | null;
  durationMs?: number | null;
  ttftMs?: number | null;
  promptTokens?: number | null;
  completionTokens?: number | null;
  attempts?: number | null;
  errorKind?: string | null;
  summary?: string | null;
  note?: string | null;
  done?: number;
  total?: number;
  liveTokens?: number;
  elapsedMs?: number;
  overallScore?: number | null;
  error?: string | null;
  updatedAt?: number;
  serverNowMs?: number;
}

export interface Sm75WorkbenchTiming {
  workspaceId: string;
  skippedEnsure: boolean;
  readySource: 'postMessage' | 'fallback_250ms' | null;
  mountAtMs: number;
  iframeMountAtMs: number | null;
  iframeLoadAtMs: number | null;
  dshReadyAtMs: number | null;
  ensureDurationMs: number | null;
  iframeLoadDurationMs: number | null;
  durationMs: number | null;
  firstOpenMs: number | null;
}

declare global {
  interface Window {
    __SM75_WORKBENCH_TIMING__?: Sm75WorkbenchTiming;
  }
}

// ============================================================================
// Native SpeedTest Contract (v0.2.2-beta3)
// ============================================================================

export interface SpeedTestStreamDetail {
  streamIndex?: number;
  repeat?: number;
  success?: boolean;
  error?: string | null;
  finishReason?: string | null;
  targetPromptTokens?: number;
  promptTokens?: number;
  completionTokens?: number;
  cachedTokens?: number;
  ttftMs?: number;
  totalTimeMs?: number;
  decodeTimeMs?: number;
  itlMeanMs?: number;
  itlP50Ms?: number;
  itlP99Ms?: number;
  prefillSpeed?: number;
  decodeSpeed?: number;
  promptText?: string;
  outputContent?: string;
  reasoningContent?: string;
}

export interface SpeedTestCellResult {
  promptLength: number;
  inputLength?: number;
  concurrency: number;
  repeats: number;
  okCount: number;
  totalCount: number;
  errors: string[];
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  ttft?: number;
  ttftMs: number;
  ttftP50Ms: number;
  ttftP99Ms: number;
  itlMeanMs: number;
  itlP50Ms: number;
  itlP99Ms: number;
  prefillSpeed: number;
  decodeSpeed: number;
  outputSpeed: number;
  aggregatePrefillSpeed: number;
  aggregateDecodeSpeed: number;
  totalTimeMs: number;
  streams?: SpeedTestStreamDetail[];
  concurrentDetails?: SpeedTestStreamDetail[];
}

export interface SpeedTestPoint {
  promptLen: number;
  promptLength?: number;
  inputLength?: number;
  concurrency: number;
  repeats?: number;
  okCount?: number;
  totalCount?: number;
  maxTokens?: number;
  prefillTokPerS: number | null;
  decodeTokPerS: number | null;
  totalTokPerS?: number | null;
  prefillSpeed?: number | null;
  decodeSpeed?: number | null;
  outputSpeed?: number | null;
  aggregatePrefillSpeed?: number | null;
  aggregateDecodeSpeed?: number | null;
  ttftMs: number | null;
  ttftP50Ms?: number | null;
  ttftP99Ms?: number | null;
  itlMeanMs?: number | null;
  itlP50Ms?: number | null;
  itlP99Ms?: number | null;
  tpotMs: number | null;
  totalMs?: number | null;
  totalTimeMs?: number | null;
  promptTokens?: number | null;
  completionTokens?: number | null;
  cachedTokens?: number | null;
  cacheHitPct?: number | null;
  streams?: SpeedTestStreamDetail[];
  concurrentDetails?: SpeedTestStreamDetail[];
  errors?: number | string[];
}

export interface SpeedTestRun {
  id: string;
  historyId?: number;
  runId?: string;
  name?: string;
  note?: string;
  notes?: string;
  state: 'queued' | 'running' | 'complete' | 'completed' | 'failed' | 'cancelled' | string;
  model?: string | null;
  modelName?: string | null;
  profileId?: string | null;
  profileName?: string | null;
  createdAt: number;
  finishedAt?: number | null;
  done?: number;
  total?: number;
  completedRequests?: number;
  totalRequests?: number;
  promptLens?: number[];
  concurrencies?: number[];
  maxTokens?: number;
  config?: Partial<SpeedTestStartRequest> & Record<string, unknown>;
  warmup?: SpeedTestStreamDetail | null;
  points: SpeedTestPoint[];
  cells?: SpeedTestCellResult[];
  results?: SpeedTestCellResult[];
  summary?: {
    peakPrefillTokPerS?: number | null;
    peakDecodeTokPerS?: number | null;
    peakTotalTokPerS?: number | null;
    minTtftMs?: number | null;
    totalCells?: number;
    completedCells?: number;
    totalRequests?: number;
    okRequests?: number;
    failedRequests?: number;
    avgTtftMs?: number;
    avgItlMs?: number;
    avgPrefillSpeed?: number;
    avgDecodeSpeed?: number;
    peakPrefillSpeed?: number;
    peakDecodeSpeed?: number;
    peakAggregateDecodeSpeed?: number;
    totalPromptTokens?: number;
    totalCompletionTokens?: number;
    totalCachedTokens?: number;
  } | null;
  error?: string | null;
}

export interface SpeedTestStatus {
  enabled?: boolean;
  busy?: boolean;
  running: boolean;
  activeId: string | null;
  activeRun?: SpeedTestRun | null;
  latestRun?: SpeedTestRun | null;
  currentModel?: {
    running: boolean;
    modelName: string | null;
    profileName: string | null;
  };
}

export interface SpeedTestStartRequest {
  name?: string;
  note?: string;
  model?: string;
  lengths?: number[];
  promptLens?: number[];
  concurrencies: number[];
  concurrency?: number;
  maxTokens?: number;
  warmup?: boolean;
  repeats?: number;
  enableThinking?: boolean | null;
  temperature?: number;
  topP?: number;
  presencePenalty?: number;
  frequencyPenalty?: number;
  timeoutSecs?: number;
  apiMode?: 'openai' | 'anthropic' | string;
  avoidPrefixCache?: boolean;
  saveDetailContent?: boolean;
}

export interface SpeedTestSseEvent {
  type: 'start' | 'point' | 'progress' | 'complete' | 'error' | 'cancelled' | string;
  runId: string;
  done?: number;
  total?: number;
  point?: SpeedTestPoint;
  cell?: SpeedTestCellResult;
  run?: SpeedTestRun;
  error?: string;
}

export interface SpeedTestImportRequest {
  runs?: SpeedTestRun[];
  run?: SpeedTestRun;
}

// ============================================================================
// gengchaogit/llm_speedtest v3.5 App Host Contract (v0.2.2-beta6)
// ============================================================================

export interface SpeedTestAppStatus {
  installed: boolean;
  running: boolean;
  url: string;
  leaderboardUrl: string;
  activeModel?: string | null;
  hardwareHint?: string | null;
  quantHint?: string | null;
  version?: string | null;
  error?: string | null;
}

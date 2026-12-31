import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Copy,
  Download,
  Lock,
  RotateCcw,
  Search,
  Sliders,
  Sparkles,
  Terminal,
  X,
  Zap,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  ProfileRecord,
  ProfileResolveResponse,
  ResolvedParamEntry,
  RtConfig,
  RtSchemaParam,
  RtSchemaResponse,
} from '../api/types';
import { useApp } from '../state/AppContext';
import { copyTextSafe } from './MarkdownRenderer';
import '../styles/drawer-b8.css';

interface RtParamDrawerProps {
  profile: ProfileRecord | null;
  baselineProfile?: ProfileRecord | null;
  initialFocusKey?: string | null;
  initialSpecMethod?: 'dflash2' | 'mtp' | 'off' | null;
  onClose: () => void;
  onSaved: (profiles: ProfileRecord[], started: boolean) => void;
}

type SectionId = 'basic' | 'parallel' | 'quant' | 'cache' | 'multimodal' | 'spec' | 'advanced';

export type PrecisionMode = 'fp16_quality' | 'int8_speed' | 'custom';

type RtParamKey = keyof RtConfig | 'precision_mode';

const PRECISION_MODE_LABELS: Record<PrecisionMode, string> = {
  fp16_quality: '原生无损',
  int8_speed: '极速 INT8',
  custom: '自定义',
};

const PRECISION_GROUP_KEYS = new Set<string>([
  'precision_mode',
  'dense_quant',
  'lm_head_quant',
  'prefill_ar_dtype',
  'qsa_indexer_dtype',
  'moe_prefill_accum',
]);

const PRECISION_SEARCH_ALIAS =
  'precision_mode --precision-mode int8_speed fp16_quality int8 fp16 极速 质量 精度与加速模式 精度模式 prefill_ar_dtype qsa_indexer_dtype moe_prefill_accum';

const PRECISION_BAR_SEARCH_TERMS = [
  'precision_mode',
  '--precision-mode',
  'int8_speed',
  'fp16_quality',
  'int8',
  '极速',
  '质量',
  '精度与加速模式',
  '精度模式',
  'prefill_ar_dtype',
  'qsa_indexer_dtype',
  'moe_prefill_accum',
];

const CLEAN_PARAM_LABELS: Record<string, string> = {
  precision_mode: '精度与加速模式',
  prefill_hc_sp: '超连接序列并行加速',
  prefill_ar_dtype: '预填跨卡通信精度',
  qsa_indexer_dtype: '稀疏索引缓存精度',
  moe_prefill_accum: 'MoE 预填充累加精度',
};

const FALLBACK_PARAM_HINTS: Record<string, string> = {
  prefill_ar_dtype:
    '控制多卡预填充阶段集合通信精度；默认 fp16 严格无损，极速 INT8 下启用 int8-g128 压缩传输（流量减半 48.4%，FP32 平衡树归约）',
  qsa_indexer_dtype:
    '仅 Qwen4 稀疏索引缓存生效；极速 INT8 下单块体积减半（+10.7%～+17.5% KV 池容量）且与 FP16 缓存物理隔离',
  moe_prefill_accum:
    '仅 Qwen4 MoE 生效；auto 在 FP8 极速模式下启用 1/512 精确预缩放 2× HMMA 提速，原生无损模式与 NVFP4 保持精确 fp32',
};

const DEFAULT_SSD_CACHE_DIR = '/var/cache/sm75-ssd';

const DEFAULT_SECTION_OPEN: Record<SectionId, boolean> = {
  basic: true,
  parallel: true,
  quant: true,
  cache: false,
  multimodal: false,
  spec: false,
  advanced: false,
};

const FULL_WIDTH_KEYS = new Set<string>([
  'model_path',
  'draft_model',
  'ssd_cache_dir',
  'pack_cache_dir',
  'extra_args',
  'extra_env',
]);

const ARCH_SHORT_LABELS: Record<string, string> = {
  qwen4: 'Qwen4 MoE',
  qwen38: 'Qwen3.8 Dense',
  muse_glimmer: 'Muse-Glimmer',
};

const SPEC_SHORT_LABELS: Record<string, string> = {
  dflash2: 'DFlash2',
  mtp: 'MTP',
  dspark: 'DSpark',
};

/**
 * Complete fallback optionLabels mirroring `rt_schema.rs::build_rt_schema_response` 100%
 * so every `<select>` renders crisp Chinese explanations even against older/mocked schemas.
 */
const FALLBACK_OPTION_LABELS: Record<string, Record<string, string>> = {
  arch: {
    qwen4: 'Qwen4 MoE（混合稀疏专家）',
    qwen38: 'Qwen3.8 Dense（稠密架构）',
    muse_glimmer: 'Muse-Glimmer（滑动窗口注意力）',
  },
  quant: {
    nvfp4: 'NVFP4（4-bit 混合精度 · 显存最省）',
    fp8: 'FP8（8-bit 浮点 · 更高精度）',
  },
  moe_top_k: {
    '4': '4（提速 · 减半激活专家，自动开启范数校准）',
    '8': '8（默认 · 训练原生，平衡速度与质量）',
    '16': '16（提质 · 2× 激活专家，自动开启范数校准）',
  },
  preset: {
    auto: '自动探测（按当前 GPU 拓扑最优配置）',
    long: '长上下文优先（单请求大上下文）',
    multi: '高并发吞吐优先（多请求并行）',
    '4xt10-peak': '4×16G 峰值配置',
    '2xt10': '2×16G 双卡配置',
    '8xt10-tp8': '8×16G 单岛 TP=8',
    '8xt10-dp2tp4': '8×16G 双岛 DP=2×TP=4',
    '4xt10-dp2tp2': '4×16G 双岛 DP=2×TP=2',
    '11g': '11G 显存紧凑配置',
    '24g': '24G 大显存配置',
  },
  spec_method: {
    off: '关闭（标准自回归解码）',
    dflash2: 'DFlash2（外部草稿模型加速 · 无损验证）',
    mtp: 'MTP（原生多词元预测 · 无需草稿模型）',
    dspark: 'DSpark（轻量草稿加速 · Qwen3.8）',
  },
  kv_cache_dtype: {
    fp8: 'FP8（默认 · 兼顾容量与无损级精度）',
    nvfp4: 'NVFP4（超长上下文 · 显存占用再减半）',
    fp16: 'FP16（全精度 · 显存占用翻倍）',
  },
  vision_mode: {
    ephemeral: '按需加载（推荐 · 无图像请求时占 0 显存）',
    resident: '常驻显存（多图高频请求零切换延迟）',
    off: '关闭视觉（纯文本模式，节省显存）',
  },
  pack_cache_mode: {
    auto: '自动（命中快速加载，未命中自动生成）',
    readonly: '只读（仅复用已有缓存，不写入磁盘）',
    off: '关闭（每次直接加载原始 Safetensors）',
    rebuild: '强制重建（覆盖刷新权重缓存）',
  },
  ple_ram_mode: {
    auto: '自动（内存充裕时常驻 RAM）',
    ram: '常驻内存（消除磁盘缺页抖动）',
    mmap: '内存映射（节省常驻主机内存）',
  },
  dense_quant: {
    fp16: '原生无损（默认 · FP8 原生 / 稠密 FP16）',
    'int8-group128': 'int8-group128（SM75 推荐 · 提速并显著省显存）',
    w8a16: 'w8a16（权重量化 · 省显存）',
  },
  lm_head_quant: {
    fp16: 'fp16（默认 · 原生无损）',
    w8a16: 'w8a16（SM75 推荐 · 显存减半且高精度）',
    'int8-group128': 'int8-group128（分组量化）',
  },
  prefill_chunk_mode: {
    auto: '自动（按显存与拓扑推导最优分块）',
    '12288': '12288 tokens（高吞吐大分块）',
    '5120': '5120 tokens（省显存中小分块）',
    locked_2048: '2048 tokens（Muse 滑动窗口锁定）',
  },
  dual_fp16_cache: {
    auto: '自动',
    on: '强制开启',
    off: '强制关闭',
  },
  fp8_half_ring: {
    auto: '自动（启用原生 FP8 稠密权重时激活 4 槽半精度环形缓存）',
    on: '强制开启（4 槽 LRU 半精度环形缓存）',
    off: '关闭（零额外显存占用）',
  },
  skinny_moe_nvfp4: {
    auto: '自动',
    on: '强制开启',
    off: '强制关闭',
  },
  prefill_pingpong: {
    auto: '自动（TP>1 开启）',
    on: '强制开启',
    off: '强制关闭',
  },
  moe_nvfp4_2cta: {
    auto: '自动',
    on: '强制开启',
    off: '强制关闭',
  },
  packed_prefill_enabled: {
    auto: '自动',
    on: '强制开启',
    off: '关闭',
  },
  p2p_dma_mode: {
    auto: '自动（按 PCIe 拓扑探测最优无损路径）',
    on: '启用 P2P DMA',
    off: '关闭（使用标准 NCCL）',
    pinned: '主机锁页中转 (Pinned)',
    direct: '直连显存 P2P (Direct)',
  },
  prefill_ar_route: {
    auto: '自动（拓扑感知无损路由）',
    nccl: 'NCCL 原生集合通信',
    direct_p2p: '全互联直连 P2P',
    hier_p2p: '分层 PCIe Switch P2P',
    host_pinned_async: '主机锁页异步中转',
    host_pinned_pipelined: '主机锁页流水线中转',
  },
  prefill_hc_sp: {
    auto: '自动',
    on: '强制开启',
    off: '强制关闭',
  },
  precision_mode: {
    fp16_quality: '原生无损（默认 · 关闭极速 INT8）',
    int8_speed: '极速 INT8（一键全量 SM75 INT8 提速并扩展 KV 容量）',
    custom: '自定义（保留手动量化与通信精度组合）',
  },
  prefill_ar_dtype: {
    fp16: 'fp16（默认 · 严格无损通信）',
    int8: 'int8（极速 INT8 · 传输流量减半 48.4%）',
  },
  qsa_indexer_dtype: {
    fp16: 'fp16（默认 · 256B/块无损）',
    int8: 'int8（极速 INT8 · 132B 页内 SoA + 130-TOPS）',
  },
  moe_prefill_accum: {
    auto: '自动（FP8 极速自动提速 · NVFP4 与质量模式保 fp32）',
    fp32: 'fp32（严格无损精确累加）',
    fp16_prescaled: 'fp16_prescaled（2× HMMA 精确预缩放提速）',
  },
  power_mode: {
    pstate: 'P-State 智能空闲降频（推荐 · 自动切换 P0/P8 省电）',
    off: '关闭电源管理',
  },
  kv_offload_mode: {
    auto: '自动（推荐 · 惰性 0 B 启动，主机内存充裕且无倒挂时自动激活 L2）',
    manual: '手动指定配额（自定义主机内存上限 GiB）',
    off: '关闭（仅使用显存 KV 与可选 SSD）',
  },
  dp_kv_p2p: {
    auto: '自动（仅在 DP>1 且单交换机 PIX 全互联时激活跨岛 P2P，否则走共享 L2）',
    off: '关闭（跨岛复用仅走共享主机内存 L2）',
    on: '强制开启（DP>1 跨岛分块 P2P，带解码 ITL 保护）',
  },
};

/**
 * Promoted beta8 fallback parameters synced 100% with `rt_schema.rs::build_rt_schema_response`
 * (includes `ssd_cache_enabled`, `moe_top_k`, `dense_quant`, `lm_head_quant`, and fixed `--packed-prefill-wait-ms`).
 */
const PROMOTED_FALLBACK_PARAMS: RtSchemaParam[] = [
  {
    key: 'moe_top_k',
    tier: 1,
    group: 'model',
    label: 'MoE 激活专家数 (Top-K)',
    type: 'enum_int',
    cli: '--moe-top-k',
    env: 'SM75_MOE_TOP_K',
    default: 8,
    models: ['qwen4'],
    constraints: {
      options: [4, 8, 16],
      presets: [4, 8, 16],
      min: 1,
      max: 32,
      optionLabels: FALLBACK_OPTION_LABELS.moe_top_k,
      hint: '默认 8（训练原生）；选 4 提速、选 16 提质，偏离 8 时自动启用 Watch Your Norms 校准',
    },
  },
  {
    key: 'ssd_cache_enabled',
    tier: 2,
    group: 'cache',
    label: '启用 SSD 前缀缓存 (L3)',
    type: 'bool',
    cli: '',
    env: '',
    default: false,
    models: [],
    constraints: {
      defaultOff: true,
      hint: '默认关闭；开启后将超长前缀 KV 持久化至本地 NVMe SSD 跨请求复用，关闭时保留目录配置但不生效',
    },
  },
  {
    key: 'dense_quant',
    tier: 3,
    group: 'operators',
    label: '稠密层在线量化模式',
    type: 'enum',
    cli: '--dense-quant',
    env: '',
    default: 'fp16',
    models: ['qwen4', 'qwen38'],
    constraints: {
      options: ['fp16', 'int8-group128', 'w8a16'],
      optionLabels: FALLBACK_OPTION_LABELS.dense_quant,
      hint: '默认原生无损（FP8 模型保持原生 1-byte 权重）；SM75 提速/省显存可选 int8-group128',
    },
  },
  {
    key: 'lm_head_quant',
    tier: 3,
    group: 'operators',
    label: '输出头量化模式 (LM Head)',
    type: 'enum',
    cli: '--lm-head-quant',
    env: '',
    default: 'fp16',
    models: ['qwen4', 'qwen38'],
    constraints: {
      options: ['fp16', 'w8a16', 'int8-group128'],
      optionLabels: FALLBACK_OPTION_LABELS.lm_head_quant,
      hint: '默认 fp16 原生无损；SM75 省显存可选 w8a16（显存减半且高精度）',
    },
  },
  {
    key: 'prefill_ar_dtype',
    tier: 3,
    group: 'operators',
    label: '预填跨卡通信精度',
    type: 'enum',
    cli: '--prefill-ar-dtype',
    env: 'SM75_PREFILL_AR_DTYPE',
    default: 'fp16',
    models: ['qwen4', 'qwen38'],
    constraints: {
      options: ['fp16', 'int8'],
      optionLabels: FALLBACK_OPTION_LABELS.prefill_ar_dtype,
      hint: FALLBACK_PARAM_HINTS.prefill_ar_dtype,
    },
  },
  {
    key: 'qsa_indexer_dtype',
    tier: 3,
    group: 'operators',
    label: '稀疏索引缓存精度',
    type: 'enum',
    cli: '--qsa-indexer-dtype',
    env: 'SM75_QSA_INDEXER_DTYPE',
    default: 'fp16',
    models: ['qwen4'],
    constraints: {
      options: ['fp16', 'int8'],
      optionLabels: FALLBACK_OPTION_LABELS.qsa_indexer_dtype,
      hint: FALLBACK_PARAM_HINTS.qsa_indexer_dtype,
    },
  },
  {
    key: 'moe_prefill_accum',
    tier: 3,
    group: 'operators',
    label: 'MoE 预填充累加精度',
    type: 'enum',
    cli: '--moe-prefill-accum',
    env: 'SM75_MOE_PREFILL_ACCUM',
    default: 'auto',
    models: ['qwen4'],
    constraints: {
      options: ['auto', 'fp32', 'fp16_prescaled'],
      optionLabels: FALLBACK_OPTION_LABELS.moe_prefill_accum,
      hint: FALLBACK_PARAM_HINTS.moe_prefill_accum,
    },
  },
  {
    key: 'kv_offload_mode',
    tier: 2,
    group: 'cache',
    label: 'L2 主机内存 KV 卸载策略',
    type: 'enum',
    cli: '--kv-offloading-size',
    env: 'SM75_KV_OFFLOAD_MODE',
    default: 'auto',
    models: [],
    constraints: {
      options: ['auto', 'manual', 'off'],
      optionLabels: FALLBACK_OPTION_LABELS.kv_offload_mode,
      hint: 'auto 模式下主机内存不足 1.1× 显存 KV 池时自动关闭，彻底消除容量倒挂告警',
    },
  },
  {
    key: 'dp_kv_p2p',
    tier: 3,
    group: 'comm',
    label: '跨 DP 岛 KV P2P 传输',
    type: 'enum',
    cli: '--dp-kv-p2p',
    env: 'SM75_DP_KV_P2P',
    default: 'auto',
    models: [],
    constraints: {
      options: ['auto', 'off', 'on'],
      optionLabels: FALLBACK_OPTION_LABELS.dp_kv_p2p,
      hint: '仅在 DP > 1 多岛部署时生效；X299/双路 SYS 拓扑下自动回退共享 L2 主机内存',
    },
  },
  {
    key: 'prefill_pingpong',
    tier: 3,
    group: 'operators',
    label: '预填充双流通信计算重叠',
    type: 'enum',
    cli: '--prefill-pingpong',
    env: '',
    default: 'auto',
    models: [],
    constraints: {
      options: ['auto', 'on', 'off'],
      optionLabels: FALLBACK_OPTION_LABELS.prefill_pingpong,
      hint: '将预填充微批拆分为双流交替执行，隐藏多卡通信开销',
    },
  },
  {
    key: 'fp8_half_ring' as keyof RtConfig,
    tier: 3,
    group: 'operators',
    label: 'FP8 稠密权重半精度环形缓存',
    type: 'enum',
    cli: '--fp8-half-ring',
    env: 'SM75_FP8_HALF_RING',
    default: 'auto',
    models: [],
    constraints: {
      options: ['auto', 'on', 'off'],
      optionLabels: FALLBACK_OPTION_LABELS.fp8_half_ring,
      hint: '当模型使用原生 FP8 稠密权重时自动激活 4 槽 LRU FP8→FP16 半精度环形缓存以加速预填充；关闭或非 FP8 权重时零显存开销',
    },
  },
  {
    key: 'skinny_moe_nvfp4',
    tier: 3,
    group: 'operators',
    label: '轻量 MoE NVFP4 快速内核',
    type: 'enum',
    cli: '--skinny-moe-nvfp4',
    env: '',
    default: 'auto',
    models: ['qwen4'],
    constraints: {
      options: ['auto', 'on', 'off'],
      optionLabels: FALLBACK_OPTION_LABELS.skinny_moe_nvfp4,
      hint: '针对小批量解码优化的 MoE NVFP4 向量化双布局内核（大显存自动开启）',
    },
  },
  {
    key: 'cuda_graph_capture_sizes',
    tier: 3,
    group: 'operators',
    label: 'CUDA Graph 预捕获批大小列表',
    type: 'string',
    cli: '--cuda-graph-capture-sizes',
    env: '',
    default: '',
    models: [],
    constraints: {
      placeholder: '留空自动（如 1,2,4,8）',
      hint: '逗号分隔需预捕获 CUDA Graph 的批大小列表，留空按 2 的幂自动生成',
    },
  },
  {
    key: 'idle_coalesce_ms',
    tier: 3,
    group: 'operators',
    label: '空闲突发请求微批合并等待 (ms)',
    type: 'int_optional',
    cli: '--idle-coalesce-ms',
    env: '',
    default: null,
    models: [],
    constraints: {
      min: 0,
      max: 500,
      hint: '引擎空闲时短暂停留合并同时到达的请求（单并发自动 0ms，多并发默认 10ms）',
    },
  },
  {
    key: 'qsa_bq2_min_vis',
    tier: 3,
    group: 'operators',
    label: '稀疏注意力精细分块阈值 (QSA)',
    type: 'int_optional',
    cli: '--qsa-bq2-min-vis',
    env: '',
    default: null,
    models: ['qwen4'],
    constraints: {
      min: 0,
      max: 1048576,
      hint: '稀疏注意力切换到更细查询分块的最小可见上下文长度（留空/0 为关闭）',
    },
  },
  {
    key: 'moe_nvfp4_2cta',
    tier: 3,
    group: 'operators',
    label: 'MoE NVFP4 双 CTA 融合预填充核',
    type: 'enum',
    cli: '--moe-nvfp4-2cta',
    env: '',
    default: 'auto',
    models: ['qwen4'],
    constraints: {
      options: ['auto', 'on', 'off'],
      optionLabels: FALLBACK_OPTION_LABELS.moe_nvfp4_2cta,
      hint: 'NVFP4 MoE 预填充阶段双协作线程阵列 FP32 累加融合内核策略',
    },
  },
  {
    key: 'pix_group_size',
    tier: 3,
    group: 'comm',
    label: 'PCIe 同域互联卡组大小 (PIX)',
    type: 'int_optional',
    cli: '--pix-group-size',
    env: '',
    default: null,
    models: [],
    constraints: {
      min: 1,
      max: 8,
      hint: '同一 PCIe 交换域内的 GPU 数量覆盖（留空由拓扑自动探测）',
    },
  },
  {
    key: 'packed_prefill_enabled',
    tier: 3,
    group: 'operators',
    label: '并发预填充合并批处理',
    type: 'enum',
    cli: '--packed-prefill-wait-ms',
    env: '',
    default: 'auto',
    models: [],
    constraints: {
      options: ['auto', 'on', 'off'],
      optionLabels: FALLBACK_OPTION_LABELS.packed_prefill_enabled,
      hint: '将并发到达的多个短提示词打包在同一批预填充中执行以提升吞吐',
    },
  },
  {
    key: 'image_allowed_hosts',
    tier: 2,
    group: 'multimodal',
    label: '远程图片域名白名单',
    type: 'string',
    cli: '--image-allowed-hosts',
    env: '',
    default: '',
    models: [],
    constraints: {
      placeholder: '留空禁止外网抓图',
      hint: '逗号分隔允许引擎拉取远程图片 URL 的主机名；留空仅接受内联 Base64/本地附件',
    },
  },
  {
    key: 'toolcall_parser',
    tier: 3,
    group: 'comm',
    label: '工具调用解析器',
    type: 'string',
    cli: '--parser',
    env: '',
    default: '',
    models: [],
    constraints: {
      placeholder: 'auto',
      hint: '留空按架构自动匹配（qwen4 / qwen3-coder / muse_glimmer）',
    },
  },
];

const FALLBACK_BY_KEY = new Map<string, RtSchemaParam>(
  PROMOTED_FALLBACK_PARAMS.map((p) => [String(p.key), p]),
);

/**
 * Explicit 7-section layout specification.
 * Full-width fields (`model_path`, `draft_model`, `ssd_cache_dir`, `pack_cache_dir`, `extra_args`, `extra_env`)
 * are strictly placed at the start or end of their respective grid so they NEVER split a 2-column pair!
 */
const SECTION_BASIC_KEYS: Array<keyof RtConfig> = [
  'model_path', // FULL — strictly first
  'served_model_name',
  'arch',
  'quant',
  'max_model_len',
  'max_num_seqs',
  'gpu_memory_utilization',
  'moe_top_k',
];

const SECTION_PARALLEL_KEYS: Array<keyof RtConfig> = [
  'tp',
  'dp',
  'ep',
  'dcp',
  'cuda_visible_devices',
  'preset',
];

const SECTION_QUANT_KEYS: Array<keyof RtConfig> = [
  'dense_quant',
  'lm_head_quant',
  'prefill_ar_dtype',
  'qsa_indexer_dtype',
  'moe_prefill_accum',
  'int8_sqnr_min_db',
  'prefill_chunk_mode',
  'max_num_batched_tokens',
];

const SECTION_CACHE_KV_KEYS: Array<keyof RtConfig> = [
  'kv_cache_dtype',
  'prefix_caching',
  'kv_offload_mode',
  'kv_cpu_offload_gb',
  'ssd_cache_enabled',
  'ssd_cache_max_gb',
  'ssd_cache_dir', // FULL — strictly last in KV/SSD sub-grid
];

const SECTION_CACHE_PACK_KEYS: Array<keyof RtConfig> = [
  'pack_cache_mode',
  'pack_cache_max_gb',
  'pack_cache_dir', // FULL — strictly last in Pack sub-grid
];

const SECTION_MULTIMODAL_KEYS: Array<keyof RtConfig> = [
  'vision_mode',
  'max_images_per_prompt',
  'max_videos_per_prompt',
  'video_fps',
  'video_max_frames',
  'image_embed_cache_mb',
  'image_decode_concurrency',
  'image_allowed_hosts',
];

const SECTION_SPEC_KEYS: Array<keyof RtConfig> = [
  'spec_method',
  'num_speculative_tokens',
  'spec_adaptive',
  'draft_model', // FULL — strictly last in Spec section
];

const ADVANCED_SUBGROUPS: Array<{ id: string; title: string; keys: RtParamKey[] }> = [
  {
    id: 'state_kernels',
    title: '计算核与显存缓存',
    keys: [
      'prefill_ws_mb',
      'dual_fp16_cache',
      'fp8_half_ring',
      'skinny_moe_nvfp4',
      'prefill_pingpong',
      'moe_nvfp4_2cta',
      'qsa_bq2_min_vis',
      'profile_layers',
    ],
  },
  {
    id: 'sched_cudagraph',
    title: '调度与 CUDA Graph',
    keys: [
      'long_prefill_token_threshold',
      'idle_coalesce_ms',
      'packed_prefill_enabled',
      'packed_prefill_wait_ms',
      'packed_prefill_min_decode',
      'packed_prefill_max_batch',
      'packed_prefill_max_tokens',
      'packed_prefill_min_len',
      'dp_max_queued_token_imbalance',
      'disable_cuda_graph',
      'cuda_graph_capture_sizes',
    ],
  },
  {
    id: 'comm_routes',
    title: '多卡通信路由',
    keys: ['p2p_dma_mode', 'prefill_ar_route', 'prefill_hc_sp', 'pix_group_size', 'dp_kv_p2p'],
  },
  {
    id: 'loading_host_mem',
    title: '加载与主机内存',
    keys: [
      'pack_read_threads',
      'pack_async_commit',
      'load_prefetch_budget_gb',
      'ple_ram_mode',
      'host_malloc_trim_secs',
      'aot_lib_path',
      'humming_lib_path',
    ],
  },
  {
    id: 'server_power',
    title: '服务与电源',
    keys: [
      'request_timeout_secs',
      'max_body_bytes',
      'worker_spin_us',
      'toolcall_parser',
      'toolcall_forward_unknown',
      'toolcall_compat_mode',
      'power_mode',
      'pstate_idle_secs',
    ],
  },
  {
    id: 'expert_passthrough',
    title: '专家透传',
    keys: ['extra_args', 'extra_env'],
  },
];

const ALL_EXPLICIT_KEYS = new Set<string>([
  'precision_mode',
  ...SECTION_BASIC_KEYS,
  ...SECTION_PARALLEL_KEYS,
  ...SECTION_QUANT_KEYS,
  ...SECTION_CACHE_KV_KEYS,
  ...SECTION_CACHE_PACK_KEYS,
  ...SECTION_MULTIMODAL_KEYS,
  ...SECTION_SPEC_KEYS,
  ...ADVANCED_SUBGROUPS.flatMap((g) => g.keys),
]);

export function inferPrecisionMode(
  cfgOrDense:
    | Pick<RtConfig, 'dense_quant' | 'lm_head_quant'>
    | {
        arch?: string;
        quant?: string;
        dense_quant?: string;
        lm_head_quant?: string;
        prefill_ar_dtype?: string;
        qsa_indexer_dtype?: string;
        moe_prefill_accum?: string;
      }
    | string
    | null
    | undefined,
  lmHeadArg?: string,
): PrecisionMode {
  if (typeof cfgOrDense === 'object' && cfgOrDense !== null) {
    const rec = cfgOrDense as {
      arch?: string;
      quant?: string;
      dense_quant?: string;
      lm_head_quant?: string;
      prefill_ar_dtype?: string;
      qsa_indexer_dtype?: string;
      moe_prefill_accum?: string;
    };
    if (rec.arch === 'muse_glimmer') {
      return 'fp16_quality';
    }
    const dq = String(rec.dense_quant || 'fp16').trim().toLowerCase();
    const lq = String(rec.lm_head_quant || 'fp16').trim().toLowerCase();
    const ar = String(rec.prefill_ar_dtype || 'fp16').trim().toLowerCase();
    const idx = String(rec.qsa_indexer_dtype || 'fp16').trim().toLowerCase();
    const accum = String(rec.moe_prefill_accum || 'auto').trim().toLowerCase();
    const isFp8 = String(rec.quant || '').trim().toLowerCase() === 'fp8';

    if (rec.arch === 'qwen38') {
      if (dq === 'fp16' && lq === 'fp16' && ar === 'fp16') return 'fp16_quality';
      if (dq === 'int8-group128' && lq === 'w8a16' && ar === 'int8') return 'int8_speed';
      return 'custom';
    }
    if (
      dq === 'fp16' &&
      lq === 'fp16' &&
      ar === 'fp16' &&
      idx === 'fp16' &&
      (accum === 'auto' || accum === 'fp32')
    ) {
      return 'fp16_quality';
    }
    if (
      dq === 'int8-group128' &&
      lq === 'w8a16' &&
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
  const dq = String(cfgOrDense || 'fp16').trim().toLowerCase();
  const lq = String(lmHeadArg || 'fp16').trim().toLowerCase();
  if (dq === 'fp16' && lq === 'fp16') return 'fp16_quality';
  if (dq === 'int8-group128' && lq === 'w8a16') return 'int8_speed';
  return 'custom';
}

function withSyncedPrecision(cfg: RtConfig, explicitMode?: PrecisionMode): RtConfig {
  const isMuseCfg = cfg.arch === 'muse_glimmer';
  const isQwen4Cfg = cfg.arch === 'qwen4';
  const nextDense = isMuseCfg ? 'fp16' : (cfg.dense_quant || 'fp16');
  const nextLmHead = isMuseCfg ? 'fp16' : (cfg.lm_head_quant || 'fp16');
  const nextAr = isMuseCfg ? 'fp16' : (cfg.prefill_ar_dtype || 'fp16');
  const nextIdx = isQwen4Cfg ? (cfg.qsa_indexer_dtype || 'fp16') : 'fp16';
  const nextAccum = isQwen4Cfg ? (cfg.moe_prefill_accum || 'auto') : 'fp32';
  const candidate = {
    ...cfg,
    dense_quant: nextDense,
    lm_head_quant: nextLmHead,
    prefill_ar_dtype: nextAr,
    qsa_indexer_dtype: nextIdx,
    moe_prefill_accum: nextAccum,
  };
  const mode: PrecisionMode = isMuseCfg
    ? 'fp16_quality'
    : (explicitMode ?? inferPrecisionMode(candidate));
  return {
    ...candidate,
    precision_mode: mode,
  } as RtConfig;
}

function computePrecisionDiffRows(
  baseProf: RtConfig,
  curProf: RtConfig,
): Array<{ key: string; from: string; to: string }> {
  if (curProf.arch === 'muse_glimmer') {
    return [];
  }
  const basePm = inferPrecisionMode(baseProf);
  const curPm = inferPrecisionMode(curProf);
  const baseDense = String(baseProf.dense_quant || 'fp16');
  const curDense = String(curProf.dense_quant || 'fp16');
  const baseLm = String(baseProf.lm_head_quant || 'fp16');
  const curLm = String(curProf.lm_head_quant || 'fp16');
  const baseAr = String(baseProf.prefill_ar_dtype || 'fp16');
  const curAr = String(curProf.prefill_ar_dtype || 'fp16');
  const baseIdx = String(baseProf.qsa_indexer_dtype || 'fp16');
  const curIdx = String(curProf.qsa_indexer_dtype || 'fp16');
  const baseAccum = String(baseProf.moe_prefill_accum || 'auto');
  const curAccum = String(curProf.moe_prefill_accum || 'auto');

  // Bijection shortcut toggle (fp16_quality <-> int8_speed): emit 1 clean summary diff row, zero multi-counting
  if (basePm !== 'custom' && curPm !== 'custom') {
    if (basePm === curPm) return [];
    return [
      {
        key: 'precision_mode',
        from: PRECISION_MODE_LABELS[basePm],
        to: PRECISION_MODE_LABELS[curPm],
      },
    ];
  }

  const rows: Array<{ key: string; from: string; to: string }> = [];
  if (basePm !== curPm) {
    rows.push({
      key: 'precision_mode',
      from: PRECISION_MODE_LABELS[basePm],
      to: PRECISION_MODE_LABELS[curPm],
    });
  }
  if (baseDense !== curDense) {
    rows.push({
      key: 'dense_quant',
      from: fmtValue(baseDense),
      to: fmtValue(curDense),
    });
  }
  if (baseLm !== curLm) {
    rows.push({
      key: 'lm_head_quant',
      from: fmtValue(baseLm),
      to: fmtValue(curLm),
    });
  }
  if (baseAr !== curAr) {
    rows.push({
      key: 'prefill_ar_dtype',
      from: fmtValue(baseAr),
      to: fmtValue(curAr),
    });
  }
  if (curProf.arch === 'qwen4' && baseIdx !== curIdx) {
    rows.push({
      key: 'qsa_indexer_dtype',
      from: fmtValue(baseIdx),
      to: fmtValue(curIdx),
    });
  }
  if (curProf.arch === 'qwen4' && baseAccum !== curAccum) {
    rows.push({
      key: 'moe_prefill_accum',
      from: fmtValue(baseAccum),
      to: fmtValue(curAccum),
    });
  }
  return rows;
}

function isSsdCacheEnabled(cfg: RtConfig): boolean {
  if (typeof cfg.ssd_cache_enabled === 'boolean') {
    return cfg.ssd_cache_enabled;
  }
  return Boolean(cfg.ssd_cache_dir && cfg.ssd_cache_dir.trim().length > 0);
}

function isForbiddenArKey(key: string): boolean {
  const upper = key.trim().toUpperCase();
  if (!upper) return false;
  if (!/(INT8|FP8|COMPRESS)/.test(upper)) return false;
  const norm = upper.replace(/[^A-Z0-9]/g, '');
  return (
    upper.includes('_AR') ||
    upper.endsWith('AR') ||
    upper.includes('ALL_REDUCE') ||
    upper.includes('ALL-REDUCE') ||
    norm.includes('ALLREDUCE') ||
    norm.includes('ARINT8') ||
    norm.includes('ARFP8') ||
    norm.includes('ARCOMPRESS')
  );
}

function downloadJsonFile(filename: string, obj: unknown) {
  const blob = new Blob([JSON.stringify(obj, null, 2) + '\n'], {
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

function fmtCleanNum(n: number): string {
  if (!Number.isFinite(n)) return String(n);
  if (Number.isInteger(n)) return String(n);
  if (n === Math.fround(n)) {
    const p7 = Number(n.toPrecision(7));
    if (Math.fround(p7) === n) return String(p7);
  }
  return String(Number(n.toPrecision(12)));
}

function fmtValue(v: unknown): string {
  if (v === null || v === undefined || v === '') return 'auto';
  if (typeof v === 'boolean') return v ? 'on' : 'off';
  if (typeof v === 'number') return fmtCleanNum(v);
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
}

function truncateShort(s: string, maxLen: number): string {
  if (s.length <= maxLen) return s;
  return `${s.slice(0, Math.max(1, maxLen - 1))}…`;
}

function normalizeComparable(key: string, val: unknown, cfg?: RtConfig): unknown {
  if (key === 'ssd_cache_enabled' && cfg) {
    return isSsdCacheEnabled(cfg);
  }
  if (key === 'precision_mode') {
    if (cfg) return inferPrecisionMode(cfg);
    return val === 'int8_speed' || val === 'custom' ? val : 'fp16_quality';
  }
  if (key === 'moe_top_k') {
    return val === null || val === undefined || val === '' ? 8 : Number(val);
  }
  if (key === 'preset' || key === 'fp8_half_ring') {
    return val === null || val === undefined || val === '' ? 'auto' : String(val);
  }
  if (key === 'moe_prefill_accum') {
    return val === null || val === undefined || val === '' ? 'auto' : String(val);
  }
  if (key === 'prefill_ar_dtype' || key === 'qsa_indexer_dtype') {
    return val === null || val === undefined || val === '' ? 'fp16' : String(val);
  }
  if (typeof val === 'number') {
    return Number(fmtCleanNum(val));
  }
  return val ?? null;
}

function applyClientCascade(next: RtConfig, changedKey: keyof RtConfig, changedVal: unknown): RtConfig {
  const out = { ...next };
  if (changedKey === 'arch' && changedVal === 'muse_glimmer') {
    out.dcp = 1;
    out.ep = 1;
    out.dense_quant = 'fp16';
    out.lm_head_quant = 'fp16';
    out.prefill_ar_dtype = 'fp16';
    out.qsa_indexer_dtype = 'fp16';
    out.moe_prefill_accum = 'fp32';
    out.prefill_chunk_mode = 'locked_2048';
    out.max_num_batched_tokens = Math.min(out.max_num_batched_tokens ?? 2048, 2048);
    if (out.spec_method !== 'off' && out.spec_method !== 'dflash2') {
      out.spec_method = 'off';
    }
  }
  if (changedKey === 'arch' && changedVal === 'qwen4' && out.spec_method === 'dspark') {
    out.spec_method = 'off';
  }
  if (changedKey === 'arch' && changedVal !== 'qwen4') {
    out.ep = 1;
  }
  if (changedKey === 'tp' || changedKey === 'dp') {
    const tp = Math.max(1, Number(out.tp) || 1);
    const dp = Math.max(1, Number(out.dp) || 1);
    out.ep = out.arch === 'qwen4' ? Math.min(tp, 4) : 1;
    if (out.arch === 'qwen4') {
      out.dcp = tp >= 8 ? 4 : tp >= 4 ? 2 : 1;
    } else if (out.arch === 'qwen38') {
      out.dcp = tp >= 8 ? 4 : 1;
    } else {
      out.dcp = 1;
    }
    const totalNeeded = tp * dp;
    out.cuda_visible_devices = Array.from({ length: totalNeeded }, (_, i) => String(i)).join(',');
  }
  if (changedKey === 'spec_method') {
    if (changedVal === 'dflash2' && (!out.num_speculative_tokens || out.num_speculative_tokens === 4)) {
      out.num_speculative_tokens = 7;
    } else if (changedVal === 'mtp' && (!out.num_speculative_tokens || out.num_speculative_tokens === 7)) {
      out.num_speculative_tokens = 4;
    }
  }
  if (changedKey === 'kv_offload_mode') {
    if (changedVal === 'off') {
      out.kv_cpu_offload_gb = 0;
    } else if (changedVal === 'manual' && (!out.kv_cpu_offload_gb || out.kv_cpu_offload_gb <= 0)) {
      out.kv_cpu_offload_gb = 32;
    }
  }
  return out;
}

interface PresetPill {
  id: string;
  label: string;
  resolveConfig: (schema: RtSchemaResponse, current: RtConfig, profileId: string) => RtConfig;
}

const PRESET_PILLS: PresetPill[] = [
  {
    id: 'hw-rec',
    label: '当前硬件推荐',
    resolveConfig: (schema, cur, pid) => {
      const isMulti = pid.includes('multi') || cur.max_num_seqs > 1;
      const base = isMulti ? schema.presets.recommendedMulti : schema.presets.recommendedLong;
      const next = {
        ...structuredClone(base),
        model_path: cur.model_path,
        served_model_name: cur.served_model_name,
      };
      next.ssd_cache_enabled = isSsdCacheEnabled(next);
      return next;
    },
  },
  {
    id: '4xt10-peak',
    label: '4 卡长上下文',
    resolveConfig: (schema, cur) => {
      const base = schema.presets['4xt10-peak'] || schema.presets['4xT10'];
      const next = {
        ...structuredClone(base),
        model_path: cur.model_path,
        served_model_name: cur.served_model_name,
        preset: '4xt10-peak',
        tp: 4,
        dp: 1,
        ep: cur.arch === 'qwen4' ? 4 : 1,
        dcp: cur.arch === 'qwen4' ? 2 : 1,
        cuda_visible_devices: '0,1,2,3',
      };
      next.ssd_cache_enabled = isSsdCacheEnabled(next);
      return next;
    },
  },
  {
    id: '2xt10',
    label: '2 卡 TP2',
    resolveConfig: (schema, cur) => {
      const base = schema.presets['2xt10'] || schema.presets['2xT10'];
      const next = {
        ...structuredClone(base),
        model_path: cur.model_path,
        served_model_name: cur.served_model_name,
        preset: '2xt10',
        tp: 2,
        dp: 1,
        ep: cur.arch === 'qwen4' ? 2 : 1,
        dcp: 1,
        cuda_visible_devices: '0,1',
      };
      next.ssd_cache_enabled = isSsdCacheEnabled(next);
      return next;
    },
  },
  {
    id: '4xt10-dp2tp2',
    label: '4 卡多并发平衡',
    resolveConfig: (schema, cur) => {
      const base = schema.presets['4xt10-dp2tp2'] || schema.presets['4xT10'];
      const next = {
        ...structuredClone(base),
        model_path: cur.model_path,
        served_model_name: cur.served_model_name,
        preset: '4xt10-dp2tp2',
        tp: 2,
        dp: 2,
        ep: cur.arch === 'qwen4' ? 2 : 1,
        dcp: 1,
        cuda_visible_devices: '0,1,2,3',
      };
      next.ssd_cache_enabled = isSsdCacheEnabled(next);
      return next;
    },
  },
  {
    id: '8xt10-tp8',
    label: '8 卡 TP8',
    resolveConfig: (schema, cur) => {
      const base = schema.presets['8xt10-tp8'] || schema.presets['8xT10'];
      const next = {
        ...structuredClone(base),
        model_path: cur.model_path,
        served_model_name: cur.served_model_name,
        preset: '8xt10-tp8',
        tp: 8,
        dp: 1,
        ep: cur.arch === 'qwen4' ? 4 : 1,
        dcp: cur.arch === 'muse_glimmer' ? 1 : 4,
        cuda_visible_devices: '0,1,2,3,4,5,6,7',
      };
      next.ssd_cache_enabled = isSsdCacheEnabled(next);
      return next;
    },
  },
  {
    id: '8xt10-dp2tp4',
    label: '8 卡 DP2×TP4',
    resolveConfig: (schema, cur) => {
      const base = schema.presets['8xt10-dp2tp4'] || schema.presets['8xT10'];
      const next = {
        ...structuredClone(base),
        model_path: cur.model_path,
        served_model_name: cur.served_model_name,
        preset: '8xt10-dp2tp4',
        tp: 4,
        dp: 2,
        ep: cur.arch === 'qwen4' ? 4 : 1,
        dcp: cur.arch === 'qwen4' ? 2 : 1,
        cuda_visible_devices: '0,1,2,3,4,5,6,7',
      };
      next.ssd_cache_enabled = isSsdCacheEnabled(next);
      return next;
    },
  },
  {
    id: '24g',
    label: '24G 显存',
    resolveConfig: (schema, cur) => {
      const base = schema.presets['24g'] || schema.presets['24G'];
      const next = {
        ...structuredClone(base),
        model_path: cur.model_path,
        served_model_name: cur.served_model_name,
        preset: '24g',
      };
      next.ssd_cache_enabled = isSsdCacheEnabled(next);
      return next;
    },
  },
  {
    id: '11g',
    label: '低显存省流 (11G)',
    resolveConfig: (schema, cur) => {
      const base = schema.presets['11g'] || schema.presets['2xT10'];
      const next = {
        ...structuredClone(base),
        model_path: cur.model_path,
        served_model_name: cur.served_model_name,
        preset: '11g',
        prefill_chunk_mode: cur.arch === 'muse_glimmer' ? 'locked_2048' : '5120',
        dual_fp16_cache: 'off',
        skinny_moe_nvfp4: 'off',
      };
      next.ssd_cache_enabled = isSsdCacheEnabled(next);
      return next;
    },
  },
];

interface ShortValueChip {
  text: string;
  tone: 'auto' | 'locked' | 'warn' | 'rec' | 'accent' | 'muted';
  title: string;
}

export const RtParamDrawer: React.FC<RtParamDrawerProps> = ({
  profile,
  baselineProfile,
  initialFocusKey = null,
  initialSpecMethod = null,
  onClose,
  onSaved,
}) => {
  const { toast } = useApp();
  const [name, setName] = useState('');
  const [profileId, setProfileId] = useState('');
  const [draft, setDraft] = useState<RtConfig | null>(null);
  const [activePresetId, setActivePresetId] = useState('');
  const [schema, setSchema] = useState<RtSchemaResponse | null>(null);
  const [resolveRes, setResolveRes] = useState<ProfileResolveResponse | null>(null);
  const [resolving, setResolving] = useState(false);
  const [loadingSchema, setLoadingSchema] = useState(false);
  const [saving, setSaving] = useState(false);
  const [validating, setValidating] = useState(false);
  const [cliMode, setCliMode] = useState<'minimal' | 'full'>('minimal');
  const [cliExpanded, setCliExpanded] = useState(false);
  const [cliCopied, setCliCopied] = useState(false);
  const [paramSearch, setParamSearch] = useState('');
  const [sectionOpen, setSectionOpen] = useState<Record<SectionId, boolean>>(DEFAULT_SECTION_OPEN);
  const [extraArgsText, setExtraArgsText] = useState('');
  const [extraEnvText, setExtraEnvText] = useState('');
  const [numBuffers, setNumBuffers] = useState<Record<string, string>>({});

  const resolveTimerRef = useRef<number | null>(null);
  const resolveSeqRef = useRef(0);

  useEffect(() => {
    if (!profile) {
      setDraft(null);
      setSchema(null);
      setResolveRes(null);
      setNumBuffers({});
      setActivePresetId('');
      return;
    }
    setName(profile.name);
    setProfileId(profile.id);
    const cloned = withSyncedPrecision(structuredClone(profile.rtConfig));
    cloned.ssd_cache_enabled = isSsdCacheEnabled(cloned);
    cloned.fp8_half_ring = cloned.fp8_half_ring ?? 'auto';
    cloned.kv_offload_mode =
      cloned.kv_offload_mode ?? (cloned.kv_cpu_offload_gb > 0 ? 'manual' : 'off');
    cloned.dp_kv_p2p = cloned.dp_kv_p2p ?? 'auto';
    if (initialSpecMethod) {
      cloned.spec_method = initialSpecMethod;
      if (initialSpecMethod === 'dflash2' && !cloned.num_speculative_tokens) {
        cloned.num_speculative_tokens = 7;
      }
    }
    setDraft(cloned);
    setActivePresetId(cloned.preset || '');
    setNumBuffers({});
    setExtraArgsText((cloned.extra_args || []).join('\n'));
    setExtraEnvText(
      Object.entries(cloned.extra_env || {})
        .map(([k, v]) => `${k}=${v}`)
        .join('\n'),
    );
    setCliExpanded(false);
    setParamSearch('');
    if (initialFocusKey === 'draft_model' || initialSpecMethod) {
      setSectionOpen({ ...DEFAULT_SECTION_OPEN, spec: true });
      window.setTimeout(() => {
        const el = document.querySelector<HTMLInputElement>(
          '[data-testid="rt-field-draft_model"] input',
        );
        el?.focus();
        el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }, 120);
    } else {
      setSectionOpen({ ...DEFAULT_SECTION_OPEN });
    }
  }, [profile, initialFocusKey, initialSpecMethod]);

  useEffect(() => {
    if (!draft?.arch) return;
    let cancelled = false;
    setLoadingSchema(true);
    api
      .getRtSchema(draft.arch)
      .then((res) => {
        if (!cancelled) setSchema(res);
      })
      .catch((err) => {
        if (!cancelled) toast(err instanceof Error ? err.message : '加载参数 Schema 失败', 'error');
      })
      .finally(() => {
        if (!cancelled) setLoadingSchema(false);
      });
    return () => {
      cancelled = true;
    };
  }, [draft?.arch, toast]);

  // Live debounced resolveProfile (150ms)
  useEffect(() => {
    if (!draft || !profile) return;
    if (resolveTimerRef.current !== null) {
      window.clearTimeout(resolveTimerRef.current);
    }
    const seq = ++resolveSeqRef.current;
    resolveTimerRef.current = window.setTimeout(() => {
      setResolving(true);
      api
        .resolveProfile({
          profileId: profileId || profile.id,
          arch: draft.arch,
          preset: draft.preset,
          rtConfig: draft,
        })
        .then((res) => {
          if (resolveSeqRef.current !== seq) return;
          setResolveRes(res);
        })
        .catch(() => {
          if (resolveSeqRef.current !== seq) return;
          setResolveRes(null);
        })
        .finally(() => {
          if (resolveSeqRef.current === seq) setResolving(false);
        });
    }, 150);

    return () => {
      if (resolveTimerRef.current !== null) window.clearTimeout(resolveTimerRef.current);
    };
  }, [draft, profile, profileId]);

  const setField = useCallback(
    (key: keyof RtConfig, value: RtConfig[keyof RtConfig]) => {
      setActivePresetId('');
      setDraft((prev) => {
        if (!prev) return prev;
        let next = { ...prev, [key]: value } as RtConfig;

        // Explicit L3 SSD Prefix Cache switch:
        // Toggle ON auto-fills `/var/cache/sm75-ssd` if `ssd_cache_dir` is empty;
        // Toggle OFF hides SSD sub-fields while preserving any typed `ssd_cache_dir`.
        if (key === 'ssd_cache_enabled') {
          const enabled = Boolean(value);
          next.ssd_cache_enabled = enabled;
          if (enabled && (!next.ssd_cache_dir || !next.ssd_cache_dir.trim())) {
            next.ssd_cache_dir = DEFAULT_SSD_CACHE_DIR;
          }
          return next;
        }

        if (
          key === 'quant' ||
          key === 'dense_quant' ||
          key === 'lm_head_quant' ||
          key === 'prefill_ar_dtype' ||
          key === 'qsa_indexer_dtype' ||
          key === 'moe_prefill_accum'
        ) {
          return withSyncedPrecision(next);
        }

        if (key === 'tp' || key === 'dp' || key === 'arch' || key === 'spec_method') {
          next = withSyncedPrecision(applyClientCascade(next, key, value));
          // Immediately probe backend suggestedCascade when topology changes
          if (key === 'tp' || key === 'dp' || key === 'arch') {
            void api
              .resolveProfile({
                profileId: profileId || profile?.id,
                arch: next.arch,
                rtConfig: next,
              })
              .then((res) => {
                if (res.suggestedCascade?.length) {
                  setDraft((cur) => {
                    if (!cur) return cur;
                    if (cur.tp !== next.tp || cur.dp !== next.dp || cur.arch !== next.arch) return cur;
                    const patched = { ...cur } as Record<string, unknown>;
                    for (const item of res.suggestedCascade) {
                      if (item.key !== key) {
                        patched[item.key] = item.suggestedValue;
                      }
                    }
                    return withSyncedPrecision(patched as unknown as RtConfig);
                  });
                }
              })
              .catch(() => {});
          }
        }
        return next;
      });
    },
    [profile, profileId],
  );

  const resetField = useCallback(
    (param: RtSchemaParam) => {
      if (param.key === 'extra_args') {
        setExtraArgsText('');
        setField('extra_args', []);
        return;
      }
      if (param.key === 'extra_env') {
        setExtraEnvText('');
        setField('extra_env', {});
        return;
      }
      setNumBuffers((prev) => {
        if (!(param.key in prev)) return prev;
        const next = { ...prev };
        delete next[param.key];
        return next;
      });
      if (param.key === 'ssd_cache_enabled') {
        setField('ssd_cache_enabled', false);
        return;
      }
      if (param.key === 'moe_top_k') {
        setField('moe_top_k', 8);
        return;
      }
      if (String(param.key) === 'fp8_half_ring') {
        setField('fp8_half_ring', 'auto');
        return;
      }
      if (String(param.key) === 'moe_prefill_accum') {
        setField('moe_prefill_accum', 'auto');
        return;
      }
      if (String(param.key) === 'prefill_ar_dtype') {
        setField('prefill_ar_dtype', 'fp16');
        return;
      }
      if (String(param.key) === 'qsa_indexer_dtype') {
        setField('qsa_indexer_dtype', 'fp16');
        return;
      }
      setField(param.key, param.default as RtConfig[typeof param.key]);
    },
    [setField],
  );

  const applyPrecisionMode = useCallback((targetMode: 'fp16_quality' | 'int8_speed') => {
    setActivePresetId('');
    setDraft((prev) => {
      if (!prev || prev.arch === 'muse_glimmer') return prev;
      const isQwen4Draft = prev.arch === 'qwen4';
      const nextDense = targetMode === 'int8_speed' ? 'int8-group128' : 'fp16';
      const nextLmHead = targetMode === 'int8_speed' ? 'w8a16' : 'fp16';
      const nextAr = targetMode === 'int8_speed' ? 'int8' : 'fp16';
      const nextIdx = isQwen4Draft && targetMode === 'int8_speed' ? 'int8' : 'fp16';
      const nextAccum = isQwen4Draft ? 'auto' : 'fp32';
      if (
        inferPrecisionMode(prev) === targetMode &&
        prev.dense_quant === nextDense &&
        prev.lm_head_quant === nextLmHead &&
        (prev.prefill_ar_dtype || 'fp16') === nextAr &&
        (prev.qsa_indexer_dtype || 'fp16') === nextIdx &&
        (prev.moe_prefill_accum || 'auto') === nextAccum &&
        prev.precision_mode === targetMode
      ) {
        return prev;
      }
      return withSyncedPrecision(
        {
          ...prev,
          dense_quant: nextDense,
          lm_head_quant: nextLmHead,
          prefill_ar_dtype: nextAr,
          qsa_indexer_dtype: nextIdx,
          moe_prefill_accum: nextAccum,
        },
        targetMode,
      );
    });
  }, []);

  const applyPreset = (pill: PresetPill) => {
    if (!schema || !draft || !profile) return;
    const nextCfg = withSyncedPrecision(pill.resolveConfig(schema, draft, profile.id));
    nextCfg.fp8_half_ring = nextCfg.fp8_half_ring ?? 'auto';
    setDraft(nextCfg);
    setActivePresetId(pill.id);
    setNumBuffers({});
    toast(`已套用预设：${pill.label}`, 'ok');
  };

  const parseAndMergeExtras = (base: RtConfig): RtConfig | null => {
    const args = extraArgsText
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    for (const a of args) {
      const low = a.toLowerCase();
      if (low === '--api-key' || low.startsWith('--api-key=')) {
        toast('API Key 由控制面统一管理，禁止在 extra_args 中传入 --api-key', 'error');
        return null;
      }
    }
    const env: Record<string, string> = {};
    for (const raw of extraEnvText.split(/\r?\n/)) {
      const line = raw.trim();
      if (!line) continue;
      const eq = line.indexOf('=');
      if (eq <= 0) {
        toast(`环境变量格式应为 KEY=VALUE：${line}`, 'error');
        return null;
      }
      const k = line.slice(0, eq).trim().toUpperCase();
      const v = line.slice(eq + 1);
      if (isForbiddenArKey(k)) {
        toast(`已拦截有损压缩集合通信环境变量：${k}`, 'error');
        return null;
      }
      if (k === 'VLLM_API_KEY') {
        toast('VLLM_API_KEY 由控制面管理，禁止覆盖', 'error');
        return null;
      }
      env[k] = v;
    }
    return withSyncedPrecision({ ...base, extra_args: args, extra_env: env });
  };

  const handleValidate = async () => {
    if (!draft) return;
    const merged = parseAndMergeExtras(draft);
    if (!merged) return;
    setValidating(true);
    try {
      const res = await api.validateProfile({
        id: profileId.trim() || 'draft',
        name: name.trim() || profileId.trim() || 'draft',
        rtConfig: merged,
      });
      if (res.ok) {
        toast(
          res.warnings?.length ? `校验通过（${res.warnings.length} 条警告）` : '校验通过，参数合法',
          res.warnings?.length ? 'warn' : 'ok',
        );
      } else {
        toast(res.errors?.join('；') || '校验未通过', 'error');
      }
    } catch (err) {
      toast(err instanceof Error ? err.message : '校验失败', 'error');
    } finally {
      setValidating(false);
    }
  };

  const handleSave = async (andStart: boolean) => {
    if (!draft) return;
    const merged = parseAndMergeExtras(draft);
    if (!merged) return;
    setSaving(true);
    try {
      const saved = await api.upsertProfile({
        id: profileId.trim(),
        name: name.trim() || profileId.trim(),
        isPersonal: !profile?.isBuiltin,
        rtConfig: merged,
      });
      if (andStart) {
        onSaved(saved.profiles, true);
        onClose();
        toast(`已保存配置，正在启动 ${saved.profile.name}…`, 'ok');
        void api.applyProfile(saved.profile.id, { async: true }).catch((err) => {
          toast(err instanceof Error ? err.message : '启动失败', 'error');
        });
        return;
      }
      toast(`已保存配置 ${saved.profile.name}`, 'ok');
      onSaved(saved.profiles, false);
      onClose();
    } catch (err) {
      toast(err instanceof Error ? err.message : '保存失败', 'error');
    } finally {
      setSaving(false);
    }
  };

  // Merge backend schema with promoted beta8/beta9/beta10 fallbacks and enrich any missing optionLabels/hints
  const mergedParams = useMemo(() => {
    const base = (schema?.parameters || []).map((p) => {
      const keyStr = String(p.key);
      const fb = FALLBACK_BY_KEY.get(keyStr);
      const fbOptLabels = FALLBACK_OPTION_LABELS[keyStr];
      const cleanLabel = CLEAN_PARAM_LABELS[keyStr];
      const fbHint = FALLBACK_PARAM_HINTS[keyStr];
      if (!fb && !fbOptLabels && !cleanLabel && !fbHint) return p;
      return {
        ...p,
        label: cleanLabel || p.label,
        constraints: {
          ...(fb?.constraints || {}),
          ...p.constraints,
          optionLabels: {
            ...(fbOptLabels || {}),
            ...(fb?.constraints.optionLabels || {}),
            ...(p.constraints?.optionLabels || {}),
          },
          hint: p.constraints?.hint || fb?.constraints.hint || fbHint,
        },
      };
    });
    const present = new Set(base.map((p) => String(p.key)));
    const extras = PROMOTED_FALLBACK_PARAMS.filter((fp) => !present.has(String(fp.key)));
    return [...base, ...extras];
  }, [schema]);

  const paramByKey = useMemo(() => {
    const m = new Map<string, RtSchemaParam>();
    for (const p of mergedParams) {
      m.set(String(p.key), p);
    }
    return m;
  }, [mergedParams]);

  const paramLabelMap = useMemo(() => {
    const m = new Map<string, string>(Object.entries(CLEAN_PARAM_LABELS));
    for (const p of mergedParams) {
      m.set(String(p.key), CLEAN_PARAM_LABELS[String(p.key)] || p.label);
    }
    return m;
  }, [mergedParams]);

  // Retired internal state/interval knobs auto-managed by the unified 3-tier KV engine
  // (kept parse-compatible in SQLite/CLI, hidden from Drawer UI).
  const isRetiredLegacyCacheKey = (k: string): boolean =>
    k === 'pool3_max_slots' ||
    k === 'pool3_host_spill_slots' ||
    k === 'enable_premix_l2' ||
    k === 'l2_state_max_slots' ||
    k === 'muse_radix_slots' ||
    k === 'ssd_cache_interval_tokens';

  // Any future unknown backend schema keys not explicitly placed in the 7 sections
  const uncategorizedParams = useMemo(
    () =>
      mergedParams.filter(
        (p) => !ALL_EXPLICIT_KEYS.has(String(p.key)) && !isRetiredLegacyCacheKey(String(p.key)),
      ),
    [mergedParams],
  );

  // Live vs baseline Diff (normalizes precision_mode via inferPrecisionMode without triple-counting)
  const diffRows = useMemo(() => {
    if (!draft || !baselineProfile) return [];
    const baseCfg = baselineProfile.rtConfig as unknown as Record<string, unknown>;
    const curCfg = draft as unknown as Record<string, unknown>;
    const keys = Array.from(new Set([...Object.keys(baseCfg), ...Object.keys(curCfg)])).filter(
      (k) => k !== 'extra_args' && k !== 'extra_env' && !PRECISION_GROUP_KEYS.has(k),
    );
    const changes: Array<{ key: string; from: string; to: string }> = [
      ...computePrecisionDiffRows(baselineProfile.rtConfig, draft),
    ];
    for (const k of keys) {
      const fv = normalizeComparable(k, baseCfg[k], baselineProfile.rtConfig);
      const tv = normalizeComparable(k, curCfg[k], draft);
      if (JSON.stringify(fv) !== JSON.stringify(tv)) {
        changes.push({ key: k, from: fmtValue(fv), to: fmtValue(tv) });
      }
    }
    return changes;
  }, [draft, baselineProfile]);

  const cliText = useMemo(() => {
    if (!resolveRes) return '';
    return cliMode === 'full' ? resolveRes.reproducibleCliFull : resolveRes.reproducibleCliMinimal;
  }, [resolveRes, cliMode]);

  const cliArgCount = useMemo(() => {
    const arr = cliMode === 'full' ? resolveRes?.cliArgsFull : resolveRes?.cliArgsMinimal;
    if (Array.isArray(arr)) {
      return arr.filter((tok) => tok.startsWith('-')).length;
    }
    if (!cliText) return 0;
    return (cliText.match(/(?:^|\s)--?[a-zA-Z0-9][a-zA-Z0-9_-]*/g) || []).length;
  }, [cliMode, cliText, resolveRes?.cliArgsFull, resolveRes?.cliArgsMinimal]);

  const handleCopyCli = async () => {
    if (!cliText) return;
    const ok = await copyTextSafe(cliText);
    if (ok) {
      setCliCopied(true);
      toast('已复制纯 CLI 复现命令（零隐藏环境变量）', 'ok');
      window.setTimeout(() => setCliCopied(false), 1600);
    } else {
      toast('复制失败，请手动复制', 'warn');
    }
  };

  const handleExportConfigJson = () => {
    if (!draft) return;
    const payload = resolveRes?.configJson ?? draft;
    downloadJsonFile(`sm75-config-${profileId || 'draft'}.json`, payload);
    toast('已导出 config.json', 'ok');
  };

  if (!profile || !draft) return null;

  const isMuse = draft.arch === 'muse_glimmer';
  const isQwen38 = draft.arch === 'qwen38';
  const isQwen4 = draft.arch === 'qwen4';
  const ssdEnabled = isSsdCacheEnabled(draft);
  const cap = resolveRes?.capacityEstimate ?? null;

  const paramQuery = paramSearch.trim().toLowerCase();
  const isSearching = paramQuery.length > 0;

  const getFieldWarning = (_key: string, entry?: ResolvedParamEntry): string | null => {
    if (entry?.warning) return entry.warning;
    return null;
  };

  const isParamVisible = (p: RtSchemaParam): boolean => {
    const k = String(p.key);
    if (isRetiredLegacyCacheKey(k)) return false;
    // Keep qsa_indexer_dtype & moe_prefill_accum visible on Qwen3.8 as explicit disabled N/A controls in Section 3.
    const qwen38NaControl =
      isQwen38 && (k === 'qsa_indexer_dtype' || k === 'moe_prefill_accum');
    if (!qwen38NaControl && p.models.length > 0 && !p.models.includes(draft.arch)) return false;

    // Hide redundant `preset` dropdown unless explicitly searched (top PRESET_PILLS bar covers it)
    if (k === 'preset' && !isSearching) return false;

    if (k === 'draft_model' && !['dflash2', 'dspark'].includes(draft.spec_method)) return false;
    if ((k === 'num_speculative_tokens' || k === 'spec_adaptive') && draft.spec_method === 'off') {
      return false;
    }
    if (k === 'kv_cpu_offload_gb' && (draft.kv_offload_mode ?? 'manual') !== 'manual') {
      return false;
    }
    if (k === 'dp_kv_p2p' && (Number(draft.dp) || 1) <= 1) {
      return false;
    }
    if (
      (k === 'ssd_cache_dir' || k === 'ssd_cache_max_gb' || k === 'ssd_cache_interval_tokens') &&
      !ssdEnabled
    ) {
      return false;
    }
    if (
      (k === 'video_fps' || k === 'video_max_frames') &&
      (draft.vision_mode === 'off' || draft.max_videos_per_prompt === 0)
    ) {
      return false;
    }
    if (
      (k === 'max_images_per_prompt' ||
        k === 'max_videos_per_prompt' ||
        k === 'image_embed_cache_mb' ||
        k === 'image_decode_concurrency' ||
        k === 'image_allowed_hosts') &&
      draft.vision_mode === 'off'
    ) {
      return false;
    }
    if ((k === 'pack_cache_dir' || k === 'pack_cache_max_gb') && draft.pack_cache_mode === 'off') {
      return false;
    }
    if (
      (k === 'pack_read_threads' || k === 'pack_async_commit') &&
      draft.pack_cache_mode === 'off'
    ) {
      return false;
    }
    if (
      (k === 'packed_prefill_wait_ms' ||
        k === 'packed_prefill_min_decode' ||
        k === 'packed_prefill_max_batch' ||
        k === 'packed_prefill_max_tokens' ||
        k === 'packed_prefill_min_len') &&
      draft.packed_prefill_enabled === 'off'
    ) {
      return false;
    }
    if (k === 'cuda_graph_capture_sizes' && draft.disable_cuda_graph) {
      return false;
    }
    if (k === 'pstate_idle_secs' && draft.power_mode === 'off') {
      return false;
    }

    if (isSearching) {
      const extraSearchAlias =
        k === 'ssd_cache_enabled'
          ? '--ssd-cache-dir ssd_cache_dir l3 nvme'
          : k === 'fp8_half_ring'
            ? 'fp8 环形 半精度 稠密权重 环形缓存 ring half lru --fp8-half-ring sm75_fp8_half_ring'
            : k === 'dense_quant' ||
                k === 'lm_head_quant' ||
                k === 'prefill_ar_dtype' ||
                k === 'qsa_indexer_dtype'
              ? PRECISION_SEARCH_ALIAS
              : k === 'moe_prefill_accum'
                ? 'moe_prefill_accum --moe-prefill-accum auto fp32 fp16_prescaled 累加 精度'
                : '';
      const optText = p.constraints?.optionLabels
        ? Object.values(p.constraints.optionLabels).join(' ')
        : '';
      const hay =
        `${p.label} ${k} ${p.cli || ''} ${p.env || ''} ${p.constraints?.hint || ''} ${optText} ${extraSearchAlias}`.toLowerCase();
      if (!hay.includes(paramQuery)) return false;
    }
    return true;
  };

  const resolveParamsForKeys = (keys: Array<keyof RtConfig | string>): RtSchemaParam[] => {
    const out: RtSchemaParam[] = [];
    for (const k of keys) {
      const p = paramByKey.get(String(k));
      if (p && isParamVisible(p)) {
        out.push(p);
      }
    }
    return out;
  };

  const countModifiedForKeys = (keys: Array<keyof RtConfig | string>): number => {
    const baseProf = baselineProfile?.rtConfig || profile.rtConfig;
    const baseRec = baseProf as unknown as Record<string, unknown>;
    const curRec = draft as unknown as Record<string, unknown>;
    let count = 0;
    let handledPrecisionGroup = false;
    for (const rawKey of keys) {
      const k = String(rawKey);
      if (PRECISION_GROUP_KEYS.has(k)) {
        if (!handledPrecisionGroup) {
          handledPrecisionGroup = true;
          count += computePrecisionDiffRows(baseProf, draft).length;
        }
        continue;
      }
      const p = paramByKey.get(k);
      if (!p) continue;
      if (p.models.length > 0 && !p.models.includes(draft.arch)) continue;
      if (k === 'extra_args') {
        const baseJoin = (baseProf.extra_args || []).join('\n').trim();
        if (extraArgsText.trim() !== baseJoin) count += 1;
        continue;
      }
      if (k === 'extra_env') {
        const baseEnvJoin = Object.entries(baseProf.extra_env || {})
          .map(([ek, ev]) => `${ek}=${ev}`)
          .join('\n')
          .trim();
        if (extraEnvText.trim() !== baseEnvJoin) count += 1;
        continue;
      }
      const bv = normalizeComparable(k, baseRec[k], baseProf);
      const cv = normalizeComparable(k, curRec[k], draft);
      if (JSON.stringify(bv) !== JSON.stringify(cv)) {
        count += 1;
      }
    }
    return count;
  };

  const isParamDirtyFromDefault = (p: RtSchemaParam): boolean => {
    const k = String(p.key);
    if (k === 'extra_args') return extraArgsText.trim().length > 0;
    if (k === 'extra_env') return extraEnvText.trim().length > 0;
    if (k === 'ssd_cache_enabled') return ssdEnabled;
    if (k === 'moe_top_k') return Number(draft.moe_top_k ?? 8) !== 8;
    if (k === 'preset') return Boolean(draft.preset && draft.preset !== 'auto');
    if (k === 'fp8_half_ring') {
      const ringVal = String(draft.fp8_half_ring ?? 'auto').trim();
      return ringVal !== '' && ringVal !== 'auto';
    }
    if (k === 'moe_prefill_accum') {
      const accumVal = String(draft.moe_prefill_accum ?? 'auto').trim();
      return accumVal !== '' && accumVal !== 'auto';
    }
    if (k === 'prefill_ar_dtype' || k === 'qsa_indexer_dtype') {
      const v = String((draft as unknown as Record<string, unknown>)[k] ?? 'fp16').trim();
      return v !== '' && v !== 'fp16';
    }
    const cur = normalizeComparable(k, draft[p.key], draft);
    const def = normalizeComparable(k, p.default);
    return JSON.stringify(cur) !== JSON.stringify(def);
  };

  const getShortMetaChip = (
    p: RtSchemaParam,
    val: unknown,
    entry: ResolvedParamEntry | undefined,
    isLocked: boolean,
    warningText: string | null,
  ): ShortValueChip | null => {
    const k = String(p.key);

    if (isLocked || entry?.locked) {
      const rawEff =
        val === 'locked_2048' ? '2048' : fmtValue(entry?.effective ?? val);
      return {
        text: `已锁定: ${truncateShort(rawEff, 8)}`,
        tone: 'locked',
        title: entry?.reason || '当前模型架构硬件安全约束锁定',
      };
    }

    if (warningText) {
      const shortWarn =
        k === 'dense_quant' ? '建议 INT8' : k === 'lm_head_quant' ? '建议 W8A16' : '显存偏紧';
      return {
        text: shortWarn,
        tone: 'warn',
        title: warningText,
      };
    }

    if (k === 'dense_quant') {
      if (val === 'int8-group128') {
        return {
          text: 'SM75 推荐',
          tone: 'rec',
          title: entry?.reason || p.constraints?.hint || 'SM75 Turing 推荐：提速并显著节省显存',
        };
      }
      if (val === 'fp16') {
        return {
          text: '原生无损',
          tone: 'muted',
          title: p.constraints?.hint || '默认 FP16 原生无损；省显存可选 int8-group128',
        };
      }
    }

    if (k === 'lm_head_quant') {
      if (val === 'w8a16') {
        return {
          text: 'SM75 推荐',
          tone: 'rec',
          title: entry?.reason || p.constraints?.hint || 'SM75 Turing 推荐：输出头显存减半且高精度',
        };
      }
      if (val === 'fp16') {
        return {
          text: '原生无损',
          tone: 'muted',
          title: p.constraints?.hint || '默认 FP16 原生无损；省显存可选 w8a16',
        };
      }
    }

    if (k === 'moe_top_k') {
      const topK = Number(val ?? 8);
      if (topK === 4) {
        return {
          text: '提速 · 范数校准',
          tone: 'accent',
          title: entry?.reason || '激活专家减半提速，已自动启用 Watch Your Norms 校准',
        };
      }
      if (topK === 16) {
        return {
          text: '提质 · 范数校准',
          tone: 'accent',
          title: entry?.reason || '2× 激活专家提升复杂推理质量，已自动启用 Watch Your Norms 校准',
        };
      }
      return {
        text: '训练原生',
        tone: 'muted',
        title: entry?.reason || '训练原生 Top-8 路由，无需额外范数缩放',
      };
    }

    if (k === 'ssd_cache_enabled') {
      if (ssdEnabled) {
        return {
          text: 'L3 已开启',
          tone: 'rec',
          title: `已启用本地 NVMe SSD 前缀持久化（目录：${draft.ssd_cache_dir || DEFAULT_SSD_CACHE_DIR}）`,
        };
      }
      return null;
    }

    if (k === 'prefill_ar_dtype') {
      if (val === 'int8') {
        return {
          text: '流量减半',
          tone: 'rec',
          title: entry?.reason || '预填集合通信 INT8-g128 压缩传输（PCIe 流量 -48.4%，FP32 平衡树归约）',
        };
      }
      return {
        text: '原生无损',
        tone: 'muted',
        title: '默认 FP16 严格无损通信',
      };
    }

    if (k === 'qsa_indexer_dtype') {
      if (val === 'int8') {
        return {
          text: '132B SoA',
          tone: 'rec',
          title: entry?.reason || 'Qwen4 稀疏索引缓存 INT8 页内 SoA（+10.7%～+17.5% KV 池容量）',
        };
      }
      return {
        text: '原生无损',
        tone: 'muted',
        title: '默认 FP16 稀疏索引缓存（256B/块）',
      };
    }

    if (k === 'moe_prefill_accum') {
      if (val === 'fp16_prescaled' || entry?.effective === 'fp16_prescaled') {
        return {
          text: '2× HMMA',
          tone: 'rec',
          title: entry?.reason || 'Qwen4-FP8 启用精确 1/512 预缩放 2× HMMA + FP32 跨组累加',
        };
      }
      return {
        text: 'FP32 精确',
        tone: 'muted',
        title: entry?.reason || '严格无损 FP32 精确累加（NVFP4 与原生无损模式保持精确 fp32）',
      };
    }

    const isAutoInput =
      val === 'auto' || val === -1 || val === null || val === undefined || val === '';
    if (isAutoInput && entry && entry.effective !== null && entry.effective !== undefined && entry.effective !== '' && entry.effective !== 'auto') {
      let effShort = '';
      if (k === 'prefill_ws_mb') {
        effShort = `${fmtValue(entry.effective)} MiB`;
      } else if (k === 'max_model_len' && typeof entry.effective === 'number' && entry.effective >= 1024) {
        effShort =
          entry.effective % 1024 === 0
            ? `${entry.effective / 1024}k`
            : String(entry.effective);
      } else if (typeof entry.effective === 'boolean') {
        effShort = entry.effective ? '开' : '关';
      } else if (entry.effective === '1' || entry.effective === 'on') {
        effShort = '开';
      } else if (entry.effective === '0' || entry.effective === 'off') {
        effShort = '关';
      } else {
        effShort = truncateShort(fmtValue(entry.effective), 9);
      }
      return {
        text: `自动 → ${effShort}`,
        tone: 'auto',
        title: [entry.reason, `实效值：${fmtValue(entry.effective)}`].filter(Boolean).join(' · '),
      };
    }

    return null;
  };

  const buildHelpTooltip = (p: RtSchemaParam, entry?: ResolvedParamEntry): string => {
    const lines: string[] = [p.label];
    const flagParts: string[] = [];
    if (p.cli) flagParts.push(`CLI: ${p.cli}`);
    if (p.env) flagParts.push(`ENV: ${p.env}`);
    if (flagParts.length > 0) lines.push(flagParts.join(' · '));
    if (p.constraints?.min !== undefined || p.constraints?.max !== undefined) {
      lines.push(`范围: ${p.constraints.min ?? '—'} .. ${p.constraints.max ?? '—'}`);
    }
    const desc = p.constraints?.description || p.constraints?.hint;
    if (desc) lines.push(desc);
    if (entry?.reason) lines.push(`当前解析: ${entry.reason}`);
    return lines.join('\n');
  };

  const getSubtitleInfo = (
    p: RtSchemaParam,
    entry: ResolvedParamEntry | undefined,
    warningText: string | null,
  ): { text: string; isWarn: boolean; title: string } => {
    // Priority: entry.warning > p.constraints?.hint > concise entry.reason > p.constraints?.description
    const text =
      warningText ||
      p.constraints?.hint ||
      entry?.reason ||
      p.constraints?.description ||
      (p.cli ? `参数标识 ${p.cli}` : '保持默认即可');
    const titleParts = [
      warningText ? `注意：${warningText}` : '',
      p.constraints?.hint || '',
      p.constraints?.description && p.constraints.description !== p.constraints.hint
        ? p.constraints.description
        : '',
      entry?.reason ? `实时解析：${entry.reason}（实效值：${fmtValue(entry.effective)}）` : '',
    ].filter(Boolean);
    return {
      text,
      isWarn: Boolean(warningText),
      title: titleParts.join('\n') || text,
    };
  };

  const getOptionLabel = (p: RtSchemaParam, opt: string | number): string => {
    const key = String(opt);
    return (
      p.constraints?.optionLabels?.[key] ??
      FALLBACK_OPTION_LABELS[String(p.key)]?.[key] ??
      key
    );
  };

  const renderField = (p: RtSchemaParam) => {
    const keyStr = String(p.key);
    const val =
      keyStr === 'ssd_cache_enabled'
        ? ssdEnabled
        : keyStr === 'fp8_half_ring'
          ? (draft.fp8_half_ring ?? 'auto')
          : keyStr === 'moe_prefill_accum'
            ? (draft.moe_prefill_accum ?? 'auto')
            : keyStr === 'prefill_ar_dtype'
              ? (draft.prefill_ar_dtype ?? 'fp16')
              : keyStr === 'qsa_indexer_dtype'
                ? (draft.qsa_indexer_dtype ?? 'fp16')
                : (draft as unknown as Record<string, unknown>)[keyStr];
    const entry = resolveRes?.resolved?.[keyStr];
    const museChunkLock = isMuse && p.key === 'prefill_chunk_mode';
    const museDcpLock = isMuse && p.key === 'dcp';
    const qwen38NaLock =
      isQwen38 && (keyStr === 'qsa_indexer_dtype' || keyStr === 'moe_prefill_accum');
    const isLocked = museChunkLock || museDcpLock || qwen38NaLock;
    const isFull = FULL_WIDTH_KEYS.has(keyStr);
    const isDirty = isParamDirtyFromDefault(p);
    const warningText = getFieldWarning(keyStr, entry);
    const chip = qwen38NaLock
      ? {
          text: '不适用 (仅 Qwen4)',
          tone: 'locked' as const,
          title: 'Qwen3.8 稠密架构无 QSA 稀疏索引/MoE，已锁定无损默认值',
        }
      : getShortMetaChip(p, val, entry, isLocked, warningText);
    const sub = getSubtitleInfo(p, entry, warningText);
    const helpTooltip = buildHelpTooltip(p, entry);

    const headRow = (
      <div className="rt-field-head">
        <div className="rt-field-title">
          <span className="rt-field-label" title={p.label}>
            {p.label}
          </span>
          {isLocked && <Lock size={12} className="rt-field-lock" aria-label="已锁定" />}
          <span className="rt-field-help" title={helpTooltip} aria-label={`${p.label} 参数说明`}>
            ?
          </span>
        </div>
        <div className="rt-field-meta">
          {chip && (
            <span className={`rt-val-chip is-${chip.tone}`} title={chip.title}>
              {chip.text}
            </span>
          )}
          <button
            type="button"
            className={`rt-reset-btn${isDirty ? ' is-dirty' : ''}`}
            disabled={isLocked}
            onClick={() => resetField(p)}
            title={isLocked ? '当前架构硬件安全约束锁定' : isDirty ? '恢复默认值' : '当前已是默认值'}
            aria-label={`重置 ${p.label}`}
          >
            <RotateCcw size={12} />
          </button>
        </div>
      </div>
    );

    const subRow = (
      <div className={`rt-field-sub${sub.isWarn ? ' is-warn' : ''}`} title={sub.title}>
        {sub.text}
      </div>
    );

    if (p.key === 'extra_args') {
      return (
        <div className="rt-field is-full" key={keyStr} data-testid={`rt-field-${keyStr}`}>
          {headRow}
          <div className="rt-field-control is-textarea">
            <textarea
              autoComplete="off"
              className="textarea mono"
              rows={2}
              value={extraArgsText}
              onChange={(e) => setExtraArgsText(e.target.value)}
              placeholder="--example-flag（每行一个参数）"
            />
          </div>
          {subRow}
        </div>
      );
    }

    if (p.key === 'extra_env') {
      return (
        <div className="rt-field is-full" key={keyStr} data-testid={`rt-field-${keyStr}`}>
          {headRow}
          <div className="rt-field-control is-textarea">
            <textarea
              autoComplete="off"
              className="textarea mono"
              rows={2}
              value={extraEnvText}
              onChange={(e) => setExtraEnvText(e.target.value)}
              placeholder="SM75_EXAMPLE=1（每行一个 KEY=VALUE）"
            />
          </div>
          {subRow}
        </div>
      );
    }

    if (p.type === 'bool') {
      const checked = Boolean(val);
      const statusLabel =
        keyStr === 'ssd_cache_enabled'
          ? checked
            ? '已开启（持久化至 NVMe SSD）'
            : '已关闭（默认不写入 SSD）'
          : checked
            ? '已启用'
            : '已关闭';
      return (
        <div
          className={`rt-field${isFull ? ' is-full' : ''}`}
          key={keyStr}
          data-testid={`rt-field-${keyStr}`}
        >
          {headRow}
          <div className="rt-field-control">
            <label className={`rt-switch-box${checked ? ' is-on' : ''}`}>
              <span className="rt-switch-text">{statusLabel}</span>
              <span className="rt-switch-track" aria-hidden="true">
                <span className="rt-switch-thumb" />
              </span>
              <input
                type="checkbox"
                className="rt-switch-input"
                checked={checked}
                onChange={(e) => setField(p.key, e.target.checked as RtConfig[typeof p.key])}
              />
            </label>
          </div>
          {subRow}
        </div>
      );
    }

    if (p.type === 'enum' || p.type === 'enum_int') {
      let opts: Array<string | number> = p.constraints.options || [];
      if (isMuse && p.key === 'spec_method' && p.constraints.museOptions) {
        opts = p.constraints.museOptions;
      } else if (isQwen4 && p.key === 'spec_method') {
        opts = opts.filter((o) => String(o) !== 'dspark' || val === 'dspark');
      } else if (isQwen38 && p.key === 'kv_cache_dtype' && p.constraints.qwen38Options) {
        opts = p.constraints.qwen38Options;
      } else if (museChunkLock) {
        opts = ['locked_2048'];
      } else if (museDcpLock) {
        opts = [1];
      }

      const selectVal =
        p.key === 'moe_top_k'
          ? String(val ?? 8)
          : keyStr === 'preset' || keyStr === 'fp8_half_ring'
            ? String(val || 'auto')
            : keyStr === 'moe_prefill_accum'
              ? String(val || 'auto')
              : keyStr === 'prefill_ar_dtype' || keyStr === 'qsa_indexer_dtype'
                ? String(val || 'fp16')
                : String(val ?? '');

      return (
        <div
          className={`rt-field${isFull ? ' is-full' : ''}`}
          key={keyStr}
          data-testid={`rt-field-${keyStr}`}
        >
          {headRow}
          <div className="rt-field-control">
            <select
              className="select rt-select"
              disabled={isLocked}
              value={selectVal}
              onChange={(e) => {
                const raw = e.target.value;
                const nextVal = p.type === 'enum_int' ? Number(raw) : raw;
                setField(p.key, nextVal as RtConfig[typeof p.key]);
              }}
            >
              {opts.map((o) => (
                <option key={String(o)} value={String(o)}>
                  {getOptionLabel(p, o)}
                </option>
              ))}
            </select>
            {p.key === 'moe_top_k' && (
              <div className="rt-quick-pills" role="group" aria-label="MoE Top-K 快捷预设">
                {[
                  { k: 4, text: '4 提速' },
                  { k: 8, text: '8 默认' },
                  { k: 16, text: '16 提质' },
                ].map((presetItem) => {
                  const active = Number(val ?? 8) === presetItem.k;
                  return (
                    <button
                      key={presetItem.k}
                      type="button"
                      className={`rt-quick-pill${active ? ' active' : ''}`}
                      onClick={() => setField('moe_top_k', presetItem.k)}
                    >
                      {presetItem.text}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
          {subRow}
        </div>
      );
    }

    if (p.type === 'int' || p.type === 'int_optional' || p.type === 'float') {
      const isOptional = p.type === 'int_optional';
      const numVal =
        p.key in numBuffers
          ? numBuffers[p.key]
          : val === null || val === undefined
            ? ''
            : typeof val === 'number'
              ? fmtCleanNum(val)
              : String(val);
      return (
        <div
          className={`rt-field${isFull ? ' is-full' : ''}`}
          key={keyStr}
          data-testid={`rt-field-${keyStr}`}
        >
          {headRow}
          <div className="rt-field-control">
            <input
              type="text"
              autoComplete="off"
              inputMode={p.type === 'float' ? 'decimal' : 'numeric'}
              className="input mono tnum"
              value={numVal}
              placeholder={p.constraints.autoValue !== undefined ? '-1 = 自动' : '留空自动'}
              onChange={(e) => {
                const raw = e.target.value;
                const numRe = p.type === 'float' ? /^-?\d*\.?\d*$/ : /^-?\d*$/;
                if (!numRe.test(raw)) return;
                setNumBuffers((prev) => ({ ...prev, [p.key]: raw }));
                const trimmed = raw.trim();
                if (trimmed === '' && isOptional) {
                  setField(p.key, null as RtConfig[typeof p.key]);
                  return;
                }
                if (trimmed === '' || trimmed === '-' || trimmed === '.' || trimmed === '-.') {
                  return;
                }
                const parsed = p.type === 'float' ? Number(trimmed) : parseInt(trimmed, 10);
                if (Number.isFinite(parsed)) {
                  setField(p.key, parsed as RtConfig[typeof p.key]);
                }
              }}
              onBlur={() => {
                const raw = (numBuffers[p.key] ?? '').trim();
                if (raw === '' && isOptional) {
                  setField(p.key, null as RtConfig[typeof p.key]);
                } else if (raw !== '' && raw !== '-' && raw !== '.' && raw !== '-.') {
                  const parsed = p.type === 'float' ? Number(raw) : parseInt(raw, 10);
                  if (Number.isFinite(parsed)) {
                    setField(p.key, parsed as RtConfig[typeof p.key]);
                  }
                }
                setNumBuffers((prev) => {
                  if (!(p.key in prev)) return prev;
                  const next = { ...prev };
                  delete next[p.key];
                  return next;
                });
              }}
            />
          </div>
          {subRow}
        </div>
      );
    }

    return (
      <div
        className={`rt-field${isFull ? ' is-full' : ''}`}
        key={keyStr}
        data-testid={`rt-field-${keyStr}`}
      >
        {headRow}
        <div className="rt-field-control">
          <input
            type="text"
            autoComplete="off"
            className="input mono"
            value={String(val ?? '')}
            placeholder={p.constraints.placeholder || ''}
            onChange={(e) => setField(p.key, e.target.value as RtConfig[typeof p.key])}
          />
        </div>
        {subRow}
      </div>
    );
  };

  // Pre-compute visible params and section metadata for the 7 functional sections
  const basicParams = resolveParamsForKeys(SECTION_BASIC_KEYS);
  const parallelParams = resolveParamsForKeys(SECTION_PARALLEL_KEYS);
  const quantParams = resolveParamsForKeys(SECTION_QUANT_KEYS);
  const cacheKvParams = resolveParamsForKeys(SECTION_CACHE_KV_KEYS);
  const cachePackParams = resolveParamsForKeys(SECTION_CACHE_PACK_KEYS);
  const multimodalParams = resolveParamsForKeys(SECTION_MULTIMODAL_KEYS);
  const specParams = resolveParamsForKeys(SECTION_SPEC_KEYS);
  const advSubgroupsResolved = ADVANCED_SUBGROUPS.map((g) => ({
    ...g,
    params: resolveParamsForKeys(g.keys),
  })).filter((g) => g.params.length > 0);
  const extraUncategorizedVisible = uncategorizedParams.filter(isParamVisible);

  const advTotalCount =
    advSubgroupsResolved.reduce((acc, g) => acc + g.params.length, 0) +
    extraUncategorizedVisible.length;

  const effectivePrecisionMode: PrecisionMode = isMuse
    ? 'fp16_quality'
    : inferPrecisionMode(draft);

  const resolvedPmEntry = resolveRes?.resolved?.precision_mode;
  const resolvedPmMatchesDraft = Boolean(
    resolvedPmEntry &&
      (resolvedPmEntry.effective === undefined ||
        resolvedPmEntry.effective === null ||
        String(resolvedPmEntry.effective) === effectivePrecisionMode),
  );

  const precisionFallbackReason =
    effectivePrecisionMode === 'int8_speed'
      ? isQwen38
        ? '极速 INT8 已开启：稠密 int8-group128 + 输出头 w8a16 + INT8 预填通信，提速并进一步释放显存预算'
        : '极速 INT8 已开启：全量联动稠密/HC IMMA + 输出头 w8a16 + INT8 预填通信 + INT8 稀疏索引（+10.7%～+17.5% KV）及 FP8 MoE 预缩放'
      : effectivePrecisionMode === 'fp16_quality'
        ? '默认原生无损（极速 INT8 关闭）：保持模型原生权重精度（FP8 原生 1-byte / NVFP4 原生）与 FP32 精确累加'
        : `自定义精度组合：稠密 ${draft.dense_quant} · 输出头 ${draft.lm_head_quant} · 通信 ${draft.prefill_ar_dtype || 'fp16'}${isQwen4 ? ` · 索引 ${draft.qsa_indexer_dtype || 'fp16'}` : ''}（保留手动配置）`;

  const precisionReasonText =
    (resolvedPmMatchesDraft && resolvedPmEntry?.reason?.trim()) || precisionFallbackReason;

  const precisionWarning =
    !isMuse && resolvedPmMatchesDraft ? resolvedPmEntry?.warning?.trim() || null : null;

  const precisionBarMatchesSearch =
    isSearching &&
    paramQuery.length >= 2 &&
    PRECISION_BAR_SEARCH_TERMS.some(
      (term) => term.includes(paramQuery) || paramQuery.includes(term),
    );

  const quantBadge: { text: string; tone: 'accent' | 'ok' | 'neutral' } | undefined = isMuse
    ? undefined
    : effectivePrecisionMode === 'int8_speed'
      ? { text: '极速 INT8', tone: 'ok' }
      : effectivePrecisionMode === 'custom'
        ? { text: '自定义精度', tone: 'accent' }
        : undefined;

  const quantSummaryText = isMuse
    ? '滑动窗口分块锁定 2048 tokens'
    : effectivePrecisionMode === 'int8_speed'
      ? isQwen38
        ? '稠密 int8-group128 · 输出头 w8a16 · 通信 int8'
        : '全量极速 INT8（稠密/HC/通信/索引联动）'
      : effectivePrecisionMode === 'fp16_quality'
        ? '原生无损（极速 INT8 关闭）'
        : `稠密 ${draft.dense_quant} · 输出头 ${draft.lm_head_quant} · 通信 ${draft.prefill_ar_dtype || 'fp16'}`;

  const sections: Array<{
    id: SectionId;
    testId: string;
    title: string;
    modCount: number;
    itemCount: number;
    forceVisibleInSearch?: boolean;
    summaryText?: string;
    badge?: { text: string; tone: 'accent' | 'ok' | 'neutral' };
    hasWarning?: boolean;
    renderBody: () => React.ReactNode;
  }> = [
    {
      id: 'basic',
      testId: 'rt-section-basic',
      title: '基础配置',
      modCount: countModifiedForKeys(SECTION_BASIC_KEYS),
      itemCount: basicParams.length,
      summaryText: `${ARCH_SHORT_LABELS[draft.arch] || draft.arch} · ${draft.quant.toUpperCase()} · ${
        draft.max_model_len > 0 ? `${Math.round(draft.max_model_len / 1024)}k` : '自动上下文'
      } · 并发 ${draft.max_num_seqs}${isQwen4 ? ` · Top-${draft.moe_top_k ?? 8}` : ''}`,
      renderBody: () => <div className="rt-field-grid">{basicParams.map(renderField)}</div>,
    },
    {
      id: 'parallel',
      testId: 'rt-section-parallel',
      title: '并行与多卡',
      modCount: countModifiedForKeys(SECTION_PARALLEL_KEYS),
      itemCount: parallelParams.length,
      summaryText: `TP${draft.tp}${draft.dp > 1 ? ` × DP${draft.dp}` : ''}${
        isQwen4 ? ` · EP${draft.ep}` : ''
      }${draft.dcp > 1 ? ` · DCP${draft.dcp}` : ''} · 共 ${draft.tp * draft.dp} 卡`,
      renderBody: () => <div className="rt-field-grid">{parallelParams.map(renderField)}</div>,
    },
    {
      id: 'quant',
      testId: 'rt-section-quant',
      title: '量化与精度',
      modCount: countModifiedForKeys(['precision_mode', ...SECTION_QUANT_KEYS]),
      itemCount: quantParams.length,
      forceVisibleInSearch: precisionBarMatchesSearch,
      hasWarning: Boolean(
        precisionWarning || getFieldWarning('dense_quant', resolveRes?.resolved?.dense_quant),
      ),
      summaryText: quantSummaryText,
      badge: quantBadge,
      renderBody: () => (
        <>
          {isMuse ? (
            <div
              className="rt-precision-bar rt-precision-locked"
              data-testid="rt-precision-locked"
              data-precision-locked="true"
              data-precision-mode="fp16_quality"
            >
              <Lock size={13} />
              <span>Muse-Glimmer 全层原生 NVFP4，已锁定原生模式（无需 INT8 量化）</span>
            </div>
          ) : (
            <div
              className={`rt-precision-bar rt-sm75-rec-bar is-${effectivePrecisionMode}${
                precisionWarning
                  ? ' is-warn'
                  : effectivePrecisionMode === 'int8_speed'
                    ? ' is-active'
                    : ''
              }`}
              data-testid="rt-precision-bar"
              data-precision-mode={effectivePrecisionMode}
            >
              <div className="rt-precision-main">
                <div className="rt-precision-status rt-sm75-rec-text" data-testid="rt-precision-reason">
                  {precisionWarning ? (
                    <AlertTriangle size={14} className="rt-precision-icon is-warn" />
                  ) : effectivePrecisionMode === 'int8_speed' ? (
                    <Zap size={14} className="rt-precision-icon is-speed" />
                  ) : effectivePrecisionMode === 'fp16_quality' ? (
                    <Sparkles size={14} className="rt-precision-icon is-quality" />
                  ) : (
                    <Sliders size={14} className="rt-precision-icon is-custom" />
                  )}
                  <span>{precisionReasonText}</span>
                </div>

                <div className="rt-precision-actions">
                  {effectivePrecisionMode === 'custom' && (
                    <>
                      <span
                        className="rt-val-chip is-accent rt-precision-custom-chip"
                        data-testid="rt-precision-custom-chip"
                        title={`当前为手动组合：稠密层 ${draft.dense_quant} · 输出头 ${draft.lm_head_quant}`}
                      >
                        自定义
                      </span>
                      <button
                        type="button"
                        className="rt-precision-btn"
                        data-testid="rt-precision-btn-fp16_quality"
                        data-precision-mode="fp16_quality"
                        title="重置为默认原生无损模式（关闭极速 INT8）"
                        onClick={() => applyPrecisionMode('fp16_quality')}
                      >
                        <span>恢复原生默认</span>
                      </button>
                    </>
                  )}
                  <div
                    className="rt-precision-seg"
                    role="group"
                    aria-label="极速 INT8 加速开关"
                    data-testid="rt-precision-seg"
                  >
                    <button
                      type="button"
                      className={`rt-precision-btn speed${
                        effectivePrecisionMode === 'int8_speed' ? ' active' : ''
                      }`}
                      data-testid="rt-precision-btn-int8_speed"
                      data-precision-mode="int8_speed"
                      aria-pressed={effectivePrecisionMode === 'int8_speed'}
                      title="默认关闭（保持模型原生无损精度）；点击开启 SM75 Turing 极速 INT8（dense=int8-group128, lm_head=w8a16, prefill_ar=int8），再次点击关闭并恢复原生默认"
                      onClick={() =>
                        applyPrecisionMode(
                          effectivePrecisionMode === 'int8_speed' ? 'fp16_quality' : 'int8_speed',
                        )
                      }
                    >
                      <Zap size={12} aria-hidden="true" />
                      <span>
                        {effectivePrecisionMode === 'int8_speed' ? '极速 INT8 · 开' : '极速 INT8'}
                      </span>
                    </button>
                  </div>
                </div>
              </div>

              {precisionWarning && (
                <div className="rt-precision-warn" data-testid="rt-precision-warn" role="status">
                  <AlertTriangle size={13} style={{ flexShrink: 0 }} />
                  <span>{precisionWarning}</span>
                </div>
              )}
            </div>
          )}
          {quantParams.length > 0 && (
            <div className="rt-field-grid">{quantParams.map(renderField)}</div>
          )}
        </>
      ),
    },
    {
      id: 'cache',
      testId: 'rt-section-cache',
      title: '显存与多级缓存',
      modCount: countModifiedForKeys([...SECTION_CACHE_KV_KEYS, ...SECTION_CACHE_PACK_KEYS]),
      itemCount: cacheKvParams.length + cachePackParams.length,
      summaryText: `KV ${draft.kv_cache_dtype.toUpperCase()} · L2 ${
        draft.kv_offload_mode === 'auto'
          ? '自动'
          : draft.kv_offload_mode === 'off' || draft.kv_cpu_offload_gb <= 0
            ? '关'
            : `${fmtCleanNum(draft.kv_cpu_offload_gb)}G`
      } · L3 SSD ${ssdEnabled ? `${draft.ssd_cache_max_gb}G` : '关'}`,
      badge: ssdEnabled ? { text: 'SSD L3 开', tone: 'ok' } : undefined,
      renderBody: () => (
        <>
          {cacheKvParams.length > 0 && (
            <div className="rt-subgroup">
              <div className="rt-subgroup-head">
                <span className="rt-subgroup-title">L1 显存 / L2 主机内存 / L3 NVMe SSD 前缀缓存</span>
              </div>
              <div className="rt-field-grid">{cacheKvParams.map(renderField)}</div>
            </div>
          )}
          {cachePackParams.length > 0 && (
            <div className="rt-subgroup">
              <div className="rt-subgroup-head">
                <span className="rt-subgroup-title">预重排权重快速加载缓存</span>
              </div>
              <div className="rt-field-grid">{cachePackParams.map(renderField)}</div>
            </div>
          )}
        </>
      ),
    },
    {
      id: 'multimodal',
      testId: 'rt-section-multimodal',
      title: '多模态（图像与视频）',
      modCount: countModifiedForKeys(SECTION_MULTIMODAL_KEYS),
      itemCount: multimodalParams.length,
      summaryText:
        draft.vision_mode === 'off'
          ? '纯文本模式（视觉已关闭）'
          : `${draft.vision_mode === 'resident' ? '常驻显存' : '按需加载'} · ${
              draft.max_images_per_prompt
            } 图${!isMuse && draft.max_videos_per_prompt > 0 ? ` · ${draft.max_videos_per_prompt} 视频` : ''}`,
      renderBody: () => <div className="rt-field-grid">{multimodalParams.map(renderField)}</div>,
    },
    {
      id: 'spec',
      testId: 'rt-section-spec',
      title: '投机解码',
      modCount: countModifiedForKeys(SECTION_SPEC_KEYS),
      itemCount: specParams.length,
      summaryText: draft.spec_method === 'off' ? '已关闭' : undefined,
      badge:
        draft.spec_method !== 'off'
          ? {
              text: `${SPEC_SHORT_LABELS[draft.spec_method] || draft.spec_method} · ${
                draft.num_speculative_tokens
              } 步`,
              tone: 'accent',
            }
          : undefined,
      renderBody: () => <div className="rt-field-grid">{specParams.map(renderField)}</div>,
    },
    {
      id: 'advanced',
      testId: 'rt-section-advanced',
      title: '底层内核与通信高级项',
      modCount: countModifiedForKeys([
        ...ADVANCED_SUBGROUPS.flatMap((g) => g.keys),
        ...uncategorizedParams.map((p) => p.key),
      ]),
      itemCount: advTotalCount,
      summaryText: '通常保持自动即可 · 仅排障与极限调优使用',
      renderBody: () => (
        <>
          <div className="rt-adv-banner">
            <span>通常保持自动即可 · 仅排障与极限调优使用（所有未改动项均由引擎按硬件拓扑自动寻优）</span>
          </div>
          {advSubgroupsResolved.map((group) => (
            <div className="rt-subgroup" key={group.id}>
              <div className="rt-subgroup-head">
                <span className="rt-subgroup-title">{group.title}</span>
                <span className="rt-sec-count">{group.params.length} 项</span>
              </div>
              <div className="rt-field-grid">{group.params.map(renderField)}</div>
            </div>
          ))}
          {extraUncategorizedVisible.length > 0 && (
            <div className="rt-subgroup">
              <div className="rt-subgroup-head">
                <span className="rt-subgroup-title">扩展运行项</span>
                <span className="rt-sec-count">{extraUncategorizedVisible.length} 项</span>
              </div>
              <div className="rt-field-grid">{extraUncategorizedVisible.map(renderField)}</div>
            </div>
          )}
        </>
      ),
    },
  ];

  return (
    <div className="slide-drawer-backdrop" onClick={onClose}>
      <div
        className="slide-drawer xl rt-drawer-b8"
        data-testid="rt-param-drawer"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="slide-drawer-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
            <strong style={{ fontSize: 'var(--text-md)' }} className="ellipsis">
              调参 · {profile.name}
            </strong>
            <span className="chip mono">{ARCH_SHORT_LABELS[draft.arch] || draft.arch}</span>
            {schema && (
              <span className="chip muted tnum">
                {schema.hardware.gpuCount} GPU · {schema.hardware.vramTier.toUpperCase()}
              </span>
            )}
            {resolving && <span className="chip chip-accent">实时解析中…</span>}
          </div>
          <button type="button" className="btn btn-ghost btn-icon" onClick={onClose} aria-label="关闭">
            <X size={16} />
          </button>
        </div>

        {/* Hardware / Multi-TP Preset Bar */}
        <div
          className="preset-bar"
          data-testid="rt-preset-bar"
          style={{ flexWrap: 'wrap', overflowX: 'visible', rowGap: 6 }}
        >
          {PRESET_PILLS.map((pill) => (
            <button
              key={pill.id}
              type="button"
              className={`preset-chip${activePresetId === pill.id ? ' active' : ''}`}
              disabled={!schema}
              onClick={() => applyPreset(pill)}
            >
              {pill.label}
            </button>
          ))}
        </div>

        {/* Lightweight Top Parameter Search Input */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            padding: '8px 20px',
            borderBottom: '1px solid var(--border-hairline)',
            background: 'var(--bg-surface)',
            flexShrink: 0,
          }}
        >
          <div style={{ position: 'relative', flex: 1 }}>
            <Search
              size={14}
              style={{
                position: 'absolute',
                left: 10,
                top: '50%',
                transform: 'translateY(-50%)',
                color: 'var(--text-muted)',
                pointerEvents: 'none',
              }}
            />
            <input
              type="search"
              className="input"
              style={{ width: '100%', paddingLeft: 32, height: 32 }}
              placeholder="搜索参数名称、中文说明或 CLI 标识（如 SSD、Top-K、FP8、环形、量化、--moe-top-k）"
              value={paramSearch}
              onChange={(e) => setParamSearch(e.target.value)}
            />
          </div>
          {isSearching && (
            <button type="button" className="btn btn-xs" onClick={() => setParamSearch('')}>
              清空
            </button>
          )}
        </div>

        {/* Scrollable Body */}
        <div className="slide-drawer-body">
          {/* Live Capacity Estimate Strip */}
          {cap && (
            <div className="kpi-strip" data-testid="rt-capacity-strip">
              <div className="kpi-cell" style={{ padding: '10px 16px' }}>
                <div className="kpi-label">KV 容量预算</div>
                <div className="kpi-val" style={{ fontSize: 'var(--text-lg)' }}>
                  {cap.kvBudgetMiB ? `${(cap.kvBudgetMiB / 1024).toFixed(1)} GiB` : '—'}
                </div>
                <div className="kpi-sub">
                  权重 {cap.weightsMiB ? `${(cap.weightsMiB / 1024).toFixed(1)} GiB` : '—'}
                </div>
              </div>
              <div className="kpi-cell" style={{ padding: '10px 16px' }}>
                <div className="kpi-label">KV 池总量</div>
                <div className="kpi-val" style={{ fontSize: 'var(--text-lg)' }}>
                  {cap.kvPoolTokensTotal ? `${Math.round(cap.kvPoolTokensTotal / 1024).toLocaleString()}k` : '—'}
                </div>
                <div className="kpi-sub">
                  CPU 卸载 {cap.cpuOffloadGiB ?? draft.kv_cpu_offload_gb} GiB
                </div>
              </div>
              <div className="kpi-cell" style={{ padding: '10px 16px' }}>
                <div className="kpi-label">预计最大上下文</div>
                <div className="kpi-val" style={{ fontSize: 'var(--text-lg)' }}>
                  {cap.maxSafeCtxTokens ? cap.maxSafeCtxTokens.toLocaleString() : '—'}
                </div>
                <div className="kpi-sub">
                  预填充工作区 {cap.prefillWsMiB ? `${cap.prefillWsMiB} MiB` : '自动'}
                </div>
              </div>
              <div className="kpi-cell" style={{ padding: '10px 16px' }}>
                <div className="kpi-label">预估并发能力</div>
                <div className="kpi-val" style={{ fontSize: 'var(--text-lg)' }}>
                  {cap.estimatedConcurrency ? `×${cap.estimatedConcurrency}` : '—'}
                </div>
                <div className="kpi-sub">
                  {resolveRes?.validationErrors?.length ? '存在配置冲突' : '适配当前拓扑'}
                </div>
              </div>
            </div>
          )}

          {/* Validation Errors / Warnings / Debug Overrides */}
          {resolveRes &&
            ((resolveRes.validationErrors?.length || 0) > 0 ||
              (resolveRes.validationWarnings?.length || 0) > 0 ||
              (resolveRes.activeDebugOverrides?.length || 0) > 0) && (
              <div
                className="flat-section"
                style={{ padding: '10px 20px', display: 'flex', flexDirection: 'column', gap: 6 }}
              >
                {resolveRes.validationErrors?.map((err, i) => (
                  <div
                    key={`err-${i}`}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 7,
                      padding: '7px 10px',
                      borderRadius: 'var(--r-sm)',
                      background: 'var(--danger-soft)',
                      border: '1px solid var(--danger-border)',
                      color: 'var(--danger)',
                      fontSize: 'var(--text-xs)',
                    }}
                  >
                    <AlertTriangle size={14} style={{ flexShrink: 0 }} />
                    <span>{err}</span>
                  </div>
                ))}
                {resolveRes.validationWarnings?.map((warn, i) => (
                  <div
                    key={`warn-${i}`}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 7,
                      padding: '7px 10px',
                      borderRadius: 'var(--r-sm)',
                      background: 'var(--warn-soft)',
                      border: '1px solid var(--warn-border)',
                      color: 'var(--warn)',
                      fontSize: 'var(--text-xs)',
                    }}
                  >
                    <AlertTriangle size={14} style={{ flexShrink: 0 }} />
                    <span>{warn}</span>
                  </div>
                ))}
                {resolveRes.activeDebugOverrides && resolveRes.activeDebugOverrides.length > 0 && (
                  <div
                    style={{
                      padding: '7px 10px',
                      borderRadius: 'var(--r-sm)',
                      background: 'var(--warn-soft)',
                      border: '1px solid var(--warn-border)',
                      color: 'var(--warn)',
                      fontSize: 'var(--text-xs)',
                    }}
                  >
                    检测到宿主机非默认调试环境变量：
                    {resolveRes.activeDebugOverrides.map((d) => `${d.name}=${d.value}`).join(', ')}
                  </div>
                )}
              </div>
            )}

          {/* Profile ID & Display Name (aligned on the exact same 2-column .rt-field-grid) */}
          {!isSearching && (
            <div className="flat-section" style={{ padding: '14px 20px' }}>
              <div className="rt-field-grid">
                <div className="rt-field">
                  <div className="rt-field-head">
                    <div className="rt-field-title">
                      <span className="rt-field-label">配置模板 ID</span>
                      {profile.isBuiltin && <Lock size={12} className="rt-field-lock" />}
                    </div>
                    <div className="rt-field-meta">
                      {profile.isBuiltin && (
                        <span className="rt-val-chip is-muted">内置预设</span>
                      )}
                    </div>
                  </div>
                  <div className="rt-field-control">
                    <input
                      type="text"
                      autoComplete="off"
                      className="input mono"
                      value={profileId}
                      disabled={profile.isBuiltin}
                      onChange={(e) => setProfileId(e.target.value)}
                    />
                  </div>
                  <div className="rt-field-sub">
                    {profile.isBuiltin
                      ? '内置预设 ID 固定，如需另存请先在卡片上点击复制'
                      : '唯一模板标识（支持字母、数字与连字符）'}
                  </div>
                </div>

                <div className="rt-field">
                  <div className="rt-field-head">
                    <div className="rt-field-title">
                      <span className="rt-field-label">显示名称</span>
                    </div>
                    <div className="rt-field-meta" />
                  </div>
                  <div className="rt-field-control">
                    <input
                      type="text"
                      autoComplete="off"
                      className="input"
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                    />
                  </div>
                  <div className="rt-field-sub">展示在运行配置卡片、对话模型选择器与监控顶栏的名称</div>
                </div>
              </div>
            </div>
          )}

          {/* 7 Functional Collapsible Sections */}
          {loadingSchema && !schema ? (
            <div className="empty-state">正在读取引擎参数配置…</div>
          ) : (
            sections.map((sec) => {
              if (sec.itemCount === 0 && !sec.forceVisibleInSearch) return null;
              const expanded = isSearching ? true : Boolean(sectionOpen[sec.id]);
              return (
                <div
                  className={`rt-sec${sec.id === 'advanced' ? ' is-advanced' : ''}`}
                  key={sec.id}
                  data-testid={sec.testId}
                >
                  <button
                    type="button"
                    className="rt-sec-head"
                    aria-expanded={expanded}
                    onClick={() => {
                      if (isSearching) return;
                      setSectionOpen((prev) => ({ ...prev, [sec.id]: !prev[sec.id] }));
                    }}
                  >
                    <span className="rt-sec-head-left">
                      <span className="rt-sec-chevron">
                        {expanded ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
                      </span>
                      <span className="rt-sec-title">{sec.title}</span>
                      {sec.modCount > 0 && (
                        <span className="rt-sec-mod">已调整 {sec.modCount} 项</span>
                      )}
                      {sec.hasWarning && (
                        <span className="rt-sec-warn-dot">
                          <AlertTriangle size={11} />
                          显存提醒
                        </span>
                      )}
                    </span>

                    <span className="rt-sec-head-right">
                      {sec.badge && (
                        <span
                          className={`rt-sec-badge${
                            sec.badge.tone === 'accent'
                              ? ' is-accent'
                              : sec.badge.tone === 'ok'
                                ? ' is-ok'
                                : ''
                          }`}
                        >
                          {sec.badge.text}
                        </span>
                      )}
                      {sec.summaryText && (
                        <span className="rt-sec-summary" title={sec.summaryText}>
                          {sec.summaryText}
                        </span>
                      )}
                      <span className="rt-sec-count">{sec.itemCount} 项</span>
                    </span>
                  </button>

                  {expanded && <div className="rt-sec-body">{sec.renderBody()}</div>}
                </div>
              );
            })
          )}

          {isSearching && sections.every((s) => s.itemCount === 0 && !s.forceVisibleInSearch) && (
            <div className="empty-state" style={{ padding: '36px 20px' }}>
              未找到匹配「{paramSearch.trim()}」的参数项。
            </div>
          )}

          {/* Live vs Baseline Diff Panel */}
          {diffRows.length > 0 && (
            <div className="flat-section" data-testid="rt-diff-panel">
              <div className="flat-section-title">
                与当前{baselineProfile?.id === profile.id ? '已保存' : '运行中'}配置的差异（{diffRows.length} 项）
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {diffRows.map((d) => (
                  <div key={d.key} className="diff-row changed">
                    <span style={{ fontWeight: 600 }} title={d.key}>
                      {paramLabelMap.get(d.key) || d.key}
                    </span>
                    <span className="muted ellipsis">{d.from}</span>
                    <ArrowRight size={13} style={{ color: 'var(--accent-text)' }} />
                    <span style={{ color: 'var(--accent-text)', fontWeight: 600 }} className="ellipsis">
                      {d.to}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Collapsible Reproducible Pure-CLI Preview Bar (collapsed by default to 38px) */}
        <div
          style={{
            borderTop: '1px solid var(--border-hairline)',
            background: 'var(--bg-code)',
            padding: cliExpanded ? '8px 20px 10px' : '0 20px',
            minHeight: 38,
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'center',
            gap: cliExpanded ? 8 : 0,
            flexShrink: 0,
          }}
        >
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 8,
              height: 38,
              flexWrap: 'wrap',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
              <Terminal size={14} style={{ color: 'var(--accent-text)', flexShrink: 0 }} />
              <span
                style={{
                  fontSize: 'var(--text-xs)',
                  fontWeight: 600,
                  color: 'var(--text-secondary)',
                  whiteSpace: 'nowrap',
                }}
              >
                CLI 预览 · 共 {cliArgCount} 项参数
              </span>
              <button
                type="button"
                className="btn btn-ghost btn-xs"
                style={{ height: 24, padding: '0 6px' }}
                onClick={() => setCliExpanded((v) => !v)}
              >
                {cliExpanded ? <ChevronDown size={13} /> : <ChevronUp size={13} />}
                <span>{cliExpanded ? '收起' : '展开'}</span>
              </button>
              <div className="seg-tabs">
                <button
                  type="button"
                  className={`seg-tab${cliMode === 'minimal' ? ' active' : ''}`}
                  style={{ height: 22, padding: '0 7px' }}
                  onClick={() => setCliMode('minimal')}
                >
                  精简
                </button>
                <button
                  type="button"
                  className={`seg-tab${cliMode === 'full' ? ' active' : ''}`}
                  style={{ height: 22, padding: '0 7px' }}
                  onClick={() => setCliMode('full')}
                >
                  全量
                </button>
              </div>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <button
                type="button"
                className="btn btn-xs"
                disabled={!cliText}
                onClick={() => void handleCopyCli()}
              >
                {cliCopied ? <Check size={12} style={{ color: 'var(--ok)' }} /> : <Copy size={12} />}
                <span>{cliCopied ? '已复制' : '复制 CLI'}</span>
              </button>
              <button type="button" className="btn btn-xs" onClick={handleExportConfigJson}>
                <Download size={12} />
                导出 JSON
              </button>
            </div>
          </div>
          {cliExpanded && (
            <div
              data-testid="rt-cli-preview"
              className="mono"
              style={{
                fontSize: 'var(--text-xs)',
                lineHeight: 1.5,
                color: 'var(--text-secondary)',
                whiteSpace: 'pre-wrap',
                wordBreak: 'break-all',
                maxHeight: 120,
                overflowY: 'auto',
              }}
            >
              {cliText ||
                (resolving
                  ? '正在解析实时 CLI 参数…'
                  : '等待后端 /console-api/profiles/resolve 返回纯 CLI 复现命令')}
            </div>
          )}
        </div>

        {/* Footer Actions */}
        <div className="slide-drawer-footer">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <button type="button" className="btn" onClick={onClose}>
              取消
            </button>
            <button type="button" className="btn" disabled={validating} onClick={() => void handleValidate()}>
              <CheckCircle2 size={14} />
              {validating ? '校验中…' : '校验'}
            </button>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="btn" disabled={saving} onClick={() => void handleSave(false)}>
              保存
            </button>
            <button
              type="button"
              className="btn btn-primary"
              data-testid="rt-save-start-btn"
              disabled={saving}
              onClick={() => void handleSave(true)}
            >
              {saving ? '处理中…' : '保存并启动'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

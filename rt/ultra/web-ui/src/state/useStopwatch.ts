import { useEffect, useState } from 'react';

const LOADING_PHASES = new Set([
  'stopping_old',
  'draining_vram',
  'spawning',
  'starting',
  'ple_ram',
  'weights',
  'h2d_quant',
  'kv_alloc',
  'cudagraph_warmup',
  'vision_load',
  'waiting_http',
]);

export function isTransitionActive(phase: string | undefined, hasTransition: boolean): boolean {
  if (hasTransition) return true;
  if (!phase) return false;
  return LOADING_PHASES.has(phase);
}

/** Smooth 100ms client stopwatch adjusted by serverNowMs clock skew (C-501). */
export function useStopwatch(
  active: boolean,
  startedAtMs: number | null | undefined,
  serverOffsetMs: number,
): number {
  const [elapsedMs, setElapsedMs] = useState(0);

  useEffect(() => {
    if (!active || !startedAtMs) {
      setElapsedMs(0);
      return;
    }
    const tick = () => {
      const serverNow = Date.now() + serverOffsetMs;
      setElapsedMs(Math.max(0, serverNow - startedAtMs));
    };
    tick();
    const timer = window.setInterval(tick, 100);
    return () => window.clearInterval(timer);
  }, [active, startedAtMs, serverOffsetMs]);

  return elapsedMs;
}

export function formatSeconds(ms: number): string {
  return `${(ms / 1000).toFixed(1)}s`;
}

export function stageLabel(stage: string | undefined | null): string {
  switch (stage) {
    case 'stopping_old':
      return '停止旧模型';
    case 'draining_vram':
      return '释放显存';
    case 'spawning':
      return '拉起进程';
    case 'starting':
      return '启动中';
    case 'ple_ram':
      return 'PLE 预载';
    case 'weights':
    case 'pack':
    case 'safetensors':
      return '加载模型权重';
    case 'h2d_quant':
      return 'H2D 量化';
    case 'kv_alloc':
      return 'KV 分配';
    case 'cudagraph_warmup':
      return 'CUDA Graph 预热';
    case 'vision_load':
      return '视觉编码';
    case 'waiting_http':
      return '健康探针就绪';
    case 'ready':
      return '已就绪';
    case 'failed':
      return '启动失败';
    case 'stopped':
    default:
      return '未运行';
  }
}

export function loadSourceLabel(src: string | undefined | null): string {
  switch (src) {
    case 'pack':
    case 'pack_v2':
    case 'sm75pack':
    case 'hot_pack':
      return '快速加载';
    case 'safetensors':
    case 'cold':
    case 'cold_safetensors':
      return '完整加载';
    default:
      return '常规加载';
  }
}

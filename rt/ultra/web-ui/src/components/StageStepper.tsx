import React from 'react';
import { Check } from 'lucide-react';
import type { TransitionState } from '../api/types';

const PIPELINE: Array<{ key: string; label: string; aliases?: string[] }> = [
  { key: 'stopping_old', label: '停旧', aliases: ['draining_vram'] },
  { key: 'ple_ram', label: 'PLE' },
  { key: 'weights', label: '权重', aliases: ['pack', 'safetensors', 'h2d_quant', 'spawning'] },
  { key: 'kv_alloc', label: 'KV 分配' },
  { key: 'cudagraph_warmup', label: 'Graph 预热' },
  { key: 'vision_load', label: '视觉' },
  { key: 'waiting_http', label: '就绪探针' },
];

export const StageStepper: React.FC<{ transition: TransitionState | null; phase: string }> = ({
  transition,
  phase,
}) => {
  const activeKey = transition?.currentStage || phase;
  const doneMap = transition?.completedStages || {};

  const activeIdx = PIPELINE.findIndex(
    (s) => s.key === activeKey || s.aliases?.includes(activeKey),
  );

  return (
    <div className="stage-stepper tnum" data-testid="load-stage-stepper">
      {PIPELINE.map((step, idx) => {
        const doneMs =
          doneMap[step.key] ??
          step.aliases?.map((a) => doneMap[a]).find((v) => typeof v === 'number');
        const isDone = (typeof doneMs === 'number' && doneMs >= 0) || (activeIdx > idx && activeIdx !== -1);
        const isActive = !isDone && (step.key === activeKey || step.aliases?.includes(activeKey));

        return (
          <span
            key={step.key}
            className={`stage-step${isDone ? ' done' : ''}${isActive ? ' active' : ''}`}
          >
            {isDone && <Check size={11} />}
            <span>{step.label}</span>
            {typeof doneMs === 'number' && doneMs > 0 && (
              <span className="mono" style={{ opacity: 0.85 }}>
                {doneMs >= 1000 ? `${(doneMs / 1000).toFixed(1)}s` : `${Math.round(doneMs)}ms`}
              </span>
            )}
          </span>
        );
      })}
    </div>
  );
};

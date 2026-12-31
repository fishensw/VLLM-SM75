import type { BenchLocalThinkingCapabilities } from '../api/types';

export type CanonicalThinkingTier = 'off' | 'low' | 'medium' | 'high' | 'xhigh';
export type NonOffThinkingTier = Exclude<CanonicalThinkingTier, 'off'>;

export const THINKING_TIER_ORDER: readonly CanonicalThinkingTier[] = [
  'off',
  'low',
  'medium',
  'high',
  'xhigh',
] as const;

export const THINKING_EFFORT_ASC_ORDER: readonly NonOffThinkingTier[] = [
  'low',
  'medium',
  'high',
  'xhigh',
] as const;

export const THINKING_EFFORT_DESC_ORDER: readonly NonOffThinkingTier[] = [
  'xhigh',
  'high',
  'medium',
  'low',
] as const;

export const THINKING_TIER_LABELS: Readonly<Record<CanonicalThinkingTier, string>> = {
  off: '关闭',
  low: '低',
  medium: '中',
  high: '高',
  xhigh: '极高',
};

export function isCanonicalThinkingTier(value: unknown): value is CanonicalThinkingTier {
  return (
    value === 'off' ||
    value === 'low' ||
    value === 'medium' ||
    value === 'high' ||
    value === 'xhigh'
  );
}

/**
 * Render canonical Chinese thinking tier label without mixed English `(off)` or legacy phrasing.
 * Examples:
 * - `formatThinkingTierLabel('off')` -> `'关闭'`
 * - `formatThinkingTierLabel('high', 'high')` -> `'高 · 推荐'`
 * - `formatThinkingTierLabel('high', 'high', '思考：')` -> `'思考：高 · 推荐'`
 */
export function formatThinkingTierLabel(
  level: CanonicalThinkingTier | string,
  recommendedLevel?: CanonicalThinkingTier | string | null,
  prefix = '',
): string {
  const base = isCanonicalThinkingTier(level) ? THINKING_TIER_LABELS[level] : String(level);
  const withRec =
    Boolean(recommendedLevel) && level === recommendedLevel ? `${base} · 推荐` : base;
  return prefix ? `${prefix}${withRec}` : withRec;
}

/**
 * Pick the highest supported thinking effort for the active model capabilities:
 * highest from `['xhigh', 'high', 'medium', 'low']` in `capabilities.effort`,
 * else `'high'` when `capabilities.budget` is true, else `'default'`.
 */
export function getMaxSupportedEffort(
  capabilities?: Pick<BenchLocalThinkingCapabilities, 'toggle' | 'budget' | 'effort'> | null,
): NonOffThinkingTier | 'default' {
  if (!capabilities || capabilities.toggle === false) {
    return 'default';
  }
  const efforts = Array.isArray(capabilities.effort) ? capabilities.effort : [];
  for (const tier of THINKING_EFFORT_DESC_ORDER) {
    if (efforts.includes(tier)) {
      return tier;
    }
  }
  if (capabilities.budget) {
    return 'high';
  }
  return 'default';
}

/**
 * List supported non-off thinking effort tiers in ascending order (`low -> medium -> high -> xhigh`)
 * strictly filtered to model capabilities (e.g. Qwen4 -> `['low', 'high', 'xhigh']`, never `medium`;
 * Qwen3.8 / budget models -> `['low', 'medium', 'high']`).
 */
export function getSupportedBenchEfforts(
  capabilities?: Pick<BenchLocalThinkingCapabilities, 'toggle' | 'budget' | 'effort'> | null,
): NonOffThinkingTier[] {
  if (!capabilities) {
    return [...THINKING_EFFORT_ASC_ORDER];
  }
  if (capabilities.toggle === false) {
    return [];
  }
  const efforts = Array.isArray(capabilities.effort) ? capabilities.effort : [];
  const matched = THINKING_EFFORT_ASC_ORDER.filter((tier) => efforts.includes(tier));
  if (matched.length > 0) {
    return matched;
  }
  if (capabilities.budget) {
    return ['low', 'medium', 'high'];
  }
  return [];
}

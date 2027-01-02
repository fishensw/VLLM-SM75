"""Numerical parity diagnostics and paired statistical tests."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def sequence_sha256(tokens: Sequence[Any]) -> str:
    """Compute a stable SHA256 digest for a token sequence."""
    payload = ",".join(str(tok) for tok in tokens).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def first_divergence_token(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> Optional[int]:
    """Return the first index where two token sequences differ, or None if equal."""
    limit = min(len(seq_a), len(seq_b))
    for idx in range(limit):
        if seq_a[idx] != seq_b[idx]:
            return idx
    if len(seq_a) != len(seq_b):
        return limit
    return None


def top1_agreement_rate(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> float:
    """Return exact position-wise agreement rate over the overlapping prefix."""
    if not seq_a and not seq_b:
        return 1.0
    limit = min(len(seq_a), len(seq_b))
    if limit == 0:
        return 0.0
    matches = sum(1 for idx in range(limit) if seq_a[idx] == seq_b[idx])
    return matches / max(len(seq_a), len(seq_b))


def top1_top2_margin(step_logprobs: Mapping[Any, float]) -> Optional[float]:
    """Return top1 - top2 logprob margin for a single step, or None if <2 entries."""
    if len(step_logprobs) < 2:
        return None
    top_two = sorted(step_logprobs.values(), reverse=True)[:2]
    return top_two[0] - top_two[1]


def shared_topk_logprob_diffs(
    logprobs_a: Sequence[Mapping[Any, float]],
    logprobs_b: Sequence[Mapping[Any, float]],
) -> List[float]:
    """Compute absolute logprob diffs strictly over candidates present in both top-k dicts.

    Missing candidates are never imputed as zero probability.
    """
    diffs: List[float] = []
    limit = min(len(logprobs_a), len(logprobs_b))
    for idx in range(limit):
        step_a = logprobs_a[idx]
        step_b = logprobs_b[idx]
        shared_keys = step_a.keys() & step_b.keys()
        for key in shared_keys:
            diffs.append(abs(float(step_a[key]) - float(step_b[key])))
    return diffs


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute quantile of empty sequence")
    if q <= 0.0:
        return sorted_vals[0]
    if q >= 1.0:
        return sorted_vals[-1]
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    weight = pos - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


def diff_quantiles(
    diffs: Sequence[float],
    quantiles: Sequence[float] = (0.5, 0.9, 0.95, 0.99),
) -> Dict[str, Optional[float]]:
    """Summarize absolute differences with count, mean, max, and requested quantiles."""
    if not diffs:
        result: Dict[str, Optional[float]] = {
            "count": 0,
            "mean": None,
            "max": None,
        }
        for q in quantiles:
            result[f"p{int(round(q * 100))}"] = None
        return result

    ordered = sorted(float(x) for x in diffs)
    result = {
        "count": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "max": ordered[-1],
    }
    for q in quantiles:
        result[f"p{int(round(q * 100))}"] = _quantile(ordered, q)
    return result


def compare_token_runs(
    tokens_a: Sequence[Any],
    tokens_b: Sequence[Any],
    logprobs_a: Optional[Sequence[Mapping[Any, float]]] = None,
    logprobs_b: Optional[Sequence[Mapping[Any, float]]] = None,
) -> Dict[str, Any]:
    """Compare two greedy token trajectories and optional top-k logprob sequences."""
    div_idx = first_divergence_token(tokens_a, tokens_b)
    margin_before_div_a: Optional[float] = None
    margin_before_div_b: Optional[float] = None
    lp_summary: Optional[Dict[str, Optional[float]]] = None

    if logprobs_a is not None and logprobs_b is not None:
        diffs = shared_topk_logprob_diffs(logprobs_a, logprobs_b)
        lp_summary = diff_quantiles(diffs)
        if div_idx is not None:
            if div_idx < len(logprobs_a):
                margin_before_div_a = top1_top2_margin(logprobs_a[div_idx])
            if div_idx < len(logprobs_b):
                margin_before_div_b = top1_top2_margin(logprobs_b[div_idx])

    return {
        "exact_match": div_idx is None,
        "first_divergence_token": div_idx,
        "top1_agreement_rate": top1_agreement_rate(tokens_a, tokens_b),
        "len_a": len(tokens_a),
        "len_b": len(tokens_b),
        "sequence_sha256_a": sequence_sha256(tokens_a),
        "sequence_sha256_b": sequence_sha256(tokens_b),
        "margin_at_divergence_a": margin_before_div_a,
        "margin_at_divergence_b": margin_before_div_b,
        "shared_topk_logprob_diff": lp_summary,
    }


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
    non_inferiority_margin: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute a deterministic paired bootstrap confidence interval for mean(b - a)."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length")
    n = len(scores_a)
    if n == 0:
        raise ValueError("Cannot bootstrap empty score sequences")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must be strictly between 0 and 1")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")

    diffs = [float(b) - float(a) for a, b in zip(scores_a, scores_b)]
    observed_diff = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()

    alpha = 1.0 - ci
    ci_low = _quantile(boot_means, alpha / 2.0)
    ci_high = _quantile(boot_means, 1.0 - alpha / 2.0)

    non_inferiority: Optional[str] = None
    if non_inferiority_margin is not None:
        margin = abs(float(non_inferiority_margin))
        if ci_low >= -margin:
            non_inferiority = "pass"
        elif ci_high < -margin:
            non_inferiority = "fail"
        else:
            non_inferiority = "inconclusive"

    return {
        "n": n,
        "mean_a": sum(float(a) for a in scores_a) / n,
        "mean_b": sum(float(b) for b in scores_b) / n,
        "mean_diff": observed_diff,
        "ci_level": ci,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_resamples": n_resamples,
        "seed": seed,
        "non_inferiority_margin": non_inferiority_margin,
        "non_inferiority": non_inferiority,
    }


def _exact_binomial_two_sided_p(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    m = min(k, n - k)
    if n <= 1000:
        denom = float(2**n)
        tail = sum(math.comb(n, i) / denom for i in range(m + 1))
        return min(1.0, 2.0 * tail)
    # Log-space sum avoids overflow for large n.
    log_denom = n * math.log(2.0)
    tail = 0.0
    for i in range(m + 1):
        log_prob = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
        tail += math.exp(log_prob)
    return min(1.0, 2.0 * tail)


def mcnemar_test(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
    *,
    case_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute exact two-sided McNemar test and continuity-corrected chi-square."""
    if len(correct_a) != len(correct_b):
        raise ValueError("correct_a and correct_b must have equal length")
    n = len(correct_a)
    if case_ids is not None and len(case_ids) != n:
        raise ValueError("case_ids must match length of correctness sequences")

    n11 = 0
    n10 = 0
    n01 = 0
    n00 = 0
    regressions: List[Any] = []
    improvements: List[Any] = []

    for idx, (a, b) in enumerate(zip(correct_a, correct_b)):
        a_bool = bool(a)
        b_bool = bool(b)
        ident = case_ids[idx] if case_ids is not None else idx
        if a_bool and b_bool:
            n11 += 1
        elif a_bool and not b_bool:
            n10 += 1
            regressions.append(ident)
        elif not a_bool and b_bool:
            n01 += 1
            improvements.append(ident)
        else:
            n00 += 1

    discordant = n10 + n01
    if discordant == 0:
        chi2_cc = 0.0
        p_value_exact = 1.0
    else:
        chi2_cc = ((abs(n10 - n01) - 1.0) ** 2) / discordant if abs(n10 - n01) >= 1 else 0.0
        p_value_exact = _exact_binomial_two_sided_p(n10, discordant)

    return {
        "n": n,
        "n11": n11,
        "n10_regressions": n10,
        "n01_improvements": n01,
        "n00": n00,
        "discordant": discordant,
        "chi2_cc": chi2_cc,
        "p_value_exact": p_value_exact,
        "regressions": regressions,
        "improvements": improvements,
    }

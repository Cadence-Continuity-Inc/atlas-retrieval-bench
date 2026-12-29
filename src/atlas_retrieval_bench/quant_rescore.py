"""Exact vs. symmetric int8/int4 quantized search with conservative floating-point-safe
upper-bound rescoring."""
from __future__ import annotations

import math
import sys
from typing import Any


def _validate_finite_vector(vec: list[float], label: str) -> None:
    if not vec:
        raise ValueError(f"empty_{label}")
    for x in vec:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            raise ValueError(f"nonfinite_component_in_{label}")


def dot(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vector_length_mismatch:{len(a)}!={len(b)}")
    return math.fsum(x * y for x, y in zip(a, b))


def quantize_symmetric(vec: list[float], bits: int) -> tuple[list[int], float]:
    _validate_finite_vector(vec, "vector")
    if bits < 2 or bits > 8:
        raise ValueError("bits must be in [2, 8]")
    qmax = (1 << (bits - 1)) - 1
    max_abs = max(abs(x) for x in vec)
    scale = (max_abs / qmax) if max_abs > 0.0 else 1.0
    q = [max(-qmax, min(qmax, int(round(x / scale)))) for x in vec]
    return q, scale


def rescore_bounded(
    query: list[float],
    exact_vectors: list[list[float]],
    bits: int = 8,
    top_k: int = 5,
) -> dict[str, Any]:
    """Score all candidates with symmetric quantized vectors, compute a conservative
    quantization + IEEE-754 floating-point error upper bound on each candidate's exact
    dot product, and recheck exact vectors whenever a candidate's upper bound could reach
    or tie the current k-th score.

    Note: recheck counts reflect exact dot-product evaluations in the second pass and do
    not include reading and quantizing the original vectors in the first pass."""
    _validate_finite_vector(query, "query_vector")
    q_dim = len(query)
    for idx, vec in enumerate(exact_vectors):
        _validate_finite_vector(vec, f"candidate_{idx}")
        if len(vec) != q_dim:
            raise ValueError(
                f"candidate_vector_length_mismatch:index={idx},got={len(vec)},expected={q_dim}"
            )
    if top_k <= 0 or not exact_vectors:
        return {
            "top_k_indices": [],
            "rechecks": 0,
            "total_candidates": len(exact_vectors),
            "recheck_ratio": 0.0,
        }

    q_l1 = math.fsum(abs(x) for x in query)
    eps = sys.float_info.epsilon
    # Conservative IEEE-754 allowance covering scale division, rounding, dot sum, and comparison
    fp_factor = (8.0 * q_dim + 32.0) * eps

    approx_rows: list[tuple[float, float, int]] = []
    for idx, vec in enumerate(exact_vectors):
        qvec, scale = quantize_symmetric(vec, bits)
        approx = scale * math.fsum(qv * x for qv, x in zip(qvec, query))
        # Quantization error <= 0.5 * scale per coordinate, plus conservative IEEE-754 margin
        quant_err = 0.5 * scale * q_l1
        fp_err = fp_factor * (abs(approx) + quant_err + scale + q_l1 + 1.0)
        upper_bound = approx + quant_err + fp_err
        approx_rows.append((upper_bound, approx, idx))

    approx_rows.sort(key=lambda r: (-r[0], -r[1], r[2]))

    exact_checked: list[tuple[float, int]] = []
    rechecks = 0
    for upper_bound, _approx, idx in approx_rows:
        if len(exact_checked) >= top_k:
            exact_checked.sort(key=lambda r: (-r[0], r[1]))
            kth_score = exact_checked[top_k - 1][0]
            # Strict < with conservative margin: exact ties and near-ties are always rechecked
            tie_margin = fp_factor * (abs(kth_score) + 1.0)
            if upper_bound + tie_margin < kth_score:
                break
        score = dot(query, exact_vectors[idx])
        rechecks += 1
        exact_checked.append((score, idx))

    exact_checked.sort(key=lambda r: (-r[0], r[1]))
    top_indices = [idx for _score, idx in exact_checked[:top_k]]
    return {
        "top_k_indices": top_indices,
        "rechecks": rechecks,
        "total_candidates": len(exact_vectors),
        "recheck_ratio": round(rechecks / max(len(exact_vectors), 1), 5),
    }

"""LoRA capacity from Engram,

Appendix A gives the bits a rank-r update of an m-by-n matrix can store.
Summing that capacity over the Linear modules a LoRA adapts, then inverting
for the dataset's bit size, is the rank prediction.

The closed form is the Marchenko-Pastur curve

    r(phi) = m * ((1+gamma) * phi - 2*sqrt(gamma)*sin(phi)
             - 2*(1-gamma)*atan(((1-sqrt(gamma))/(1+sqrt(gamma)))*tan(phi/2)))
             / (2*pi*gamma)

    C(phi) = m*n / (2*ln 2) * (phi - sin(phi)*cos(phi)) / pi

with gamma = min(m, n) / max(m, n) and phi in [0, pi]. At full rank this is
m*n / (2 ln 2) bits. At low rank it is about 1.3-1.4 bits per LoRA parameter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_LN2 = math.log(2.0)
_PAPER_ALPHA = 256


@dataclass(frozen=True)
class RankEstimate:
    rank: float
    recommended_rank: int
    fits: bool
    target_bits: float
    capacity_at_recommended: float
    full_capacity_bits: float
    max_rank: int
    parameters_at_recommended: int
    parameters_per_rank: int
    capacity_scale: float

    @property
    def coverage(self) -> float:
        if self.target_bits <= 0:
            return 1.0
        return self.capacity_at_recommended / self.target_bits


@dataclass(frozen=True)
class TrainingCurve:
    bits_inf: float
    c: float
    tau: float

    def at(self, step: float) -> float:
        if step <= 0:
            return 0.0
        grow = step**self.c
        return self.bits_inf * grow / (grow + self.tau**self.c)


def full_capacity_bits(out_features: int, in_features: int) -> float:
    rows, cols = _dims(out_features, in_features)
    return (rows * cols) / (2.0 * _LN2)


def low_rank_capacity_bits(out_features: int, in_features: int, rank: float) -> float:
    if rank <= 0:
        return 0.0
    rows, cols = _dims(out_features, in_features)
    edge = math.sqrt(rows) + math.sqrt(cols)
    return rank * edge * edge / (2.0 * _LN2)


def low_rank_bits_per_parameter(out_features: int, in_features: int) -> float:
    """Bits per trained LoRA parameter in the low-rank limit.

    (1/ln 2) * (1/2 + sqrt(m*n)/(m+n)). Qwen3.5-0.8B v_proj is 1.40;
    up_proj is 1.32.
    """

    rows, cols = _dims(out_features, in_features)
    return (0.5 + math.sqrt(rows * cols) / (rows + cols)) / _LN2


def capacity_bits(out_features: int, in_features: int, rank: float) -> float:
    if rank <= 0:
        return 0.0
    rows, cols = _dims(out_features, in_features)
    small, large = min(rows, cols), max(rows, cols)
    full = (rows * cols) / (2.0 * _LN2)
    if rank >= small:
        return full
    gamma = small / large
    phi = _phi_for_rank(rank, small, gamma)
    fraction = (phi - math.sin(phi) * math.cos(phi)) / math.pi
    return full * min(1.0, max(0.0, fraction))


def total_capacity_bits(
    shapes: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    rank: float,
    scale: float = 1.0,
) -> float:
    """Sum of per-matrix capacities, times an optional empirical scale.

    ``shapes`` are ``(out_features, in_features)``. ``scale`` is 1 for the
    additive theory. Engram measured more than this when many layers are
    adapted together (about 2.5x on a 24-layer MLP LoRA), because the
    layers interact. A scale above 1 records that extra capacity.
    """

    if scale < 0:
        raise ValueError("capacity scale must be non-negative")
    return scale * sum(capacity_bits(out, inp, rank) for out, inp in shapes)


def low_rank_bits_per_parameter_of(
    shapes: list[tuple[int, int]] | tuple[tuple[int, int], ...],
) -> float:
    bits = 0.0
    params = 0.0
    for out, inp in shapes:
        bits += low_rank_capacity_bits(out, inp, 1.0)
        params += out + inp
    if params <= 0:
        raise ValueError("no LoRA parameters")
    return bits / params


def lora_parameter_count(
    shapes: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    rank: int,
) -> int:
    if rank < 0:
        raise ValueError("rank must be non-negative")
    return sum(rank * (out + inp) for out, inp in shapes)


def invert_rank(
    target_bits: float,
    shapes: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    scale: float = 1.0,
) -> RankEstimate:
    """Smallest rank whose capacity covers ``target_bits``.

    The continuous rank is the exact inverse of the capacity curve (the blog
    reports values like 3.45). ``recommended_rank`` is the smallest integer
    rank a Hugging Face PEFT config can use.
    """

    if not shapes:
        raise ValueError("no matrices to adapt")
    if target_bits < 0:
        raise ValueError("target bits must be non-negative")
    if scale < 0:
        raise ValueError("capacity scale must be non-negative")

    max_rank = max(min(out, inp) for out, inp in shapes)
    params_per_rank = lora_parameter_count(shapes, 1)
    full = total_capacity_bits(shapes, max_rank, scale)

    if target_bits == 0 or full == 0:
        return RankEstimate(
            rank=0.0,
            recommended_rank=0,
            fits=True,
            target_bits=target_bits,
            capacity_at_recommended=0.0,
            full_capacity_bits=full,
            max_rank=max_rank,
            parameters_at_recommended=0,
            parameters_per_rank=params_per_rank,
            capacity_scale=scale,
        )

    fits = target_bits <= full * (1 + 1e-9)
    if not fits:
        capacity = full
        recommended = max_rank
        continuous = float(max_rank)
    else:
        continuous = _invert_continuous(target_bits, shapes, scale, max_rank)
        recommended = _smallest_integer_rank(target_bits, shapes, scale, max_rank, continuous)
        capacity = total_capacity_bits(shapes, recommended, scale)

    return RankEstimate(
        rank=continuous,
        recommended_rank=recommended,
        fits=fits,
        target_bits=target_bits,
        capacity_at_recommended=capacity,
        full_capacity_bits=full,
        max_rank=max_rank,
        parameters_at_recommended=lora_parameter_count(shapes, recommended),
        parameters_per_rank=params_per_rank,
        capacity_scale=scale,
    )


def validation_ranks(estimate: RankEstimate) -> list[int]:
    if estimate.recommended_rank <= 0:
        return []
    center = estimate.rank if estimate.rank > 0 else float(estimate.recommended_rank)
    lo = max(1, math.floor(center / 2.0))
    hi = min(estimate.max_rank, max(lo, math.ceil(center * 2.0)))
    hi = max(hi, min(estimate.max_rank, estimate.recommended_rank))
    lo = min(lo, estimate.recommended_rank)
    if hi - lo <= 16:
        return list(range(lo, hi + 1))
    ranks = []
    rank = lo
    while rank < hi:
        ranks.append(rank)
        rank = max(rank + 1, rank * 2)
    ranks.append(hi)
    if estimate.recommended_rank not in ranks:
        ranks.append(estimate.recommended_rank)
    return sorted(set(ranks))


def rank_that_stores(
    observations: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    dataset_bits: float,
    fraction: float = 0.95,
) -> float | None:
    """Interpolate the smallest rank that stores ``fraction`` of the dataset.

    ``observations`` are ``(rank, stored_bits)`` from trained adapters. This
    is how the blog turns a rank sweep into a fractional measured rank.
    Returns None when even the largest run is short of the target.
    """

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if dataset_bits < 0:
        raise ValueError("dataset bits must be non-negative")
    if not observations:
        raise ValueError("no training observations")

    target = fraction * dataset_bits
    points = sorted((float(rank), float(stored)) for rank, stored in observations)
    if points[0][1] >= target:
        return points[0][0]
    for (left_rank, left_bits), (right_rank, right_bits) in zip(points, points[1:]):
        if right_bits < target:
            continue
        if right_bits == left_bits:
            return right_rank
        weight = (target - left_bits) / (right_bits - left_bits)
        return left_rank + (right_rank - left_rank) * weight
    return None


def fit_capacity_scale(
    observations: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    shapes: list[tuple[int, int]] | tuple[tuple[int, int], ...],
) -> float:
    """Least-squares scale that lines the theory up with measured capacities.

    Each observation is ``(rank, stored_bits)``. Use this after a short rank
    sweep on one dataset, then pass the scale when predicting a new dataset
    on the same model and target modules.
    """

    if not observations:
        raise ValueError("no training observations")
    numerator = 0.0
    denominator = 0.0
    for rank, stored in observations:
        predicted = total_capacity_bits(shapes, float(rank), scale=1.0)
        numerator += predicted * float(stored)
        denominator += predicted * predicted
    if denominator == 0.0:
        raise ValueError("theoretical capacity is zero at the observed ranks")
    return numerator / denominator


def fit_training_curve(
    steps: list[float] | tuple[float, ...],
    stored_bits: list[float] | tuple[float, ...],
) -> TrainingCurve:
    """Fit the blog's infinite-training extrapolation to a single run.

    The blog fits runs of 1k steps and up, and reports ``bits_inf`` as the
    adapter's capacity. ``steps`` and ``stored_bits`` are paired measurements
    from one training run.
    """

    if len(steps) != len(stored_bits) or len(steps) < 2:
        raise ValueError("need at least two (step, stored bits) points")
    xs = [float(step) for step in steps]
    ys = [float(bits) for bits in stored_bits]
    if any(step <= 0 for step in xs):
        raise ValueError("training steps must be positive")
    if any(bits < 0 for bits in ys):
        raise ValueError("stored bits must be non-negative")

    best: tuple[float, float, float, float] | None = None
    for c, tau in _curve_grid(xs, rounds=1):
        bits_inf, error = _bits_inf_and_error(xs, ys, c, tau)
        if bits_inf > 0 and (best is None or error < best[0]):
            best = (error, bits_inf, c, tau)
    if best is None:
        raise ValueError("could not fit a training curve")

    _, bits_inf, c, tau = best
    for _ in range(3):
        c, tau, bits_inf = _refine_curve(xs, ys, c, tau)
    return TrainingCurve(bits_inf=bits_inf, c=c, tau=tau)


def paper_lora_alpha() -> int:
    return _PAPER_ALPHA


def _dims(out_features: int, in_features: int) -> tuple[int, int]:
    rows, cols = int(out_features), int(in_features)
    if rows < 1 or cols < 1:
        raise ValueError("matrix dimensions must be positive")
    return rows, cols


def _r_of_phi(phi: float, small: float, gamma: float) -> float:
    if phi <= 0.0:
        return 0.0
    # tan(phi/2) overflows as phi approaches pi, which is already full rank.
    if phi >= math.pi - 1e-10:
        return small
    root = math.sqrt(gamma)
    trig = (1.0 + gamma) * phi - 2.0 * root * math.sin(phi)
    gap = 1.0 - gamma
    if gap > 0.0:
        half = phi / 2.0
        if half >= math.pi / 2.0 - 1e-15:
            atan_term = math.pi / 2.0
        else:
            coef = (1.0 - root) / (1.0 + root)
            atan_term = math.atan(coef * math.tan(half))
        trig -= 2.0 * gap * atan_term
    return max(0.0, small * trig / (2.0 * math.pi * gamma))


def _phi_for_rank(rank: float, small: float, gamma: float) -> float:
    if rank <= 0.0:
        return 0.0
    if rank >= small:
        return math.pi
    lo = 0.0
    hi = math.pi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _r_of_phi(mid, small, gamma) < rank:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _invert_continuous(
    target_bits: float,
    shapes: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    scale: float,
    max_rank: int,
) -> float:
    lo = 0.0
    hi = float(max_rank)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if total_capacity_bits(shapes, mid, scale) < target_bits:
            lo = mid
        else:
            hi = mid
    return hi


def _smallest_integer_rank(
    target_bits: float,
    shapes: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    scale: float,
    max_rank: int,
    continuous: float,
) -> int:
    recommended = min(max_rank, max(1, math.ceil(continuous - 1e-8)))
    while recommended < max_rank and total_capacity_bits(shapes, recommended, scale) < target_bits:
        recommended += 1
    while recommended > 1 and total_capacity_bits(shapes, recommended - 1, scale) >= target_bits:
        recommended -= 1
    return recommended


def _bits_inf_and_error(
    steps: list[float],
    stored: list[float],
    c: float,
    tau: float,
) -> tuple[float, float]:
    weights = []
    for step in steps:
        grow = step**c
        weights.append(grow / (grow + tau**c))
    denominator = sum(weight * weight for weight in weights)
    if denominator <= 0:
        return 0.0, math.inf
    bits_inf = sum(weight * bits for weight, bits in zip(weights, stored)) / denominator
    error = sum((bits_inf * weight - bits) ** 2 for weight, bits in zip(weights, stored))
    return bits_inf, error


def _curve_grid(steps: list[float], rounds: int) -> list[tuple[float, float]]:
    del rounds
    cs = (0.4, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5, 3.5)
    low = min(steps) * 0.25
    high = max(steps) * 8.0
    taus = [low * (high / low) ** (index / 24.0) for index in range(25)]
    return [(c, tau) for c in cs for tau in taus]


def _refine_curve(
    steps: list[float],
    stored: list[float],
    c: float,
    tau: float,
) -> tuple[float, float, float]:
    best_error = math.inf
    best = (c, tau, 0.0)
    for c_factor in (0.85, 0.92, 1.0, 1.08, 1.15):
        for tau_factor in (0.7, 0.85, 1.0, 1.2, 1.45):
            trial_c = c * c_factor
            trial_tau = tau * tau_factor
            bits_inf, error = _bits_inf_and_error(steps, stored, trial_c, trial_tau)
            if bits_inf > 0 and error < best_error:
                best_error = error
                best = (trial_c, trial_tau, bits_inf)
    return best

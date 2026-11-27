from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from lorarank.capacity import (
    fit_training_curve,
    invert_rank,
    low_rank_bits_per_parameter_of,
    low_rank_capacity_bits,
    total_capacity_bits,
)

_THEORY = "#2b6cb0"
_LINEAR = "#718096"
_MARK = "#dd6b20"
_GUIDE = "#a0aec0"
_INK = "#1a202c"
_MUTED = "#4a5568"


def plot_capacity(
    shapes: Sequence[tuple[int, int]],
    *,
    scale: float = 1.0,
    dataset_bits: float | None = None,
    measured: Sequence[tuple[float, float]] | None = None,
):
    """Capacity in KB against rank.

    ``measured`` points are ``(rank, stored_bits)`` from trained adapters.
    A ``dataset_bits`` value marks the rank the theory assigns to that dataset.
    """

    ranks, capacities = _capacity_curve(shapes, scale)
    fig, ax = _axes("Theory predicts capacity", "Rank", "Capacity (KB)")
    ax.plot(ranks, [_kb(bits) for bits in capacities], color=_THEORY, linewidth=2.0, label=_theory_label(scale))
    linear = [_kb(_low_rank_bits(shapes, rank, scale)) for rank in ranks]
    ax.plot(ranks, linear, color=_LINEAR, linewidth=1.2, linestyle="--", label=_linear_label(shapes, scale))
    top = max(_kb(bits) for bits in capacities)
    if dataset_bits is not None and dataset_bits > 0:
        estimate = invert_rank(dataset_bits, _as_list(shapes), scale)
        top = max(top, _kb(dataset_bits))
        ax.scatter(
            [estimate.rank],
            [_kb(dataset_bits)],
            s=46,
            color=_MARK,
            zorder=4,
            label="Dataset",
        )
        _annotate(ax, estimate.rank, _kb(dataset_bits), f"rank {estimate.rank:.2f}\n{_kb_label(dataset_bits)}", xytext=(14, 18))
    if measured:
        top = max(top, max(_kb(bits) for _rank, bits in measured))
    _scatter_measured(ax, measured, "stored")
    _log_rank(ax, ranks)
    ax.set_ylim(0, top * 1.12)
    ax.legend(frameon=False, loc="upper left")
    return fig


def plot_rank_vs_size(
    shapes: Sequence[tuple[int, int]],
    *,
    scale: float = 1.0,
    dataset_bits: float | None = None,
    dataset_name: str | None = None,
    measured: Sequence[tuple[float, float]] | None = None,
):
    """Predicted rank against dataset size.

    This is the post's rank-versus-size figure. The line is the rank whose
    theoretical capacity equals that dataset size. ``measured`` points are
    ``(dataset_bits, rank)``.
    """

    ranks, capacities = _capacity_curve(shapes, scale)
    fig, ax = _axes("Predicted LoRA rank versus dataset size", "Dataset size (KB)", "LoRA rank")
    ax.plot([_kb(bits) for bits in capacities], ranks, color=_THEORY, linewidth=2.0, label="Prediction")
    if dataset_bits is not None and dataset_bits > 0:
        estimate = invert_rank(dataset_bits, _as_list(shapes), scale)
        ax.scatter([_kb(dataset_bits)], [estimate.rank], s=46, color=_THEORY, zorder=4, label=dataset_name or "Dataset")
        _annotate(ax, _kb(dataset_bits), estimate.rank, f"{_kb_label(dataset_bits)}\nrank {estimate.rank:.2f}")
    if measured:
        xs = [_kb(bits) for bits, _rank in measured]
        ys = [rank for _bits, rank in measured]
        ax.scatter(xs, ys, s=42, marker="^", color=_MARK, zorder=4, label="Measured")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(frameon=False, loc="upper left")
    return fig


def plot_storage(
    shapes: Sequence[tuple[int, int]],
    *,
    scale: float = 1.0,
    dataset_bits: float | None = None,
    ranks: Sequence[int] | None = None,
):
    """Stored KB against dataset size for several ranks.

    Each curve follows the diagonal until that rank's theoretical capacity,
    then flattens. That plateau is C(r), the ceiling from Appendix A.
    """

    chosen = list(ranks) if ranks is not None else _storage_ranks(shapes, scale, dataset_bits)
    if not chosen:
        raise ValueError("no ranks to draw")
    ceiling = max(total_capacity_bits(shapes, rank, scale) for rank in chosen)
    upper = ceiling * 1.15
    if dataset_bits:
        upper = max(upper, dataset_bits * 1.05)
    grid = _linspace(0.0, upper, 240)
    fig, ax = _axes("Storage versus dataset size", "Dataset size (KB)", "Stored (KB)")
    ax.plot([0, _kb(upper)], [0, _kb(upper)], color=_GUIDE, linewidth=1.0, linestyle=":", label="Entire dataset")
    colors = _blues(len(chosen))
    for rank, color in zip(chosen, colors):
        cap = total_capacity_bits(shapes, rank, scale)
        stored = [min(size, cap) for size in grid]
        ax.plot([_kb(size) for size in grid], [_kb(bits) for bits in stored], color=color, linewidth=1.8, label=f"Rank {rank}")
        ax.text(
            _kb(upper) * 0.985,
            _kb(cap),
            str(rank),
            color=color,
            fontsize=8,
            ha="right",
            va="bottom",
        )
    if dataset_bits is not None and dataset_bits > 0:
        ax.axvline(_kb(dataset_bits), color=_MARK, linewidth=1.0, linestyle="--", label="This dataset")
    ax.set_xlim(0, _kb(upper))
    ax.set_ylim(0, _kb(upper))
    ax.legend(frameon=False, loc="upper left")
    return fig


def plot_bits_per_parameter(
    shapes: Sequence[tuple[int, int]],
    *,
    scale: float = 1.0,
    rank: float | None = None,
):
    """Bits per trained LoRA parameter against rank.

    The post's result is the downward slope: a low rank stores about 1.3 to
    1.4 bits per parameter, and a high rank stores less.
    """

    ranks, capacities = _capacity_curve(shapes, scale)
    params = sum(out + inp for out, inp in _as_list(shapes))
    bpp = [bits / (r * params) for r, bits in zip(ranks, capacities)]
    limit = low_rank_bits_per_parameter_of(_as_list(shapes)) * scale
    fig, ax = _axes("Bits per parameter versus rank", "Rank", "Bits per LoRA parameter")
    ax.plot(ranks, bpp, color=_THEORY, linewidth=2.0, label="Theory, C(r)")
    ax.axhline(limit, color=_LINEAR, linewidth=1.2, linestyle="--", label=f"Low rank, {limit:.2f}")
    if rank is not None and rank > 0:
        here = total_capacity_bits(shapes, rank, scale) / (rank * params)
        ax.scatter([rank], [here], s=46, color=_MARK, zorder=4, label=f"Rank {rank:.2f}")
    _log_rank(ax, ranks)
    ax.set_ylim(0, max(limit, max(bpp)) * 1.18)
    ax.legend(frameon=False, loc="lower left")
    return fig


def plot_dataset_size(points: Sequence[tuple[str, int, float]]):
    """Dataset size against token count, with bits-per-token guide lines.

    ``points`` are ``(name, tokens, bits)``. Guide lines are 0.5, 1, 2, and
    4 bits per token, the references in the post's dataset-size figure.
    """

    usable = [(name, tokens, bits) for name, tokens, bits in points if tokens > 0 and bits > 0]
    if not usable:
        raise ValueError("need at least one dataset with tokens and bits")
    tokens = [row[1] for row in usable]
    low = min(tokens) / 4
    high = max(tokens) * 4
    guide_x = _geomspace(low, high, 40)
    fig, ax = _axes("Dataset size in bits", "Tokens", "Size (KB)")
    for rate in (0.5, 1.0, 2.0, 4.0):
        guide_y = [_kb(rate * count) for count in guide_x]
        ax.plot(guide_x, guide_y, color=_GUIDE, linewidth=1.0, linestyle="--")
        label_at = int(len(guide_x) * 0.9)
        ax.text(
            guide_x[label_at],
            guide_y[label_at],
            f"{rate:g} bits/token",
            color=_MUTED,
            fontsize=8,
            ha="right",
            va="bottom",
        )
    ax.scatter(
        [row[1] for row in usable],
        [_kb(row[2]) for row in usable],
        s=46,
        color=_MARK,
        zorder=4,
    )
    for name, count, bits in usable:
        ax.annotate(
            name,
            (count, _kb(bits)),
            textcoords="offset points",
            xytext=(0, 9),
            fontsize=8,
            color=_INK,
            ha="center",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.margins(x=0.18)
    return fig


def plot_training(
    steps: Sequence[float],
    stored_bits: Sequence[float],
    *,
    dataset_bits: float | None = None,
):
    """Bits stored against training step, with the post's log-logistic fit."""

    curve = fit_training_curve(list(steps), list(stored_bits))
    start = min(steps) * 0.85
    stop = max(steps) * 1.25
    grid = _geomspace(start, stop, 80)
    fig, ax = _axes("Bits stored versus training step", "Training step", "Stored (KB)")
    ax.plot(grid, [_kb(curve.at(step)) for step in grid], color=_THEORY, linewidth=2.0, label="Log-logistic fit")
    ax.scatter(list(steps), [_kb(bits) for bits in stored_bits], s=36, color=_MARK, zorder=4, label="Measured")
    if dataset_bits is not None and dataset_bits > 0:
        ax.axhline(_kb(dataset_bits), color=_GUIDE, linewidth=1.0, linestyle=":", label="Dataset size")
    ax.set_xscale("log")
    ax.legend(frameon=False, loc="lower right")
    return fig


def plot_conservation(
    learned_bits: Sequence[float],
    forgotten_bits: Sequence[float],
):
    """Bits forgotten against bits learned.

    The dashed line is the post's observation that forgetting tracks learning.
    """

    if len(learned_bits) != len(forgotten_bits) or not learned_bits:
        raise ValueError("learned and forgotten bits need the same non-empty length")
    learned = [_kb(bits) for bits in learned_bits]
    forgotten = [_kb(bits) for bits in forgotten_bits]
    limit = max(max(learned), max(forgotten)) * 1.08
    fig, ax = _axes("Forgetting versus learning", "Learning (KB)", "Forgetting (KB)")
    ax.plot([0, limit], [0, limit], color=_LINEAR, linewidth=1.2, linestyle="--", label="Forgets as much as it learns")
    ax.scatter(learned, forgotten, s=36, color=_MARK, zorder=4, label="Trained adapters")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, loc="upper left")
    return fig


def save_prediction_figures(prediction, directory: str | Path) -> list[Path]:
    """Write the post's charts for one rank prediction. Returns the file paths."""

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    shapes = [matrix.shape for matrix in prediction.matrices]
    scale = prediction.estimate.capacity_scale
    bits = prediction.bits
    rank = prediction.rank
    figures = {
        "capacity.png": plot_capacity(shapes, scale=scale, dataset_bits=bits),
        "rank-vs-size.png": plot_rank_vs_size(
            shapes,
            scale=scale,
            dataset_bits=bits,
            dataset_name=prediction.dataset,
        ),
        "storage.png": plot_storage(shapes, scale=scale, dataset_bits=bits),
        "bits-per-parameter.png": plot_bits_per_parameter(shapes, scale=scale, rank=rank),
    }
    if prediction.tokens > 0 and bits > 0:
        figures["dataset-size.png"] = plot_dataset_size([(prediction.dataset, prediction.tokens, bits)])
    paths = []
    for name, fig in figures.items():
        path = out / name
        _save(fig, path)
        paths.append(path)
    return paths


def save_figures(
    shapes: Sequence[tuple[int, int]],
    directory: str | Path,
    *,
    scale: float = 1.0,
    dataset_bits: float | None = None,
    tokens: int | None = None,
    dataset_name: str = "dataset",
    measured_rank: float | None = None,
) -> list[Path]:
    """Write the same charts from matrix shapes, without a loaded model."""

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    measured_size = None
    measured_capacity = None
    if measured_rank is not None and dataset_bits is not None:
        measured_size = [(dataset_bits, measured_rank)]
        measured_capacity = [(measured_rank, dataset_bits)]
    rank = None
    if dataset_bits is not None and dataset_bits > 0:
        rank = invert_rank(dataset_bits, _as_list(shapes), scale).rank
    figures = {
        "capacity.png": plot_capacity(
            shapes, scale=scale, dataset_bits=dataset_bits, measured=measured_capacity
        ),
        "rank-vs-size.png": plot_rank_vs_size(
            shapes,
            scale=scale,
            dataset_bits=dataset_bits,
            dataset_name=dataset_name,
            measured=measured_size,
        ),
        "storage.png": plot_storage(shapes, scale=scale, dataset_bits=dataset_bits),
        "bits-per-parameter.png": plot_bits_per_parameter(shapes, scale=scale, rank=rank),
    }
    if tokens is not None and tokens > 0 and dataset_bits is not None and dataset_bits > 0:
        figures["dataset-size.png"] = plot_dataset_size([(dataset_name, tokens, dataset_bits)])
    paths = []
    for name, fig in figures.items():
        path = out / name
        _save(fig, path)
        paths.append(path)
    return paths


def _capacity_curve(shapes, scale: float) -> tuple[list[float], list[float]]:
    rows = _as_list(shapes)
    max_rank = max(min(out, inp) for out, inp in rows)
    ranks = _rank_grid(max_rank)
    return ranks, [total_capacity_bits(rows, rank, scale) for rank in ranks]


def _rank_grid(max_rank: int) -> list[float]:
    if max_rank <= 1:
        return [1.0]
    if max_rank <= 48:
        return [float(rank) for rank in range(1, max_rank + 1)]
    dense = [float(rank) for rank in range(1, 25)]
    sparse = _geomspace(25.0, float(max_rank), 70)
    return sorted(set(dense + sparse + [float(max_rank)]))


def _storage_ranks(shapes, scale: float, dataset_bits: float | None) -> list[int]:
    rows = _as_list(shapes)
    max_rank = max(min(out, inp) for out, inp in rows)
    target = dataset_bits * 4 if dataset_bits else total_capacity_bits(rows, min(max_rank, 16), scale)
    ranks: list[int] = []
    rank = 1
    while rank <= max_rank and len(ranks) < 6:
        ranks.append(rank)
        if len(ranks) >= 3 and total_capacity_bits(rows, rank, scale) >= target:
            break
        rank *= 2
    return ranks


def _low_rank_bits(shapes, rank: float, scale: float) -> float:
    return scale * sum(low_rank_capacity_bits(out, inp, rank) for out, inp in _as_list(shapes))


def _as_list(shapes: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    rows = [(int(out), int(inp)) for out, inp in shapes]
    if not rows:
        raise ValueError("no matrices to plot")
    return rows


def _kb(bits: float) -> float:
    return bits / 8.0 / 1000.0


def _kb_label(bits: float) -> str:
    size = _kb(bits)
    if size < 1:
        return f"{size * 1000:.0f} B"
    if size < 1000:
        return f"{size:.2f} KB"
    return f"{size / 1000:.2f} MB"


def _theory_label(scale: float) -> str:
    if scale == 1.0:
        return "Theory, C(r)"
    return f"Theory, C(r) × {scale:g}"


def _linear_label(shapes, scale: float) -> str:
    bpp = low_rank_bits_per_parameter_of(_as_list(shapes)) * scale
    return f"Linear, {bpp:.2f} bits/param"


def _axes(title: str, xlabel: str, ylabel: str):
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_title(title, loc="left", color=_INK, fontsize=13, pad=8)
    ax.set_xlabel(xlabel, color=_MUTED)
    ax.set_ylabel(ylabel, color=_MUTED)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color("#e2e8f0")
    ax.grid(True, color="#edf2f7", linewidth=0.8)
    ax.tick_params(colors=_MUTED, labelsize=9)
    return fig, ax


def _annotate(ax, x: float, y: float, text: str, xytext: tuple[int, int] = (10, 12)) -> None:
    ax.annotate(
        text,
        (x, y),
        textcoords="offset points",
        xytext=xytext,
        fontsize=8,
        color=_INK,
        ha="left",
        va="bottom",
    )


def _scatter_measured(ax, measured: Sequence[tuple[float, float]] | None, kind: str) -> None:
    if not measured:
        return
    if kind == "stored":
        xs = [rank for rank, _bits in measured]
        ys = [_kb(bits) for _rank, bits in measured]
    else:
        xs = [_kb(bits) for bits, _rank in measured]
        ys = [rank for _bits, rank in measured]
    ax.scatter(xs, ys, s=42, marker="^", color=_MARK, zorder=4, label="Measured")


def _log_rank(ax, ranks: list[float]) -> None:
    if ranks[-1] / ranks[0] >= 8:
        ax.set_xscale("log")


def _blues(count: int) -> list[str]:
    palette = ["#1a365d", "#234e70", "#2b6cb0", "#2c7a7b", "#3d8bfd", "#805ad5"]
    if count <= len(palette):
        return palette[:count]
    return [palette[int(i * (len(palette) - 1) / (count - 1))] for i in range(count)]


def _linspace(start: float, stop: float, count: int) -> list[float]:
    if count < 2:
        return [start]
    step = (stop - start) / (count - 1)
    return [start + index * step for index in range(count)]


def _geomspace(start: float, stop: float, count: int) -> list[float]:
    if start <= 0 or stop <= 0:
        raise ValueError("log grid needs positive endpoints")
    if count < 2 or start == stop:
        return [start]
    log_start = _log(start)
    log_stop = _log(stop)
    step = (log_stop - log_start) / (count - 1)
    return [_exp(log_start + index * step) for index in range(count)]


def _log(value: float) -> float:
    import math

    return math.log(value)


def _exp(value: float) -> float:
    import math

    return math.exp(value)


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("drawing figures requires matplotlib. Install it with: pip install matplotlib") from exc
    return plt


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=140)
    _pyplot().close(fig)

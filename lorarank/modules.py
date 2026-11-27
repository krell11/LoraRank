"""Find the Linear modules a LoRA would adapt and record their shapes."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

_SKIP_NAME_PARTS = (
    "lm_head",
    "embed_tokens",
    "embed_positions",
    "wte",
    "wpe",
    "lora_a",
    "lora_b",
    "lora_embedding",
)

_PRESETS = {
    "all-linear": "all-linear",
    "all_linear": "all-linear",
    "mlp": "mlp",
    "attention": "attention",
    "attn": "attention",
    "v_proj": "suffix",
    "qv": "suffix",
}

_SUFFIX_PRESETS = {
    "v_proj": ("v_proj",),
    "qv": ("q_proj", "v_proj"),
}


@dataclass(frozen=True)
class MatrixSpec:
    name: str
    out_features: int
    in_features: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.out_features, self.in_features


def collect_matrices(model, targets: str | list[str] = "all-linear") -> list[MatrixSpec]:
    """Linear modules selected by a preset or a list of name suffixes.

    Presets are ``all-linear``, ``mlp``, ``attention``, ``v_proj``, and
    ``qv``. A list such as ``["q_proj", "v_proj"]`` matches modules whose
    name is that suffix or ends with ``.<suffix>``. Embeddings, the LM head,
    and already-injected LoRA factors are skipped.
    """

    base = unwrap_base_model(model)
    selected = _select(base, _normalize_targets(targets))
    if not selected:
        found = [name for name, _module in _linear_modules(base)]
        preview = ", ".join(found[:12]) or "(none)"
        raise ValueError(
            f"no Linear modules matched targets {targets!r}. "
            f"Linear modules on this model start with: {preview}"
        )
    return selected


def unwrap_base_model(model):
    """Use the frozen base model when a PEFT wrapper is passed in."""

    if hasattr(model, "get_base_model"):
        return model.get_base_model()
    base = getattr(model, "base_model", None)
    inner = getattr(base, "model", None)
    if inner is not None and hasattr(inner, "named_modules"):
        return inner
    return model


def shape_groups(matrices: list[MatrixSpec]) -> list[tuple[str, int, int, int]]:
    """``(suffix, count, out_features, in_features)`` sorted by suffix."""

    counts: Counter[tuple[str, int, int]] = Counter()
    for matrix in matrices:
        suffix = matrix.name.rsplit(".", 1)[-1]
        counts[(suffix, matrix.out_features, matrix.in_features)] += 1
    rows = [
        (suffix, count, out_features, in_features)
        for (suffix, out_features, in_features), count in counts.items()
    ]
    return sorted(rows, key=lambda row: (row[0], -row[1], row[2], row[3]))


def _normalize_targets(targets: str | list[str]) -> tuple[str, tuple[str, ...]]:
    if isinstance(targets, str):
        key = targets.strip()
        preset = _PRESETS.get(key)
        if preset == "suffix":
            return "suffix", _SUFFIX_PRESETS[key]
        if preset is not None:
            return preset, ()
        return "suffix", (key,)
    if not targets:
        raise ValueError("target module list is empty")
    return "suffix", tuple(targets)


def _select(model, spec: tuple[str, tuple[str, ...]]) -> list[MatrixSpec]:
    kind, suffixes = spec
    chosen: list[MatrixSpec] = []
    for name, module in _linear_modules(model):
        if _skipped(name):
            continue
        if kind == "all-linear" or _matches(name, kind, suffixes):
            out_features, in_features = _linear_shape(module)
            chosen.append(MatrixSpec(name, out_features, in_features))
    return chosen


def _linear_modules(model):
    for name, module in model.named_modules():
        if _linear_shape(module) is not None and name:
            yield name, module


def _linear_shape(module) -> tuple[int, int] | None:
    out_features = getattr(module, "out_features", None)
    in_features = getattr(module, "in_features", None)
    if isinstance(out_features, int) and isinstance(in_features, int):
        return out_features, in_features
    # GPT-2 Conv1D stores weight as (in_features, out_features).
    # GPT-2 projections are Conv1D modules and store weight as (in_features, out_features).
    if module.__class__.__name__.endswith("Conv1D") and hasattr(module, "weight"):
        in_features, out_features = module.weight.shape
        return int(out_features), int(in_features)
    return None


def _skipped(name: str) -> bool:
    parts = set(name.lower().split("."))
    return any(part in parts for part in _SKIP_NAME_PARTS)


def _matches(name: str, kind: str, suffixes: tuple[str, ...]) -> bool:
    if kind == "mlp":
        if ".mlp." in name or name.startswith("mlp.") or ".feed_forward." in name:
            return True
        return _has_suffix(name, ("gate_proj", "up_proj", "down_proj", "gate_up_proj"))
    if kind == "attention":
        if any(piece in name for piece in (".self_attn.", ".attn.", ".attention.")):
            return True
        return _has_suffix(name, ("q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "c_attn"))
    return _has_suffix(name, suffixes)


def _has_suffix(name: str, suffixes: tuple[str, ...]) -> bool:
    return any(name == suffix or name.endswith("." + suffix) for suffix in suffixes)

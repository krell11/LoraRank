from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from lorarank.format import FormatSpec, render_ids, resolve_format
from lorarank.windows import TokenPacker, chunk_with_prompt, scored_token_count

_DEFAULT_WINDOW = 2048


@dataclass
class BitMeasurement:
    bits: float
    tokens: int
    scored_tokens: int
    examples: int
    windows: int
    window_tokens: int
    formatting: str
    completion_only: bool
    examples_in_split: int | None = None
    extrapolated_bits: float | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def bytes(self) -> float:
        return self.bits / 8.0

    @property
    def bits_per_token(self) -> float:
        if self.scored_tokens <= 0:
            return 0.0
        return self.bits / self.scored_tokens

    def scaled(self, extrapolate: bool) -> float:
        if extrapolate and self.extrapolated_bits is not None:
            return self.extrapolated_bits
        return self.bits


def measure_dataset_bits(
    model,
    tokenizer,
    dataset,
    *,
    text_column: str | None = None,
    messages_column: str | None = None,
    prompt_column: str | None = None,
    response_column: str | None = None,
    completion_only: bool = False,
    max_samples: int | None = None,
    max_length: int | None = None,
    batch_size: int = 4,
    seed: int = 0,
    progress: bool = True,
) -> BitMeasurement:
    """Sum -log2 p_theta over a ``datasets.Dataset`` or an iterable of rows."""

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    rows, columns, n_total, warnings = prepare_rows(dataset, max_samples=max_samples, seed=seed)
    spec, format_warnings = resolve_format(
        columns,
        text_column=text_column,
        messages_column=messages_column,
        prompt_column=prompt_column,
        response_column=response_column,
        completion_only=completion_only,
    )
    warnings.extend(format_warnings)
    window = resolve_window(model, tokenizer, max_length)
    if max_length is None and native_context(model, tokenizer) > window:
        warnings.append(
            f"scoring in windows of {window} tokens "
            f"(model context is {native_context(model, tokenizer)}). "
            "Raise max_length for a slightly tighter bit estimate."
        )
    measurement = _score_rows(
        model,
        tokenizer,
        rows,
        spec,
        window_tokens=window,
        batch_size=batch_size,
        progress=progress,
        total=_progress_total(max_samples, n_total),
    )
    measurement.warnings = warnings + measurement.warnings
    measurement.examples_in_split = n_total
    if (
        n_total is not None
        and measurement.examples > 0
        and measurement.examples < n_total
    ):
        measurement.extrapolated_bits = measurement.bits * (n_total / measurement.examples)
    return measurement


def prepare_rows(dataset, max_samples: int | None, seed: int):
    """Return an iterable of rows, column names, the full split length, warnings."""

    warnings: list[str] = []
    if isinstance(dataset, Sequence) and not isinstance(dataset, (str, bytes)) and not _is_hf_dataset(dataset):
        columns = _columns_from_rows(dataset)
        n_total = len(dataset)
        rows: Iterable = dataset
        if max_samples is not None and max_samples < n_total:
            rows = _sample_sequence(dataset, max_samples, seed)
        return rows, columns, n_total, warnings

    columns = _columns_from_dataset(dataset)
    n_total = _len_or_none(dataset)
    rows = dataset
    if max_samples is not None and n_total is not None and max_samples < n_total:
        rows = _sample_dataset(dataset, max_samples, seed)
    elif max_samples is not None and n_total is None:
        rows = _take(dataset, max_samples)
        warnings.append("dataset length is unknown, so the bit count is not extrapolated")
    return rows, columns, n_total, warnings


def resolve_window(model, tokenizer, max_length: int | None) -> int:
    native = native_context(model, tokenizer)
    if max_length is None:
        return max(2, min(native, _DEFAULT_WINDOW))
    if max_length < 2:
        raise ValueError("max_length must be at least 2")
    return max_length


def native_context(model, tokenizer) -> int:
    config = getattr(model, "config", None)
    for attr in ("max_position_embeddings", "n_positions", "seq_length"):
        value = getattr(config, attr, None)
        if isinstance(value, int) and 2 <= value < 10**8:
            return value
    value = getattr(tokenizer, "model_max_length", None)
    if isinstance(value, int) and 2 <= value < 10**8:
        return value
    return _DEFAULT_WINDOW


def _score_rows(
    model,
    tokenizer,
    rows: Iterable,
    spec: FormatSpec,
    *,
    window_tokens: int,
    batch_size: int,
    progress: bool,
    total: int | None,
) -> BitMeasurement:
    import torch

    device = next(model.parameters()).device
    model.eval()
    pad_id = _pad_id(tokenizer)
    bits = 0.0
    tokens = 0
    scored = 0
    examples = 0
    windows = 0
    packer = TokenPacker(window_tokens) if not spec.completion_only else None
    eos_id = getattr(tokenizer, "eos_token_id", None)
    separate_docs = isinstance(eos_id, int) and not spec.completion_only
    batch: list[tuple[list[int], int]] = []
    iterator = _progress(rows, progress=progress, total=total)
    first = True

    def consume(window: list[int], prompt_tokens: int) -> None:
        nonlocal windows, tokens
        tokens += len(window)
        if scored_token_count(len(window), prompt_tokens) <= 0:
            return
        batch.append((window, prompt_tokens))
        windows += 1
        if len(batch) >= batch_size:
            _flush()

    def _flush() -> None:
        nonlocal bits, scored
        if not batch:
            return
        got_bits, got_scored = _batch_bits(model, batch, pad_id, device, torch)
        bits += got_bits
        scored += got_scored
        batch.clear()

    for row in iterator:
        if not isinstance(row, Mapping):
            raise TypeError("each dataset row must be a mapping of column names")
        token_ids, prompt_tokens = render_ids(row, tokenizer, spec)
        examples += 1
        if spec.completion_only:
            for window, local_prompt in chunk_with_prompt(token_ids, prompt_tokens, window_tokens):
                consume(window, local_prompt)
        else:
            assert packer is not None
            if separate_docs and not first:
                token_ids = [eos_id] + token_ids
            first = False
            for window in packer.push(token_ids):
                consume(window, 0)
    if packer is not None:
        for window in packer.finish():
            consume(window, 0)
    _flush()
    if examples == 0 or scored == 0:
        raise ValueError("the dataset produced no scored tokens")
    return BitMeasurement(
        bits=bits,
        tokens=tokens,
        scored_tokens=scored,
        examples=examples,
        windows=windows,
        window_tokens=window_tokens,
        formatting=spec.description,
        completion_only=spec.completion_only,
    )


def _batch_bits(model, batch: list[tuple[list[int], int]], pad_id: int, device, torch) -> tuple[float, int]:
    import torch.nn.functional as F

    width = max(len(token_ids) for token_ids, _prompt in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros((len(batch), width), dtype=torch.long, device=device)
    label_keep = torch.zeros((len(batch), width), dtype=torch.bool, device=device)
    for row, (token_ids, prompt_tokens) in enumerate(batch):
        length = len(token_ids)
        input_ids[row, :length] = torch.tensor(token_ids, dtype=torch.long, device=device)
        attention[row, :length] = 1
        start = max(prompt_tokens, 1)
        if start < length:
            label_keep[row, start:length] = True
    with torch.inference_mode():
        try:
            output = model(input_ids=input_ids, attention_mask=attention, use_cache=False)
        except TypeError:
            output = model(input_ids=input_ids, attention_mask=attention)
    logits = output.logits if hasattr(output, "logits") else output[0]
    logits = logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    keep = label_keep[:, 1:]
    vocab = logits.size(-1)
    nats = F.cross_entropy(
        logits.reshape(-1, vocab),
        labels.reshape(-1),
        reduction="none",
    ).view(labels.shape)
    bits = float((nats * keep).sum().item() / math.log(2.0))
    return bits, int(keep.sum().item())


def _pad_id(tokenizer) -> int:
    pad = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pad, int):
        return pad
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        return eos
    return 0


def _is_hf_dataset(dataset) -> bool:
    return hasattr(dataset, "column_names") or (
        hasattr(dataset, "features") and hasattr(dataset, "select")
    )


def _columns_from_dataset(dataset) -> list[str]:
    features = getattr(dataset, "features", None)
    if features is not None:
        return list(features)
    column_names = getattr(dataset, "column_names", None)
    if isinstance(column_names, list):
        return column_names
    raise ValueError("pass a Hugging Face dataset, or a list of row dicts")


def _columns_from_rows(rows: Sequence) -> list[str]:
    if not rows:
        raise ValueError("dataset is empty")
    first = rows[0]
    if not isinstance(first, Mapping):
        raise TypeError("each dataset row must be a mapping of column names")
    return list(first)


def _sample_dataset(dataset, max_samples: int, seed: int):
    import random

    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    return dataset.select(indices[:max_samples])


def _sample_sequence(rows: Sequence, max_samples: int, seed: int):
    import random

    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    return [rows[index] for index in indices[:max_samples]]


def _take(rows: Iterable, max_samples: int) -> Iterator:
    for index, row in enumerate(rows):
        if index >= max_samples:
            break
        yield row


def _progress_total(max_samples: int | None, n_total: int | None) -> int | None:
    if max_samples is not None and n_total is not None:
        return min(max_samples, n_total)
    return max_samples if max_samples is not None else n_total


def _len_or_none(dataset) -> int | None:
    try:
        return len(dataset)
    except TypeError:
        return None


def _progress(rows: Iterable, progress: bool, total: int | None) -> Iterable:
    if not progress:
        return rows
    try:
        from tqdm import tqdm
    except ImportError:
        return rows
    return tqdm(rows, total=total, desc="Measuring bits", unit="ex")

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from lorarank.capacity import (
    RankEstimate,
    fit_capacity_scale,
    invert_rank,
    low_rank_bits_per_parameter_of,
    paper_lora_alpha,
    total_capacity_bits,
    validation_ranks,
)
from lorarank.measure import BitMeasurement, measure_dataset_bits
from lorarank.modules import MatrixSpec, collect_matrices, shape_groups, unwrap_base_model


@dataclass
class RankPrediction:
    model: str
    dataset: str
    bits: float
    tokens: int
    scored_tokens: int
    examples: int
    bits_per_token: float
    formatting: str
    completion_only: bool
    window_tokens: int
    extrapolated: bool
    examples_in_split: int | None
    targets: str
    matrices: list[MatrixSpec]
    estimate: RankEstimate
    low_rank_bits_per_parameter: float
    validation_ranks: list[int]
    lora_alpha: int
    warnings: list[str] = field(default_factory=list)

    @property
    def recommended_rank(self) -> int:
        return self.estimate.recommended_rank

    @property
    def rank(self) -> float:
        return self.estimate.rank

    def target_module_suffixes(self) -> list[str]:
        suffixes = {matrix.name.rsplit(".", 1)[-1] for matrix in self.matrices}
        return sorted(suffixes)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["target_modules"] = self.target_module_suffixes()
        payload["shape_groups"] = [
            {"suffix": suffix, "count": count, "out_features": out_features, "in_features": in_features}
            for suffix, count, out_features, in_features in shape_groups(self.matrices)
        ]
        return payload


def predict_lora_rank(
    model_name: str,
    dataset_name: str,
    *,
    dataset_config: str | None = None,
    split: str = "train",
    data_files: str | list[str] | None = None,
    text_column: str | None = None,
    messages_column: str | None = None,
    prompt_column: str | None = None,
    response_column: str | None = None,
    completion_only: bool = False,
    targets: str | list[str] = "all-linear",
    max_samples: int | None = None,
    extrapolate: bool = False,
    max_length: int | None = None,
    batch_size: int = 4,
    capacity_scale: float = 1.0,
    seed: int = 0,
    device: str | None = None,
    dtype: str | None = None,
    trust_remote_code: bool = False,
    progress: bool = True,
    model=None,
    tokenizer=None,
    dataset=None,
) -> RankPrediction:
    """Measure a dataset under a base model and invert the LoRA capacity curve.

    Pass ``model`` and ``tokenizer`` to skip loading. Pass ``dataset`` to skip
    the Hub download. ``capacity_scale`` multiplies the additive theory; leave
    it at 1 unless a calibration run on this model and these target modules
    showed extra capacity from adapting layers together.
    """

    loaded_model = model
    if loaded_model is None or tokenizer is None:
        loaded_model, tokenizer = load_causal_lm(
            model_name,
            device=device,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
    else:
        loaded_model = unwrap_base_model(loaded_model)
    if dataset is None:
        dataset = load_hf_dataset(
            dataset_name,
            dataset_config=dataset_config,
            split=split,
            data_files=data_files,
        )
    measurement = measure_dataset_bits(
        loaded_model,
        tokenizer,
        dataset,
        text_column=text_column,
        messages_column=messages_column,
        prompt_column=prompt_column,
        response_column=response_column,
        completion_only=completion_only,
        max_samples=max_samples,
        max_length=max_length,
        batch_size=batch_size,
        seed=seed,
        progress=progress,
    )
    matrices = collect_matrices(loaded_model, targets)
    return prediction_from_measurement(
        measurement,
        matrices,
        model_name=model_name,
        dataset_name=_dataset_label(dataset_name, dataset_config, split),
        targets=_targets_label(targets),
        capacity_scale=capacity_scale,
        extrapolate=extrapolate,
    )


def prediction_from_measurement(
    measurement: BitMeasurement,
    matrices: list[MatrixSpec],
    *,
    model_name: str,
    dataset_name: str,
    targets: str,
    capacity_scale: float = 1.0,
    extrapolate: bool = False,
) -> RankPrediction:
    factor = 1.0
    if extrapolate and measurement.extrapolated_bits is not None and measurement.bits > 0:
        factor = measurement.extrapolated_bits / measurement.bits
    bits = measurement.bits * factor
    shapes = [matrix.shape for matrix in matrices]
    estimate = invert_rank(bits, shapes, scale=capacity_scale)
    warnings = list(measurement.warnings)
    if extrapolate and measurement.extrapolated_bits is None:
        warnings.append("extrapolation was requested, but the full split length is unknown")
    elif factor != 1.0:
        warnings.append(
            f"bit count extrapolated from {measurement.examples} of "
            f"{measurement.examples_in_split} examples"
        )
    elif measurement.extrapolated_bits is not None:
        warnings.append(
            "rank is for the measured sample. "
            "Pass extrapolate=True to scale bits by the full split length."
        )
    if capacity_scale == 1.0 and len(matrices) > 3:
        warnings.append(
            "capacity is the sum of per-matrix theory, which underestimates "
            "adapters that cover many layers. Engram measured about 2.5x this "
            "on a 24-layer MLP LoRA. Calibrate capacity_scale on one rank sweep "
            "before trusting a tight rank."
        )
    if not estimate.fits:
        warnings.append(
            "this dataset is larger than the full-rank capacity of the selected "
            "modules. A LoRA on these matrices cannot store all of it."
        )
    return RankPrediction(
        model=model_name,
        dataset=dataset_name,
        bits=bits,
        tokens=_scaled_count(measurement.tokens, factor),
        scored_tokens=_scaled_count(measurement.scored_tokens, factor),
        examples=measurement.examples_in_split if factor != 1.0 and measurement.examples_in_split else measurement.examples,
        bits_per_token=measurement.bits_per_token,
        formatting=measurement.formatting,
        completion_only=measurement.completion_only,
        window_tokens=measurement.window_tokens,
        extrapolated=bool(extrapolate and measurement.extrapolated_bits is not None),
        examples_in_split=measurement.examples_in_split,
        targets=targets,
        matrices=matrices,
        estimate=estimate,
        low_rank_bits_per_parameter=low_rank_bits_per_parameter_of(shapes),
        validation_ranks=validation_ranks(estimate),
        lora_alpha=paper_lora_alpha(),
        warnings=warnings,
    )


def load_causal_lm(
    model_name: str,
    *,
    device: str | None = None,
    dtype: str | None = None,
    trust_remote_code: bool = False,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = _dtype(dtype, torch)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if getattr(model, "hf_device_map", None) is None:
        model.to(device)
    model.eval()
    return model, tokenizer


def load_hf_dataset(
    dataset_name: str,
    *,
    dataset_config: str | None = None,
    split: str = "train",
    data_files: str | list[str] | None = None,
):
    from datasets import load_dataset

    kwargs = {"split": split}
    if dataset_config is not None:
        kwargs["name"] = dataset_config
    if data_files is not None:
        kwargs["data_files"] = data_files
    return load_dataset(dataset_name, **kwargs)


def format_report(prediction: RankPrediction) -> str:
    estimate = prediction.estimate
    size = _format_bytes(prediction.bits / 8.0)
    lines = [
        f"Model: {prediction.model}",
        f"Dataset: {prediction.dataset}",
        f"Formatting: {prediction.formatting}",
        "Examples: "
        + (
            f"{prediction.examples_in_split} (scaled from a sample)"
            if prediction.extrapolated and prediction.examples_in_split is not None
            else (
                f"{prediction.examples} of {prediction.examples_in_split}"
                if prediction.examples_in_split is not None
                and prediction.examples != prediction.examples_in_split
                else f"{prediction.examples}"
            )
        ),
        f"Tokens: {prediction.tokens:,}",
        f"Scored tokens: {prediction.scored_tokens:,}",
        f"Dataset size: {size} ({prediction.bits:,.0f} bits)",
        f"Bits per token: {prediction.bits_per_token:.3f}",
        f"Window: {prediction.window_tokens} tokens",
        "",
        f"Targets: {prediction.targets} ({len(prediction.matrices)} matrices)",
    ]
    for suffix, count, out_features, in_features in shape_groups(prediction.matrices):
        lines.append(f"  {suffix}: {count} x ({out_features}, {in_features})")
    lines.extend(
        [
            f"LoRA parameters per rank: {estimate.parameters_per_rank:,}",
            f"Low-rank theory: {prediction.low_rank_bits_per_parameter:.3f} bits/parameter",
            f"Capacity scale: {estimate.capacity_scale:g}",
            "",
            f"Predicted rank: {estimate.rank:.2f}",
            f"Recommended rank: {estimate.recommended_rank}",
            f"LoRA alpha: {prediction.lora_alpha}",
            f"Parameters at rank {estimate.recommended_rank}: {estimate.parameters_at_recommended:,}",
            "Capacity at that rank: "
            + _format_bytes(estimate.capacity_at_recommended / 8.0)
            + f" ({estimate.capacity_at_recommended:,.0f} bits)",
            f"Full-rank capacity of these modules: {_format_bytes(estimate.full_capacity_bits / 8.0)}",
            "Fits: " + ("yes" if estimate.fits else "no"),
        ]
    )
    if prediction.validation_ranks:
        sweep = prediction.validation_ranks
        if sweep[-1] - sweep[0] + 1 == len(sweep):
            sweep_text = f"{sweep[0]}..{sweep[-1]}"
        else:
            sweep_text = ", ".join(str(rank) for rank in sweep)
        lines.append(
            f"Validation sweep: ranks {sweep_text} "
            "(smallest rank that stores 95% of the dataset)"
        )
    lines.append("")
    lines.append("PEFT targets: " + ", ".join(prediction.target_module_suffixes()))
    if prediction.warnings:
        lines.append("")
        lines.append("Notes:")
        lines.extend(f"- {warning}" for warning in prediction.warnings)
    return "\n".join(lines)


def calibrate_scale(
    observations: list[tuple[float, float]],
    matrices: list[MatrixSpec],
) -> float:
    """Scale that matches theory to measured ``(rank, stored_bits)`` points."""

    return fit_capacity_scale(observations, [matrix.shape for matrix in matrices])


def capacity_curve(
    matrices: list[MatrixSpec],
    ranks: list[int],
    scale: float = 1.0,
) -> list[tuple[int, float]]:
    shapes = [matrix.shape for matrix in matrices]
    return [(rank, total_capacity_bits(shapes, rank, scale)) for rank in ranks]


def _dataset_label(name: str, config: str | None, split: str) -> str:
    if config:
        return f"{name}/{config}[{split}]"
    return f"{name}[{split}]"


def _targets_label(targets: str | list[str]) -> str:
    if isinstance(targets, str):
        return targets
    return ",".join(targets)


def _dtype(name: str | None, torch):
    if name is None:
        if torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    table = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    try:
        return table[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown dtype {name!r}") from exc


def _scaled_count(value: int, factor: float) -> int:
    return int(round(value * factor))


def _format_bytes(size: float) -> str:
    if size < 1000:
        return f"{size:.1f} B"
    if size < 1000**2:
        return f"{size / 1000:.2f} KB"
    if size < 1000**3:
        return f"{size / 1000**2:.2f} MB"
    return f"{size / 1000**3:.2f} GB"

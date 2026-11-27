
from __future__ import annotations

import argparse
import json
import sys

from lorarank.capacity import capacity_bits, full_capacity_bits, invert_rank, low_rank_bits_per_parameter
from lorarank.predict import format_report, predict_lora_rank


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lorarank",
        description=(
            "Predict the LoRA rank that fits a Hugging Face dataset, "
            "following Engram (2026), https://engram.com/blog/lora-size"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    predict = sub.add_parser("predict", help="measure a dataset and recommend a rank")
    predict.add_argument("--model", required=True, help="Hugging Face causal LM id or local path")
    predict.add_argument("--dataset", required=True, help="Hugging Face dataset id, or json/csv/parquet")
    predict.add_argument("--dataset-config", default=None, help="dataset configuration name")
    predict.add_argument("--split", default="train")
    predict.add_argument("--data-files", default=None, help="local file, for --dataset json|csv|parquet")
    predict.add_argument("--text-column", default=None)
    predict.add_argument("--messages-column", default=None)
    predict.add_argument("--prompt-column", default=None)
    predict.add_argument("--response-column", default=None)
    predict.add_argument(
        "--completion-only",
        action="store_true",
        help="score response tokens only, which is what a standard SFT loss trains",
    )
    predict.add_argument(
        "--targets",
        default="all-linear",
        help="all-linear, mlp, attention, v_proj, qv, or comma-separated suffixes",
    )
    predict.add_argument("--max-samples", type=int, default=None)
    predict.add_argument(
        "--extrapolate",
        action="store_true",
        help="scale the measured bits by the full split length",
    )
    predict.add_argument("--max-length", type=int, default=None, help="token window (default: min(context, 2048))")
    predict.add_argument("--batch-size", type=int, default=4)
    predict.add_argument(
        "--capacity-scale",
        type=float,
        default=1.0,
        help="multiply additive theory; use >1 after calibrating multi-layer capacity",
    )
    predict.add_argument("--seed", type=int, default=0)
    predict.add_argument("--device", default=None)
    predict.add_argument("--dtype", default=None, help="float32, float16, or bfloat16")
    predict.add_argument("--trust-remote-code", action="store_true")
    predict.add_argument("--json", action="store_true", dest="as_json")
    predict.add_argument("--plot", default=None, metavar="DIR", help="write the paper's charts into this directory")

    capacity = sub.add_parser("capacity", help="bits stored by one matrix at a rank")
    capacity.add_argument("--out", type=int, required=True, help="out features (rows of W)")
    capacity.add_argument("--in", dest="in_features", type=int, required=True, help="in features (columns of W)")
    capacity.add_argument("--rank", type=float, default=None)
    capacity.add_argument("--bits", type=float, default=None, help="invert: rank that stores this many bits")

    chart = sub.add_parser("plot", help="draw the capacity, rank, and dataset-size charts")
    chart.add_argument(
        "--matrix",
        nargs=2,
        type=int,
        action="append",
        required=True,
        metavar=("OUT", "IN"),
        help="one adapted matrix; repeat for every Linear the LoRA trains",
    )
    chart.add_argument("--bits", type=float, default=None, help="dataset size in bits, marked on the charts")
    chart.add_argument("--tokens", type=int, default=None, help="dataset token count, for the size chart")
    chart.add_argument("--name", default="dataset", help="label for the dataset marker")
    chart.add_argument("--capacity-scale", type=float, default=1.0)
    chart.add_argument(
        "--measured-rank",
        type=float,
        default=None,
        help="rank that actually fit this dataset, drawn against the prediction",
    )
    chart.add_argument("--save", required=True, metavar="DIR", help="directory for the PNG files")

    args = parser.parse_args(argv)
    try:
        if args.command == "capacity":
            _run_capacity(args)
        elif args.command == "plot":
            _run_plot(args)
        else:
            _run_predict(args)
    except (ValueError, OSError, KeyError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_predict(args) -> None:
    targets: str | list[str] = args.targets
    if "," in args.targets:
        targets = [part.strip() for part in args.targets.split(",") if part.strip()]
    prediction = predict_lora_rank(
        args.model,
        args.dataset,
        dataset_config=args.dataset_config,
        split=args.split,
        data_files=args.data_files,
        text_column=args.text_column,
        messages_column=args.messages_column,
        prompt_column=args.prompt_column,
        response_column=args.response_column,
        completion_only=args.completion_only,
        targets=targets,
        max_samples=args.max_samples,
        extrapolate=args.extrapolate,
        max_length=args.max_length,
        batch_size=args.batch_size,
        capacity_scale=args.capacity_scale,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
    )
    if args.as_json:
        print(json.dumps(prediction.to_dict(), indent=2))
    else:
        print(format_report(prediction))
    if args.plot:
        from lorarank.plot import save_prediction_figures

        paths = save_prediction_figures(prediction, args.plot)
        print("\nFigures:")
        for path in paths:
            print(f"  {path}")


def _run_plot(args) -> None:
    from lorarank.plot import save_figures

    shapes = [(out, inp) for out, inp in args.matrix]
    paths = save_figures(
        shapes,
        args.save,
        scale=args.capacity_scale,
        dataset_bits=args.bits,
        tokens=args.tokens,
        dataset_name=args.name,
        measured_rank=args.measured_rank,
    )
    for path in paths:
        print(path)


def _run_capacity(args) -> None:
    if args.bits is None and args.rank is None:
        raise ValueError("pass --rank, or --bits to invert the curve")
    if args.bits is not None:
        estimate = invert_rank(args.bits, [(args.out, args.in_features)])
        print(f"predicted rank: {estimate.rank:.4f}")
        print(f"recommended rank: {estimate.recommended_rank}")
        print(f"fits: {'yes' if estimate.fits else 'no'}")
        print(f"full-rank capacity: {estimate.full_capacity_bits:.1f} bits")
        return
    exact = capacity_bits(args.out, args.in_features, args.rank)
    print(f"capacity: {exact:.2f} bits")
    print(f"full rank: {full_capacity_bits(args.out, args.in_features):.2f} bits")
    print(f"low-rank bits/parameter: {low_rank_bits_per_parameter(args.out, args.in_features):.4f}")


if __name__ == "__main__":
    raise SystemExit(main())

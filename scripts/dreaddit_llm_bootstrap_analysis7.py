"""Compare saved zero-shot LLM predictions with experiments 1-4.

This script makes no API requests. It loads the complete Experiment 5 JSONL
checkpoint, recreates the four TF-IDF + Logistic Regression predictions, and
uses paired post-level bootstrap resampling to estimate test-sample
uncertainty.

Example:
    py scripts/dreaddit_llm_bootstrap_analysis7.py
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path
from typing import TextIO

import numpy as np
import pandas as pd

from dreaddit_ablation_common import load_dataset
from dreaddit_bootstrap_analysis6 import (
    METRICS,
    VARIANTS,
    build_cluster_index,
    calculate_metrics,
    percentile_interval,
    sample_indices,
    train_and_predict,
)


LLM_KEY = "llm_zero_shot"
LLM_LABEL = "Zero-shot LLM"


class Tee:
    """Write the same text to the terminal and a report file."""

    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent.parent
    output_dir = project_dir / "outputs"
    parser = argparse.ArgumentParser(
        description=(
            "Compare saved Experiment 5 LLM predictions with experiments 1-4 "
            "using paired post-level bootstrap resampling. No API calls."
        )
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=project_dir / "dreaddit-train.csv",
        help="Official Dreaddit training CSV",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=project_dir / "dreaddit-test.csv",
        help="Official Dreaddit test CSV",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=output_dir / "llm_predictions5.jsonl",
        help="Complete Experiment 5 prediction checkpoint",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=1_000,
        help="Number of bootstrap replicates (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Bootstrap random seed (default: 2026)",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=20_000,
        help="Maximum TF-IDF vocabulary size (default: 20000)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=output_dir / "output7.txt",
        help="Human-readable summary report",
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=output_dir / "bootstrap_metrics7.csv",
        help="Per-replicate metrics for all five models",
    )
    parser.add_argument(
        "--differences-csv",
        type=Path,
        default=output_dir / "bootstrap_differences7.csv",
        help="Per-replicate LLM-minus-LR paired differences",
    )
    parser.add_argument(
        "--report-title",
        default="Experiment 7: Saved LLM vs LR paired bootstrap",
        help="Heading written to the report",
    )
    parser.add_argument(
        "--llm-label",
        default=LLM_LABEL,
        help="Reader-facing label for the saved LLM predictions",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_llm_predictions(
    checkpoint: Path, test: pd.DataFrame, test_path: Path
) -> tuple[np.ndarray, dict[str, object]]:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"LLM checkpoint not found: {checkpoint}")

    metadata_path = checkpoint.with_suffix(checkpoint.suffix + ".metadata.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    expected_hash = file_sha256(test_path)
    if metadata.get("test_file_sha256") != expected_hash:
        raise ValueError(
            "Checkpoint metadata does not match the supplied test CSV."
        )
    if metadata.get("requested_row_count") != len(test):
        raise ValueError(
            "Checkpoint row count does not match the supplied test CSV."
        )

    records: dict[int, bool] = {}
    with checkpoint.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                row_index = int(item["row_index"])
                stressed = item["stressed"]
                if not isinstance(stressed, bool):
                    raise TypeError("stressed must be boolean")
                expected_post_hash = hashlib.sha256(
                    str(test.iloc[row_index]["post_id"]).encode("utf-8")
                ).hexdigest()
                if item.get("post_id_sha256") != expected_post_hash:
                    raise ValueError("post ID hash mismatch")
                if row_index in records:
                    raise ValueError("duplicate row index")
            except (
                IndexError,
                KeyError,
                TypeError,
                ValueError,
                json.JSONDecodeError,
            ) as exc:
                raise ValueError(
                    f"Invalid checkpoint entry at line {line_number}: {exc}"
                ) from exc
            records[row_index] = stressed

    expected_indices = set(range(len(test)))
    if set(records) != expected_indices:
        missing = len(expected_indices.difference(records))
        extra = len(set(records).difference(expected_indices))
        raise ValueError(
            f"Checkpoint is incomplete or misaligned: {missing} missing, "
            f"{extra} extra row indices."
        )

    predictions = np.array(
        [int(records[index]) for index in range(len(test))], dtype=int
    )
    return predictions, metadata


def print_full_results(
    full_results: pd.DataFrame,
) -> None:
    print("\n=== Full official test-set point estimates ===")
    print(
        f"{'Model':<30} {'Accuracy':>9} {'Precision':>10} "
        f"{'Recall':>9} {'Stress F1':>10} {'Macro F1':>9}"
    )
    for row in full_results.itertuples(index=False):
        print(
            f"{row.model_label:<30} "
            f"{row.accuracy:>9.4f} "
            f"{row.stress_precision:>10.4f} "
            f"{row.stress_recall:>9.4f} "
            f"{row.stress_f1:>10.4f} "
            f"{row.macro_f1:>9.4f}"
        )


def print_bootstrap_summary(
    metrics: pd.DataFrame, model_labels: dict[str, str]
) -> None:
    print("\n=== Bootstrap summary: mean, SD, and percentile 95% interval ===")
    for model_key, model_label in model_labels.items():
        print(f"\n{model_label}")
        subset = metrics.loc[metrics["model"] == model_key]
        for metric in METRICS:
            values = subset[metric]
            lower, upper = percentile_interval(values)
            print(
                f"  {metric:<18} "
                f"mean={values.mean():.4f} "
                f"SD={values.std(ddof=1):.4f} "
                f"95% interval=[{lower:.4f}, {upper:.4f}]"
            )


def print_difference_summary(
    differences: pd.DataFrame,
    model_labels: dict[str, str],
    llm_label: str,
) -> None:
    print(f"\n=== Paired differences: {llm_label} minus LR variant ===")
    print(f"Positive values favor {llm_label}.")
    for reference_key, reference_label in model_labels.items():
        if reference_key == LLM_KEY:
            continue
        print(f"\n{llm_label} - {reference_label}")
        subset = differences.loc[
            differences["reference_model"] == reference_key
        ]
        for metric in METRICS:
            values = subset[metric]
            lower, upper = percentile_interval(values)
            print(
                f"  {metric:<18} "
                f"mean_delta={values.mean():+.4f} "
                f"SD={values.std(ddof=1):.4f} "
                f"95% interval=[{lower:+.4f}, {upper:+.4f}] "
                f"P(delta>0)={(values > 0).mean():.3f}"
            )


def main() -> int:
    args = parse_args()
    if args.iterations < 2:
        print("Error: --iterations must be at least 2.", file=sys.stderr)
        return 1
    if args.max_features < 1:
        print("Error: --max-features must be positive.", file=sys.stderr)
        return 1

    try:
        train = load_dataset(args.train, "Training set")
        test = load_dataset(args.test, "Test set")
        if set(train["post_id"]).intersection(test["post_id"]):
            raise ValueError(
                "Train and test contain shared post_id values."
            )
        llm_predictions, metadata = load_llm_predictions(
            args.checkpoint, test, args.test
        )
    except (
        FileNotFoundError,
        ValueError,
        json.JSONDecodeError,
        pd.errors.ParserError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    model_labels = {
        variant.key: variant.label for variant in VARIANTS
    }
    model_labels[LLM_KEY] = args.llm_label
    predictions: dict[str, np.ndarray] = {}
    y_test = test["label"].to_numpy()

    for variant in VARIANTS:
        print(f"Training and predicting: {variant.label}")
        predictions[variant.key] = train_and_predict(
            train, test, variant, args.max_features
        )
    predictions[LLM_KEY] = llm_predictions

    full_records: list[dict[str, float | str]] = []
    for model_key, model_predictions in predictions.items():
        full_records.append(
            {
                "model": model_key,
                "model_label": model_labels[model_key],
                **calculate_metrics(y_test, model_predictions),
            }
        )

    _, clusters = build_cluster_index(test)
    rng = np.random.default_rng(args.seed)
    metric_records: list[dict[str, float | int | str]] = []
    difference_records: list[dict[str, float | int | str]] = []

    for iteration in range(1, args.iterations + 1):
        sampled = sample_indices(
            rng=rng,
            row_count=len(test),
            bootstrap_unit="post",
            clusters=clusters,
        )
        sampled_true = y_test[sampled]
        iteration_metrics: dict[str, dict[str, float]] = {}

        for model_key, model_predictions in predictions.items():
            scores = calculate_metrics(
                sampled_true, model_predictions[sampled]
            )
            iteration_metrics[model_key] = scores
            metric_records.append(
                {
                    "iteration": iteration,
                    "model": model_key,
                    "sampled_rows": len(sampled),
                    **scores,
                }
            )

        llm_scores = iteration_metrics[LLM_KEY]
        for variant in VARIANTS:
            reference_scores = iteration_metrics[variant.key]
            difference_records.append(
                {
                    "iteration": iteration,
                    "reference_model": variant.key,
                    **{
                        metric: llm_scores[metric] - reference_scores[metric]
                        for metric in METRICS
                    },
                }
            )

    full_results = pd.DataFrame(full_records)
    bootstrap_metrics = pd.DataFrame(metric_records)
    paired_differences = pd.DataFrame(difference_records)

    for path in (args.output, args.metrics_csv, args.differences_csv):
        path.parent.mkdir(parents=True, exist_ok=True)
    bootstrap_metrics.to_csv(args.metrics_csv, index=False)
    paired_differences.to_csv(args.differences_csv, index=False)

    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        with contextlib.redirect_stdout(Tee(sys.stdout, output_file)):
            print(f"=== {args.report_title} ===")
            print("API requests during bootstrap: 0")
            print(f"Training rows:           {len(train):,} (unchanged)")
            print(f"Test rows:               {len(test):,}")
            print(f"Unique test posts:       {test['post_id'].nunique():,}")
            print("Bootstrap unit:          post_id cluster")
            print(f"Bootstrap replicates:    {args.iterations:,}")
            print(f"Random seed:             {args.seed}")
            print(f"Saved LLM model:         {metadata.get('model', 'unknown')}")
            print(
                f"Saved prompt version:     "
                f"{metadata.get('prompt_version', 'unknown')}"
            )
            print(
                "All predictions were fixed before resampling; LR models were "
                "trained once and the LLM was not called."
            )
            print_full_results(full_results)
            print_bootstrap_summary(bootstrap_metrics, model_labels)
            print_difference_summary(
                paired_differences, model_labels, args.llm_label
            )
            print(
                "\nCAVEAT: This analysis estimates uncertainty from the fixed "
                "Dreaddit test sample. It does not estimate LLM run-to-run "
                "variability, prompt variability, model-version variability, "
                "training variability, or out-of-domain generalization."
            )
            print(f"\nReport saved to:            {args.output}")
            print(f"Per-replicate metrics:      {args.metrics_csv}")
            print(f"Paired difference records:  {args.differences_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

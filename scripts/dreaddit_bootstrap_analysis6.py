"""Paired cluster-bootstrap analysis for Dreaddit experiments 1-4.

The four TF-IDF + Logistic Regression variants are trained once on the
unchanged official training set and evaluated on the full official test set.
Uncertainty is then estimated by repeatedly sampling test-set post IDs with
replacement. The same sampled observations are used for every model in each
replicate, enabling paired comparisons.

This measures uncertainty from the available test sample. It does not measure
training randomness, prompt/model variability, or generalization to a new
platform or population.

Example:
    py scripts/dreaddit_bootstrap_analysis6.py
    py scripts/dreaddit_bootstrap_analysis6.py --iterations 1000
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from dreaddit_ablation_common import clean_text, load_dataset


METRICS = (
    "accuracy",
    "stress_precision",
    "stress_recall",
    "stress_f1",
    "macro_f1",
)


@dataclass(frozen=True)
class Variant:
    key: str
    label: str
    remove_urls: bool
    remove_pronouns: bool


VARIANTS = (
    Variant("original", "Original baseline", False, False),
    Variant("no_url", "Remove URL artifacts", True, False),
    Variant("no_pronouns", "Remove personal pronouns", False, True),
    Variant("no_url_or_pronouns", "Remove URLs and pronouns", True, True),
)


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
            "Run paired bootstrap uncertainty analysis for Dreaddit "
            "experiments 1-4."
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
        "--iterations",
        type=int,
        default=50,
        help="Number of bootstrap replicates (default: 50)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Bootstrap random seed (default: 2026)",
    )
    parser.add_argument(
        "--bootstrap-unit",
        choices=("post", "row"),
        default="post",
        help=(
            "Resample unique post IDs (recommended) or individual rows "
            "(default: post)"
        ),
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
        default=output_dir / "output6.txt",
        help="Human-readable summary report",
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=output_dir / "bootstrap_metrics6.csv",
        help="Per-replicate metric output",
    )
    parser.add_argument(
        "--differences-csv",
        type=Path,
        default=output_dir / "bootstrap_differences6.csv",
        help="Per-replicate paired differences from the original baseline",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.iterations < 2:
        raise ValueError("--iterations must be at least 2.")
    if args.max_features < 1:
        raise ValueError("--max-features must be positive.")


def prepare_text(
    frame: pd.DataFrame, *, remove_urls: bool, remove_pronouns: bool
) -> pd.Series:
    text = frame["text"].astype(str).map(
        lambda value: clean_text(value, remove_urls, remove_pronouns)
    )
    if text.eq("").any():
        raise ValueError("Preprocessing produced an empty document.")
    return text


def train_and_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    variant: Variant,
    max_features: int,
) -> np.ndarray:
    train_text = prepare_text(
        train,
        remove_urls=variant.remove_urls,
        remove_pronouns=variant.remove_pronouns,
    )
    test_text = prepare_text(
        test,
        remove_urls=variant.remove_urls,
        remove_pronouns=variant.remove_pronouns,
    )
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=max_features,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(train_text)
    x_test = vectorizer.transform(test_text)
    model = LogisticRegression(
        solver="liblinear",
        max_iter=1_000,
        random_state=42,
    )
    model.fit(x_train, train["label"].to_numpy())
    return model.predict(x_test)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "stress_precision": precision_score(
            y_true, y_pred, pos_label=1, zero_division=0
        ),
        "stress_recall": recall_score(
            y_true, y_pred, pos_label=1, zero_division=0
        ),
        "stress_f1": f1_score(
            y_true, y_pred, pos_label=1, zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
    }


def build_cluster_index(test: pd.DataFrame) -> tuple[np.ndarray, list[np.ndarray]]:
    post_ids = test["post_id"].astype(str).unique()
    positions = np.arange(len(test))
    clusters = [
        positions[test["post_id"].astype(str).to_numpy() == post_id]
        for post_id in post_ids
    ]
    return post_ids, clusters


def sample_indices(
    *,
    rng: np.random.Generator,
    row_count: int,
    bootstrap_unit: str,
    clusters: list[np.ndarray],
) -> np.ndarray:
    if bootstrap_unit == "row":
        return rng.integers(0, row_count, size=row_count)

    sampled_cluster_numbers = rng.integers(
        0, len(clusters), size=len(clusters)
    )
    return np.concatenate(
        [clusters[cluster_number] for cluster_number in sampled_cluster_numbers]
    )


def percentile_interval(values: pd.Series) -> tuple[float, float]:
    lower, upper = np.percentile(values.to_numpy(), [2.5, 97.5])
    return float(lower), float(upper)


def print_full_test_results(full_results: pd.DataFrame) -> None:
    print("=== Full official test-set point estimates ===")
    print(
        f"{'Experiment':<30} {'Accuracy':>9} {'Precision':>10} "
        f"{'Recall':>9} {'Stress F1':>10} {'Macro F1':>9}"
    )
    for row in full_results.itertuples(index=False):
        print(
            f"{row.variant_label:<30} "
            f"{row.accuracy:>9.4f} "
            f"{row.stress_precision:>10.4f} "
            f"{row.stress_recall:>9.4f} "
            f"{row.stress_f1:>10.4f} "
            f"{row.macro_f1:>9.4f}"
        )


def print_bootstrap_summary(metrics: pd.DataFrame) -> None:
    print("\n=== Bootstrap summary: mean, SD, and percentile 95% interval ===")
    for variant in VARIANTS:
        print(f"\n{variant.label}")
        subset = metrics.loc[metrics["variant"] == variant.key]
        for metric in METRICS:
            values = subset[metric]
            lower, upper = percentile_interval(values)
            print(
                f"  {metric:<18} "
                f"mean={values.mean():.4f} "
                f"SD={values.std(ddof=1):.4f} "
                f"95% interval=[{lower:.4f}, {upper:.4f}]"
            )


def print_paired_summary(differences: pd.DataFrame) -> None:
    print("\n=== Paired differences versus Original baseline ===")
    print("Positive values favor the named ablation variant.")
    for variant in VARIANTS[1:]:
        print(f"\n{variant.label} - Original baseline")
        subset = differences.loc[differences["variant"] == variant.key]
        for metric in METRICS:
            values = subset[metric]
            lower, upper = percentile_interval(values)
            positive_share = float((values > 0).mean())
            print(
                f"  {metric:<18} "
                f"mean_delta={values.mean():+.4f} "
                f"SD={values.std(ddof=1):.4f} "
                f"95% interval=[{lower:+.4f}, {upper:+.4f}] "
                f"P(delta>0)={positive_share:.3f}"
            )


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        train = load_dataset(args.train, "Training set")
        test = load_dataset(args.test, "Test set")
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    overlap = set(train["post_id"]).intersection(test["post_id"])
    if overlap:
        print(
            "Error: train and test contain shared post_id values.",
            file=sys.stderr,
        )
        return 1

    predictions: dict[str, np.ndarray] = {}
    full_records: list[dict[str, float | str]] = []
    y_test = test["label"].to_numpy()
    for variant in VARIANTS:
        print(f"Training and predicting: {variant.label}")
        predicted = train_and_predict(
            train, test, variant, args.max_features
        )
        predictions[variant.key] = predicted
        full_records.append(
            {
                "variant": variant.key,
                "variant_label": variant.label,
                **calculate_metrics(y_test, predicted),
            }
        )

    _, clusters = build_cluster_index(test)
    rng = np.random.default_rng(args.seed)
    bootstrap_records: list[dict[str, float | int | str]] = []
    difference_records: list[dict[str, float | int | str]] = []

    for iteration in range(1, args.iterations + 1):
        sampled = sample_indices(
            rng=rng,
            row_count=len(test),
            bootstrap_unit=args.bootstrap_unit,
            clusters=clusters,
        )
        sampled_true = y_test[sampled]
        iteration_metrics: dict[str, dict[str, float]] = {}
        for variant in VARIANTS:
            scores = calculate_metrics(
                sampled_true, predictions[variant.key][sampled]
            )
            iteration_metrics[variant.key] = scores
            bootstrap_records.append(
                {
                    "iteration": iteration,
                    "variant": variant.key,
                    "sampled_rows": len(sampled),
                    **scores,
                }
            )

        baseline_scores = iteration_metrics["original"]
        for variant in VARIANTS[1:]:
            difference_records.append(
                {
                    "iteration": iteration,
                    "variant": variant.key,
                    **{
                        metric: (
                            iteration_metrics[variant.key][metric]
                            - baseline_scores[metric]
                        )
                        for metric in METRICS
                    },
                }
            )

    full_results = pd.DataFrame(full_records)
    bootstrap_metrics = pd.DataFrame(bootstrap_records)
    paired_differences = pd.DataFrame(difference_records)

    for path in (args.output, args.metrics_csv, args.differences_csv):
        path.parent.mkdir(parents=True, exist_ok=True)
    bootstrap_metrics.to_csv(args.metrics_csv, index=False)
    paired_differences.to_csv(args.differences_csv, index=False)

    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        with contextlib.redirect_stdout(Tee(sys.stdout, output_file)):
            print("=== Experiment 6: Paired bootstrap analysis ===")
            print(f"Training rows:       {len(train):,} (unchanged)")
            print(f"Test rows:           {len(test):,}")
            print(f"Unique test posts:   {test['post_id'].nunique():,}")
            print(f"Bootstrap unit:      {args.bootstrap_unit}")
            print(f"Bootstrap replicates:{args.iterations:>7,}")
            print(f"Random seed:         {args.seed}")
            print(
                "Models were trained once; only test observations were "
                "resampled."
            )
            print_full_test_results(full_results)
            print_bootstrap_summary(bootstrap_metrics)
            print_paired_summary(paired_differences)
            print(
                "\nCAVEAT: These replicates are resamples of one fixed test "
                "set, not 50 independent experiments or datasets. With only "
                "50 replicates, percentile intervals are coarse and should be "
                "treated as exploratory. Use at least 1,000 replicates for a "
                "more stable final analysis."
            )
            print(f"\nReport saved to:            {args.output}")
            print(f"Per-replicate metrics:      {args.metrics_csv}")
            print(f"Paired difference records:  {args.differences_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

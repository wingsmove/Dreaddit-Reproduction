from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path
from typing import TextIO

try:
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install the required packages with:\n"
        "  python -m pip install pandas scikit-learn"
    ) from exc


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN = PROJECT_DIR / "dreaddit-train.csv"
DEFAULT_TEST = PROJECT_DIR / "dreaddit-test.csv"
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "output1.txt"
REQUIRED_COLUMNS = {"text", "label", "post_id"}


class Tee:
    """Write the same text to the terminal and an output file."""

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
    parser = argparse.ArgumentParser(
        description="Evaluate TF-IDF + Logistic Regression on official Dreaddit CSV files."
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=DEFAULT_TRAIN,
        help=f"Training CSV path (default: {DEFAULT_TRAIN})",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=DEFAULT_TEST,
        help=f"Test CSV path (default: {DEFAULT_TEST})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output report path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=20_000,
        help="Maximum TF-IDF vocabulary size (default: 20000)",
    )
    parser.add_argument(
        "--top-words",
        type=int,
        default=15,
        help="Number of highest-weight words to display per class (default: 15)",
    )
    return parser.parse_args()


def load_dataset(path: Path, split_name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{split_name} file not found: {path}")

    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(
            f"{split_name} is missing required columns: {sorted(missing)}"
        )

    if frame["text"].isna().any() or frame["text"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{split_name} contains empty text values.")

    numeric_labels = pd.to_numeric(frame["label"], errors="coerce")
    if numeric_labels.isna().any() or not set(numeric_labels.unique()).issubset({0, 1}):
        raise ValueError(f"{split_name} labels must contain only 0 and 1.")

    frame = frame.copy()
    frame["label"] = numeric_labels.astype(int)
    frame["post_id"] = frame["post_id"].astype(str)
    return frame


def print_dataset_summary(train: pd.DataFrame, test: pd.DataFrame) -> None:
    overlap = set(train["post_id"]).intersection(test["post_id"])

    print("=== Dataset summary ===")
    print(
        f"Train: {len(train):,} rows "
        f"(non-stress={int((train['label'] == 0).sum()):,}, "
        f"stress={int((train['label'] == 1).sum()):,})"
    )
    print(
        f"Test:  {len(test):,} rows "
        f"(non-stress={int((test['label'] == 0).sum()):,}, "
        f"stress={int((test['label'] == 1).sum()):,})"
    )
    print(f"Post IDs shared by train and test: {len(overlap):,}")
    if overlap:
        raise ValueError(
            "Data leakage detected: train and test contain shared post_id values."
        )


def run_analysis(args: argparse.Namespace) -> int:
    try:
        train = load_dataset(args.train, "Training set")
        test = load_dataset(args.test, "Test set")
        print_dataset_summary(train, test)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # fit_transform learns the vocabulary and IDF values from training text only.
    # transform reuses those learned values without learning from the test set.
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=args.max_features,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(train["text"].astype(str))
    x_test = vectorizer.transform(test["text"].astype(str))
    y_train = train["label"].to_numpy()
    y_test = test["label"].to_numpy()

    model = LogisticRegression(
        solver="liblinear",
        max_iter=1_000,
        random_state=42,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, pos_label=1, zero_division=0)
    recall = recall_score(y_test, predictions, pos_label=1, zero_division=0)
    stress_f1 = f1_score(y_test, predictions, pos_label=1, zero_division=0)
    macro_f1 = f1_score(y_test, predictions, average="macro", zero_division=0)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    print("\n=== Model ===")
    print("Text features: TF-IDF word unigrams + bigrams")
    print("Classifier:    Logistic Regression")
    print(f"Vocabulary:    {len(vectorizer.get_feature_names_out()):,} features")

    print("\n=== Test metrics ===")
    print(f"Accuracy:         {accuracy:.4f}")
    print(f"Stress Precision: {precision:.4f}")
    print(f"Stress Recall:    {recall:.4f}")
    print(f"Stress F1:        {stress_f1:.4f}")
    print(f"Macro F1:         {macro_f1:.4f}")

    tn, fp, fn, tp = matrix.ravel()
    print("\n=== Confusion matrix ===")
    print("                         Predicted")
    print("                     Non-stress  Stress")
    print(f"Actual Non-stress       {tn:4d}      {fp:4d}")
    print(f"Actual Stress           {fn:4d}      {tp:4d}")

    print("\n=== Classification report ===")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Non-stress", "Stress"],
            digits=4,
            zero_division=0,
        )
    )

    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]
    count = max(0, min(args.top_words, len(feature_names)))
    if count:
        non_stress_indices = coefficients.argsort()[:count]
        stress_indices = coefficients.argsort()[-count:][::-1]

        print(f"=== Top {count} features associated with Stress ===")
        for index in stress_indices:
            print(f"{feature_names[index]:<30} {coefficients[index]: .4f}")

        print(f"\n=== Top {count} features associated with Non-stress ===")
        for index in non_stress_indices:
            print(f"{feature_names[index]:<30} {coefficients[index]: .4f}")

    print(
        "\nInterpretation warning: feature weights show statistical associations "
        "in this dataset, not causes or clinical diagnoses."
    )
    return 0


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        with contextlib.redirect_stdout(Tee(sys.stdout, output_file)):
            result = run_analysis(args)
            if result == 0:
                print(f"\nReport saved to: {args.output}")
            return result


if __name__ == "__main__":
    raise SystemExit(main())

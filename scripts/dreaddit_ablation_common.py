"""Shared runner for Dreaddit TF-IDF + LR ablation experiments."""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
from pathlib import Path
from typing import TextIO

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


REQUIRED_COLUMNS = {"text", "label", "post_id"}
URL_PATTERN = re.compile(
    r"(?ix)"
    r"(?:https?://|www\.)\S+"
    r"|(?:\b(?:url|http|https|www)\b)"
)
PERSONAL_PRONOUN_PATTERN = re.compile(
    r"\b(?:"
    r"i|me|my|mine|myself|"
    r"we|us|our|ours|ourselves|"
    r"you|your|yours|yourself|yourselves|"
    r"he|him|his|himself|"
    r"she|her|hers|herself|"
    r"they|them|their|theirs|themselves"
    r")\b",
    flags=re.IGNORECASE,
)
WHITESPACE_PATTERN = re.compile(r"\s+")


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


def clean_text(text: str, remove_urls: bool, remove_pronouns: bool) -> str:
    cleaned = str(text)
    if remove_urls:
        cleaned = URL_PATTERN.sub(" ", cleaned)
    if remove_pronouns:
        cleaned = PERSONAL_PRONOUN_PATTERN.sub(" ", cleaned)
    return WHITESPACE_PATTERN.sub(" ", cleaned).strip()


def parse_args(
    project_dir: Path, default_output: str, description: str
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--train",
        type=Path,
        default=project_dir / "dreaddit-train.csv",
        help="Training CSV path",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=project_dir / "dreaddit-test.csv",
        help="Test CSV path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "outputs" / default_output,
        help=f"Output report path (default: {default_output})",
    )
    parser.add_argument("--max-features", type=int, default=20_000)
    parser.add_argument("--top-words", type=int, default=15)
    return parser.parse_args()


def load_dataset(path: Path, split_name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{split_name} file not found: {path}")

    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"{split_name} is missing columns: {sorted(missing)}")
    if frame["text"].isna().any() or frame["text"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{split_name} contains empty text values.")

    labels = pd.to_numeric(frame["label"], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError(f"{split_name} labels must contain only 0 and 1.")

    frame = frame.copy()
    frame["label"] = labels.astype(int)
    frame["post_id"] = frame["post_id"].astype(str)
    return frame


def run_experiment(
    *,
    experiment_name: str,
    default_output: str,
    remove_urls: bool,
    remove_pronouns: bool,
) -> int:
    project_dir = Path(__file__).resolve().parent.parent
    args = parse_args(project_dir, default_output, experiment_name)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        tee_out = Tee(sys.stdout, output_file)
        tee_err = Tee(sys.stderr, output_file)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            try:
                train = load_dataset(args.train, "Training set")
                test = load_dataset(args.test, "Test set")

                overlap = set(train["post_id"]).intersection(test["post_id"])
                print(f"=== Experiment: {experiment_name} ===")
                print(f"Remove URL artifacts:     {remove_urls}")
                print(f"Remove personal pronouns: {remove_pronouns}")
                print("\n=== Dataset summary ===")
                print(
                    f"Train: {len(train):,} rows "
                    f"(non-stress={(train['label'] == 0).sum():,}, "
                    f"stress={(train['label'] == 1).sum():,})"
                )
                print(
                    f"Test:  {len(test):,} rows "
                    f"(non-stress={(test['label'] == 0).sum():,}, "
                    f"stress={(test['label'] == 1).sum():,})"
                )
                print(f"Post IDs shared by train and test: {len(overlap):,}")
                if overlap:
                    raise ValueError("Train and test contain shared post_id values.")

                train_text = train["text"].map(
                    lambda value: clean_text(value, remove_urls, remove_pronouns)
                )
                test_text = test["text"].map(
                    lambda value: clean_text(value, remove_urls, remove_pronouns)
                )
                if train_text.eq("").any() or test_text.eq("").any():
                    raise ValueError("Preprocessing produced an empty document.")

                vectorizer = TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    max_features=args.max_features,
                    sublinear_tf=True,
                )
                x_train = vectorizer.fit_transform(train_text)
                x_test = vectorizer.transform(test_text)
                y_train = train["label"].to_numpy()
                y_test = test["label"].to_numpy()

                model = LogisticRegression(
                    solver="liblinear", max_iter=1_000, random_state=42
                )
                model.fit(x_train, y_train)
                predictions = model.predict(x_test)

                accuracy = accuracy_score(y_test, predictions)
                precision = precision_score(
                    y_test, predictions, pos_label=1, zero_division=0
                )
                recall = recall_score(
                    y_test, predictions, pos_label=1, zero_division=0
                )
                stress_f1 = f1_score(
                    y_test, predictions, pos_label=1, zero_division=0
                )
                macro_f1 = f1_score(
                    y_test, predictions, average="macro", zero_division=0
                )
                matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

                print("\n=== Model ===")
                print("Text features: TF-IDF word unigrams + bigrams")
                print("Classifier:    Logistic Regression")
                print(
                    f"Vocabulary:    "
                    f"{len(vectorizer.get_feature_names_out()):,} features"
                )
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
                        print(
                            f"{feature_names[index]:<30} "
                            f"{coefficients[index]: .4f}"
                        )
                    print(
                        f"\n=== Top {count} features associated with Non-stress ==="
                    )
                    for index in non_stress_indices:
                        print(
                            f"{feature_names[index]:<30} "
                            f"{coefficients[index]: .4f}"
                        )

                print(
                    "\nInterpretation warning: feature weights show statistical "
                    "associations, not causes or clinical diagnoses."
                )
                print(f"Report saved to: {args.output}")
                return 0
            except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1

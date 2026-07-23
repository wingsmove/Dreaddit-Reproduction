"""Zero-shot LLM evaluation on the official Dreaddit test set.

The model receives only one test text at a time and returns a structured
boolean field named ``stressed``. It never receives the gold label, training
examples, or other rows. Predictions are checkpointed without storing text.

This script sends potentially sensitive mental-health-related Reddit text to
an external API. A deliberate confirmation flag is required for live requests.

Examples:
    # Validate files and configuration without making API requests
    py dreaddit_llm_analysis5.py --dry-run

    # Test the first 10 rows (incurs API usage)
    py dreaddit_llm_analysis5.py --limit 10 --confirm-send-sensitive-data

    # Evaluate all 715 test rows (incurs API usage)
    py dreaddit_llm_analysis5.py --confirm-send-sensitive-data
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, TextIO

try:
    import pandas as pd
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
        "Missing dependency. Install requirements with:\n"
        "  py -m pip install -r requirements.txt"
    ) from exc


PROMPT_VERSION = "dreaddit-zero-shot-v1"
SYSTEM_PROMPT = """\
Classify whether the author of the supplied text is personally expressing
negative stress.

Use this definition: stress is mental or emotional strain or tension resulting
from adverse or demanding circumstances, where the author is uncertain that
they can handle the situation and feels negatively about it.

Label stressed=true only when the text expresses the author's own negative
stress. A situation that merely seems stressful is not enough. Do not label
positive excitement as stress. If the text primarily describes another
person's distress and does not express the author's own stress, label false.

Return only the required structured boolean. Do not provide an explanation,
diagnosis, advice, or any additional content.
"""
DEFAULT_MODEL = "gpt-5.6-luna"
REQUIRED_COLUMNS = {"text", "label", "post_id"}


class Tee:
    """Write text to both the terminal and a report file."""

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
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    output_dir = project_dir / "outputs"
    parser = argparse.ArgumentParser(
        description="Zero-shot LLM stress classification on Dreaddit test data."
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=project_dir / "dreaddit-test.csv",
        help="Official Dreaddit test CSV",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenAI model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=output_dir / "output5.txt",
        help="Metrics report path (default: output5.txt)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=output_dir / "llm_predictions5.jsonl",
        help="Resumable prediction checkpoint; text is never stored",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N test rows; default evaluates all rows",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Maximum API attempts per row (default: 5)",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=60.0,
        help="API timeout in seconds (default: 60)",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default=None,
        help=(
            "Optional reasoning effort for supported models. If omitted, "
            "GPT-5 family requests use none."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs without importing OpenAI or sending data",
    )
    parser.add_argument(
        "--confirm-send-sensitive-data",
        action="store_true",
        help="Required for live API calls; acknowledges external transmission",
    )
    parser.add_argument(
        "--report-title",
        default="Experiment 5: Zero-shot LLM classification",
        help="Heading written to the metrics report",
    )
    return parser.parse_args()


def load_test_data(path: Path, limit: int | None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Test file not found: {path}")

    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Test set is missing columns: {sorted(missing)}")
    if frame["text"].isna().any() or frame["text"].astype(str).str.strip().eq("").any():
        raise ValueError("Test set contains empty text values.")

    labels = pd.to_numeric(frame["label"], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("Test labels must contain only 0 and 1.")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be a positive integer.")

    frame = frame.copy()
    frame["label"] = labels.astype(int)
    frame["post_id"] = frame["post_id"].astype(str)
    frame["row_index"] = range(len(frame))
    if limit is not None:
        frame = frame.iloc[:limit].copy()
    return frame


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata_path(checkpoint: Path) -> Path:
    return checkpoint.with_suffix(checkpoint.suffix + ".metadata.json")


def expected_metadata(args: argparse.Namespace, row_count: int) -> dict[str, Any]:
    metadata = {
        "model": args.model,
        "prompt_version": PROMPT_VERSION,
        "test_file_sha256": file_sha256(args.test),
        "requested_row_count": row_count,
        "checkpoint_format": 1,
    }
    if args.reasoning_effort is not None:
        metadata["reasoning_effort"] = args.reasoning_effort
    return metadata


def ensure_checkpoint_metadata(
    checkpoint: Path, expected: dict[str, Any]
) -> None:
    meta_path = metadata_path(checkpoint)
    if meta_path.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing != expected:
            raise ValueError(
                "Checkpoint metadata does not match this run. Use a different "
                "--checkpoint path or remove the old checkpoint and metadata."
            )
        return

    if checkpoint.exists() and checkpoint.stat().st_size:
        raise ValueError(
            f"Checkpoint exists without matching metadata: {checkpoint}"
        )
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_predictions(checkpoint: Path) -> dict[int, dict[str, Any]]:
    predictions: dict[int, dict[str, Any]] = {}
    if not checkpoint.exists():
        return predictions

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
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Invalid checkpoint entry at line {line_number}"
                ) from exc
            predictions[row_index] = item
    return predictions


def append_prediction(checkpoint: Path, item: dict[str, Any]) -> None:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(item, sort_keys=True) + "\n")
        handle.flush()


def classify_text(
    *,
    client: Any,
    classification_type: Any,
    model: str,
    text: str,
    max_retries: int,
    reasoning_effort: str | None,
) -> tuple[bool, int, int, str]:
    from openai import (
        APIConnectionError,
        APITimeoutError,
        InternalServerError,
        RateLimitError,
    )

    retryable = (
        APIConnectionError,
        APITimeoutError,
        InternalServerError,
        RateLimitError,
    )
    for attempt in range(1, max_retries + 1):
        try:
            request: dict[str, Any] = {
                "model": model,
                "instructions": SYSTEM_PROMPT,
                "input": text,
                "text_format": classification_type,
                "store": False,
            }
            if model.startswith(("gpt-5", "o")):
                request["reasoning"] = {
                    "effort": reasoning_effort or "none"
                }
            response = client.responses.parse(
                **request
            )
            parsed = response.output_parsed
            if parsed is None:
                raise RuntimeError(
                    "The model returned no parsed classification, possibly "
                    "because the response was refused or incomplete."
                )
            usage = response.usage
            input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
            return bool(parsed.stressed), input_tokens, output_tokens, response.id
        except retryable:
            if attempt >= max_retries:
                raise
            delay = min(30.0, (2 ** (attempt - 1)) + random.random())
            time.sleep(delay)

    raise RuntimeError("Unreachable retry state.")


def print_metrics(
    frame: pd.DataFrame,
    predictions: dict[int, dict[str, Any]],
    model: str,
    output: Path,
    report_title: str,
    reasoning_effort: str | None,
) -> None:
    ordered_rows = [
        row
        for row in frame.itertuples(index=False)
        if int(row.row_index) in predictions
    ]
    if not ordered_rows:
        print("No completed predictions are available.")
        return

    y_true = [int(row.label) for row in ordered_rows]
    y_pred = [
        int(predictions[int(row.row_index)]["stressed"])
        for row in ordered_rows
    ]
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    stress_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    total_input_tokens = sum(
        int(item.get("input_tokens", 0)) for item in predictions.values()
    )
    total_output_tokens = sum(
        int(item.get("output_tokens", 0)) for item in predictions.values()
    )

    print(f"=== {report_title} ===")
    print(f"Model:                 {model}")
    print(f"Prompt version:        {PROMPT_VERSION}")
    if reasoning_effort is not None:
        print(f"Reasoning effort:      {reasoning_effort}")
    print(f"Evaluated rows:        {len(ordered_rows):,} / {len(frame):,}")
    print(f"Total input tokens:    {total_input_tokens:,}")
    print(f"Total output tokens:   {total_output_tokens:,}")
    if len(ordered_rows) != len(frame):
        print("WARNING: Metrics below are for an incomplete/limited subset.")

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
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Non-stress", "Stress"],
            digits=4,
            zero_division=0,
        )
    )
    print(
        "Interpretation warning: these labels are research predictions, "
        "not clinical diagnoses or assessments."
    )
    print(f"Report saved to: {output}")


def load_local_environment() -> Path:
    """Load .env beside this script without overriding existing environment."""
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "Missing python-dotenv. Run: py -m pip install -r requirements.txt"
        ) from exc

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        raise FileNotFoundError(f"Environment file not found: {env_path}")
    load_dotenv(dotenv_path=env_path, override=False)
    return env_path


def main() -> int:
    args = parse_args()
    try:
        frame = load_test_data(args.test, args.limit)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("=== Dreaddit LLM evaluation configuration ===")
    print(f"Test file:       {args.test}")
    print(f"Rows requested:  {len(frame):,}")
    print(f"Model:           {args.model}")
    print(f"Output:          {args.output}")
    print(f"Checkpoint:      {args.checkpoint}")
    print("Gold labels will not be included in API prompts.")
    print("Checkpoint records will not include source text.")

    if args.dry_run:
        print("Dry run complete. No API requests were made.")
        return 0
    if not args.confirm_send_sensitive_data:
        print(
            "Refusing to send data. Re-run with "
            "--confirm-send-sensitive-data after reviewing API data controls.",
            file=sys.stderr,
        )
        return 2

    try:
        env_path = load_local_environment()
        print(f"Loaded environment variables from: {env_path}")
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not os.environ.get("OPENAI_API_KEY"):
        print(
            "OPENAI_API_KEY is not set in the process environment or .env. "
            "Do not place the key in source code or commit it to Git.",
            file=sys.stderr,
        )
        return 2

    try:
        from openai import OpenAI
        from pydantic import BaseModel
    except ImportError as exc:
        print(
            "Missing OpenAI dependencies. Run:\n"
            "  py -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    class StressClassification(BaseModel):
        stressed: bool

    expected = expected_metadata(args, len(frame))
    try:
        ensure_checkpoint_metadata(args.checkpoint, expected)
        predictions = load_predictions(args.checkpoint)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    client = OpenAI(timeout=args.request_timeout, max_retries=0)
    for position, row in enumerate(frame.itertuples(index=False), start=1):
        row_index = int(row.row_index)
        if row_index in predictions:
            print(f"[{position}/{len(frame)}] row {row_index}: checkpointed")
            continue

        print(f"[{position}/{len(frame)}] row {row_index}: requesting...")
        try:
            stressed, input_tokens, output_tokens, response_id = classify_text(
                client=client,
                classification_type=StressClassification,
                model=args.model,
                text=str(row.text),
                max_retries=args.max_retries,
                reasoning_effort=args.reasoning_effort,
            )
        except Exception as exc:
            print(
                f"Stopped at row {row_index}: {type(exc).__name__}: {exc}\n"
                "Completed predictions are checkpointed; rerun the same command "
                "to resume.",
                file=sys.stderr,
            )
            break

        item = {
            "row_index": row_index,
            "post_id_sha256": hashlib.sha256(
                str(row.post_id).encode("utf-8")
            ).hexdigest(),
            "stressed": stressed,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "response_id": response_id,
        }
        append_prediction(args.checkpoint, item)
        predictions[row_index] = item

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        with contextlib.redirect_stdout(Tee(sys.stdout, output_file)):
            print_metrics(
                frame,
                predictions,
                args.model,
                args.output,
                args.report_title,
                args.reasoning_effort,
            )

    return 0 if len(predictions) >= len(frame) else 1


if __name__ == "__main__":
    raise SystemExit(main())

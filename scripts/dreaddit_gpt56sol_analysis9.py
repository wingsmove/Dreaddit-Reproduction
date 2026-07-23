"""Run GPT-5.6 Sol with low reasoning, then bootstrap the results.

This sends every official Dreaddit test text independently to the pinned model
configuration, saves resumable predictions, and compares the fixed predictions
with experiments 1-4 using paired post-level bootstrap resampling.

Example:
    py scripts/dreaddit_gpt56sol_analysis9.py --dry-run
    py scripts/dreaddit_gpt56sol_analysis9.py --confirm-send-sensitive-data
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


MODEL = "gpt-5.6-sol"
REASONING_EFFORT = "low"


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent.parent
    output_dir = project_dir / "outputs"
    parser = argparse.ArgumentParser(
        description=(
            "Classify all official Dreaddit test rows with GPT-5.6 Sol at low "
            "reasoning effort and run paired post-level bootstrap analysis."
        )
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=project_dir / "dreaddit-train.csv",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=project_dir / "dreaddit-test.csv",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=output_dir / "llm_predictions9.jsonl",
    )
    parser.add_argument(
        "--classification-output",
        type=Path,
        default=output_dir / "output9_classification.txt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=output_dir / "output9.txt",
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=output_dir / "bootstrap_metrics9.csv",
    )
    parser.add_argument(
        "--differences-csv",
        type=Path,
        default=output_dir / "bootstrap_differences9.csv",
    )
    parser.add_argument("--iterations", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--request-timeout", type=float, default=90.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--confirm-send-sensitive-data",
        action="store_true",
        help="Required for transmitting the test text to the OpenAI API",
    )
    return parser.parse_args()


def run(command: list[str]) -> int:
    print("\n>", subprocess.list2cmdline(command), flush=True)
    return subprocess.run(command, check=False).returncode


def main() -> int:
    args = parse_args()
    if args.iterations < 2:
        print("Error: --iterations must be at least 2.", file=sys.stderr)
        return 1

    scripts_dir = Path(__file__).resolve().parent
    classify_command = [
        sys.executable,
        str(scripts_dir / "dreaddit_llm_analysis5.py"),
        "--test",
        str(args.test),
        "--model",
        MODEL,
        "--reasoning-effort",
        REASONING_EFFORT,
        "--output",
        str(args.classification_output),
        "--checkpoint",
        str(args.checkpoint),
        "--max-retries",
        str(args.max_retries),
        "--request-timeout",
        str(args.request_timeout),
        "--report-title",
        "Experiment 9a: GPT-5.6 Sol low-reasoning classification",
    ]
    if args.dry_run:
        classify_command.append("--dry-run")
        return run(classify_command)
    if not args.confirm_send_sensitive_data:
        print(
            "Refusing to send data. Re-run with "
            "--confirm-send-sensitive-data after reviewing API data controls.",
            file=sys.stderr,
        )
        return 2
    classify_command.append("--confirm-send-sensitive-data")

    classification_status = run(classify_command)
    if classification_status:
        print(
            "Classification did not complete. Existing predictions are "
            "checkpointed; rerun the same command to resume.",
            file=sys.stderr,
        )
        return classification_status

    bootstrap_command = [
        sys.executable,
        str(scripts_dir / "dreaddit_llm_bootstrap_analysis7.py"),
        "--train",
        str(args.train),
        "--test",
        str(args.test),
        "--checkpoint",
        str(args.checkpoint),
        "--iterations",
        str(args.iterations),
        "--seed",
        str(args.seed),
        "--output",
        str(args.output),
        "--metrics-csv",
        str(args.metrics_csv),
        "--differences-csv",
        str(args.differences_csv),
        "--report-title",
        "Experiment 9: GPT-5.6 Sol low vs LR paired bootstrap",
        "--llm-label",
        "GPT-5.6 Sol low-reasoning",
    ]
    return run(bootstrap_command)


if __name__ == "__main__":
    raise SystemExit(main())

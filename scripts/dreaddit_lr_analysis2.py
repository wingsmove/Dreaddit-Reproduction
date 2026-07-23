"""Ablation 2: remove URL artifacts before TF-IDF + LR analysis."""

from dreaddit_ablation_common import run_experiment


if __name__ == "__main__":
    raise SystemExit(
        run_experiment(
            experiment_name="Ablation 2 - URL artifacts removed",
            default_output="output2.txt",
            remove_urls=True,
            remove_pronouns=False,
        )
    )

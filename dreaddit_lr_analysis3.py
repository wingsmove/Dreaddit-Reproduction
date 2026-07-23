"""Ablation 3: remove personal pronouns before TF-IDF + LR analysis."""

from dreaddit_ablation_common import run_experiment


if __name__ == "__main__":
    raise SystemExit(
        run_experiment(
            experiment_name="Ablation 3 - personal pronouns removed",
            default_output="output3.txt",
            remove_urls=False,
            remove_pronouns=True,
        )
    )

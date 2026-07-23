"""Ablation 4: remove URL artifacts and personal pronouns."""

from dreaddit_ablation_common import run_experiment


if __name__ == "__main__":
    raise SystemExit(
        run_experiment(
            experiment_name="Ablation 4 - URL artifacts and pronouns removed",
            default_output="output4.txt",
            remove_urls=True,
            remove_pronouns=True,
        )
    )

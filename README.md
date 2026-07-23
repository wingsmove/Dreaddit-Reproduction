# Dreaddit Stress Classification Reproduction

This project implements a reproducible traditional machine-learning baseline
for binary stress classification on the official **Dreaddit** train/test split.
It also evaluates whether URL artifacts and personal pronouns influence model
performance through three controlled ablation experiments.
The repository also includes three zero-shot large-language-model (LLM) comparison
on the same official test set.

The project is inspired by:

> Turcan, E., & McKeown, K. (2019). *Dreaddit: A Reddit Dataset for Stress
> Analysis in Social Media*. Proceedings of the 10th Workshop on Health Text
> Mining and Information Analysis (LOUHI), 97-107.
> <https://doi.org/10.18653/v1/D19-6213>

## Research Questions

1. How well does a simple TF-IDF and logistic-regression model classify
   stressful versus non-stressful text on the official Dreaddit test set?
2. Does removing URL-related artifacts improve generalization?
3. How much does the classifier rely on personal pronouns?
4. How does a zero-shot LLM behave on the same fixed test set when it receives
   only the text and must return a binary stress label?
5. Are the observed differences between the fixed LLM and logistic-regression
   predictions stable under paired post-level resampling?

This is an **approximate reproduction of a traditional text-classification
baseline**, not a full reproduction of every model in the original paper. The
original study also evaluated domain-specific Word2Vec features, LIWC features,
CNNs, recurrent neural networks, and BERT.

## Dataset

The official dataset files are:

- `dreaddit-train.csv`: 2,838 labeled text segments
- `dreaddit-test.csv`: 715 labeled text segments

Class distribution:

| Split | Non-stress (`0`) | Stress (`1`) | Total |
|---|---:|---:|---:|
| Train | 1,350 | 1,488 | 2,838 |
| Test | 346 | 369 | 715 |
| Total | 1,696 | 1,857 | 3,553 |

The official split contains no overlapping `post_id` values between the
training and test sets. This prevents segments from the same Reddit post from
appearing in both sets.

The dataset was originally released by the paper's authors at:

<https://www.cs.columbia.edu/~eturcan/data/dreaddit.zip>

Review the original dataset terms and applicable Reddit data policies before
redistributing the CSV files.

## Method

Experiments 1-4 use the same model and official train/test split:

- TF-IDF word features
- Unigrams and bigrams
- Maximum vocabulary size of 20,000
- Minimum document frequency of 2
- Logistic Regression with the `liblinear` solver
- Random seed 42

TF-IDF is fitted on the training text only. The test set is transformed using
the vocabulary and inverse-document-frequency values learned from the training
set, preventing test-set leakage.

Experiment 5 is a separate zero-shot evaluation using `gpt-5.6-luna`. The LLM
receives each test text independently, without the training set or gold label,
and is constrained to return only a structured boolean `stressed` prediction.
The prompt version used for the reported run is
`dreaddit-zero-shot-v1`.

Experiment 6 estimates test-sample uncertainty for experiments 1-4 with paired
`post_id` cluster-bootstrap resampling. Experiment 7 extends that design to the
saved Experiment 5 predictions, uses 1,000 replicates, and makes no new API
requests.

Experiment 8 is a zero-shot evaluation using 'gpt-4o-mini'.

Experiment 9 is a zero-shot evaluation using 'gpt-5.6-sol' with 'low' reasoning.

### Experiment Variants

| Script | Experiment |
|---|---|
| `scripts/dreaddit_lr_analysis1.py` | Original text baseline |
| `scripts/dreaddit_lr_analysis2.py` | Remove URLs and URL-related placeholders |
| `scripts/dreaddit_lr_analysis3.py` | Remove personal pronouns |
| `scripts/dreaddit_lr_analysis4.py` | Remove both URL artifacts and personal pronouns |
| `scripts/dreaddit_llm_analysis5.py` | Zero-shot LLM classification of the test set |
| `scripts/dreaddit_bootstrap_analysis6.py` | Paired cluster-bootstrap uncertainty analysis for experiments 1-4 |
| `scripts/dreaddit_llm_bootstrap_analysis7.py` | Zero-cost paired bootstrap comparison of saved LLM and LR predictions |
| `scripts/dreaddit_gpt4omini_analysis8.py` | Full GPT-4o mini evaluation followed by paired post-level bootstrap |
| `scripts/dreaddit_gpt56sol_analysis9.py` | Full GPT-5.6 Sol low-reasoning evaluation followed by paired bootstrap |

Experiments 2-4 use the shared implementation in
`scripts/dreaddit_ablation_common.py`.

## Installation

Python 3 is required. Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

On Windows, the Python launcher can also be used:

```powershell
py -m pip install -r requirements.txt
```

## Running the Experiments

Run the commands from the project directory:

```powershell
py scripts/dreaddit_lr_analysis1.py
py scripts/dreaddit_lr_analysis2.py
py scripts/dreaddit_lr_analysis3.py
py scripts/dreaddit_lr_analysis4.py
py scripts/dreaddit_bootstrap_analysis6.py
py scripts/dreaddit_llm_bootstrap_analysis7.py
```

Scripts 2-4 automatically save complete reports to:

- `outputs/output2.txt`
- `outputs/output3.txt`
- `outputs/output4.txt`

The initial baseline output is stored in `outputs/output1.txt`.

Experiments 5, 8, and 9 require an `OPENAI_API_KEY` in a local `.env` file. The `.env`
file and resumable prediction checkpoints are excluded from Git. Because this
experiment transmits mental-health-related Reddit text to an external API, the
script requires an explicit acknowledgement flag:

```powershell
py scripts/dreaddit_llm_analysis5.py --confirm-send-sensitive-data
py scripts/dreaddit_gpt4omini_analysis8.py --confirm-send-sensitive-data
py scripts/dreaddit_gpt56sol_analysis9.py --confirm-send-sensitive-data
```

Its complete report is stored in `outputs/output5.txt`, `outputs/output8.txt`, and `outputs/output9.txt`. Review the API provider's
current data-retention terms and expected usage costs before running it.

Experiment 6 trains experiments 1-4 once on the unchanged official training
set, then resamples test-set `post_id` clusters with replacement. Its default
1,000-replicate run writes:

- `outputs/output6.txt`
- `outputs/bootstrap_metrics6.csv`
- `outputs/bootstrap_differences6.csv`

Experiment 7 reads the complete local Experiment 5 checkpoint and compares its
fixed zero-shot LLM predictions with experiments 1-4 using 1,000 paired
post-level bootstrap replicates. It makes no API requests and writes:

- `outputs/output7.txt`
- `outputs/bootstrap_metrics7.csv`
- `outputs/bootstrap_differences7.csv`

The checkpoint remains excluded from Git because it contains API response
identifiers. Experiment 7 validates the test-file hash, all 715 row indices,
and anonymized post-ID hashes before using it. A complete local Experiment 5
checkpoint is required; if it is missing, Experiment 5 must be completed before
Experiment 7 can run.

Experiment 8 sends all 715 test texts to the pinned
`gpt-4o-mini-2024-07-18` model, saves resumable predictions locally, and then
runs 1,000 paired post-level bootstrap replicates against experiments 1-4:

```powershell
py scripts/dreaddit_gpt4omini_analysis8.py --confirm-send-sensitive-data
```

It writes:

- `outputs/output8_classification.txt`
- `outputs/output8.txt`
- `outputs/bootstrap_metrics8.csv`
- `outputs/bootstrap_differences8.csv`

The ignored local checkpoint is `outputs/llm_predictions8.jsonl`. Re-running
the same command resumes incomplete predictions instead of paying for completed
rows again. Gold labels are used only for local evaluation and are not sent to
the API.

Experiment 9 follows the same full-test and 1,000-replicate bootstrap design
with `gpt-5.6-sol` and `reasoning.effort="low"`. The user-facing description
"light reasoning" is mapped to the API's supported `low` value. It writes:

- `outputs/output9_classification.txt`
- `outputs/output9.txt`
- `outputs/bootstrap_metrics9.csv`
- `outputs/bootstrap_differences9.csv`

Its resumable local checkpoint is `outputs/llm_predictions9.jsonl`, which is
excluded from Git.

Custom data and output locations can be passed to experiments 2-4:

```powershell
py scripts/dreaddit_lr_analysis2.py `
  --train "path\to\dreaddit-train.csv" `
  --test "path\to\dreaddit-test.csv" `
  --output "path\to\output2.txt"
```

## Results

| Experiment | Accuracy | Stress Precision | Stress Recall | Stress F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Original baseline | 0.7203 | 0.7007 | 0.7995 | 0.7468 | 0.7172 |
| Remove URL artifacts | **0.7245** | **0.7038** | 0.8049 | 0.7509 | **0.7213** |
| Remove personal pronouns | 0.7231 | 0.6993 | **0.8130** | **0.7519** | 0.7193 |
| Remove URLs and pronouns | 0.7217 | 0.6977 | **0.8130** | 0.7509 | 0.7178 |
| Zero-shot LLM (`gpt-5.6-luna`) | **0.7636** | 0.6969 | **0.9593** | **0.8073** | **0.7508** |
| Zero-shot GPT-4o mini | 0.7245 | 0.6564 | 0.9783 | 0.7856 | 0.7001 |
| GPT-5.6 Sol, low reasoning | **0.7790** | **0.7175** | 0.9431 | **0.8150** | **0.7703** |

### Initial Interpretation

- Removing URL artifacts produced the highest accuracy and Macro F1, although
  the improvement over the baseline was small.
- Removing personal pronouns increased Stress recall and Stress F1, but also
  increased false-positive predictions for the Non-stress class.
- Removing both feature groups did not improve Macro F1 beyond removing URLs
  alone.
- Personal pronouns contain predictive information, but the current experiment
  cannot determine whether they represent meaningful linguistic signals,
  dataset-specific shortcuts, or both.

These point estimates describe one fixed test set. Experiments 6 and 7 add
paired bootstrap intervals to show how much the comparisons change when test
posts are resampled, but they do not measure every source of uncertainty.

### Zero-Shot LLM Result

In one complete run over all 715 official test samples, the zero-shot LLM
correctly classified 546 samples and produced the following confusion matrix:

|  | Predicted Non-stress | Predicted Stress |
|---|---:|---:|
| Actual Non-stress | 192 | 154 |
| Actual Stress | 15 | 354 |

The LLM achieved high Stress recall (`0.9593`), missing 15 of 369 Stress
samples. However, it classified 154 of 346 Non-stress samples as Stress, giving
the Non-stress class a recall of only `0.5549`. The result therefore indicates
a strong tendency to over-predict Stress. Its higher Stress F1 and Macro F1
relative to the logistic-regression runs should not be interpreted as evidence
of general superiority without further controlled evaluation.

**The predictions come from a single LLM run with one model, one prompt, and
one fixed test set. Experiment 7 provides paired bootstrap intervals for these
fixed predictions, but no repeated LLM runs, prompt-variation analysis,
provider-independent replication, or external-dataset validation was
performed. The bootstrap therefore does not measure LLM run-to-run or
model-version variability.**

The run consumed 196,319 input tokens and 10,010 output tokens. Token counts are
reported for reproducibility and cost tracking; they are not measures of model
quality.

### Paired Bootstrap Uncertainty Analysis

Experiment 6 kept all 2,838 training rows unchanged and trained each of the four
logistic-regression variants once. It then performed 1,000 paired cluster-bootstrap
replicates by sampling the 586 unique test-set `post_id` values with replacement.
The same sampled observations were used for every model in each replicate.

| Experiment | Mean Accuracy (95% interval) | Mean Stress F1 (95% interval) | Mean Macro F1 (95% interval) |
|---|---|---|---|
| Original baseline | 0.7209 [0.6882, 0.7538] | 0.7469 [0.7133, 0.7789] | 0.7175 [0.6841, 0.7506] |
| Remove URL artifacts | 0.7251 [0.6929, 0.7575] | 0.7510 [0.7177, 0.7825] | 0.7216 [0.6887, 0.7545] |
| Remove personal pronouns | 0.7233 [0.6875, 0.7597] | 0.7513 [0.7169, 0.7871] | 0.7193 [0.6839, 0.7550] |
| Remove URLs and pronouns | 0.7218 [0.6875, 0.7566] | 0.7503 [0.7150, 0.7845] | 0.7177 [0.6841, 0.7523] |

Because the resamples are paired, differences from the original baseline can be
examined directly:

| Variant minus Original | Mean Accuracy difference (95% interval) | Mean Stress F1 difference (95% interval) | Mean Macro F1 difference (95% interval) |
|---|---|---|---|
| Remove URL artifacts | +0.0041 [+0.0000, +0.0097] | +0.0041 [+0.0000, +0.0097] | +0.0041 [+0.0000, +0.0095] |
| Remove personal pronouns | +0.0024 [-0.0228, +0.0289] | +0.0044 [-0.0177, +0.0285] | +0.0018 [-0.0244, +0.0294] |
| Remove URLs and pronouns | +0.0009 [-0.0252, +0.0258] | +0.0034 [-0.0195, +0.0257] | +0.0002 [-0.0264, +0.0246] |

URL removal showed a small nonnegative paired difference in most resamples:
`94.5%` of the Accuracy, Stress-F1, and Macro-F1 differences were above zero,
while their percentile intervals began at zero. The intervals for removing
pronouns and removing both feature groups crossed zero widely. These results
support, at most, a small URL-removal improvement and do not show a stable
benefit from removing pronouns.

**These are 1,000 resamples of one fixed test set, not 1,000 independent
experiments or datasets. The models were not retrained in each replicate.
These intervals estimate test-sample uncertainty under the paired post-level
sampling design; they are not evidence of model-training stability,
out-of-domain generalization, or clinical validity.**

### Saved LLM vs. Logistic Regression

Experiment 7 reused all 715 saved Experiment 5 predictions and made no API
requests. It compared the fixed zero-shot LLM predictions with experiments 1-4
over 1,000 paired `post_id` cluster-bootstrap replicates.

On the full official test set, the zero-shot LLM achieved `0.7636` accuracy,
`0.8073` Stress F1, and `0.7508` Macro F1. Its Stress recall was `0.9593`, while
its Stress precision was `0.6969`. Relative to the original LR baseline, the
paired mean differences were:

| Metric | LLM minus Original mean difference | 95% interval |
|---|---:|---:|
| Accuracy | +0.0428 | [+0.0042, +0.0802] |
| Stress Precision | -0.0043 | [-0.0389, +0.0309] |
| Stress Recall | +0.1594 | [+0.1151, +0.2027] |
| Stress F1 | +0.0601 | [+0.0278, +0.0926] |
| Macro F1 | +0.0332 | [-0.0063, +0.0722] |

The LLM's clearest advantage was sensitivity to the Stress class: its paired
Stress recall and Stress F1 differences remained positive across their
bootstrap intervals. Its Stress precision was not better than the LR baseline,
and the Macro F1 difference interval crossed zero. The result therefore does
not support the broader claim that the LLM is uniformly superior.

These intervals quantify uncertainty from the fixed Dreaddit test sample only.
They do not measure LLM run-to-run variation, prompt or model-version changes,
training variation, or performance on a different population.

### GPT-4o Mini Full-Test and Bootstrap Result

Experiment 8 classified all 715 official test texts with the pinned
`gpt-4o-mini-2024-07-18` snapshot and the same
`dreaddit-zero-shot-v1` prompt used in Experiment 5. The run consumed 197,749
input tokens and 5,005 output tokens. It produced this confusion matrix:

|  | Predicted Non-stress | Predicted Stress |
|---|---:|---:|
| Actual Non-stress | 157 | 189 |
| Actual Stress | 8 | 361 |

GPT-4o mini achieved `0.7245` accuracy, `0.6564` Stress precision, `0.9783`
Stress recall, `0.7856` Stress F1, and `0.7001` Macro F1. It detected nearly
all labeled Stress examples, but also labeled 189 of 346 Non-stress examples
as Stress.

The 1,000-replicate paired post-level bootstrap comparison with the original
LR baseline produced:

| Metric | GPT-4o mini minus Original mean difference | 95% interval |
|---|---:|---:|
| Accuracy | +0.0036 | [-0.0382, +0.0498] |
| Stress Precision | -0.0449 | [-0.0777, -0.0083] |
| Stress Recall | +0.1786 | [+0.1370, +0.2228] |
| Stress F1 | +0.0384 | [+0.0057, +0.0746] |
| Macro F1 | -0.0178 | [-0.0628, +0.0304] |

The stable positive Stress-recall and Stress-F1 differences reflect a strong
tendency to predict Stress. The Stress-precision difference was consistently
negative, while the accuracy and Macro-F1 intervals crossed zero. GPT-4o mini
therefore showed a sensitivity-specific tradeoff rather than a uniform
improvement over logistic regression.

As in Experiment 7, these intervals resample fixed predictions from one model
run. They do not measure run-to-run, prompt, model-version, training, or
out-of-domain variability.

### GPT-5.6 Sol Low-Reasoning Result

Experiment 9 classified all 715 test texts with `gpt-5.6-sol`,
`reasoning.effort="low"`, and the same `dreaddit-zero-shot-v1` prompt. The run
consumed 196,319 input tokens and 15,629 output tokens. At the documented
standard uncached rates, that corresponds to approximately `$1.45`; the actual
account charge may differ if any tokens received cache discounts.

The full-test confusion matrix was:

|  | Predicted Non-stress | Predicted Stress |
|---|---:|---:|
| Actual Non-stress | 209 | 137 |
| Actual Stress | 21 | 348 |

GPT-5.6 Sol achieved `0.7790` accuracy, `0.7175` Stress precision, `0.9431`
Stress recall, `0.8150` Stress F1, and `0.7703` Macro F1. Relative to the
original LR baseline, the 1,000-replicate paired post-level bootstrap produced:

| Metric | GPT-5.6 Sol minus Original mean difference | 95% interval |
|---|---:|---:|
| Accuracy | +0.0582 | [+0.0209, +0.0941] |
| Stress Precision | +0.0164 | [-0.0181, +0.0519] |
| Stress Recall | +0.1430 | [+0.0994, +0.1861] |
| Stress F1 | +0.0678 | [+0.0355, +0.0991] |
| Macro F1 | +0.0527 | [+0.0157, +0.0909] |

Unlike GPT-4o mini, GPT-5.6 Sol's accuracy, Stress recall, Stress F1, and Macro
F1 paired-difference intervals were entirely above zero. The Stress-precision
interval crossed zero, so a precision improvement was not stable under the
test-post resampling. These results support a model-specific advantage on this
fixed dataset and prompt, not a general claim about clinical validity or
performance on other populations.

## Relationship to the Original Paper

The original paper reported an F1 score of `0.7441` for its n-gram baseline.
The original-text TF-IDF and logistic-regression model in this repository
achieved a Stress F1 of `0.7468`.

The two values are close, but they are not necessarily directly comparable
because the exact feature representation, preprocessing, hyperparameter search,
and model configuration may differ. The result should therefore be described
as an approximate baseline reproduction rather than a claim that this model
outperforms the original method.

## Limitations

- Dreaddit contains Reddit text from selected stress-related communities and
  may not generalize to other platforms or populations.
- The labels represent crowdworker judgments of expressed stress, not clinical
  diagnoses.
- Annotator agreement in the original study was moderate, reflecting ambiguity
  in stress expression.
- TF-IDF and logistic regression primarily learn lexical associations and do
  not fully understand context, the person experiencing stress, temporality, or
  sarcasm.
- All results use one official test set. The paired bootstrap quantifies
  test-sample uncertainty but does not establish external validity.
- The LLM result comes from one run and may depend on the selected model alias,
  prompt wording, API implementation, and provider-side model updates.
- Experiment 7 compares predictions with 1,000 paired bootstrap replicates, but
  no repeated LLM trials were conducted. The analysis cannot support a claim
  of uniform or general LLM superiority.
- Experiments 6-9 use 1,000 bootstrap replicates, but all leave model-training
  variability and out-of-domain generalization unmeasured.
- Removing a feature can change the vocabulary selected by the 20,000-feature
  limit, so an ablation may affect more than the explicitly removed tokens.

## Planned Extensions

- Evaluate leave-one-domain-out generalization across the five Dreaddit domains
- Add training-only cross-validation for preprocessing and hyperparameter
  decisions
- Compare per-domain precision, recall, F1, and confusion matrices
- Analyze examples that are misclassified across multiple experiment variants
- Evaluate label-confidence subsets without tuning decisions on the test set
- Add a paired disagreement analysis for the fixed LLM and LR predictions
- Repeat the LLM evaluation across fixed model snapshots, prompts, and runs

## Responsible-Use Notice

This repository is intended for educational and research purposes. It is not a
medical device and must not be used to diagnose mental-health conditions,
assess an individual's clinical status, or make treatment or emergency
decisions. Model feature weights indicate associations in this dataset; they do
not establish causes or clinical meaning.

Research involving new participants, identifiable information, or newly
collected mental-health data may require institutional ethics review. Consult
the appropriate research-compliance office before collecting or deploying such
data.

## Citation

```bibtex
@inproceedings{turcan-mckeown-2019-dreaddit,
  title     = {Dreaddit: A Reddit Dataset for Stress Analysis in Social Media},
  author    = {Turcan, Elsbeth and McKeown, Kathleen},
  booktitle = {Proceedings of the Tenth International Workshop on Health Text
               Mining and Information Analysis},
  year      = {2019},
  pages     = {97--107},
  doi       = {10.18653/v1/D19-6213}
}
```

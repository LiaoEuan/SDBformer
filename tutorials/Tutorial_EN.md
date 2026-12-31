---
title: "Decoding the direction of auditory attention with SDBformer · DTU S01"
date: "2026-12-30"
tags:
  - "#pipeline/5_dl_model"
  - "#modality/eeg"
  - "#method/time_series"
status: "active"
---

# Decoding the direction of auditory attention with SDBformer

Using DTU participant S01, this tutorial covers leave-one-subject-out evaluation, trial-wise and window-wise five-fold cross-validation, and the effect of training set size on decoding accuracy.

## Study design

![Experimental framework and model variants](report/framework.png)

*Figure 1. Four experiments and two model variants. Cross-subject decoding uses the disentangled temporal–spatial model. The three within-subject experiments use the same spectral–spatial model. The learning curve inherits the outer split from Tutorial 02.*

**Task and data.** The task is binary classification of the attended direction from electroencephalography (EEG). The DTU files contain 60 trials of 50 s per participant for 18 participants. EEG was sampled at 128 Hz across 66 channels. S01 contributed 34 trials of class 0 and 26 of class 1. Event codes 1 and 2 were mapped to 0 and 1, respectively.

**Evaluation.** Each model was evaluated once on held-out data after a prespecified number of epochs. Accuracy, macro-averaged F1 and Cohen’s κ were computed over windows. For five-fold evaluation, metrics were calculated per fold and then averaged with equal weights. Values following ± denote the sample standard deviation of accuracy across folds within S01.

**Optimization.** Both models used AdamW with a fixed learning rate of 0.0001 and weight decay of 0.001. Training windows were reshuffled each epoch. The outer split, nested subset sampling and model training use distinct random number settings documented below.

## Tutorial 01 · Leave-One-Subject-Out

![S01 held out, S02–S18 used for training](report/split_loso.png)

*Figure 2. Training and test participants. The timeline illustrates overlapping 2 s windows during the first 5 s of a trial.*

### Experimental design

Train on S02–S18 and reserve S01 for testing. Join adjacent 1 s segments within each trial to form 2 s windows at a stride of 1 s. Each trial yields 49 windows, giving 49,980 training windows and 2,940 test windows. The target participant was prespecified. The training seed was `3408`.

### Model configuration

Disentangled SDBformer takes 66 channels × 256 time samples. Apply min–max scaling within each channel of each window. Temporal and spatial branches feed a joint encoder that separates task and subject-specific representations. A gradient reversal layer discourages identity information in the task representation. A second classifier predicts subject identity from the subject-specific representation.

The objective sums three cross-entropy terms for direction, adversarial domain classification and subject identification, plus an orthogonality penalty weighted by 0.1. The embedding dimension was 128, with three layers and eight attention heads per branch. Training used batches of 64 for 50 epochs.

### Results

The classifier correctly labeled 1,659 of 2,940 test windows. Accuracy was **56.43%**, macro-F1 was 56.38% and κ was 0.1360. This leave-one-subject-out (LOSO) result covers the single fold with S01 held out.

## Tutorial 02 · Trial-Wise 5-Fold

![Fold 1 with 48 training trials and 12 test trials](report/split_trial.png)

*Figure 3. Cross-trial evaluation. Each block represents one trial. Fold 1 uses 48 complete trials for training and the other 12 for testing.*

### Experimental design

**Shuffle the 60 trials into five folds.** The 50 one-second windows from each trial stay together. Each fold uses 2,400 training windows and 600 test windows. Each trial is tested once.

Stratify by class with `StratifiedKFold`, `shuffle=True` and `random_state=42`. Training seeds for folds 1–5 are `3408–3412`.

### Model configuration

SDBformer-DE uses five bands per 1 s window, spanning 0.1–4, 4–8, 8–14, 14–31 and 31–50 Hz. The preprocessing script applies fifth-order Butterworth bandpass filters and estimates Gaussian differential entropy (DE) from the sample variance of each band. Each window yields a 66-channel × 5-band matrix.

Fit common spatial patterns (CSP) to the training DE features and labels within each fold. Retain 66 spatial components and apply the fitted projection to the test set. The two branches encode frequency bands and spatial components. The model minimizes direction classification cross-entropy. The embedding dimension was 48 with three layers and eight heads per branch. Training used batches of 128 for 60 epochs.

### Results

| Fold | Training seed | Accuracy | Macro-F1 | κ |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3408 | 70.50% | 70.30% | 0.4100 |
| 2 | 3409 | 66.50% | 64.48% | 0.2935 |
| 3 | 3410 | 71.50% | 70.70% | 0.4140 |
| 4 | 3411 | 61.33% | 56.92% | 0.1604 |
| 5 | 3412 | 68.17% | 67.16% | 0.3433 |

Mean cross-trial accuracy was **67.60% ± 4.01%**.

## Tutorial 03 · Window-Wise 5-Fold

![Fold 1 after shuffling windows, with both sets represented in every trial](report/split_window.png)

*Figure 4. Fold 1 after shuffling all windows. Each block still represents one trial. The two colors show the shares of training and test windows within that trial.*

### Experimental design

**Shuffle all 3,000 one-second windows into five folds.** Each fold uses 2,400 training windows and 600 test windows. Each window is tested once. All 60 trials contributed to both sets in every fold of this experiment.

Stratify by class with `StratifiedKFold`, `shuffle=True` and `random_state=42`. Training seeds for folds 1–5 are `3408–3412`.

### Model configuration

Use the SDBformer-DE model and training settings from Tutorial 02. Refit CSP using only the training windows in each fold.

### Results

| Fold | Training seed | Accuracy | Macro-F1 | κ |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3408 | 68.50% | 66.12% | 0.3348 |
| 2 | 3409 | 77.33% | 76.60% | 0.5330 |
| 3 | 3410 | 74.17% | 73.35% | 0.4680 |
| 4 | 3411 | 73.17% | 71.60% | 0.4381 |
| 5 | 3412 | 72.17% | 70.95% | 0.4220 |

Mean window-wise accuracy was **73.07% ± 3.21%**.

## Tutorial 04 · Learning Curve

![Fixed test trials and nested subsets in fold 1](report/split_curve.png)

*Figure 5. Each row represents a separate model fit in fold 1. The outlined 50% run uses 24 training trials, 12 test trials and leaves 24 trials unused. The next row adds five training trials. The same 12 orange trials are reserved for testing throughout.*

**From one row to one point.** The outlined run achieved **70.67%** test accuracy. Each of the other four folds also used 24 training trials. Averaging the five test accuracies gives **67.33%**, the leftmost point in Figure 6.

### Experimental design

Reuse the outer test folds from Tutorial 02 (split seed `42`). Select 50%, 60%, 70%, 80% and 90% of the 48 training trials in each fold. Round to the nearest whole trial.

Initialize `np.random.default_rng([42, 1, fold])` once per fold, where `1` identifies S01 and `fold` ranges from 1 to 5. Randomly permute trials within each class and take prefixes in proportion to the class counts in the training pool. The five budgets across five folds yield 25 fits.

### Model configuration

Use SDBformer-DE from Tutorial 02 with an embedding dimension of 48, three layers and eight heads per branch. For each subset, refit CSP on selected trials and initialize a fresh model and AdamW optimizer. The five budgets share the same training seed within a fold, `3407 + fold`. With batch size 128 and 60 epochs, larger subsets entail more parameter updates per epoch.

### Results

![Five-point trial-wise learning curve](report/learning_curve.png)

*Figure 6. The horizontal axis gives the target training percentage and the corresponding number of trials per fold. The vertical axis shows test accuracy. The dark line is the five-fold mean, thin lines show individual folds and shading spans one standard deviation on either side of the mean.*

**Reading the 60% tick.** Each fold reserves 12 of the 60 trials for testing, leaving 48 available for training. Selecting 60% of those 48 and rounding to the nearest whole trial gives 29 trials per fold. The mean test accuracy across the five folds is **67.53%**.

| Target | Training trials | Accuracy ± SD | Macro-F1 | κ |
| --- | ---: | ---: | ---: | ---: |
| 50% | 24 | 67.33% ± 6.04% | 65.78% | 0.3219 |
| 60% | 29 | 67.53% ± 4.75% | 66.39% | 0.3311 |
| 70% | 34 | 68.00% ± 4.99% | 66.50% | 0.3341 |
| 80% | 38 | 69.40% ± 5.61% | 67.95% | 0.3639 |
| 90% | 43 | 69.90% ± 4.47% | 68.58% | 0.3739 |

Increasing the training set from 24 to 43 trials raised mean accuracy by **2.57 percentage points**. Individual folds varied. Accuracy rose by 2.17 points in fold 3 and fell by 1.00 point in fold 5.

## Results and discussion

| Experiment | Test set | Accuracy | Fits |
| --- | ---: | ---: | ---: |
| Tutorial 01 · Leave-One-Subject-Out | 1 target listener | 56.43% | 1 |
| Tutorial 02 · Trial-Wise 5-Fold | 12 trials per fold | 67.60% ± 4.01% | 5 |
| Tutorial 03 · Window-Wise 5-Fold | 600 windows per fold | 73.07% ± 3.21% | 5 |
| Tutorial 04 · Learning Curve | 12 fixed trials per fold | 67.33% → 69.90% | 25 |

**The two splits shuffle different units.** Tutorial 02 tests generalization to unseen trials. Tutorial 03 shuffles individual windows, so training and test samples may share stimulus context and short-term EEG dynamics. Window-wise accuracy was **5.47 percentage points** higher for S01.

**Interpret the LOSO result separately.** All four experiments test on S01. Tutorial 01 uses other participants for training and also changes the input representation, window length and training objective. A difference in accuracy therefore cannot isolate the effect of any one model component. A population-level cross-subject estimate requires rotating the target participant and aggregating participant-level outcomes.

**Scope of the curve.** All five estimates describe S01 under one fixed partition. Estimating calibration requirements across listeners requires replication across participants and sampling seeds.

## Appendix  Reproduction and checks

### Seeds and implementation

| Purpose | Setting | Scope |
| --- | ---: | ---: |
| Outer split | `random_state=42` | Stratified trial and window splits. LOSO fixes S01. |
| Subset order | `default_rng([42, 1, fold])` | One permutation per class and fold shared across budgets. |
| Initialization and batch order | `torch.manual_seed(3407 + fold)` | Folds 1–5 use 3408, 3409, 3410, 3411 and 3412. LOSO uses 3408. |

`run.sh` sets `PYTHONHASHSEED=42` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Training disables cuDNN benchmarking and enables its deterministic option. The `seed` column of `report/all_runs.csv` records each training seed. Files under `splits/` contain the exact indices.

### Learning curve by fold

| Target | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50% | 70.67% | 64.50% | 72.33% | 58.00% | 71.17% | 67.33% |
| 60% | 69.67% | 62.67% | 71.17% | 62.17% | 72.00% | 67.53% |
| 70% | 73.17% | 68.67% | 69.33% | 59.67% | 69.17% | 68.00% |
| 80% | 72.83% | 68.50% | 72.00% | 60.00% | 73.67% | 69.40% |
| 90% | 70.50% | 71.83% | 74.50% | 62.50% | 70.17% | 69.90% |

### Check fold 1

The following example uses the archived NumPy arrays to verify nested subsets and trial isolation. Window indices start at 0. Trial IDs in the figures start at 1. The expected trial counts are 24, 29, 34, 38 and 43.

```python
import numpy as np

with np.load("splits/trial_01.npz") as fold:
    test = set(fold["test"] // 50 + 1)
    assert len(test) == 12
    previous = set()
    for ratio in [50, 60, 70, 80, 90]:
        ids = fold[f"train_{ratio}"] // 50 + 1
        trials, counts = np.unique(ids, return_counts=True)
        current = set(trials)
        assert np.all(counts == 50)
        assert previous < current and current.isdisjoint(test)
        print(ratio, len(current))
        previous = current
```

### Regenerate the figures offline

Run these commands from `experiments/DTU_S01_SDBformer_20261230_seed42`. The split plots use archived indices, and `plot_curve.py` requires training outputs from all 25 learning-curve runs and reads their `metrics.json` files. Both work on a CPU.

```bash
python plot_splits.py
python plot_curve.py
```

To verify one point, filter `report/learning_curve_runs.csv` to `ratio_pct=70`. Take the mean of the five `accuracy` values and convert it to a percentage to obtain 68.00%.

### Environment and inputs

Linux · NVIDIA GeForce RTX 4090 D · Python 3.10.18 · PyTorch 2.7.1+cu128 · NumPy 2.2.5 · scikit-learn 1.7.1 · MNE 1.10.0 · SciPy 1.15.3 · pandas 2.2.3 · Matplotlib 3.10.0 · tqdm 4.67.1

Training requires a CUDA GPU. Supply the following DTU inputs in their original trial order.

- `DTU_DE` points to the S01 NPZ file. It contains `DE` with shape 3000 × 66 × 5 and `labels` with 3,000 binary entries.
- `DTU_EEG` points to a directory containing `S1_Dataset_1s.npz` through `S18_Dataset_1s.npz`. Each file contains `eeg_slices` of shape 3000 × 66 × 128 and `event_slices` of shape 3000 × 1. The loader expects the original nested event format, with one object shared by all 50 windows of a trial.

### Submit and verify

Start from `experiments/DTU_S01_SDBformer_20261230_seed42`. The commands create a fresh working copy because training skips runs with an existing `metrics.json`. Activate the Python environment and adjust the partition in `run.sh` and the data paths below for your cluster. The archived splits are ready to use. To regenerate indices, run `python within_data.py` before submission.

```bash
set -eu
mkdir ../S01_rerun
cp -r models splits *.py run.sh ../S01_rerun/
cd ../S01_rerun
mkdir logs
export DTU_DE=/path/to/S1_DE_Features_1s.npz
export DTU_EEG=/path/to/DTU
sbatch --array=1-5%2 -J SD1_curve run.sh curve
sbatch --array=1-5%2 -J SD1_trial run.sh trial
sbatch --array=1-5%2 -J SD1_window run.sh window
sbatch -J SD1_loso run.sh loso
```

Once all jobs finish, run `python verify.py` to check weights, predictions and metrics, followed by `python plot_folds.py` for the comparison plot. Model definitions are in `models/loso.py` and `models/within.py`. The calls in `train.py` determine the settings used for these experiments.

### File index

| Relative path | Contents |
| --- | ---: |
| `report/learning_curve.csv` | Five means, standard deviations and realized shares |
| `report/learning_curve_runs.csv` | 25 fits across five budgets and five folds |
| `report/all_runs.csv` | Seeds, metrics and job IDs for 36 fits |
| `report/predictions_all.csv` | 23,940 window-level predictions and labels |
| `report/config.json` | Environment and source checksums |
| `splits/` | Outer folds and nested subset indices |
| `results/` | Checkpoints, epoch histories, predictions and within-subject CSP parameters |
| `logs/` | Training and validation logs |

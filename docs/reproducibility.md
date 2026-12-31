# Reproducibility

The runtime baseline is recorded in [`../requirements.txt`](../requirements.txt). The installation example uses Python 3.12. The [recorded S01 environment](../tutorials/Tutorial_EN.md#environment-and-inputs) used Python 3.10.18 and PyTorch 2.7.1+cu128.

## Seeds

The public S01 configuration uses fixed seeds at each stage.

| Stage | Setting |
|---|---|
| Stratified fold assignment | `random_state=42` |
| Trial subset order | `np.random.default_rng([42, 1, fold])` |
| PyTorch training | `torch.manual_seed(3407 + fold)` |
| Within-subject fold seeds | 3408, 3409, 3410, 3411, 3412 |
| LOSO run seed | 3408 |

CUDA deterministic mode is enabled in `train.py`. The exact GPU and CUDA stack can still affect runtime and low-order floating-point differences.

## Entry points

| File | Role |
|---|---|
| `within_data.py` | Creates trial-wise and window-wise split files and fits CSP on a selected training subset. |
| `train.py` | Trains one LOSO target, one within-subject fold, or one learning-curve level. |
| `models/loso.py` | Disentangled SDBformer used for cross-subject LOSO. |
| `models/within.py` | SDBformer-DE used for within-subject protocols. |
| `plot_splits.py` | Draws the split visualisations. |
| `plot_curve.py` | Draws the learning-curve figures. |
| `plot_folds.py` | Summarises fold-level metrics. |
| `verify.py` | Checks saved metrics, predictions, and split consistency. |
| `run.sh` | Slurm GPU wrapper. |

## Data format

Set the following environment variables before running the scripts.

```bash
export DTU_EEG=/path/to/DTU_EEG
export DTU_DE=/path/to/S1_DE_Features_1s.npz
```

For LOSO, `DTU_EEG` contains `S1_Dataset_1s.npz` through `S18_Dataset_1s.npz`. Each file stores `eeg_slices` of shape `(3000, 66, 128)` and `event_slices` of shape `(3000, 1)` in the [original event format](../tutorials/Tutorial_EN.md#environment-and-inputs).

For within-subject evaluation, `DTU_DE` must contain `DE` with shape `(3000, 66, 5)` and `labels` with shape `(3000,)`. The 3,000 windows represent 60 trials with 50 windows per trial. The public repository does not include DTU raw EEG or DE feature files.

## Recorded outputs

The `tutorials/report/` directory contains the recorded S01 summaries, split figures, predictions, and configuration used in the tutorial. Training outputs are written under `results/<protocol>/fold_<n>/ratio_<pct>/` and include `model_final.pt`, `metrics.json`, `predictions.csv`, and `train_history.csv`.

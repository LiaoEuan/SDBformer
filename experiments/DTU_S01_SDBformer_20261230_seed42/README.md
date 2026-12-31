# DTU S01 experiment

This folder contains the public code and fixed split indices for the DTU S01 tutorial example.

## Code map

```text
DTU_S01_SDBformer_20261230_seed42/
├── models/
│   ├── loso.py       # Disentangled SDBformer for LOSO
│   └── within.py     # SDBformer-DE for within-subject evaluation
├── splits/           # Saved trial-wise and window-wise indices
├── train.py          # Training and final evaluation
├── within_data.py    # Split creation and CSP fitting
├── plot_splits.py    # Split figures
├── plot_curve.py     # Learning-curve figures
├── plot_folds.py     # Fold-level summaries
├── verify.py         # Consistency checks
└── run.sh            # Slurm GPU wrapper
```

## Run order

```bash
mkdir -p logs
sbatch --array=1-5%2 run.sh trial
sbatch --array=1-5%2 run.sh window
sbatch --array=1-5%2 run.sh curve
sbatch run.sh loso
```

After all 36 runs finish, run `python verify.py` and then `python plot_folds.py`.

Set `DTU_EEG` and `DTU_DE` before running. See [`../../docs/reproducibility.md`](../../docs/reproducibility.md) for the expected data format and seed settings.

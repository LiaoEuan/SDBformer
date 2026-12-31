# SDBformer

**English** · [简体中文](README_CN.md) · [Tutorial](tutorials/Tutorial_EN.md) · [Results](tutorials/report/summary.csv)

PyTorch implementation of **SDBformer** (Spiking Dual-Branch Transformer) for EEG-based auditory attention decoding (AAD), with four evaluation protocols for DTU participant S01.

## What's New

- **Result tables are mapped to their actual experiments.** The earlier shortened label `Raw 5-fold CV Results` could be read as a strict cross-trial result. The updated tutorial states the split unit and evaluation question for every table.
- **AAD terms are used consistently.** The repository uses `Leave-One-Subject-Out`, `Trial-Wise 5-Fold`, `Window-Wise 5-Fold`, and `Learning Curve`.
- **Model versions are separated by evaluation setting.** Cross-subject LOSO uses `Disentangled SDBformer`; within-subject experiments use `SDBformer-DE`.
- **Figure 5d is explained in the Learning Curve context.** The previous description was shortened, which made the table title and the experiment meaning look inconsistent. This update clarifies the naming and interpretation without changing the reported results.

## Four experiments

| Tutorial | Question | Split unit | Model |
|---|---|---|---|
| [01 · Leave-One-Subject-Out](tutorials/Tutorial_EN.md#tutorial-01--leave-one-subject-out) | Can the model decode a new participant? | Subject | Disentangled SDBformer |
| [02 · Trial-Wise 5-Fold](tutorials/Tutorial_EN.md#tutorial-02--trial-wise-5-fold) | Can the model decode new trials from the same participant? | Complete trial | SDBformer-DE |
| [03 · Window-Wise 5-Fold](tutorials/Tutorial_EN.md#tutorial-03--window-wise-5-fold) | What happens when all 1 s windows are shuffled? | Individual window | SDBformer-DE |
| [04 · Learning Curve](tutorials/Tutorial_EN.md#tutorial-04--learning-curve) | How does accuracy change as more training trials are used? | Fixed test trials, increasing training trials | SDBformer-DE |

`Trial-Wise 5-Fold` keeps all windows from one trial together. `Window-Wise 5-Fold` shuffles individual windows. These two protocols answer different questions.

## DTU S01 results

| Evaluation setting | Accuracy |
|---|---:|
| Leave-One-Subject-Out | 56.43% |
| Trial-Wise 5-Fold | 67.60% ± 4.01% |
| Window-Wise 5-Fold | 73.07% ± 3.21% |
| Learning Curve, 50% → 90% training trials | 67.33% → 69.90% |

The figures and run-level files are in [`tutorials/report/`](tutorials/report/).

## Repository layout

```text
SDBformer/
├── README.md                         # Project entry point
├── README_CN.md                      # 中文入口
├── extract_de_features.py            # Five-band DE feature extraction
├── DE_SDBformer_DTU.py               # Cross-subject ablations
├── Caculate_EEG_model.py             # Model energy estimates
├── requirements.txt                  # Python runtime dependencies
├── CITATION.cff                      # GitHub citation metadata
├── CITATION.bib                      # BibTeX citation
├── LICENSE                           # MIT License
├── docs/
│   ├── evaluation_protocols.md       # Split definitions and interpretation
│   └── reproducibility.md            # Seeds, entry points, and data format
├── tutorials/
│   ├── Tutorial_EN.md                # Full English tutorial
│   ├── Tutorial_ZH.md                # 完整中文教程
│   ├── Tutorial_EN.html              # Offline English page
│   ├── Tutorial_ZH.html              # 离线中文页面
│   └── report/                       # Figures, CSV summaries, and config
└── experiments/
    └── DTU_S01_SDBformer_20261230_seed42/
        ├── models/
        │   ├── loso.py               # Disentangled SDBformer
        │   └── within.py             # SDBformer-DE
        ├── splits/                   # Saved trial and window indices
        ├── train.py                  # Training and evaluation entry point
        ├── within_data.py            # Split creation and CSP fitting
        ├── plot_splits.py            # Split visualisations
        ├── plot_curve.py             # Learning-curve plots
        ├── plot_folds.py             # Fold summaries
        ├── verify.py                 # Output checks
        └── run.sh                    # Slurm GPU entry point
```

## Installation

```bash
conda create -n sdbformer-aad python=3.12 -y
conda activate sdbformer-aad
pip install -r requirements.txt
```

Install the PyTorch build that matches the CUDA driver on the target machine when the pinned wheel is not available for that platform.

## Quick start

Prepare the [DTU inputs](docs/reproducibility.md#data-format) on Linux and set the GPU partition in `run.sh` for your Slurm cluster. These commands use the saved splits for all 36 runs.

```bash
cd experiments/DTU_S01_SDBformer_20261230_seed42
export DTU_DE=/path/to/S1_DE_Features_1s.npz
export DTU_EEG=/path/to/DTU_EEG
mkdir -p logs
sbatch --array=1-5%2 run.sh trial
sbatch --array=1-5%2 run.sh window
sbatch --array=1-5%2 run.sh curve
sbatch run.sh loso
```

After all jobs finish, verify the results and generate the figures.

```bash
python verify.py
python plot_splits.py
python plot_curve.py
python plot_folds.py
```

[Evaluation protocols](docs/evaluation_protocols.md) · [Seeds and data format](docs/reproducibility.md)

## Citation

Please cite the repository when you use the code, split definitions, or recorded tutorial results.

```bibtex
@software{liao_sdbformer_aad_evaluation_2026,
  author  = {Liao, Euan},
  title   = {SDBformer AAD Evaluation},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/LiaoEuan/SDBformer}
}
```

[BibTeX](CITATION.bib) · [CITATION.cff](CITATION.cff)

## License

This repository is released under the [MIT License](LICENSE).

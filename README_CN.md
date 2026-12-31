# SDBformer

[English](README.md) · **简体中文** · [实验教程](tutorials/Tutorial_ZH.md) · [结果汇总](tutorials/report/summary.csv)

SDBformer 是用于脑电听觉注意解码（AAD）的脉冲双分支 Transformer。本仓库提供 PyTorch 实现和 DTU S01 的四类评估实验。

## What's New

- **每张结果表都明确对应实验。** 旧版使用过 `Raw 5-fold CV Results` 这样的缩略标题，可能被误读为严格的跨试次实验。新版同时写出划分单位和评估问题。
- **统一 AAD 实验名称。** 现在使用 `Leave-One-Subject-Out`、`Trial-Wise 5-Fold`、`Window-Wise 5-Fold` 和 `Learning Curve`。
- **按评估场景区分模型版本。** 跨被试 LOSO 使用 `Disentangled SDBformer`，被试内实验使用 `SDBformer-DE`。
- **补充 Figure 5d 的实验语境。** 早期描述在缩略时把标题和实验含义写得不够清楚。新版将其放回 Learning Curve 语境中解释，已有结果不改写。

## 四类实验

| Tutorial | 评估问题 | 划分单位 | 模型 |
|---|---|---|---|
| [01 · Leave-One-Subject-Out](tutorials/Tutorial_ZH.md#tutorial-01--leave-one-subject-out) | 能否解码新被试？ | 被试 | Disentangled SDBformer |
| [02 · Trial-Wise 5-Fold](tutorials/Tutorial_ZH.md#tutorial-02--trial-wise-5-fold) | 能否解码同一被试的新试次？ | 完整 Trial | SDBformer-DE |
| [03 · Window-Wise 5-Fold](tutorials/Tutorial_ZH.md#tutorial-03--window-wise-5-fold) | 把全部 1 秒窗口打乱后，结果如何？ | 单个 Window | SDBformer-DE |
| [04 · Learning Curve](tutorials/Tutorial_ZH.md#tutorial-04--learning-curve) | 增加训练试次后，准确率如何变化？ | 测试 Trial 固定，训练 Trial 递增 | SDBformer-DE |

`Trial-Wise 5-Fold` 会把同一个 Trial 的所有窗口放在同一集合中。`Window-Wise 5-Fold` 会打乱单个窗口。这两个实验回答的问题不同。

## DTU S01 结果

| 实验 | 准确率 |
|---|---:|
| Leave-One-Subject-Out | 56.43% |
| Trial-Wise 5-Fold | 67.60% ± 4.01% |
| Window-Wise 5-Fold | 73.07% ± 3.21% |
| Learning Curve，50% → 90% 训练试次 | 67.33% → 69.90% |

图和逐次实验文件位于 [`tutorials/report/`](tutorials/report/)。

## 项目结构

```text
SDBformer/
├── README.md                         # English entry point
├── README_CN.md                      # 中文入口
├── extract_de_features.py            # 提取五频带 DE 特征
├── DE_SDBformer_DTU.py               # 跨被试消融实验
├── Caculate_EEG_model.py             # 模型能耗估算
├── requirements.txt                  # Python 运行依赖
├── CITATION.cff                      # GitHub 引用元数据
├── CITATION.bib                      # BibTeX 引用
├── LICENSE                           # MIT 许可证
├── docs/
│   ├── evaluation_protocols.md       # 划分定义与结果解释
│   └── reproducibility.md            # Seed、入口脚本和数据格式
├── tutorials/
│   ├── Tutorial_EN.md                # English Tutorial
│   ├── Tutorial_ZH.md                # 中文 Tutorial
│   ├── Tutorial_EN.html              # 离线英文页面
│   ├── Tutorial_ZH.html              # 离线中文页面
│   └── report/                       # 图、CSV 汇总和配置
└── experiments/
    └── DTU_S01_SDBformer_20261230_seed42/
        ├── models/
        │   ├── loso.py               # Disentangled SDBformer
        │   └── within.py             # SDBformer-DE
        ├── splits/                   # Trial 和 Window 划分索引
        ├── train.py                  # 训练与测试入口
        ├── within_data.py            # 划分生成与 CSP 拟合
        ├── plot_splits.py            # 划分可视化
        ├── plot_curve.py             # 学习曲线
        ├── plot_folds.py             # 五折结果汇总
        ├── verify.py                 # 输出检查
        └── run.sh                    # Slurm GPU 入口
```

## 安装

```bash
conda create -n sdbformer-aad python=3.12 -y
conda activate sdbformer-aad
pip install -r requirements.txt
```

如果目标机器没有对应的 PyTorch 预编译包，请根据 CUDA 驱动安装兼容的 PyTorch 版本。

## 快速开始

在 Linux 上准备 [DTU 输入文件](docs/reproducibility.md#data-format)，按集群配置调整 `run.sh` 的 GPU 分区。以下命令使用已保存的划分，提交全部 36 次训练。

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

全部任务结束后，依次运行以下命令核对结果并绘图。

```bash
python verify.py
python plot_splits.py
python plot_curve.py
python plot_folds.py
```

[评估协议](docs/evaluation_protocols.md) · [随机种子与数据格式](docs/reproducibility.md)

## 引用

如果使用本仓库的代码、数据划分定义或 Tutorial 结果，请引用本仓库。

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

## 许可证

本仓库采用 [MIT License](LICENSE)。

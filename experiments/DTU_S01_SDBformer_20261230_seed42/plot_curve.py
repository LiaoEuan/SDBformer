"""Rebuild the five-point DTU S01 curve from the 25 run records. Requires matplotlib."""
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
RATIOS = [50, 60, 70, 80, 90]


def write_rows(path, records):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def build_report(dest):
    dest.mkdir(exist_ok=True)
    rows, summary = [], []
    for ratio in RATIOS:
        trials = round(48 * ratio / 100)
        group = []
        for fold in range(1, 6):
            run = ROOT / f'results/trial/fold_{fold:02d}/ratio_{ratio:03d}'
            record = json.loads((run / 'metrics.json').read_text())
            assert (record['protocol'], record['fold'], record['ratio_pct']) == ('trial', fold, ratio)
            assert record['n_train'] == 50 * trials and record['n_test'] == 600
            group.append(record)
        rows.extend(group)
        scores = [r['accuracy'] for r in group]
        summary.append(dict(ratio_pct=ratio, actual_pct=100*trials/48,
                            trials=trials, train_seconds=50*trials, test_windows=600,
                            accuracy_mean=statistics.mean(scores), accuracy_sd=statistics.stdev(scores),
                            macro_f1_mean=statistics.mean(r['macro_f1'] for r in group),
                            kappa_mean=statistics.mean(r['kappa'] for r in group)))
    write_rows(dest / 'learning_curve_runs.csv', rows)
    write_rows(dest / 'learning_curve.csv', summary)
    return rows, summary


def plot_curve(dest, rows, summary, chinese=False):
    def label(zh, en):
        return zh if chinese else en

    if chinese:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42
    average = [100 * point["accuracy_mean"] for point in summary]
    deviation = [100 * point["accuracy_sd"] for point in summary]
    fig, ax = plt.subplots(figsize=(11.6, 5.9))
    fig.subplots_adjust(left=.105, right=.96, bottom=.235, top=.735)
    navy, teal = "#15314a", "#00685f"
    fig.text(.05, .905, label("训练试次越多，测试准确率如何变化？", "How does accuracy vary with the number of training trials?"),
             fontsize=16, weight="bold", color=navy)
    fig.text(.05, .835, label("DTU S01    每折先留出 12 个试次测试，再从其余 48 个试次中选取训练数据。",
                               "DTU S01    Each fold reserves 12 trials for testing and samples training data from the other 48."),
             fontsize=11.5, color="#4a6277")
    lower = [v - s for v, s in zip(average, deviation)]
    upper = [v + s for v, s in zip(average, deviation)]
    band = ax.fill_between(RATIOS, lower, upper, color="#d5f0ed", label=label("均值 ± 1 个折间标准差", "Mean ± 1 SD across folds"))
    for fold in range(1, 6):
        scores = [100 * r["accuracy"] for r in rows if r["fold"] == fold]
        line, = ax.plot(RATIOS, scores, color="#94adbf", lw=1.2, alpha=.85, label=label("各折准确率", "Individual folds"))
    main, = ax.plot(RATIOS, average, "o-", color=teal, lw=2.9, ms=7, label=label("五折平均准确率", "Five-fold mean"))
    for x, y in zip(RATIOS, average):
        ax.annotate(f"{y:.2f}%", (x, y), xytext=(0, 10), textcoords="offset points", ha="center",
                    weight="bold", fontsize=11, color=teal, bbox=dict(fc="white", ec="none", alpha=.9, pad=1))
    ticks = [f"{r['ratio_pct']}%\n{r['trials']} " + label("个试次", "trials") for r in summary]
    ax.set_xticks(RATIOS, ticks)
    ax.set_xlabel(label("训练比例（以每折可用的 48 个训练试次为基数）", "Target share of the 48 available training trials per fold"),
                  labelpad=11, color=navy, fontsize=12)
    ax.set_ylabel(label("测试准确率", "Test accuracy"), labelpad=9, color=navy, fontsize=12)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlim(47, 93)
    ax.margins(y=.22)
    ax.grid(axis="y", color="#d7e1eb", lw=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#a3b2bf")
    ax.tick_params(axis="both", colors=navy, length=0, pad=7, labelsize=11)
    ax.legend(handles=[main, line, band], loc="upper center", ncol=3, frameon=False, fontsize=10.5)
    name = "learning_curve_zh" if chinese else "learning_curve"
    fig.savefig(dest / f"{name}.png", dpi=180)
    fig.savefig(dest / f"{name}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--zh", action="store_true", help="Use Chinese labels for the figure.")
    options = parser.parse_args()
    output = ROOT / "report"
    runs, points = build_report(output)
    plot_curve(output, runs, points, chinese=options.zh)

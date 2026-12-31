"""Plot S01 partitions from archived indices. Run with --zh for Chinese labels."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "report"
SPLITS = ROOT / "splits"
INK, MUTED = "#15324a", "#496279"
TRAIN, TEST, UNUSED = "#087b78", "#c55520", "#dce4e9"


def text(zh, en):
    return zh if chinese else en


def panel(title, legend, height=3.45):
    fig = plt.figure(figsize=(11.6, height), facecolor="white")
    fig.text(.03, .885, title, fontsize=15, weight="bold", color=INK, va="center")
    fig.legend(handles=[Patch(facecolor=c, label=l) for c,l in legend],
               loc="center right", bbox_to_anchor=(.985,.885), frameon=False,
               fontsize=11, ncol=len(legend), handlelength=1.0, handletextpad=.45,
               columnspacing=1.3, labelcolor=INK)
    return fig


def save(fig, name):
    suffix = "_zh" if chinese else ""
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}{suffix}.{ext}", dpi=180)
    plt.close(fig)


def plot_loso():
    config = json.loads((SPLITS/"loso.json").read_text())
    subjects = sorted(config["source_subjects"]+[config["target_subject"]])
    assert subjects == list(range(1,19)) and config["target_subject"] == 1
    fig = panel(text("跨被试划分","Subject-level split"),
                [(TRAIN,text("训练 · 17 人","Train · 17 subjects")),(TEST,text("测试 · 1 人","Test · 1 subject"))],3.25)
    ax=fig.add_axes([.03,.58,.94,.18])
    ax.axis("off")
    for i,subject in enumerate(subjects):
        color = TEST if subject == config["target_subject"] else TRAIN
        ax.add_patch(Rectangle((i/18,0),.0526,1,fc=color))
        ax.text((i+.47)/18,.5,f"S{subject:02d}",color="white",ha="center",va="center",weight="bold",fontsize=11)
    fig.text(.03,.44,text("每个试次内的滑窗","Windowing within each trial"),weight="bold",fontsize=12,color=INK)
    ax=fig.add_axes([.036,.115,.49,.25])
    ax.set(xlim=(0,5),ylim=(0,4))
    for j in range(4):
        ax.add_patch(Rectangle((j,3-j+.1),2,.78,fc="#8baec9",ec="none"))
    ax.set_xticks(range(6),[f"{i} s" for i in range(6)])
    ax.set_yticks([])
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    ax.spines[:].set_visible(False)
    fig.text(.585,.32,text("窗长 2 s，步长 1 s，限于同一试次。","2 s windows, 1 s stride, within trial boundaries."),color=INK,fontsize=11.5)
    fig.text(.585,.215,text("每人 60 个试次，每个试次 49 个窗口。","60 trials per subject × 49 windows per trial."),color=INK,fontsize=11.5)
    fig.text(.585,.11,text("训练 49,980 窗，测试 2,940 窗。","49,980 training windows and 2,940 test windows."),color=INK,fontsize=11.5)
    save(fig,"split_loso")


def grid(fig, values, labels, counts, axis_title):
    """Show one run per row. The border includes its label and sample counts."""
    rows, cols = values.shape
    left, right = .108, .797
    top, bottom = .745, .405
    height = (top - bottom) / rows
    width = (right - left) / cols
    colors = (UNUSED, TRAIN, TEST)
    for i, row in enumerate(values):
        y = top - (i + 1) * height
        if i == 0:
            fig.add_artist(Rectangle((.019, y), .962, height, facecolor="#f0f6fa",
                                     edgecolor=INK, lw=2, transform=fig.transFigure))
        style = dict(va="center", color=INK, fontsize=11.3, weight="bold" if i == 0 else "normal")
        fig.text(.063, y + height / 2, labels[i], ha="center", **style)
        fig.text(.816, y + height / 2, counts[i], **style)
        for j, code in enumerate(row):
            fig.add_artist(Rectangle((left + j * width, y + .009), width - .0011, height - .018,
                                     transform=fig.transFigure, fc=colors[code], ec="none"))
    ticks = [1, 10, 20, 30, 40, 50, 60]
    for number in ticks:
        fig.text(left + (number - .5) * width, bottom - .030, str(number),
                 color=MUTED, ha="center", va="center", fontsize=10)
    fig.text((left + right) / 2, bottom - .088, axis_title, color=MUTED, fontsize=11,
             ha="center", va="center")


def example(fig, title, description):
    fig.add_artist(Rectangle((.019, .025), .962, .223, fc="#edf4f7", transform=fig.transFigure))
    fig.text(.039, .187, title, fontsize=12.5, color=INK, va="center", weight="bold")
    fig.text(.039, .118, description, fontsize=11.3, color=INK, va="center")


def plot_cv(protocol):
    trial_mode = protocol == "trial"
    split_map = np.zeros((5, 3000), dtype=int)
    for i in range(5):
        with np.load(SPLITS / f"{protocol}_{i+1:02d}.npz") as fold:
            split_map[i, fold["train_100"]] = 1
            split_map[i, fold["test"]] = 2
    assert np.all(split_map > 0) and np.all((split_map == 2).sum(axis=0) == 1)
    assert np.all((split_map == 2).sum(axis=1) == 600)
    by_trial = split_map.reshape(5, 60, 50)
    shared = ((by_trial == 1).any(2) & (by_trial == 2).any(2)).sum(1)
    assert np.all(shared == (0 if trial_mode else 60))

    # Each block summarizes the 50 windows of one trial in the first fold.
    test_counts = (by_trial[0] == 2).sum(axis=1)
    if trial_mode:
        assert (test_counts == 50).sum() == 12
        title = text("跨试次五折", "Trial-Wise 5-Fold")
        totals = text("48 个试次训练，12 个试次测试", "48 training trials, 12 test trials")
    else:
        assert np.all((test_counts > 0) & (test_counts < 50))
        title = text("全部样本打乱五折", "Window-Wise 5-Fold")
        totals = text("2,400 个样本训练，600 个样本测试", "2,400 training samples, 600 test samples")

    fig = panel(title, legend, height=2.15)
    fig.text(.032, .665, text("第 1 折", "Fold 1"), color=INK, weight="bold", fontsize=12, va="center")
    fig.text(.135, .665, totals, color=INK, fontsize=12, va="center")
    left, right = .035, .965
    bottom, height = .288, .222
    step = (right - left) / len(test_counts)
    fig.add_artist(Rectangle((left - .007, bottom - .035), right - left + .014, height + .07,
                             edgecolor=INK, facecolor="none", transform=fig.transFigure, lw=1.35))
    for index, count in enumerate(test_counts):
        x = left + index * step
        train_share = 1 - count / 50
        for color, start, share in [(TRAIN, 0, train_share), (TEST, train_share, count / 50)]:
            if share > 0:
                fig.add_artist(Rectangle((x + .001, bottom + start * height), step - .002, share * height,
                                         transform=fig.transFigure, fc=color, ec="none"))
        if index == 0 or (index + 1) % 5 == 0:
            fig.text(x + step / 2, .135, f"T{index + 1}", color=MUTED, fontsize=10.5,
                     va="center", ha="center")
    save(fig, "split_" + protocol)


def plot_nested():
    shares = [50, 60, 70, 80, 90]
    values = np.zeros((5, 60), dtype=int)
    with np.load(SPLITS / "trial_01.npz") as fold:
        test = np.unique(fold["test"] // 50)
        assert len(test) == 12
        values[:, test] = 2
        previous = set()
        for i, share in enumerate(shares):
            ids, counts = np.unique(fold[f"train_{share}"] // 50, return_counts=True)
            assert previous < set(ids) and set(ids).isdisjoint(test)
            assert (counts == 50).all() and len(ids) == round(48 * share / 100)
            values[i, ids] = 1
            previous = set(ids)
    fig = panel(text("第 1 折：固定测试试次，逐步增加训练试次", "Fold 1 • More training trials, same test set"),
                legend + [(UNUSED, text("未使用", "Unused"))], height=5.3)
    fig.text(.03, .794, text("每行单独训练一个模型。百分比以可用于训练的 48 个试次为基数。",
                              "Each row trains a new model on a subset of the 48 available training trials."),
             color=MUTED, fontsize=11.5)
    counts = [text(f"训练 {n}    测试 12", f"{n} train  /  12 test") for n in (values == 1).sum(1)]
    grid(fig, values, [f"{s}%" for s in shares], counts,
         text("试次编号（每格为一个完整试次）", "Trial number (one complete trial per cell)"))
    example(fig, text("框内的一次实验    第 1 折，训练比例 50%", "Outlined run    Fold 1 at 50%"),
            text("从 48 个候选试次中选 24 个训练，其余 24 个暂时不用。另有 12 个试次专用于测试。",
                 "Train on 24 of the 48 available trials. Leave 24 unused. Test on the 12 held-out trials."))
    fig.text(.039, .053, text("下一行加入 5 个训练试次，测试集保持固定。",
                               "The next row adds five training trials and uses the same test set."),
             color=MUTED, fontsize=11, va="center")
    save(fig, "split_curve")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--zh",action="store_true")
    chinese=parser.parse_args().zh
    if chinese:
        plt.rcParams["font.sans-serif"]=["Microsoft YaHei","Noto Sans CJK SC","SimHei","DejaVu Sans"]
    plt.rcParams["pdf.fonttype"]=42
    legend=[(TRAIN,text("训练","Training")),(TEST,text("测试","Test"))]
    OUT.mkdir(exist_ok=True)
    plot_loso()
    plot_cv("trial")
    plot_cv("window")
    plot_nested()

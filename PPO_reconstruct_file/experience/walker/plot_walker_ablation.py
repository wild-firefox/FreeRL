"""从 Walker 实验批次的逐种子评估及 TensorBoard 日志重画结果。"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


LABELS = {
    "A": "固定 LR · 熵 0.01", "B": "固定 LR · 熵 0", "C": "衰减 LR · 熵 0.01",
    "D": "衰减 LR · 熵 0", "P2": "线性均值 · clip", "P3": "tanh 均值 · tanh",
    "P4": "线性均值 · tanh", "V2": "单环境 · 256 步分段", "V3": "8 环境 × 256 步",
    "E": "固定 LR · 熵 0.001", "F": "衰减 LR · 熵 0.001",
}
COLORS = dict(A="#445a70", B="#157b80", C="#b65b2c", D="#8c6093",
              P2="#b65b2c", P3="#8c6093", P4="#2268ad", V2="#b65b2c", V3="#478566",
              E="#c78315", F="#28769d")
TITLES = {"entropy_lr": "熵系数与学习率", "action": "高斯均值与动作变换",
          "sampling": "轨迹分段与环境数", "confirmation": "新训练种子复核",
          "entropy_fixed": "熵系数与固定学习率", "entropy_decay": "熵系数与衰减学习率"}


def read_run(batch, group, seed, terrains, budget, horizon):
    r = json.loads((batch / "jobs" / f"{group}_seed{seed}.json").read_text(encoding="utf-8"))
    path = Path(r["checkpoint"])
    assert path.is_file() and r["seed"] == seed and r["steps"] == budget * horizon
    assert r["terrain_seeds"] == terrains and len(r["returns"]) == len(terrains)
    np.testing.assert_allclose(r["final_mean"], np.mean(r["returns"]))
    events = EventAccumulator(str(path.parent), size_guidance={"scalars": 0}).Reload()
    pts = events.Scalars("Eval/Average Return")
    assert [p.step for p in pts] == list(range(budget + 1))
    series = np.array([p.value for p in pts])
    assert np.isfinite(series).all()
    np.testing.assert_allclose(r["last100"], series[-100:].mean())
    return r, series, (pts[-1].wall_time - pts[0].wall_time) / 60


def read_batch(batch):
    protocol = json.loads((batch / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((batch / "summary.json").read_text(encoding="utf-8"))
    budget = protocol["budget"]
    horizon = protocol["ppo"]["horizon"]
    runs = {}
    for stage in summary["stages"]:
        for group, scores in stage["scores"].items():
            means, tails = [], []
            for seed in stage["seeds"]:
                key = group, seed
                if key not in runs:
                    terrains = protocol["confirmation_terrains" if stage["stage"] == "confirmation" else "selection_terrains"]
                    runs[key] = read_run(batch, group, seed, terrains, budget, horizon)
                means.append(runs[key][0]["final_mean"])
                tails.append(runs[key][0]["last100"])
            np.testing.assert_allclose([np.mean(means), np.mean(tails)], [scores["final_mean"], scores["last100"]])
    return summary, runs, horizon


def clean(ax, axis="y"):
    ax.grid(axis=axis, color="#d8dfe4", linewidth=.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def training_plot(batch, summary, runs, horizon):
    fig, axs = plt.subplots(2, 2, figsize=(14.4, 8.4), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("BipedalWalker-v3   |   策略更新后的评估回报", fontsize=18, fontweight="bold")
    window = 50
    for ax, stage in zip(axs.flat, summary["stages"]):
        seeds = stage["seeds"]
        ax.set_title(f"{TITLES[stage['stage']]}    ·    seed {', '.join(map(str, seeds))}", loc="left")
        for group in stage["scores"]:
            samples = [runs[group, s] for s in seeds]
            smooth = np.stack([np.convolve(series[1:], np.ones(window)/window, "valid") for _, series, _ in samples])
            mean, sd = smooth.mean(0), smooth.std(0, ddof=1)
            x = np.arange(window, window + len(mean))
            label = LABELS[group]
            if stage["stage"] == "action" and group == "B":
                label = "tanh 均值 · clip"
            if stage["stage"] == "sampling" and group == "P4":
                label = "单环境 · 2048 步"
            minutes = np.mean([m for _, _, m in samples])
            ax.fill_between(x, mean-sd, mean+sd, color=COLORS[group], alpha=.10, linewidth=0)
            ax.plot(x, mean, color=COLORS[group], lw=1.6, label=f"{group}  {label}  ·  {minutes:.0f} 分")
        ax.legend(loc="lower right", fontsize=8, frameon=True, ncol=2 if len(stage["scores"]) == 4 else 1)
        ax.set_xlim(0, x[-1])
        clean(ax)
    fig.supylabel("评估回报")
    fig.supxlabel(f"策略更新次数（每次 {horizon:,} 个环境步）\n每个种子先做 50 次更新的滑动平均，再取种子均值 ±1 个样本标准差。图例用时为每个种子的平均训练分钟数。", fontsize=10)
    fig.savefig(batch / "Walker_ablation_learning_curves.png", dpi=165)
    plt.close(fig)


def final_plot(batch, summary, runs):
    confirmation = summary["stages"][-1]["stage"] == "confirmation"
    if confirmation:
        fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 5.65), gridspec_kw={"width_ratios": [1.55, 1]},
                                          layout="constrained")
    else:
        fig, left = plt.subplots(figsize=(11, 6.8), layout="constrained")
    fig.suptitle("BipedalWalker-v3   |   最终模型在 30 个地形上的评估回报", fontsize=17, fontweight="bold")
    groups = list(dict.fromkeys(g for stage in summary["stages"] for g in stage["scores"]))
    seeds = summary["stages"][0]["seeds"]
    tints = ["#4c79a6", "#ce7635", "#509788", "#965d92", "#918034"]
    values = [runs[g,s][0]["final_mean"] for g in groups for s in seeds]
    span = max(max(values) - min(values), 50)
    label_x = max(values) + span * .05
    for i, group in enumerate(groups):
        vals = [runs[group,s][0]["final_mean"] for s in seeds]
        left.plot([min(vals), max(vals)], [i,i], color="#bfc8cf", lw=1.3)
        for seed, (val,c) in enumerate(zip(vals,tints)):
            left.scatter(val,i+(seed-(len(seeds)-1)/2)*.10,color=c,s=30,label=f"seed {seeds[seed]}" if i==0 else None)
        left.scatter(np.mean(vals), i, marker="D", s=35, color="#243548", label="跨种子均值" if i==0 else None)
        left.text(label_x,i,f"{np.mean(vals):.1f} ± {np.std(vals, ddof=1):.1f}",va="center",fontsize=9,color="#243548")
    left.set_yticks(range(len(groups)), [f"{g}  {LABELS[g]}" for g in groups])
    left.invert_yaxis()
    left.set_xlim(min(values)-span*.05, label_x+span*.30)
    left.set_title("训练种子 " + "、".join(map(str,seeds)),loc="left")
    left.set_xlabel("每点为一个模型的 30 回合均值；右列为训练种子间的均值 ± 样本标准差")
    left.legend(loc="upper center", bbox_to_anchor=(.5,-.11), ncol=len(seeds)+1, fontsize=8, frameon=False)
    clean(left,"x")
    if not confirmation:
        fig.savefig(batch / "Walker_ablation_final_models.png", dpi=165)
        plt.close(fig)
        return
    stage = summary["stages"][-1]
    names = list(stage["scores"])
    for seed,c in zip(stage["seeds"], ["#2268ad","#a9552a"]):
        pair = [runs[g,seed][0]["final_mean"] for g in names]
        right.plot([0,1],pair,"o-",lw=2,ms=7,color=c,label=f"seed {seed}   +{pair[1]-pair[0]:.1f}")
        for i, val in enumerate(pair):
            right.annotate(f"{val:.1f}",(i,val),xytext=((-10 if i==0 else 10),0),
                           textcoords="offset points",ha="right" if i==0 else "left",va="center",color=c)
    tick_labels = []
    for group in names:
        scores = [runs[group, seed][0]["final_mean"] for seed in stage["seeds"]]
        tick_labels.append(f"{group}   {LABELS[group]}\n{np.mean(scores):.1f} ± {np.std(scores, ddof=1):.1f}")
    right.set(xlim=(-.42,1.42),xticks=[0,1],xticklabels=tick_labels,
              ylabel="评估回报",xlabel="同一条线连接同一个新训练种子")
    right.set_title("复核   ·   训练种子 3、4，另用 30 个地形",loc="left")
    right.legend(loc="upper left", frameon=False)
    right.margins(y=.22)
    clean(right)
    fig.savefig(batch / "Walker_ablation_final_models.png", dpi=165)
    plt.close(fig)


def write_paired_analysis(batch, summary, runs):
    seeds = summary["stages"][0]["seeds"]
    lines = ["# Walker 五种子结果", "",
             "最终回报为各最终模型在相同 30 个地形上的平均回报。末段回报取最后 100 次更新的评估均值。± 表示训练种子间的样本标准差。", "",
             "|配置|最终回报|末段回报|", "|---|---:|---:|"]
    for group in summary["groups"]:
        rows = [runs[group,s][0] for s in seeds]
        cells = []
        for key in ("final_mean", "last100"):
            vals = [r[key] for r in rows]
            cells.append(f"{np.mean(vals):.1f} ± {np.std(vals, ddof=1):.1f}")
        lines.append(f"|{group} {LABELS[group]}|{'|'.join(cells)}|")
    lines += ["", "## 相同训练种子的配对差", "",
              "每一行用右侧配置减去左侧配置。逐种子列按 seed 0 至 4 排列。", "",
              "|对照|最终回报平均差|逐种子回报差|提升种子数|末段回报平均差|",
              "|---|---:|---|---:|---:|"]
    for left, right in (("A","E"),("E","B"),("C","F"),("F","D"),("E","F"),
                        ("B","P2"),("B","P3"),("B","P4"),("P4","V2"),("V2","V3"),("P4","V3")):
        diffs = [runs[right,s][0]["final_mean"] - runs[left,s][0]["final_mean"] for s in seeds]
        tail = np.mean([runs[right,s][0]["last100"] - runs[left,s][0]["last100"] for s in seeds])
        lines.append(f"|{left} → {right}|{np.mean(diffs):+.1f}|{' / '.join(f'{v:+.1f}' for v in diffs)}|{sum(v>0 for v in diffs)}/5|{tail:+.1f}|")
    lines += ["", "## 分阶段比较", ""]
    for stage in summary["stages"]:
        groups = list(stage["scores"])
        best = max(groups, key=lambda g: stage["scores"][g]["final_mean"])
        steady = min(groups, key=lambda g: stage["scores"][g]["final_std"])
        late = max(groups, key=lambda g: stage["scores"][g]["last100"])
        other = max((g for g in groups if g != best), key=lambda g: stage["scores"][g]["final_mean"])
        paired = [runs[best,s][0]["final_mean"] - runs[other,s][0]["final_mean"] for s in seeds]
        lines.append(f"- **{TITLES[stage['stage']]}**。最终均值最高的是 {best}，比 {other} 高 {np.mean(paired):.1f} 分，"
                     f"同种子对比在 {sum(v>0 for v in paired)}/5 个种子上领先。训练末段均值最高的是 {late}，最终回报跨种子波动最小的是 {steady}。")
    lines += ["", "V2 与 V3 使用相同的 256 步 GAE 段长，二者适合比较轨迹来源。这里的种子间标准差衡量最终策略表现的波动，梯度估计的方差需要在固定策略上另行测量。"]
    (batch / "Walker_5seeds_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_batch(batch):
    summary, runs, horizon = read_batch(batch)
    plt.rcParams.update({"font.family": ["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus": False})
    training_plot(batch, summary, runs, horizon)
    final_plot(batch, summary, runs)
    if len(summary["stages"][0]["seeds"]) == 5 and "F" in summary["groups"]:
        write_paired_analysis(batch, summary, runs)
    print(f"Verified {len(runs)} models from {len(summary['stages'])} stages.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    plot_batch(parser.parse_args().batch.resolve())

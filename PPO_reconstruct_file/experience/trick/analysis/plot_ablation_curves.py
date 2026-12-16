"""合并完整批次的三种子训练曲线。从 trick 目录运行 python analysis/plot_ablation_curves.py。"""
import argparse
import sys
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experience.trick.experiments.log_paths import COMPARISONS, ablation_batches

COLORS = {
    "P4": "#23476d", "ObsRMS": "#007d7a", "RewardRMS": "#ca651c",
    "Ortho": "#86529d", "LinearLR": "#aa3e53", "Count": "#007d7a",
    "Tanh": "#168ac8",
}
SEEDS = (0, 1, 2)
WINDOW = 50


def read_campaign(campaign):
    groups = defaultdict(lambda: defaultdict(dict))
    for batch in ablation_batches(campaign):
        paths = sorted(batch.glob("*/seed_*/*/*/ppo_metrics.json"))
        if not paths or f"FINISHED completed={len(paths)}/{len(paths)} failed=[]" not in (
            batch / "batch.log"
        ).read_text(encoding="utf-8").splitlines()[-1]:
            raise ValueError(f"批次尚未完整结束: {batch}")
        for path in paths:
            row = json.loads(path.read_text(encoding="utf-8"))
            seed_runs = groups[row["environment"]][row["algorithm"]]
            seed = row["training_seed"]
            if seed in seed_runs or row["steps_per_update"] != 2048:
                raise ValueError(f"重复种子或不同更新预算: {path}")
            y = np.asarray(row["online_returns"], dtype=float)
            if y.shape != (row["iterations"],) or not np.isfinite(y).all():
                raise ValueError(f"在线评估长度或数值异常: {path}")
            np.testing.assert_allclose([y[-1], y[-WINDOW:].mean()],
                                       [row["last_update_return"], row["last_50_mean"]])
            fixed = np.asarray(row["fixed_seed_returns"], dtype=float)
            if (row["eval_seeds"] != list(range(91000, 91030)) or fixed.shape != (30,)
                    or not np.isfinite(fixed).all()):
                raise ValueError(f"固定 30 回合评估不一致: {path}")
            np.testing.assert_allclose(fixed.mean(), row["fixed_seed_mean"])
            seed_runs[seed] = (y, row["minutes"], fixed.mean())
    return groups


def draw(groups, campaign, *, variance=False, activation=False):
    if len(groups) != 4:
        raise ValueError(f"预期 4 个环境，读到 {list(groups)}")
    matplotlib.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                                "axes.unicode_minus": False, "font.size": 10})
    figure = Figure(figsize=(14.8, 9.8), layout="constrained")
    grid = figure.add_gridspec(4, 2, height_ratios=[1, .13, 1, .13])
    heading = "评估回报的跨种子方差" if variance else "策略更新后的评估回报"
    title = "PPO 隐藏层激活函数 · ReLU 与 Tanh" if activation else "PPO 单因素消融"
    figure.suptitle(f"{title}  |  {heading}", fontsize=20, fontweight="bold")
    for idx, (env, variants) in enumerate(groups.items()):
        r, c = divmod(idx, 2)
        ax = figure.add_subplot(grid[2*r, c])
        key = figure.add_subplot(grid[2*r+1, c])
        key.axis("off")
        n = len(next(iter(variants.values()))[0][0])
        x = np.arange(1, n+1)
        start = np.maximum(0, x-WINDOW)
        zero_curves = []
        names = sorted(variants, key=lambda name: list(COLORS).index(name) if name in COLORS else len(COLORS))
        for name in names:
            runs = variants[name]
            if set(runs) != set(SEEDS):
                raise ValueError(f"{env} / {name}: 种子不完整")
            curves = np.stack([runs[s][0] for s in SEEDS])
            if curves.shape != (len(SEEDS), n):
                raise ValueError(f"{env} / {name}: 更新预算无法对齐")
            sums = np.pad(curves.cumsum(axis=1), ((0, 0), (1, 0)))
            rolling = (sums[:, x]-sums[:, start]) / (x-start)
            np.testing.assert_allclose(rolling[:, -1], curves[:, -WINDOW:].mean(axis=1))
            minutes = np.mean([runs[s][1] for s in SEEDS])
            y = rolling.var(axis=0, ddof=1) if variance else rolling.mean(axis=0)
            label = f"{name}  {minutes:.1f} 分"
            if activation:
                fixed = np.array([runs[s][2] for s in SEEDS])
                method = "P4 · ReLU" if name == "P4" else "Tanh"
                label = (f"{method}   {minutes:.1f} 分   "
                         f"固定 30 回合 {fixed.mean():.1f} ± {fixed.std(ddof=1):.1f}")
            line, = ax.plot(x, y, lw=1.9, color=COLORS.get(name), label=label)
            if not variance:
                sd = rolling.std(axis=0, ddof=1)
                ax.fill_between(x, y-sd, y+sd, lw=0, color=line.get_color(), alpha=.14)
            if np.all(y == 0):
                zero_curves.append(name)
        ax.set(title=f"{env}  ·  {n:,} 次更新", xlim=(1, n),
               ylabel="样本方差（回报平方）" if variance else "评估回报")
        if variance:
            ax.set_ylim(bottom=0)
        if len(zero_curves) == len(variants):
            ax.set(ylim=(-.04, 1), yticks=[0])
            note = "所有方法的跨种子方差均为 0" if variance else "所有方法的在线评估均值均为 0"
            ax.text(.5, .50, note, transform=ax.transAxes,
                    ha="center", va="center", color="#474f59", fontsize=12)
        elif zero_curves:
            ax.text(.98, .96, "、".join(zero_curves) + " 全程为 0", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9, color="#474f59")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d9e0e6", lw=.7)
        ax.set_axisbelow(True)
        key.legend(*ax.get_legend_handles_labels(), ncols=1 if activation else 3, loc="center",
                   columnspacing=1.2, fontsize=9, frameon=False)
    detail = ("曲线为种子 0、1、2 的样本方差（分母为 2）。"
              if variance else "实线为种子 0、1、2 的均值，阴影为 ±1 个样本标准差。")
    legend_note = "图例为平均训练分钟数和最终模型复评的均值 ± 样本标准差。" if activation else "图例为平均训练分钟数。"
    figure.supxlabel("策略更新次数（每次 2,048 个训练环境步）\n"
                     f"每个种子先取最近至多 50 次在线评估的均值。{detail}{legend_note}", fontsize=10)
    suffix = "variance" if variance else "1std"
    COMPARISONS.mkdir(parents=True, exist_ok=True)
    target = COMPARISONS / f"learning_curves_{campaign}_3seeds_{suffix}.png"
    figure.savefig(target, dpi=170)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default="1211234406", help="Ablation 下的时间戳，或原批次名中 t 之后的十位编号")
    parser.add_argument("--tanh-campaign", help="仅含 Tanh 的补训批次，同时生成激活函数对照图")
    args = parser.parse_args()
    campaign = args.campaign
    groups = read_campaign(campaign)
    if args.tanh_campaign:
        extra = read_campaign(args.tanh_campaign)
        if set(extra) != set(groups):
            parser.error("补训与首轮的环境不一致")
        pairs = {}
        for env, variants in groups.items():
            if "P4" not in variants or "Tanh" in variants or set(extra[env]) != {"Tanh"}:
                parser.error(f"{env} 需要首轮 P4 和单独补训的 Tanh")
            variants.update(extra[env])
            pairs[env] = {key: variants[key] for key in ("P4", "Tanh")}
        campaign += f"_{args.tanh_campaign}"
        for variance in (False, True):
            print(draw(pairs, f"activation_{campaign}", variance=variance, activation=True))
    for variance in (False, True):
        print(draw(groups, campaign, variance=variance))

"""从五种子在线评估和固定种子复评生成同预算的三算法对比图、表。"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from ppo_report import training_minutes


ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
BATCH = LOGS / "batch_P4_trust_region_20261210-191558-446267"
PPO_RUNS = {
    "CartPole-v1": LOGS / "batch_P4_20261210-164308-456184",
    "Pendulum-v1": LOGS / "batch_P4_20261210-184334-514814",
    "BipedalWalker-v3": ROOT / "experience/walker/logs/walker_ablation_20261202-203515-545426",
}
BUDGETS = {"CartPole-v1": 100, "Pendulum-v1": 200, "BipedalWalker-v3": 1000}
COLORS = {"PPO": "#1969a8", "TRPO_minibatch": "#c3621b", "TRGPPO": "#18826e"}
METRICS = ("末次在线回报", "末 50 次均值", "固定 30 种子均值", "训练分钟")


def read_run(env, algo, seed, n, trust_region_batch):
    historical = env == "BipedalWalker-v3" and algo == "PPO"
    source = PPO_RUNS[env] if algo == "PPO" else trust_region_batch
    tag = "P4" if historical else algo
    config_file, = (source / env / f"seed_{seed}" / tag).glob("*/config.json")
    run = config_file.parent
    cfg = json.loads(config_file.read_text(encoding="utf-8"))
    assert (cfg["id"], cfg["algo"], cfg["seed"]) == (env, tag, seed)
    assert cfg["num_iterations"] == (2000 if historical else n)
    assert cfg["PPO"]["horizon"] == 2048 and cfg["PPO"]["eval_episodes"] == 1
    ev = EventAccumulator(str(run), size_guidance={"scalars": 0}).Reload()
    pts = ev.Scalars("Eval/Average Return")[:n + 1]
    assert [p.step for p in pts] == list(range(n + 1)), run
    y = np.array([p.value for p in pts[1:]])
    minutes = training_minutes(pts, run)
    assert np.isfinite(y).all() and minutes > 0
    fixed = np.nan
    if historical and n == 2000:
        evaluations = source.parent / "walker_5seeds_20261203-161237-469065" / "jobs"
        report = json.loads((evaluations / f"P4_seed{seed}.json").read_text(encoding="utf-8"))
        assert report["terrain_seeds"] == list(range(91000, 91030)) and len(report["returns"]) == 30
        assert report["steps"] == n * 2048 and report["seed"] == seed
        assert Path(report["checkpoint"]).parent.name == run.name and Path(report["checkpoint"]).name == "model_final.pth"
        fixed = np.mean(report["returns"])
        np.testing.assert_allclose(report["final_mean"], fixed)
    elif not historical:
        report = json.loads((run / "ppo_metrics.json").read_text(encoding="utf-8"))
        assert report["eval_seeds"] == list(range(91000, 91030))
        assert len(report["fixed_seed_returns"]) == 30
        np.testing.assert_allclose(report["online_returns"], y)
        fixed = np.mean(report["fixed_seed_returns"])
        np.testing.assert_allclose([y[-1], y[-50:].mean(), fixed, minutes],
                                   [report[k] for k in ("last_update_return", "last_50_mean", "fixed_seed_mean", "minutes")])
    return y, [y[-1], y[-50:].mean(), fixed, minutes]


def trailing_mean(y):
    end = np.arange(1, len(y) + 1)
    start = np.maximum(0, end - 50)
    sums = np.r_[0., y.cumsum()]
    return (sums[end] - sums[start]) / (end - start)


def main(walker_batch=None):
    budgets = dict(BUDGETS)
    destination = BATCH
    if walker_batch is not None:
        budgets["BipedalWalker-v3"] = 2000
        destination = walker_batch.resolve(strict=True)
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10})
    fig = plt.figure(figsize=(13, 8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.1))
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
    fig.suptitle("P4 配置下的策略更新与评估回报", fontsize=18, fontweight="bold")
    fig.supxlabel("策略更新次数（每次 2,048 个训练环境步）", fontsize=11)
    summary = ["| 环境 | 算法 | 更新次数 | 末次在线回报 | 末 50 次均值 | 固定 30 种子均值 | 训练分钟 |",
               "|---|---|---:|---:|---:|---:|---:|"]
    detail = ["| 环境 | 算法 | 指标 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 | 样本标准差 | 样本方差 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ax, (env, n) in zip(axes, budgets.items()):
        source = destination if env == "BipedalWalker-v3" else BATCH
        for algo, color in COLORS.items():
            seeds = [read_run(env, algo, s, n, source) for s in range(5)]
            curves = np.stack([trailing_mean(y) for y, _ in seeds])
            values = np.array([v for _, v in seeds])
            np.testing.assert_allclose(curves[:, -1], values[:, 1])
            x = np.arange(1, n + 1)
            mean, sd = curves.mean(0), curves.std(0, ddof=1)
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=.13, linewidth=0)
            ax.plot(x, mean, lw=2, color=color, label=f"{algo}  ·  {values[:, 3].mean():.1f} 分")
            cells = []
            for metric, v in zip(METRICS, values.T):
                if np.isnan(v).all():
                    cells.append("缺第 1,000 次权重")
                    detail.append(f"| {env} | {algo} | {metric} |" + " — |" * 8)
                    continue
                assert np.isfinite(v).all()
                cells.append(f"{v.mean():.2f} ± {v.std(ddof=1):.2f}")
                numbers = [*v, v.mean(), v.std(ddof=1), v.var(ddof=1)]
                detail.append(f"| {env} | {algo} | {metric} | " + " | ".join(f"{z:.2f}" for z in numbers) + " |")
            summary.append(f"| {env} | {algo} | {n} | " + " | ".join(cells) + " |")
        ax.set(title=env, ylabel="评估回报", xlim=(1, n))
        ax.grid(axis="y", color="#d8dfe4", lw=.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", fontsize=9, framealpha=.93)
    fig.text(.5, -.025, "每个种子先取最近至多 50 次更新的均值；实线为 5 个种子均值，阴影为 ±1 个样本标准差。图例为每个种子的平均训练分钟数。",
             ha="center", fontsize=10)
    fig.savefig(destination / "P4_three_algorithms.png", dpi=165, bbox_inches="tight", pad_inches=.16)
    plt.close(fig)
    notes = ["# P4 配置下的三算法对比", "", "训练种子 0–4，每次更新 2,048 个环境步。表中为五个种子的均值 ± 样本标准差。", "",
             "1. 末次在线回报取第 N 次更新后的确定性单回合成绩，在线环境沿自己的随机序列 reset。",
             "2. 末 50 次均值先在每个种子内取第 N−49 到 N 次的在线回报均值，再跨种子统计。等于图的末点。",
             "3. 固定 30 种子均值用第 N 次权重在 91000–91029 各评估一回合，再将每个训练种子的 30 回合均值等权汇总。",
             "4. 训练分钟取 TensorBoard 第 0 到第 N 次在线评估的实际时间差，包含期间的采样、更新和在线评估；不含训练后的固定种子复评。历史批次的机器负载可能不同。", "",
             "![五种子学习曲线](P4_three_algorithms.png)", "", *summary, "", "## 逐种子读数", "", *detail, "",
             "## 数据来源", "", f"TRPO_minibatch 与 TRGPPO 的 CartPole、Pendulum 取自 {BATCH.name}，Walker 取自 {destination.name}。PPO 取以下批次。", ""]
    for env, path in PPO_RUNS.items():
        notes.append(f"- {env}：`{path.relative_to(ROOT).as_posix()}`")
    if walker_batch is None:
        notes += ["", "Walker 的 PPO 取历史 P4 完整曲线的前 1,000 次。五个种子的 best 和 final 均未保留第 1,000 次权重，因此该预算的固定种子复评缺失。"]
    else:
        notes += ["", "Walker 三种算法均比较第 2,000 次更新。PPO 的 30 地形结果取自 walker_5seeds_20261203-161237-469065 对同一组最终权重的复评。"]
        continued = sorted(destination.glob("BipedalWalker-v3/seed_*/*/continued/resume_timing.json"))
        if continued:
            jobs = "、".join(f"{p.parents[2].name}/{p.parents[1].name}" for p in continued)
            notes += ["", f"从历史断点继续的任务为 {jobs}。曲线保留断点前的在线评估，用时扣除两段训练之间的间隔。断点保存了模型、优化器及 PyTorch/NumPy 随机状态，续训从新回合开始。"]
    (destination / "P4_three_algorithms.md").write_text("\n".join(notes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walker-batch", type=Path, help="两个信赖域算法均训练到 2,000 次的 Walker 批次")
    main(parser.parse_args().walker_batch)

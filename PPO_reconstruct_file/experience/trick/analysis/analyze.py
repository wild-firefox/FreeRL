"""每个算法设置与同一环境、同一训练种子的 P4 配对。"""
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from ..trick_config import VARIANTS
from ..experiments.experiment_config import ITERATIONS, SEEDS


def analyze(batch: Path, env: str, *, baseline_batch=None):
    figure = Figure(figsize=(11, 5.5), layout='constrained')
    ax = figure.subplots()
    lines = [f'# {env} 单因素结果', '',
             f'每组 {ITERATIONS[env]} 次更新，每次 2,048 步。每个种子独立训练，最终权重在 91000–91029 各测一回合。',
             '配对差等于同一训练种子下该方法的固定 30 回合均值减去 P4 的均值。', '',
             '| 方法 | 末次在线 | 末 50 次 | 固定 30 回合 | 配对差 0 / 1 / 2 | 平均配对差 | 平均分钟 |',
             '|---|---:|---:|---:|---|---:|---:|']
    signals = []
    comparisons = {}
    names = ['P4', *(name for name in VARIANTS if name != 'P4' and (batch / env / 'seed_0' / name).is_dir())]
    for name in names:
        rows = []
        for seed in SEEDS:
            source = baseline_batch if name == 'P4' and baseline_batch else batch
            path, = (source / env / f'seed_{seed}' / name).glob('*/ppo_metrics.json')
            r = json.loads(path.read_text(encoding='utf-8'))
            assert (r['training_seed'], r['iterations'], r['eval_seeds']) == (seed, ITERATIONS[env], list(range(91000, 91030)))
            rows.append(r)
        vals = np.array([[r[k] for k in ('last_update_return', 'last_50_mean', 'fixed_seed_mean')] for r in rows])
        if name == 'P4':
            baseline = vals[:, 2].copy()
            baseline_tail = vals[:, 1].copy()
        diff = vals[:, 2] - baseline
        if name != 'P4':
            wins = np.count_nonzero(diff > 0)
            tail_difference = (vals[:, 1] - baseline_tail).mean()
            if wins == len(SEEDS) and tail_difference > 0:
                verdict = '可在本环境用新种子复验'
            elif np.all(diff == 0):
                verdict = '本预算下最终回报持平'
            else:
                verdict = '本轮保留 P4 默认值'
            signals.append(f'- {name} 有 {wins}/{len(SEEDS)} 个种子的最终固定评估高于 P4，末 50 次平均差 {tail_difference:+.2f}，{verdict}。')
            comparisons[name] = f'{diff.mean():+.2f} ({wins}/3)'
        stats = [f'{col.mean():.2f} ± {col.std(ddof=1):.2f}' for col in vals.T]
        lines.append('| ' + ' | '.join([name, *stats, ' / '.join(f'{v:+.2f}' for v in diff),
                                        f'{diff.mean():+.2f}', f'{np.mean([r["minutes"] for r in rows]):.1f}']) + ' |')
        curves = np.array([r['online_returns'] for r in rows])
        x = np.arange(1, curves.shape[1]+1)
        sums = np.pad(curves.cumsum(1), ((0, 0), (1, 0)))
        start = np.maximum(0, x-50)
        rolling = (sums[:, x] - sums[:, start]) / (x-start)
        mean, sd = rolling.mean(0), rolling.std(0, ddof=1)
        curve, = ax.plot(x, mean, label=name)
        ax.fill_between(x, mean-sd, mean+sd, color=curve.get_color(), alpha=.12, linewidth=0)
    ax.set(title=env, xlabel='Policy updates (2,048 training steps each)', ylabel='Evaluation return (trailing 50)')
    ax.legend()
    ax.grid(axis='y', alpha=.2)
    figure.savefig(batch / 'comparison.png', dpi=150)
    lines.extend(['', '## 本环境的候选项', '', *signals,
                  '', '三个配对种子用于筛选。通用默认值还需其他环境与新增种子验证。'])
    if baseline_batch:
        lines.extend(['', f'P4 对照来自 `{baseline_batch.name}`。'])
    (batch / 'analysis.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return comparisons


def write_overview(path, completed):
    envs = list(completed)
    lines = ['# 各环境相对 P4 的表现', '',
             '单元格为固定 30 回合原始回报的平均配对差，括号为改善的训练种子数。各环境的回报量纲不同。', '',
             '| 方法 | ' + ' | '.join(envs) + ' |', '|---|' + '---:|' * len(envs)]
    for method in VARIANTS:
        if not any(method in completed[e] for e in envs):
            continue
        lines.append('| ' + method + ' | ' + ' | '.join(completed[e].get(method, '未安排') for e in envs) + ' |')
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')

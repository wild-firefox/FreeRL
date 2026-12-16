"""按 plan.json 汇总已完成的复验。运行 python analysis/report_followup.py logs/Followup/<时间戳>。"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

if __package__:
    from .plot_ablation_curves import COLORS, WINDOW
else:
    from plot_ablation_curves import COLORS, WINDOW


METRICS = ('last_update_return', 'last_50_mean', 'fixed_seed_mean')
# 同一种方法在不同环境、对照和更新后的图中保持相同颜色。
PALETTE = {**COLORS, 'Std05': '#8c559b', 'AdaptiveKL': '#d07815', 'AdamEps': '#ab4437',
           'ActorHead': '#3a8654', 'CountGlobal': '#ba5427', 'CNN84': '#137c6d',
           'ObsRMS_Std05': '#a04b88', 'ObsRMS_AdaptiveKL': '#c86725'}


def read_result(root, item):
    """只有正式落盘的最终指标才纳入统计，缺少的新结果可在训练后补读。"""
    paths = list((root / item['dir']).rglob('ppo_metrics.json'))
    if not paths and item['source'] == 'train':
        return None
    if len(paths) != 1:
        raise ValueError(f"需要唯一结果，找到 {len(paths)} 份：{item['dir']}")
    path = paths[0]
    row = json.loads(path.read_text(encoding='utf-8'))
    expected = (item['env'], item.get('recorded_algo', item['algo']), item['seed'], item['iterations'])
    if (row['environment'], row['algorithm'], row['training_seed'], row['iterations']) != expected:
        raise ValueError(f'结果与计划不一致：{path}')
    online = np.asarray(row['online_returns'], float)
    fixed = np.asarray(row['fixed_seed_returns'], float)
    if (online.shape != (item['iterations'],) or not np.isfinite(online).all()
            or row['eval_seeds'] != list(range(91000, 91030)) or fixed.shape != (30,)
            or not np.isfinite(fixed).all() or not np.isfinite(row['minutes']) or row['minutes'] < 0):
        raise ValueError(f'评估窗口、固定种子或用时异常：{path}')
    np.testing.assert_allclose([online[-1], fixed.mean()], [row['last_update_return'], row['fixed_seed_mean']])
    if online.size >= WINDOW:
        np.testing.assert_allclose(online[-WINDOW:].mean(), row['last_50_mean'])
    return row


def stats(values, *, signed=False, digits=2):
    if not values:
        return '—'
    numbers = list(values.values())
    mean = format(np.mean(numbers), f"{'+' if signed else ''}.{digits}f")
    if len(numbers) == 1:
        return mean
    return f'{mean} ± {np.std(numbers, ddof=1):.{digits}f}'


def success(runs, key):
    if not runs:
        return '—'
    rewards = np.array([row[key] for row in runs.values()])
    wins = np.count_nonzero(rewards > 0)
    return f'{wins}/{rewards.size} ({wins / rewards.size:.2%})'


def plot_curves(panels, path):
    """同一任务有多组对照时分别作图。每个面板只显示已有最终评估的数据。"""
    cols = min(2, len(panels))
    rows = (len(panels) + cols - 1) // cols
    with matplotlib.rc_context({'font.family': ['Microsoft YaHei', 'DejaVu Sans'],
                                'axes.unicode_minus': False, 'font.size': 10}):
        figure = Figure(figsize=(8 * cols, rows * 4.8 + 1), layout='constrained')
        figure.suptitle('PPO 复验  |  策略更新后的评估回报', fontsize=18, weight='bold')
        grid = figure.add_gridspec(rows, cols)
        for slot, (env, baseline, steps, methods) in enumerate(panels):
            position = grid[-1, :] if slot == len(panels) - 1 and len(panels) % cols else grid[slot]
            ax = figure.add_subplot(position)
            flat = []
            for name, runs in methods.items():
                if not runs:
                    continue
                values = np.stack([run['online_returns'] for run in runs.values()])
                x = np.arange(1, values.shape[1] + 1)
                start = np.maximum(0, x - WINDOW)
                sums = np.pad(values.cumsum(axis=1), ((0, 0), (1, 0)))
                rolling = (sums[:, x] - sums[:, start]) / (x - start)
                mean = rolling.mean(axis=0)
                minutes = np.mean([run['minutes'] for run in runs.values()])
                label = f'{name}  ·  n={len(runs)}  ·  {minutes:.1f} 分'
                line, = ax.plot(x, mean, label=label, lw=1.8, color=PALETTE.get(name))
                if len(runs) > 1:
                    sd = rolling.std(axis=0, ddof=1)
                    ax.fill_between(x, mean - sd, mean + sd, color=line.get_color(), alpha=.13, lw=0)
                if not values.any():
                    flat.append(name)
            control = baseline if methods[baseline] else f'{baseline}（待完成）'
            ax.set(title=f'{env}  ·  对照 {control}', xlabel=f'更新次数（每次 {steps:,} 步）', ylabel='回报')
            if flat:
                ax.text(.98, .95, '、'.join(flat) + ' 全程为 0', ha='right', va='top', transform=ax.transAxes)
            ax.spines[['right', 'top']].set_visible(False)
            ax.grid(axis='y', alpha=.22)
            ax.margins(x=0)
            ax.legend(loc='upper center', bbox_to_anchor=(.5, -.19), ncols=2, frameon=False, fontsize=9)
        figure.supxlabel(f'每种子取最近至多 {WINDOW} 次在线评估的均值，再跨训练种子取均值。'
                         '阴影为 ±1 个样本标准差，单种子不画阴影。图例显示平均训练分钟数。', fontsize=9)
        figure.savefig(path, dpi=155)


def write_report(root):
    root = Path(root)
    items = json.loads((root / 'plan.json').read_text(encoding='utf-8'))['items']
    groups = defaultdict(lambda: defaultdict(dict))
    controls, budgets, horizons = {}, {}, {}
    counts = defaultdict(int)
    for item in items:
        env, algo, seed = item['env'], item['algo'], item['seed']
        runs = groups[env][algo]
        if seed in runs or controls.setdefault((env, algo), item['baseline']) != item['baseline']:
            raise ValueError(f'重复的种子或对照不一致：{env} {algo} {seed}')
        if budgets.setdefault(env, item['iterations']) != item['iterations']:
            raise ValueError(f'同一环境的迭代预算不同：{env}')
        runs[seed] = row = read_result(root, item)
        if row:
            counts[item['source']] += 1
            if horizons.setdefault(env, row['steps_per_update']) != row['steps_per_update']:
                raise ValueError(f'同一环境每轮采样量不同：{env}')

    new = sum(item['source'] == 'train' for item in items)
    lines = ['# PPO 配对复验', '',
             f"新训练完成 {counts['train']}/{new}，复用 {counts['reuse']} 份。仅汇总已生成最终复评结果的模型。",
             '每项报告跨训练种子的均值 ± 样本标准差。一个种子不报告标准差。平均分钟按每种子计算，并发负载会影响用时。',
             '末次和末 50 次来自更新后的单回合评估，固定 30 回合用最终权重逐个测试 91000–91029。',
             '配对差只比较相同训练种子，计算方法为本组固定复评减去对照组固定复评。不同方法的可用种子可能不同。',
             '各训练种子的原始读数和配对差见 [CSV](ppo_summary.csv)。', '']
    seeds = sorted({item['seed'] for item in items})
    records = [['environment', 'algorithm', 'baseline', 'metric', 'n', *(f'seed_{s}' for s in seeds),
                'mean', 'sample_sd', 'sample_variance']]
    panels = []
    for env, planned in groups.items():
        ready = {name: {s: r for s, r in sorted(runs.items()) if r} for name, runs in planned.items()}
        n6 = 'MultiRoom-N6' in env
        digits = 5 if n6 else 2
        lines += [f'## {env} · {budgets[env]:,} 次更新', '',
                  '| 方法 | 完成 | 末次 | 末 50 次 | 固定 30 回合 | 平均分钟 | 对照 | 配对差 | 胜出/已配对 |',
                  '|---|---:|---:|---:|---:|---:|---|---:|---:|']
        by_control = defaultdict(dict)
        for name, runs in ready.items():
            baseline = controls[env, name]
            ref = ready[baseline]
            by_control[baseline][baseline] = ref
            by_control[baseline][name] = runs
            metrics = {key: {s: r[key] for s, r in runs.items() if r[key] is not None}
                       for key in (*METRICS, 'minutes')}
            diff = {s: r['fixed_seed_mean'] - ref[s]['fixed_seed_mean']
                    for s, r in runs.items() if name != baseline and s in ref}
            if name != baseline:
                metrics['paired_fixed_delta'] = diff
            if n6:
                for key in ('online_returns', 'fixed_seed_returns'):
                    metrics[key + '_success_rate'] = {s: np.mean(np.asarray(r[key]) > 0) for s, r in runs.items()}
            for key, values in metrics.items():
                v = list(values.values())
                records.append([env, name, baseline, key, len(v), *(values.get(s) for s in seeds),
                                np.mean(v) if v else None, np.std(v, ddof=1) if len(v) > 1 else None,
                                np.var(v, ddof=1) if len(v) > 1 else None])
            wins = f'{sum(d > 0 for d in diff.values())}/{len(diff)}' if diff else '—'
            minutes = f"{np.mean(list(metrics['minutes'].values())):.1f}" if runs else '—'
            cells = [name, f'{len(runs)}/{len(planned[name])}', *(stats(metrics[k], digits=digits) for k in METRICS),
                     minutes, baseline, stats(diff, signed=True, digits=digits), wins]
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')
        if n6:
            lines.extend(['外部回报大于零计为一次成功。', '', '| 方法 | 在线成功 | 固定复评成功 |', '|---|---:|---:|'])
            for name, runs in ready.items():
                lines.append(f"| {name} | {success(runs, 'online_returns')} | {success(runs, 'fixed_seed_returns')} |")
            lines.append('')
        for baseline, methods in by_control.items():
            if any(methods.values()):
                panels.append((env, baseline, horizons[env], methods))

    if panels:
        plot_curves(panels, root / 'learning_curves.png')
        lines += ['![按环境分组的评估曲线](learning_curves.png)', '']
    with (root / 'ppo_summary.csv').open('w', encoding='utf-8-sig', newline='') as target:
        csv.writer(target).writerows(records)
    (root / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    write_report(parser.parse_args().root)

"""普通 PPO 按迭代训练后的三项回报，以及各训练种子的学习曲线。"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

if __package__:
    from .PPO2_utils import evaluate_fixed_seeds
else:
    from PPO2_utils import evaluate_fixed_seeds

WINDOW = 50
METRICS = ('last_update_return', 'last_50_mean', 'fixed_seed_mean')


def training_minutes(points, run_dir):
    elapsed = points[-1].wall_time - points[0].wall_time
    timing_file = Path(run_dir) / 'resume_timing.json'
    if timing_file.is_file():
        timing = json.loads(timing_file.read_text(encoding='utf-8'))
        cut = timing['completed_updates']
        if points[-1].step > cut:
            assert points[cut].step == cut and points[cut].wall_time <= timing['restart_time'] <= points[cut+1].wall_time
            elapsed -= timing['restart_time'] - points[cut].wall_time
    return elapsed / 60


def write_run_report(run_dir, agent_class, *, make_eval_env=None):
    root = Path(run_dir)
    cfg = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    budget = cfg['num_iterations']
    points = EventAccumulator(str(root), size_guidance={'scalars': 0}).Reload().Scalars('Eval/Average Return')
    if [p.step for p in points] != list(range(budget + 1)):
        raise ValueError(f'Expected one evaluation at each update 0..{budget}: {root}')
    curve = [p.value for p in points[1:]]
    final = torch.load(root / 'model_final.pth', map_location='cpu', weights_only=False)
    steps = final.get('training_env_steps', final.get('env_steps'))  # 早期 checkpoint 只保存 learn_iterations
    if final['learn_iterations'] != budget or (steps is not None and steps != budget * cfg['PPO']['horizon']):
        raise ValueError(f'Final checkpoint does not match the training budget: {root}')
    if ('squash_gaussian_action' in final and
            final['squash_gaussian_action'] != cfg.get('squash_gaussian_action', False)):
        raise ValueError(f'Final checkpoint and config disagree on the action transform: {root}')

    # train_post 可能已加载 best。重建独立 Actor，直接取 final 权重。
    # 保留调用方的 NumPy 和 PyTorch 随机数序列。
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            agent = agent_class(cfg)
            agent.P.load_state_dict(final['P_state_dict'])
            agent.P.eval()
            eval_returns = evaluate_fixed_seeds(agent, cfg, cfg['final_eval_seeds'], make_eval_env=make_eval_env)
    finally:
        np.random.set_state(numpy_state)
    row = dict(environment=cfg['id'], algorithm=cfg['algo'], training_seed=cfg['seed'],
               iterations=budget, steps_per_update=cfg['PPO']['horizon'],
               minutes=(final['elapsed_seconds']/60 if 'elapsed_seconds' in final else training_minutes(points, root)),
               last_update_return=curve[-1],
               last_50_mean=float(np.mean(curve[-WINDOW:])) if budget >= WINDOW else None,
               fixed_seed_mean=float(np.mean(eval_returns)), eval_seeds=cfg['final_eval_seeds'],
               fixed_seed_returns=eval_returns, online_returns=curve)
    plot_curves([row], root / 'learning_curves.png')
    target = root / 'ppo_metrics.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(row, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(target)


def plot_curves(rows, path):
    from matplotlib.figure import Figure

    groups = defaultdict(list)
    for row in rows:
        groups[row['environment'], row['algorithm']].append(row)
    fig = Figure(figsize=(8, 3.3 * len(groups)), layout='constrained')
    for ax, ((env, algo), runs) in zip(fig.subplots(len(groups), squeeze=False).flat, sorted(groups.items())):
        curves = np.asarray([r['online_returns'] for r in runs])
        n = curves.shape[1]
        minutes = np.mean([r['minutes'] for r in runs])
        x = np.arange(1, n + 1)
        # 每个种子单独取最近至多 50 次的均值，从第一次更新便有读数。
        rolling = np.stack([curves[:, max(0, t - WINDOW):t].mean(axis=1) for t in x], axis=1)
        mean = rolling.mean(axis=0)
        ax.plot(x, mean, color='#116c80', lw=2, label=f'Trailing mean (up to {WINDOW} updates)')
        if len(runs) > 1:
            sd = rolling.std(axis=0, ddof=1)
            ax.fill_between(x, mean - sd, mean + sd, color='#116c80', alpha=.18,
                            linewidth=0, label='±1 SD across seeds')
        ax.set(title=f'{env} | {algo} | {len(runs)} seed(s) | {minutes:.1f} min/seed',
               ylabel='Evaluation return', xlabel=f"Policy updates ({runs[0]['steps_per_update']:,} env steps/update)")
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=160)


def summarize_batch(root, budgets, algorithms, seeds, output_dir):
    """按环境、算法汇总，每个训练种子在每项指标中占一个观测。"""
    rows, records = [], []
    for env, budget in budgets.items():
        for algo in algorithms:
            group = []
            for seed in seeds:
                path, = (root / env / f'seed_{seed}' / algo).glob('*/ppo_metrics.json')
                r = json.loads(path.read_text(encoding='utf-8'))
                if (r['environment'], r['algorithm'], r['training_seed'], r['iterations']) != (env, algo, seed, budget):
                    raise ValueError(f'Mismatched run: {path}')
                extra_path = path.with_name('extra_eval.json')
                r['extra_metrics'] = {}
                if extra_path.exists():
                    extra = json.loads(extra_path.read_text(encoding='utf-8'))
                    if extra['eval_seeds'] != r['eval_seeds']:
                        raise ValueError(f'Mismatched evaluation seeds: {extra_path}')
                    r['extra_metrics'] = extra['metrics']
                if group and r['extra_metrics'].keys() != group[0]['extra_metrics'].keys():
                    raise ValueError(f'Mismatched additional evaluation metrics: {path}')
                if group and (r['eval_seeds'], r['steps_per_update']) != (group[0]['eval_seeds'], group[0]['steps_per_update']):
                    raise ValueError(f'Incompatible evaluation or rollout settings: {path}')
                group.append(r)
            for key in (*METRICS, *group[0]['extra_metrics']):
                values = [r[key] if key in METRICS else r['extra_metrics'][key] for r in group]
                available = all(v is not None for v in values)
                stats = available and len(values) > 1
                records.append([env, algo, key, *values, np.mean(values) if available else None,
                                np.std(values, ddof=1) if stats else None, np.var(values, ddof=1) if stats else None])
            rows.extend(group)
    with (output_dir / 'ppo_summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['environment', 'algorithm', 'metric', *(f'seed_{s}' for s in seeds),
                         'mean', 'sample_sd', 'sample_variance'])
        writer.writerows(records)
    plot_curves(rows, output_dir / 'learning_curves.png')

"""生成同预算、同训练种子的 P4 与 VecEnv 对照。可在批次运行中手动刷新。"""
import argparse
import sys
import csv
import json
from pathlib import Path
import time

import matplotlib
import numpy as np
from matplotlib.figure import Figure

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config import PPO_COBFIG
from PPO2_utils import device_mode
from experience.benchmark.benchmark_config import SEAQUEST_FRAME_SIZE
from experience.trick.experiments.experiment_config import VEC_BUDGETS as BUDGETS, HORIZON, SEA, SEEDS, SHIFT
from experience.trick.trick_config import BASE_SWITCHES, VARIANTS, VEC_SEED_STRIDE
from experience.trick.analysis.report_followup import METRICS, WINDOW, read_result


HERE = Path(__file__).resolve().parents[1]


def baselines():
    """固定使用主表的 P4。排除 Walker 专题、CNN、42 像素等不同协议。"""
    runs = json.loads((HERE / 'data/runs.json').read_text(encoding='utf-8'))['runs']
    found = {}
    for run in runs:
        if run['env'] == 'history' or run['algo'] != 'P4' or run['seed'] not in SEEDS:
            continue
        folder = HERE / run['path']
        cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        cfg['device_mode'] = device_mode(cfg)
        env = cfg['id']
        if env not in BUDGETS:
            continue
        key = env, run['seed']
        settings = ('PPO', 'iteration_eval',
                    'squash_gaussian_action', 'device_mode', 'cpu_threads')
        if (key in found or not run['done'] or cfg['seed'] != run['seed']
                or cfg['num_iterations'] != BUDGETS[env]
                or cfg.get('tricks', BASE_SWITCHES) != BASE_SWITCHES
                or any(cfg[k] != PPO_COBFIG[k] for k in settings)
                or cfg['final_eval_seeds'] != list(PPO_COBFIG['final_eval_seeds'])
                or (env == SEA and cfg.get('seaquest_frame_size') != SEAQUEST_FRAME_SIZE)
                or not (folder / 'ppo_metrics.json').is_file()):
            raise ValueError(f'Incompatible P4 baseline: {folder}')
        found[key] = folder
    if len(found) != len(SEEDS) * len(BUDGETS):
        raise ValueError('Missing paired P4 seeds')
    return found


def read_pair(env, seed, baseline, folder):
    cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    cfg['device_mode'] = device_mode(cfg)
    ref = json.loads((baseline / 'config.json').read_text(encoding='utf-8'))
    ref['device_mode'] = device_mode(ref)
    count = VARIANTS['VecEnv']['num_envs']
    keys = ('id', 'seed', 'PPO', 'device_mode', 'cpu_threads', 'iteration_eval',
            'num_iterations', 'discrete', 's_dim', 'a_dim', 'squash_gaussian_action',
            'final_eval_seeds', 'seaquest_frame_size')
    if (any(cfg.get(k) != ref.get(k) for k in keys)
            or cfg['tricks'] != {**BASE_SWITCHES, **VARIANTS['VecEnv']}
            or cfg['env_seeds'] != [seed + VEC_SEED_STRIDE*i for i in range(count)]):
        raise ValueError(f'Unpaired configuration: {folder}')
    pair = []
    for path, algo in ((baseline, ref['algo']), (folder, 'VecEnv')):
        row = read_result(path, dict(dir='.', env=env, algo=algo, seed=seed,
                                    iterations=BUDGETS[env], source='reuse'))
        if row['steps_per_update'] != HORIZON:
            raise ValueError(f'Unexpected batch size: {path}')
        if env == SHIFT:
            transfer = json.loads((path / 'extra_eval.json').read_text(encoding='utf-8'))
            if transfer['eval_seeds'] != row['eval_seeds'] or transfer['evaluation_environment'] != 'MiniGrid-DistShift2-v0':
                raise ValueError(f'Wrong transfer test: {path}')
            row['distshift2_fixed_seed_mean'] = np.mean(transfer['returns'])
        pair.append(row)
    return pair


def plot(pairs, output):
    available = [(env, runs) for env, runs in pairs.items() if runs]
    cols = min(2, len(available))
    rows = (len(available) + cols - 1) // cols
    with matplotlib.rc_context({'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False}):
        fig = Figure(figsize=(14 if cols == 2 else 11, rows*3.6 + 1.1), layout='constrained')
        n = sum(map(len, pairs.values()))
        total = len(SEEDS)*len(pairs)
        fig.suptitle(f'策略更新后的在线回报    /    已完成 {n} 组配对，共 {total} 组', fontsize=17, weight='bold')
        axes = fig.subplots(rows, cols, squeeze=False).flatten()
        for ax in axes[len(available):]:
            ax.remove()
        for ax, (env, runs) in zip(axes, available):
            title = env + ('  ·  MLP 84×84' if env == SEA else '')
            ax.set_title(title, loc='left', fontsize=12)
            ax.set_ylabel('在线回报')
            x = np.arange(1, BUDGETS[env]+1)
            start = np.maximum(0, x-WINDOW)
            for idx, (name, color) in enumerate([('P4  1×2048', '#26486e'), ('VecEnv  8×256', '#078879')]):
                y = np.array([r[idx]['online_returns'] for r in runs.values()])
                sums = np.pad(y.cumsum(axis=1), ((0, 0), (1, 0)))
                smooth = (sums[:, x] - sums[:, start]) / (x-start)
                m = smooth.mean(axis=0)
                minutes = np.mean([r[idx]['minutes'] for r in runs.values()])
                ax.plot(x, m, color=color, lw=1.7, label=f'{name}  ·  {minutes:.1f} 分')
                if len(runs) > 1:
                    sd = smooth.std(axis=0, ddof=1)
                    ax.fill_between(x, m-sd, m+sd, color=color, alpha=.14)
            ax.set_xlabel(f'更新次数（每次 {HORIZON:,} 步）    seed ' + ', '.join(map(str, runs)))
            ax.spines[['right','top']].set_visible(False)
            ax.grid(axis='y', alpha=.2)
            ax.legend(fontsize=9, loc='best')
        fig.supxlabel('每个种子先取最近至多 50 次更新的均值，阴影为跨种子 ±1 样本标准差。用时为每种子平均训练分钟数。', fontsize=11)
        fig.savefig(output, dpi=150)


def compare(root, references, require_all=False):
    pairs = {env: {} for env in BUDGETS}
    rows = []
    for env, runs in pairs.items():
        for seed in SEEDS:
            files = list((root / env / f'seed_{seed}' / 'VecEnv').glob('*/ppo_metrics.json'))
            if not files or (env == SHIFT and not files[0].with_name('extra_eval.json').exists()):
                if require_all:
                    raise ValueError(f'Incomplete: {env} seed {seed}')
                continue
            file, = files
            runs[seed] = read_pair(env, seed, references[env, seed], file.parent)
        if not runs:
            continue
        metrics = [*METRICS, 'minutes']
        if env == SHIFT:
            metrics.append('distshift2_fixed_seed_mean')
        for metric in metrics:
            a, b = np.array([[r[metric] for r in pair] for pair in runs.values()]).T
            diff = b-a
            row = dict(env=env, metric=metric, steps=BUDGETS[env]*HORIZON, n=len(runs),
                       paired_seeds=','.join(map(str, runs)))
            for name, arr in [('P4', a), ('VecEnv', b), ('VecEnv_minus_P4', diff)]:
                row[name+'_mean'] = arr.mean()
                row[name+'_sd'] = arr.std(ddof=1) if len(runs)>1 else ''
                row[name+'_variance'] = arr.var(ddof=1) if len(runs)>1 else ''
                for seed in SEEDS:
                    row[f'{name}_seed_{seed}'] = dict(zip(runs, arr)).get(seed, '')
            rows.append(row)
    print('Validated pairs:', sum(map(len, pairs.values())), '/', len(references))
    if rows:
        with (root/'VecEnv_vs_P4.tmp').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (root/'VecEnv_vs_P4.tmp').replace(root/'VecEnv_vs_P4.csv')
        plot(pairs, root/'VecEnv_vs_P4.tmp.png')
        (root/'VecEnv_vs_P4.tmp.png').replace(root/'VecEnv_vs_P4.png')


def watch(batch):
    """批次执行期间按完成数刷新。全部完成时训练入口会自己做最终核验和绘图。"""
    references = baselines()
    previous = -1
    while True:
        log = (batch/'batch.log').read_text(encoding='utf-8')
        completed = log.count(' DONE ')
        if completed == len(references):
            return
        if completed != previous:
            compare(batch, references)
            previous = completed
        if ' FINISHED ' in log:
            return
        time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--watch', action='store_true', help='每增加一个完成的种子就刷新，批次完成后结束')
    args = parser.parse_args()
    batch = args.batch.resolve(strict=True)
    if args.watch:
        watch(batch)
    else:
        compare(batch, baselines())

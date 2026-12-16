"""等已启动的三种子 VecEnv 批次退出，只在约定时间前成功完成时追加两个种子。"""
import argparse
import sys
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, stdev

import psutil

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from experience.trick.train_tricks import HERE
from experience.trick.experiments.vecenv.train_vecenv import train_vector
from experience.trick.experiments.experiment_config import (
    VEC_BUDGETS as BUDGETS, SEEDS, EXTRA_SEEDS as EXTRA, ALL_SEEDS, SHIFT,
)
from train_batch import run_batch


def ready(batch, now, deadline):
    """运行批次自己的完成标记和 18 份最终复评都必须存在。等于截止时间也跳过。"""
    if now >= deadline:
        return False
    log = (batch / 'batch.log').read_text(encoding='utf-8').splitlines()
    n = len(BUDGETS) * len(SEEDS)
    if not log or not log[-1].endswith(f' FINISHED completed={n}/{n} failed=[]'):
        return False
    if (batch / 'added_seeds_3_4').exists():
        return False
    for env, steps in BUDGETS.items():
        for seed in SEEDS:
            paths = list((batch / env / f'seed_{seed}' / 'VecEnv').glob('*/ppo_metrics.json'))
            if len(paths) != 1:
                return False
            result = json.loads(paths[0].read_text(encoding='utf-8'))
            if (result['environment'], result['algorithm'], result['training_seed'], result['iterations']) != (
                    env, 'VecEnv', seed, steps):
                return False
            if len(result['fixed_seed_returns']) != 30 or not paths[0].with_name('model_final.pth').is_file():
                return False
            if env == SHIFT and not paths[0].with_name('extra_eval.json').is_file():
                return False
    return True


def summarize_five(batch):
    """全部五种子统一汇总。固定复评另取原主表 P4 的共同种子，保留 Walker 的历史固定复评。"""
    from ppo_report import summarize_batch
    output = batch / 'added_seeds_3_4' / 'combined'
    output.mkdir(exist_ok=True)
    summarize_batch(batch, BUDGETS, ['VecEnv'], ALL_SEEDS, output)
    runs = json.loads((HERE / 'data/runs.json').read_text(encoding='utf-8'))['runs']
    p4 = {}
    for run in runs:
        if run['env'] == 'history' or run['algo'] != 'P4' or not run['done']:
            continue
        cfg = json.loads((HERE / run['path'] / 'config.json').read_text(encoding='utf-8'))
        env = cfg['id']
        if env in BUDGETS and run['steps'] == BUDGETS[env] and len(run['fixed']) == 30:
            p4[env, run['seed']] = mean(run['fixed'])
    rows = []
    for env in BUDGETS:
        common = [s for s in ALL_SEEDS if (env, s) in p4]
        old, new = [], []
        for seed in common:
            file, = (batch / env / f'seed_{seed}' / 'VecEnv').glob('*/ppo_metrics.json')
            result = json.loads(file.read_text(encoding='utf-8'))
            if result['eval_seeds'] != list(range(91000, 91030)):
                raise ValueError(f'Unexpected evaluation seeds: {file}')
            old.append(p4[env, seed])
            new.append(mean(result['fixed_seed_returns']))
        delta = [b-a for a, b in zip(old, new)]
        rows.append([env, ','.join(map(str, common)), len(common), mean(old), stdev(old),
                     mean(new), stdev(new), mean(delta), stdev(delta), sum(d > 0 for d in delta)])
    with (output / 'fixed_30_vs_P4.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['environment', 'paired_seeds', 'n', 'P4_mean', 'P4_sd', 'VecEnv_mean',
                         'VecEnv_sd', 'delta_mean', 'delta_sd', 'wins'])
        writer.writerows(rows)


def after_batch(batch, process, deadline, workers):
    log = batch / 'extension.log'
    def record(message):
        line = f'{datetime.now(deadline.tzinfo).isoformat(timespec="seconds")} {message}'
        with log.open('a', encoding='utf-8') as f:
            print(line, file=f)
        print(line, flush=True)

    time_left = (deadline - datetime.now(deadline.tzinfo)).total_seconds()
    if time_left <= 0:
        record('SKIP deadline passed')
        return
    record(f'WAIT pid={process.pid} before={deadline.isoformat()} seeds={EXTRA} workers={workers}')
    try:
        code = process.wait(timeout=time_left)
    except psutil.TimeoutExpired:
        record('SKIP deadline reached, original training continues')
        return
    if code != 0 or not ready(batch, datetime.now(deadline.tzinfo), deadline):
        record(f'SKIP exit={code}, check completion, deadline or existing extension')
        return
    if datetime.now(deadline.tzinfo) >= deadline:
        record('SKIP deadline passed')
        return
    record('START 12 additional VecEnv runs')
    ok = run_batch(train_vector, {'VecEnv': 'experience.trick.PPO2'}, BUDGETS, EXTRA, workers,
                   by_iteration=True, batch_name='vecenv', extend_batch=batch, project_dir=HERE,
                   report_all=True)
    if not ok:
        record('FAILED see added_seeds_3_4/batch.log')
        raise SystemExit(1)
    summarize_five(batch)
    record('FINISHED 30 VecEnv runs, see added_seeds_3_4/combined')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--pid', required=True, type=int)
    parser.add_argument('--before', required=True, type=datetime.fromisoformat)
    parser.add_argument('--workers', default=5, type=int)
    args = parser.parse_args()
    if args.before.tzinfo is None or args.workers < 1:
        parser.error('Use a timezone-aware deadline and a positive worker count')
    batch = args.batch.resolve(strict=True)
    batch.relative_to(HERE / 'logs')
    process = psutil.Process(args.pid)
    command = process.cmdline()
    if not any(Path(a).name == 'train_vecenv.py' for a in command) or '--smoke' in command:
        parser.error('Expected the formal train_vecenv.py process')
    after_batch(batch, process, args.before, args.workers)

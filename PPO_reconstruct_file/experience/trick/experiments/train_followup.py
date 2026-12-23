"""五环境配对复验。先生成可核对的清单，再按清单启动独立训练进程。"""
import argparse
import sys
import csv
import json
import multiprocessing as mp
import os
import traceback
from collections import deque
from datetime import datetime
from functools import partial
from multiprocessing.connection import wait
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config import PPO_COBFIG
from experience.trick.train_tricks import HERE, train_one
from train_batch import _train_job
from experience.benchmark.benchmark_config import SEAQUEST_FRAME_SIZE
from experience.trick.trick_config import BASE_SWITCHES, PPO_OVERRIDES, VARIANTS
from experience.trick.analysis.report_followup import read_result, write_report
from experience.trick.experiments.experiment_config import (
    FOLLOWUP_BUDGETS as BUDGET, HUMAN, GRID, SEA, WALKER, LUNAR, HUMANOID_CHECKPOINT, followup_jobs,
)
from experience.trick.experiments.log_paths import LOGS, new_batch_dir


def old_run(env, algo, seed):
    """只认首轮消融和 84 像素批次，不能混入 42 像素或较短的旧训练。"""
    from PPO2_utils import device_mode

    if env == SEA:
        root = HERE.parent / 'benchmark' / 'logs' / 'batch_P4_Seaquest_84_20261211-134940-224125'
        recorded = 'PPO'
    else:
        root, = [p for p in LOGS.glob('t1211234406_*') if (p / env).is_dir()]
        recorded = algo
    file, = (root / env / f'seed_{seed}' / recorded).glob('*/config.json')
    old = json.loads(file.read_text(encoding='utf-8'))
    old['device_mode'] = device_mode(old)
    keys = ('PPO', 'squash_gaussian_action',
            'cpu_threads', 'device_mode', 'iteration_eval')
    if (any(old[k] != PPO_COBFIG[k] for k in keys)
            or old['final_eval_seeds'] != list(PPO_COBFIG['final_eval_seeds'])
            or (old['id'], old['seed'], old['algo'], old['num_iterations']) != (env, seed, recorded, BUDGET[env])
            or old.get('tricks', BASE_SWITCHES) != {**BASE_SWITCHES, **VARIANTS[algo]}
            or (env == SEA and old.get('seaquest_frame_size') != SEAQUEST_FRAME_SIZE)):
        raise ValueError(f'Incompatible baseline: {file}')
    return file.parent, recorded


def prepare(root, workers):
    items, replays = [], []

    for env, algo, seed, baseline, reuse in followup_jobs():
        item = dict(env=env, algo=algo, seed=seed, iterations=BUDGET[env], baseline=baseline)
        if reuse:
            run, recorded = old_run(env, algo, seed)
            item.update(dir=Path(os.path.relpath(run, root)).as_posix(), recorded_algo=recorded,
                        source='reuse')
            read_result(root, item)
            if env == HUMAN:
                replays.append(dict(env=env, algo=algo, seed=seed, iterations=HUMANOID_CHECKPOINT,
                                    dir=f'replay488/{env}/seed_{seed}/{algo}', source='train',
                                    original=item['dir']))
        else:
            item.update(dir=f'{env}/seed_{seed}/{algo}', source='train')
        items.append(item)

    plan = dict(workers=workers, items=items, replays=replays,
                variants={a: VARIANTS[a] for a in sorted({x['algo'] for x in items})})
    root.mkdir(parents=True, exist_ok=False)
    (root / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    write_report(root)
    print(root, 'new:', sum(x['source'] == 'train' for x in items),
          'reused:', sum(x['source'] == 'reuse' for x in items), 'replays:', len(replays))


def report_humanoid(root, plan):
    """第 488 次更新独立复评。旧模型须先逐点通过重播一致性校验。"""
    rows = []
    if 'previous_488' in plan:
        reused = {(x['algo'], x['seed']) for x in plan['items']
                  if x['env'] == HUMAN and x['source'] == 'reuse'}
        with (root / plan['previous_488']).open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                key = row['algorithm'], int(row['seed'])
                if key in reused:
                    rows.append([*key, row['replayed'], float(row['fixed_seed_mean'])])
                    reused.remove(key)
        if reused:
            raise ValueError(f'Missing previous Humanoid evaluations: {reused}')
    for item in plan['replays'] + plan['items']:
        if item['env'] != HUMAN or item['source'] != 'train':
            continue
        path = root / item['dir']
        if 'original' in item:
            result = read_result(root, item)
            if not result:
                continue
            original = json.loads((root / item['original'] / 'ppo_metrics.json').read_text(encoding='utf-8'))
            if result['online_returns'] != original['online_returns'][:HUMANOID_CHECKPOINT]:
                raise ValueError(f'Online replay differs from original: {path}')
        else:
            files = list(path.glob(f'*/eval_{HUMANOID_CHECKPOINT}.json'))
            if not files:
                continue
            result = json.loads(files[0].read_text(encoding='utf-8'))
        if result['eval_seeds'] != list(PPO_COBFIG['final_eval_seeds']):
            raise ValueError(f'Wrong evaluation seeds: {path}')
        rows.append([item['algo'], item['seed'], 'original' in item, result['fixed_seed_mean']])
    with (root / 'humanoid_488.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['algorithm', 'seed', 'replayed', 'fixed_seed_mean'])
        writer.writerows(sorted(rows))


def run(root):
    plan = json.loads((root / 'plan.json').read_text(encoding='utf-8'))
    if any(VARIANTS[k] != v for k, v in plan['variants'].items()):
        raise ValueError('Variants changed after preparation')
    if any(PPO_OVERRIDES.get(k, {}) != v for k, v in plan.get('ppo_overrides', {}).items()):
        raise ValueError('PPO overrides changed after preparation')
    pending = [x for x in plan['items'] if x['source'] == 'train']
    # 首批先覆盖五个环境，CNN84 留三个位置。其余按实验顺序推进。
    first = [x for x in pending if x['env'] == SEA or
             (x['env'] in (LUNAR, HUMAN) and x['seed'] == 3) or
             (x['algo'] in ('CountGlobal', 'Std05') and x['env'] in (GRID, WALKER) and x['seed'] == 0)]
    pending = first + [x for x in pending if x not in first] + plan['replays']
    total = len(pending)
    pending = deque(pending)
    workers = plan['workers']
    ctx = mp.get_context('spawn')
    active, failures = {}, []
    jobs = root / 'jobs'
    jobs.mkdir(exist_ok=False)  # 禁止同一清单并发重复启动
    with (root / 'batch.log').open('x', encoding='utf-8', buffering=1) as log:
        def report(message):
            line = f'{datetime.now():%Y-%m-%d %H:%M:%S} {message}'
            print(line, file=log)
            print(line, flush=True)

        report(f'jobs={total} workers={workers} batch={root}')
        try:
            while active or pending:
                while pending and len(active) < workers:
                    item = pending.popleft()
                    env, seed, algo = item['env'], item['seed'], item['algo']
                    name = f"{env.replace('/', '_')}_{algo}_seed{seed}"
                    options = dict(diagnostics=True)
                    module = 'experience.trick.PPO2'
                    if env == SEA:
                        options.update(seaquest_frame_size=SEAQUEST_FRAME_SIZE, collect_eval_data=False)
                        if 'kl_reference' in item:
                            module = 'experience.trick.components.seaquest_kl'
                            reference = (root / item['kl_reference']).resolve(strict=True)
                            recorded = json.loads((reference / 'config.json').read_text(encoding='utf-8'))
                            # KL 取证逐步重放原训练。没有 use_speed 字段的历史运行未使用加速。
                            options.update(kl_reference=str(reference), use_speed=recorded.get('use_speed', False))
                    if env == HUMAN and 'original' not in item:
                        options['checkpoint_eval'] = HUMANOID_CHECKPOINT
                    if 'original' in item:
                        name = 'replay488_' + name
                    output = root / 'replay488' if 'original' in item else root
                    process = ctx.Process(target=_train_job, name=name, args=(
                        partial(train_one, run_options=options), (env, seed, algo), module,
                        item['iterations'], True, output, jobs / f'{name}.log'))
                    process.start()
                    active[process.sentinel] = (process, item)
                    report(f'START {name} pid={process.pid}')
                for key in wait(active):
                    process, item = active.pop(key)
                    process.join()
                    try:
                        if process.exitcode or read_result(root, item) is None:
                            raise RuntimeError(f'Exit={process.exitcode} or missing results')
                        report(f'DONE {process.name}')
                    except Exception:
                        report(f'FAILED {process.name} {traceback.format_exc()}')
                        failures.append(process.name)
                    process.close()
                try:
                    write_report(root)
                    report_humanoid(root, plan)
                except Exception:
                    report(f'REPORT ERROR {traceback.format_exc()}')
                    if not pending and not active:
                        failures.append('report')
        finally:
            for process, _ in active.values():
                if process.is_alive():
                    process.terminate()
                process.join()
                process.close()
        report(f'FINISHED jobs={total} failed={failures}')
    return int(bool(failures))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=9, help='生成计划时指定并发进程数')
    parser.add_argument('--run', type=Path, help='启动已生成且未启动的计划目录')
    args = parser.parse_args()
    if args.run:
        raise SystemExit(run(args.run.resolve()))
    if args.workers < 1:
        parser.error('workers must be positive')
    prepare(new_batch_dir('Followup'), args.workers)

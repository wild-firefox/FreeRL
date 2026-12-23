"""只补 MultiRoom N6 单环境方案的 seed 3、4。已完成的 VecEnv 直接沿用。"""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config import PPO_COBFIG
from train_batch import add_workers_argument, run_batch
from experience.trick.experiments.experiment_config import GRID, ITERATIONS, SEEDS, EXTRA_SEEDS, variants_for
from experience.trick.experiments.log_paths import new_batch_dir
from experience.trick.train_tricks import HERE, train_one
from experience.trick.trick_config import BASE_SWITCHES, VARIANTS, PPO_OVERRIDES


FOLLOWUP = ('AdaptiveKL', 'CountGlobal')
METHODS = variants_for(GRID) + FOLLOWUP


def check_history():
    from PPO2_utils import device_mode

    runs = json.loads((HERE / 'data/runs.json').read_text(encoding='utf-8'))['runs']
    for algo in METHODS:
        rows = [r for r in runs if r['env'] == 'grid' and r['algo'] == algo]
        if sorted(r['seed'] for r in rows) != list(SEEDS):
            raise ValueError(f'{algo} 需要已有且仅有训练种子 {SEEDS}，请先核对报告。')
        for r in rows:
            path = HERE / r['path'] / 'config.json'
            cfg = json.loads(path.read_text(encoding='utf-8'))
            cfg['device_mode'] = device_mode(cfg)
            expected = {k: PPO_COBFIG[k] for k in ('device_mode',
                        'cpu_threads', 'iteration_eval', 'squash_gaussian_action')}
            expected.update(id=GRID, algo=algo, seed=r['seed'], num_iterations=ITERATIONS[GRID],
                            final_eval_seeds=list(PPO_COBFIG['final_eval_seeds']),
                            PPO={**PPO_COBFIG['PPO'], **PPO_OVERRIDES.get(algo, {})},
                            tricks={**BASE_SWITCHES, **VARIANTS[algo]})
            if (not r['done'] or any(cfg[k] != v for k, v in expected.items())
                    or bool(cfg.get('diagnostics')) != (algo in FOLLOWUP)):
                raise ValueError(f'历史配置不匹配，检查 {path}')


def train_extra(env, algo, seed, **kwargs):
    # 前三种子在引入采样加速前完成。只为先前开过诊断的两个方案记录更新诊断。
    train_one(env, algo, seed, run_options={'use_speed': False, 'diagnostics': algo in FOLLOWUP}, **kwargs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_workers_argument(parser, default=len(METHODS))
    args = parser.parse_args()
    check_history()
    batch = new_batch_dir('MultiRoomN6')
    ok = run_batch(train_extra, dict.fromkeys(METHODS, 'experience.trick.PPO2'),
                   {GRID: ITERATIONS[GRID]}, EXTRA_SEEDS, args.workers, by_iteration=True,
                   project_dir=HERE, report_all=True, batch_dir=batch)
    raise SystemExit(0 if ok else 1)

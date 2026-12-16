"""补齐 Walker 归一化消融的两个种子。确认前三个种子的原始配置，沿用同一训练入口。"""
import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from train_batch import run_batch
from experience.trick.experiments.log_paths import new_batch_dir
from experience.trick.train_tricks import HERE, train_one
from experience.trick.experiments.experiment_config import (
    WALKER, ITERATIONS, SEEDS, EXTRA_SEEDS, WALKER_EXTRA_VARIANTS,
)
from experience.trick.experiments.train_followup import old_run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algo', choices=WALKER_EXTRA_VARIANTS, default='RewardRMS')
    algo = parser.parse_args().algo
    for seed in SEEDS:
        old_run(WALKER, algo, seed)
    ok = run_batch(train_one, {algo: 'experience.trick.PPO2'},
                   {WALKER: ITERATIONS[WALKER]}, EXTRA_SEEDS, 2, by_iteration=True,
                   project_dir=HERE, report_all=True, batch_dir=new_batch_dir(f'Walker_{algo}'))
    raise SystemExit(0 if ok else 1)

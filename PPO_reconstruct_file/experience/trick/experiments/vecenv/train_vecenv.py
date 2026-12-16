"""六环境 P4 + VecEnv 配对实验。直接运行本文件，--smoke 只跑短测。"""
import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from experience.trick.train_tricks import HERE, train_one
from train_batch import run_batch
from experience.trick.experiments.log_paths import new_batch_dir
from experience.benchmark.benchmark_config import SEAQUEST_FRAME_SIZE
from experience.benchmark.train_benchmark import report_distshift_transfer
from experience.trick.experiments.experiment_config import VEC_BUDGETS as BUDGETS, SEEDS, SHIFT, SEA
from experience.trick.analysis.report_vecenv import baselines, compare


def train_vector(env_id, algo, seed, *, agent_class, log_root, num_iterations):
    options = {}
    if env_id == SEA:
        # 同预算 MLP84 对照。跳过额外的十局图像轨迹落盘，保留三种评估读数。
        options.update(seaquest_frame_size=SEAQUEST_FRAME_SIZE, collect_eval_data=False)
    agent = train_one(env_id, algo, seed, agent_class=agent_class, log_root=log_root,
                      num_iterations=num_iterations, run_options=options)
    if env_id == SHIFT:
        report_distshift_transfer(agent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=5, help='并发训练任务数，每个任务另开 8 个环境进程')
    parser.add_argument('--smoke', action='store_true', help='六环境各做两次更新和固定 30 回合复评')
    args = parser.parse_args()
    baselines()
    seeds = (0,) if args.smoke else SEEDS
    budgets = dict.fromkeys(BUDGETS, 2) if args.smoke else BUDGETS
    batch = new_batch_dir('VecEnv', smoke=args.smoke)
    ok = run_batch(train_vector, {'VecEnv': 'experience.trick.PPO2'}, budgets, seeds, args.workers,
                   by_iteration=True, batch_dir=batch, project_dir=HERE, report_all=True)
    if ok and not args.smoke:
        compare(batch, baselines(), require_all=True)
    return int(not ok)


if __name__ == '__main__':
    raise SystemExit(main())

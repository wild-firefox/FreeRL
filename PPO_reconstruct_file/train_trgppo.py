"""在三个环境和三个种子上训练所选的 PPO、TRGPPO 算法。"""

import argparse
from functools import partial
from pathlib import Path

from train_ppo_trpo import EPISODES, SEEDS, train_one
from config import TRAIN_ITERATIONS
from train_batch import add_ppo_arguments, add_workers_argument, run_batch, validate_ppo_arguments

AGENT_MODULES = {
    "PPO": "PPO2",
    "TRGPPO": "PPO2_trgppo",
    "TRGPPO_new_old": "PPO2_trgppo", # 表示kl散度反过来用
    "TRGPPO_lookup": "PPO2_trgppo_lookup", # 表示用查表方式
    "PPO_lr_decay": "PPO2",
    "TRGPPO_lr_decay": "PPO2_trgppo",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--algo", nargs="+", choices=AGENT_MODULES, help="选择一个或多个算法，共用 workers 个名额")
    mode.add_argument("--compare", action="store_true", help="串行跑新对旧和旧对新查表两批完整实验")
    parser.add_argument("--env", choices=EPISODES, help="只跑指定环境，默认跑全部环境")
    parser.add_argument("--seed", type=int, nargs="+", help="指定一个或多个训练种子，默认 0 1 2")
    parser.add_argument("--extend-batch", type=Path, help="把新种子的迭代训练写入已有批次")
    parser.add_argument("--by-iteration", action="store_true", help="按 config.py 的 TRAIN_ITERATIONS 训练，默认比较 PPO 和三个 TRGPPO 版本")
    add_workers_argument(parser)
    add_ppo_arguments(parser)
    args = parser.parse_args()
    if args.seed and (min(args.seed) < 0 or max(args.seed) >= 2**32 or len(set(args.seed)) != len(args.seed)):
        parser.error("--seed requires distinct nonnegative 32-bit seeds")
    if args.extend_batch and (not args.by_iteration or not args.seed or not args.algo):
        parser.error("--extend-batch requires --by-iteration, --seed and --algo")
    if args.compare:
        if args.env is not None or args.seed is not None or args.by_iteration:
            parser.error("--compare runs both episode-based batches; use --by-iteration separately")
        # 两个算法依次启动，各批内部使用相同的并发上限。
        results = []
        for algo in ("TRGPPO_new_old", "TRGPPO_lookup"):
            results.append(run_batch(train_one, {algo: AGENT_MODULES[algo]}, EPISODES, SEEDS, args.workers,
                                     by_iteration=False, batch_name=f"batch_{algo}"))
        return 0 if all(results) else 1

    default_comparison = ("PPO", "TRGPPO", "TRGPPO_new_old", "TRGPPO_lookup")
    algorithms = args.algo or (default_comparison if args.by_iteration else ["TRGPPO"])
    budgets = TRAIN_ITERATIONS if args.by_iteration else EPISODES
    modules = {algo: AGENT_MODULES[algo] for algo in algorithms}
    if 'PPO2' in modules.values():
        validate_ppo_arguments(parser, args, by_iteration=args.by_iteration)
    # 仅普通 PPO 和 PPO_lr_decay 使用共享加速，TRGPPO 仍用自己的实现。
    success = run_batch(partial(train_one, num_envs=args.num_envs, use_speed=args.use_speed, device_mode=args.device_mode), modules,
                        {args.env: budgets[args.env]} if args.env else budgets,
                        args.seed or SEEDS, args.workers, extend_batch=args.extend_batch,
                        by_iteration=args.by_iteration,
                        batch_name="batch_by_iteration" if args.by_iteration else "batch_trgppo")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())

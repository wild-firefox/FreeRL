"""以 P4 配置跑五个种子。默认跑 PPO，--trust-region 在三个环境比较 TRPO_minibatch 和 TRGPPO。"""
import argparse
from functools import partial

from config import P4_TRAIN_SEEDS, PPO_COBFIG, TRAIN_ITERATIONS
from train_batch import add_ppo_arguments, add_workers_argument, run_batch, validate_ppo_arguments
from train_ppo_trpo import train_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trust-region', action='store_true', help='按与 PPO 相同的预算运行两个信赖域算法')
    parser.add_argument('--env', choices=TRAIN_ITERATIONS, help='只运行指定环境的五个种子')
    add_workers_argument(parser)
    add_ppo_arguments(parser)
    args = parser.parse_args()
    if args.trust_region:
        modules = {'TRPO_minibatch': 'PPO2_trpo', 'TRGPPO': 'PPO2_trgppo'}
        budgets = TRAIN_ITERATIONS
        batch_name = 'batch_P4_trust_region'
    else:
        validate_ppo_arguments(parser, args)
        modules = {'PPO': 'PPO2'}
        budgets = {env: TRAIN_ITERATIONS[env] for env in ('CartPole-v1', 'Pendulum-v1')}
        batch_name = 'batch_P4'
    if args.env:
        budgets = {args.env: TRAIN_ITERATIONS[args.env]}
    launch = partial(train_one, base_config=PPO_COBFIG, num_envs=args.num_envs, use_speed=args.use_speed, device_mode=args.device_mode)
    ok = run_batch(launch, modules, budgets, P4_TRAIN_SEEDS, args.workers,
                   by_iteration=True, batch_name=batch_name, report_all=True)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

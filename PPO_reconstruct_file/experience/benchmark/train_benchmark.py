"""使用 PPO_reconstruct_file/PPO2.py 和 benchmark 的环境、配置及评估入口。"""
import argparse
from copy import deepcopy
from functools import partial
import json
from math import ceil
from pathlib import Path
import sys

BENCHMARK_DIR = Path(__file__).resolve().parent
# 与主训练入口使用同一组模块，包括 Windows spawn 启动的子进程。
sys.path.insert(0, str(BENCHMARK_DIR.parents[1]))
from config import PPO_COBFIG
from train_batch import add_ppo_arguments, add_workers_argument, run_batch, validate_ppo_arguments
from experience.benchmark.benchmark_config import (
    BENCHMARK_SEEDS, BENCHMARK_STEPS, BENCHMARK_WORKERS, SEAQUEST_FRAME_SIZE,
)


def report_distshift_transfer(agent):
    """用同一份最终 Actor 在第二张地图上复评。DistShift 只有到达目标才有正回报。"""
    import numpy as np
    import torch
    from PPO2_utils import evaluate_fixed_seeds
    from experience.benchmark.benchmark_envs import make_env_from_config

    run_dir = Path(agent.config['log_dir'])
    baseline = json.loads((run_dir / 'ppo_metrics.json').read_text(encoding='utf-8'))
    weights = torch.load(run_dir / 'model_final.pth', map_location='cpu', weights_only=False)
    agent.P.load_state_dict(weights['P_state_dict'])
    agent.P.eval()
    test_cfg = dict(agent.config, id='MiniGrid-DistShift2-v0')
    seeds = baseline['eval_seeds']
    returns = evaluate_fixed_seeds(agent, test_cfg, seeds, make_eval_env=make_env_from_config)
    metrics = {
        'distshift1_success_rate': float(np.mean(np.asarray(baseline['fixed_seed_returns']) > 0)),
        'distshift2_fixed_seed_mean': float(np.mean(returns)),
        'distshift2_success_rate': float(np.mean(np.asarray(returns) > 0)),
    }
    record = dict(evaluation_environment=test_cfg['id'], eval_seeds=seeds, returns=returns, metrics=metrics)
    tmp = run_dir / 'extra_eval.tmp'
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(run_dir / 'extra_eval.json')


def train_one(env_id, algo, seed, *, agent_class, log_root, num_iterations, num_envs=None, use_speed=None, device_mode=None):
    import torch
    from experience.benchmark.benchmark_envs import make_env_from_config
    from PPO2_utils import training_env

    cfg = deepcopy(PPO_COBFIG)
    if device_mode is not None:
        cfg['device_mode'] = device_mode
    torch.set_num_threads(cfg['cpu_threads'])
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if num_envs is not None:
        cfg['num_envs'] = num_envs
    if use_speed is not None:
        cfg['use_speed'] = use_speed
    cfg.update(id=env_id, algo=algo, seed=seed, agent_class=agent_class.__name__,
               log_dir=str(BENCHMARK_DIR / log_root / env_id / f'seed_{seed}'))
    if env_id == 'ALE/Seaquest-v5':
        cfg['seaquest_frame_size'] = SEAQUEST_FRAME_SIZE
    with training_env(cfg, make_env_from_config) as training:
        # online_eval_env 始终创建独立单环境。网络输入和输出维度也以一个环境为准。
        agent = agent_class(cfg)
        print(f"{env_id} seed={seed} class={cfg['agent_class']} rollout={agent.rollout_device} update={agent.device} "
              f"use_speed={cfg['use_speed']} num_envs={cfg['num_envs']} env_seeds={cfg['env_seeds']} iterations={num_iterations}", flush=True)
        agent.train(training, num_iterations=num_iterations, make_eval_env=make_env_from_config)
        if env_id == 'MiniGrid-DistShift1-v0':
            report_distshift_transfer(agent)
        if cfg['use_speed']:
            print('采样优化', agent.speed.last_rollout_optimizations, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_workers_argument(parser, default=BENCHMARK_WORKERS)
    parser.add_argument('--env', choices=BENCHMARK_STEPS, help='只训练指定环境')
    parser.add_argument('--seed', type=int, help='只训练一个种子')
    parser.add_argument('--iterations', type=int, help='覆盖默认的迭代次数，方便短测')
    add_ppo_arguments(parser)
    args = parser.parse_args()
    validate_ppo_arguments(parser, args)
    horizon = PPO_COBFIG['PPO']['horizon']
    if args.iterations is not None and args.iterations < 1:
        parser.error('--iterations 必须大于 0')
    budgets = {env: args.iterations or ceil(steps / horizon) for env, steps in BENCHMARK_STEPS.items()
               if args.env is None or args.env == env}
    seeds = BENCHMARK_SEEDS if args.seed is None else (args.seed,)
    name = f'batch_P4_Seaquest_{SEAQUEST_FRAME_SIZE}' if args.env == 'ALE/Seaquest-v5' else 'batch_P4'
    name += f"_{'AdaptivePPO' if args.use_speed else 'PPO'}_n{args.num_envs}"
    launch = partial(train_one, num_envs=args.num_envs, use_speed=args.use_speed, device_mode=args.device_mode)
    # 继续使用 PPO 作为算法名，保持原有目录和三项评估的格式。
    ok = run_batch(launch, {'PPO': 'PPO2'}, budgets, seeds, args.workers,
                   by_iteration=True, batch_name=name, project_dir=BENCHMARK_DIR, report_all=True)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

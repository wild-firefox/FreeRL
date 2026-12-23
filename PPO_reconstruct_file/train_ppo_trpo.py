"""用三个随机种子训练 PPO 和 TRPO；默认运行三个环境的全部 18 组实验。"""

import argparse
from copy import deepcopy
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import time

from config import LEGACY_PPO_CONFIG, PPO_COBFIG, TRAIN_ITERATIONS
from train_batch import (add_ppo_arguments, add_workers_argument, apply_single_ppo_args,
                         run_batch, validate_ppo_arguments)

EPISODES = {"CartPole-v1": 500, "Pendulum-v1": 500, "BipedalWalker-v3": 500}
SEEDS = (0, 1, 2)
ALGORITHMS = ("TRPO", "PPO")


def train_one(env_id, algo, seed, num_episodes=None, agent_class=None, *, num_iterations=None, log_root="logs",
              base_config=None, num_envs=None, use_speed=None, device_mode=None):
    import torch
    from PPO2_utils import training_env
    is_ppo = algo in ('PPO', 'PPO_lr_decay')
    if base_config is None:
        base_config = PPO_COBFIG if is_ppo else LEGACY_PPO_CONFIG
    config = deepcopy(base_config)
    if device_mode is not None:
        config['device_mode'] = device_mode
    config.update(id=env_id, algo=algo, seed=seed, num_episodes=num_episodes)
    if log_root is not None:
        config.update(log_dir=f"{log_root}/{env_id}/seed_{seed}")
    if agent_class is None:
        if is_ppo:
            from PPO2 import PPO as agent_class
        else:
            from PPO2_trpo import PPO as agent_class

    if is_ppo:
        if use_speed is not None:
            config['use_speed'] = use_speed
        if num_envs is not None:
            config['num_envs'] = num_envs
        if config['num_envs'] > 1 and num_iterations is None:
            raise ValueError('向量 PPO 需要按 num_iterations 训练')
    else:
        # TRPO、TRGPPO 和历史消融保留原有的训练入口与各自的采样设置。
        config.update(num_envs=1, use_speed=False)
    torch.set_num_threads(config['cpu_threads'])
    # training_env 只在启动时设种子，后续 reset 沿用各自的随机序列。
    with training_env(config) as wrapper:
        agent = agent_class(config)  # 原构造函数使用同一个 seed 初始化 PyTorch 和 NumPy。
        config['agent_class'] = type(agent).__name__
        print(f"rollout={agent.rollout_device} update={agent.device} torch_threads={torch.get_num_threads()} "
              f"class={config['agent_class']} use_speed={config['use_speed']} "
              f"num_envs={config['num_envs']} env_seeds={config['env_seeds']}", flush=True)
        budget = f"episodes={num_episodes}" if num_iterations is None else f"iterations={num_iterations}"
        print(f"\n{env_id} | {algo} | seed={seed} | {budget}", flush=True)
        try:
            if num_iterations is None:
                agent.train(wrapper, num_episodes=num_episodes)
            else:
                # 已排队的任务也能从该种子目录中显式准备的断点续训。
                resume_dir = Path(__file__).resolve().parent / config['log_dir'] / algo / 'continued'
                checkpoint = resume_dir / 'model_resume.pth'
                if log_root is not None and resume_dir.exists():
                    if not checkpoint.is_file():
                        raise FileNotFoundError(checkpoint)
                    if (resume_dir / 'resume_timing.json').exists():
                        raise FileExistsError(f'Continuation already started: {resume_dir}')
                    parent = json.loads((resume_dir / 'resume_source.json').read_text(encoding='utf-8'))
                    if not 0 < parent['completed_updates'] < num_iterations:
                        raise ValueError(f'Invalid resume budget: {checkpoint}')
                    print(f"Resuming {checkpoint} at update {parent['completed_updates']} of {num_iterations}", flush=True)
                    timing = dict(completed_updates=parent['completed_updates'], restart_time=time.time())
                    (resume_dir / 'resume_timing.json').write_text(json.dumps(timing), encoding='utf-8')
                    agent.train(wrapper, model_path=str(checkpoint), num_iterations=num_iterations)
                else:
                    agent.train(wrapper, num_iterations=num_iterations)
            if config['use_speed']:
                print('采样优化', agent.speed.last_rollout_optimizations, flush=True)
        finally:
            if hasattr(agent, "writer"):
                agent.writer.close()


def run_single_ppo(description, *, speed_logs=False):
    """单任务命令行入口，供 adaptive_ppo.py 使用。PPO2.py 直接展示训练流程。"""
    cfg = dict(PPO_COBFIG)
    apply_single_ppo_args(cfg, description)
    from PPO2 import PPO
    root = None
    if speed_logs:
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        # 保持历史测速目录名称，两个分支都构造 PPO。
        label = 'AdaptivePPO' if cfg['use_speed'] else 'PPO'
        root = Path(__file__).resolve().parent / 'logs' / 'speed' / label / stamp
        print(f'运行方式 {label}，输出目录 {root}', flush=True)
    train_one(cfg['id'], 'PPO' if speed_logs else cfg['algo'], cfg['seed'], agent_class=PPO,
              num_iterations=cfg['num_iterations'], num_envs=cfg['num_envs'], log_root=root, base_config=cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", nargs="+", choices=(*ALGORITHMS, "TRPO_minibatch"), help="选择一个或多个算法")
    parser.add_argument("--env", choices=EPISODES, help="仅训练指定环境")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="仅训练指定种子")
    parser.add_argument("--by-iteration", action="store_true",
                        help="按 config.py 的 TRAIN_ITERATIONS 训练，默认比较 TRPO、TRPO_minibatch 和 PPO")
    add_workers_argument(parser)
    add_ppo_arguments(parser)
    args = parser.parse_args()

    algorithms = (*ALGORITHMS, "TRPO_minibatch") if args.by_iteration else ALGORITHMS
    budgets = TRAIN_ITERATIONS if args.by_iteration else EPISODES
    modules = {algo: 'PPO2' if algo == "PPO" else "PPO2_trpo" for algo in args.algo or algorithms}
    if 'PPO' in modules:
        validate_ppo_arguments(parser, args, by_iteration=args.by_iteration)
    success = run_batch(partial(train_one, num_envs=args.num_envs, use_speed=args.use_speed, device_mode=args.device_mode), modules,
                        {args.env: budgets[args.env]} if args.env else budgets,
                        [args.seed] if args.seed is not None else SEEDS, args.workers,
                        by_iteration=args.by_iteration,
                        batch_name="batch_trpo_by_iteration" if args.by_iteration else "batch_ppo_trpo")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())

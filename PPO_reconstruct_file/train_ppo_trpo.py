"""用三个随机种子训练 PPO 和 TRPO；默认运行三个环境的全部 18 组实验。"""

import argparse
from copy import deepcopy

from config import PPO_COBFIG, TRAIN_ITERATIONS
from train_batch import add_workers_argument, run_batch

EPISODES = {"CartPole-v1": 500, "Pendulum-v1": 500, "BipedalWalker-v3": 500}
SEEDS = (0, 1, 2)
ALGORITHMS = ("TRPO", "PPO")


def train_one(env_id, algo, seed, num_episodes=None, agent_class=None, *, num_iterations=None, log_root="logs"):
    import gymnasium as gym
    import torch
    from PPO2_utils import gymEnvWrapper
    if agent_class is None:
        from PPO2_trpo import PPO as agent_class

    with gym.make(env_id) as env:
        config = deepcopy(PPO_COBFIG)
        if not config['use_gpu']:
            torch.set_num_threads(config['cpu_threads'])
        discrete = isinstance(env.action_space, gym.spaces.Discrete)
        config.update(
            id=env_id,
            algo=algo,
            seed=seed,
            discrete=discrete,
            s_dim=env.observation_space.shape[0],
            a_dim=int(env.action_space.n) if discrete else env.action_space.shape[0],
            num_episodes=num_episodes,
            log_dir=f"{log_root}/{env_id}/seed_{seed}",
            env_reproducible=False,
        )
        # 只在启动时给环境设种子。之后 wrapper 用 reset(seed=None)，
        # 各回合沿同一随机序列取初始状态；重跑同一 seed 可复现该序列。
        env.reset(seed=seed)
        agent = agent_class(config)  # 原构造函数使用同一个 seed 初始化 PyTorch 和 NumPy。
        print(f"device={agent.device} torch_threads={torch.get_num_threads()}", flush=True)
        budget = f"episodes={num_episodes}" if num_iterations is None else f"iterations={num_iterations}"
        print(f"\n{env_id} | {algo} | seed={seed} | {budget}", flush=True)
        try:
            wrapper = gymEnvWrapper(env, config)
            if num_iterations is None:
                agent.train(wrapper, num_episodes=num_episodes)
            else:
                agent.train(wrapper, num_iterations=num_iterations)
        finally:
            if hasattr(agent, "writer"):
                agent.writer.close()
            if hasattr(agent, "eval_env"):
                agent.eval_env.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", nargs="+", choices=(*ALGORITHMS, "TRPO_minibatch"), help="选择一个或多个算法")
    parser.add_argument("--env", choices=EPISODES, help="仅训练指定环境")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="仅训练指定种子")
    parser.add_argument("--by-iteration", action="store_true",
                        help="按 config.py 的 TRAIN_ITERATIONS 训练，默认比较 TRPO、TRPO_minibatch 和 PPO")
    add_workers_argument(parser)
    args = parser.parse_args()

    algorithms = (*ALGORITHMS, "TRPO_minibatch") if args.by_iteration else ALGORITHMS
    budgets = TRAIN_ITERATIONS if args.by_iteration else EPISODES
    success = run_batch(train_one, dict.fromkeys(args.algo or algorithms, "PPO2_trpo"),
                        {args.env: budgets[args.env]} if args.env else budgets,
                        [args.seed] if args.seed is not None else SEEDS, args.workers,
                        by_iteration=args.by_iteration,
                        batch_name="batch_trpo_by_iteration" if args.by_iteration else "batch_ppo_trpo")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())

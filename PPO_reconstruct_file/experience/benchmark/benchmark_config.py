"""新增环境的采样预算、训练种子和输入尺寸。PPO 超参数见主目录 config.py。"""

BENCHMARK_STEPS = {
    'Humanoid-v5': 5_000_000,
    'MiniGrid-MultiRoom-N6-v0': 3_000_000,
    'MiniGrid-DistShift1-v0': 500_000,
    'ALE/Seaquest-v5': 5_000_000,
}
BENCHMARK_SEEDS = (0, 1, 2)
SEAQUEST_FRAME_SIZE = 84

# 一个任务只训练一个策略。采样环境数 num_envs 和加速开关 use_speed 见主 config.py。
BENCHMARK_WORKERS = 3  # benchmark 默认同时训练 3 个独立策略，可用 --workers 覆盖

"""实验范围与顺序。PPO 超参数来自主 config，开关定义见 trick_config。"""
from math import ceil

from config import PPO_COBFIG
from experience.benchmark.benchmark_config import BENCHMARK_STEPS

LUNAR = 'LunarLander-v3'
WALKER = 'BipedalWalker-v3'
HUMAN = 'Humanoid-v5'
GRID = 'MiniGrid-MultiRoom-N6-v0'
SHIFT = 'MiniGrid-DistShift1-v0'
SEA = 'ALE/Seaquest-v5'
SEEDS = (0, 1, 2)
EXTRA_SEEDS = (3, 4)
ALL_SEEDS = SEEDS + EXTRA_SEEDS
HORIZON = PPO_COBFIG['PPO']['horizon']
HUMANOID_CHECKPOINT = 488
SEAQUEST_END = ceil(10_000_000 / HORIZON)

# 首轮与复验保持原来的任务顺序。以步数给预算的任务向上取整到完整一批。
ITERATIONS = {
    LUNAR: 500,
    WALKER: 2000,
    HUMAN: ceil(BENCHMARK_STEPS[HUMAN] / HORIZON),
    GRID: ceil(BENCHMARK_STEPS[GRID] / HORIZON),
}
FOLLOWUP_BUDGETS = {**ITERATIONS, SEA: ceil(BENCHMARK_STEPS[SEA] / HORIZON)}
SHIFT_UPDATES = ceil(BENCHMARK_STEPS[SHIFT] / HORIZON)
VEC_BUDGETS = {
    SEA: FOLLOWUP_BUDGETS[SEA],
    SHIFT: SHIFT_UPDATES,
    **ITERATIONS,
}
DISTSHIFT_VARIANTS = ('P4', 'Ortho', 'Tanh', 'LinearLR', 'AdaptiveKL', 'Count', 'CountGlobal', 'Entropy01')
WALKER_EXTRA_VARIANTS = ('RewardRMS', 'ObsRMS')


def variants_for(env):
    if env == GRID:
        return ('P4', 'Ortho', 'LinearLR', 'Count', 'Tanh')
    return ('P4', 'ObsRMS', 'RewardRMS', 'Ortho', 'LinearLR', 'Tanh')


def followup_jobs():
    """按历史计划返回任务、方案、训练种子、配对基线和是否复用已有模型。"""
    def jobs(env, algo, seeds=SEEDS, *, baseline='P4', reuse=False):
        for seed in seeds:
            yield env, algo, seed, baseline, reuse

    for env in (LUNAR, WALKER, HUMAN, GRID, SEA):
        yield from jobs(env, 'P4', reuse=True)
    for env in (LUNAR, HUMAN):
        yield from jobs(env, 'ObsRMS', reuse=True)
    yield from jobs(GRID, 'Count', reuse=True)

    # 三条耗时最长的图像任务先启动，其余空位持续补入不同环境。
    yield from jobs(SEA, 'CNN84')
    for env in (LUNAR, HUMAN):
        for algo in ('P4', 'ObsRMS'):
            yield from jobs(env, algo, EXTRA_SEEDS)
    yield from jobs(GRID, 'CountGlobal', baseline='Count')
    yield from jobs(WALKER, 'Std05')
    yield from jobs(HUMAN, 'Std05')
    for env in (LUNAR, HUMAN, WALKER, GRID):
        yield from jobs(env, 'AdaptiveKL')
    for env in (LUNAR, HUMAN):
        yield from jobs(env, 'ObsRMS_AdaptiveKL', baseline='ObsRMS')
    yield from jobs(HUMAN, 'ObsRMS_Std05', baseline='ObsRMS')
    for env in (HUMAN, WALKER):
        yield from jobs(env, 'LogStdM1')
    for algo in ('ActorHead', 'AdamEps'):
        for env in (LUNAR, HUMAN, WALKER):
            yield from jobs(env, algo)

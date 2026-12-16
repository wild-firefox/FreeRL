"""P4 对照和单因素实验。每个种子在同一环境使用同样的总预算。"""
from math import log
from config import VEC_SEED_STRIDE

BASE_SWITCHES = dict(obs_rms=False, reward_rms=False, orthogonal=False,
                     linear_lr=False, count_beta=0.0)
# 在整次 PPO 更新后按旧策略到新策略的联合 KL 调整下一次 Actor 学习率。
ADAPTIVE_KL = dict(target=0.01, factor=1.5, min_lr=1e-5, max_lr=1e-3)
# VecEnv 只改变采样。horizon 仍是所有环境合计的步数，种子间隔沿用 Walker V3。
VEC_ENVS = 8
VARIANTS = {
    'P4': {},
    'VecEnv': {'num_envs': VEC_ENVS},
    'ObsRMS_VecEnv': {'obs_rms': True, 'num_envs': VEC_ENVS},
    'CNN84_VecEnv': {'cnn': True, 'num_envs': VEC_ENVS},
    'ObsRMS': {'obs_rms': True},
    'RewardRMS': {'reward_rms': True},
    'Ortho': {'orthogonal': True},
    'LinearLR': {'linear_lr': True},
    'Count': {'count_beta': 0.05},
    'Tanh': {},
    'Entropy01': {},
    'CountGlobal': {'count_beta': 0.05, 'count_global': True},
    'Std05': {'log_std_init': log(0.5)},
    'LogStdM1': {'log_std_init': -1.0},
    'AdaptiveKL': {'adaptive_kl': ADAPTIVE_KL},
    'ObsRMS_Std05': {'obs_rms': True, 'log_std_init': log(0.5)},
    'ObsRMS_AdaptiveKL': {'obs_rms': True, 'adaptive_kl': ADAPTIVE_KL},
    'ObsRMS_LR4e-5': {'obs_rms': True},
    'ActorHead': {'actor_head_gain': 0.01},
    'AdamEps': {'adam_eps': 1e-5},
    'CNN84': {'cnn': True},
}
# Actor 和 Critic 已从 cfg['PPO']['activation'] 构造隐藏层。
PPO_OVERRIDES = {
    'Tanh': {'activation': 'Tanh'},
    'Entropy01': {'ent_weight': 0.01},
    # 仅降低 Actor 学习率，Critic 沿用 P4。与 Humanoid 组合组的全程学习率中位数接近。
    'ObsRMS_LR4e-5': {'p_lr': 4e-5},
}

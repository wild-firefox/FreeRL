import os
from copy import deepcopy

# 批量训练入口先加载 config，再导入 PyTorch。空闲的 OpenMP 线程被动等待。
os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
current_dir = os.path.dirname(os.path.abspath(__file__))

# 将需要复用的值存入变量
run_id = 'BipedalWalker-v3' #'BipedalWalker-v3'#'Pendulum-v1' # 'CartPole-v1' ; 'Pendulum-v1'

s_dim ={
    'Pendulum-v1': 3,
    'CartPole-v1': 4,
    'BipedalWalker-v3': 24,
}

a_dim = {
    'Pendulum-v1': 1,
    'CartPole-v1': 2,
    'BipedalWalker-v3': 4,
}

algo = "PPO" # 文件夹名 可换
TRAIN_ITERATIONS = {'CartPole-v1': 100, 'Pendulum-v1': 200, 'BipedalWalker-v3': 2000}
P4_TRAIN_SEEDS = (0, 1, 2, 3, 4)
FINAL_EVAL_SEEDS = tuple(range(91000, 91030))
TRAIN_WORKERS = 2  # 批量实验同时运行的独立训练进程数，每组占一个进程
VEC_SEED_STRIDE = 10_000  # 同一策略的各采样环境分别从 seed + i * stride 开始

# Walker 控制变量实验。horizon 仍表示所有采样环境合计的步数。
WALKER_ABLATION = {
    'lr_decay': False, 'tanh_mean': True, 'tanh_action': False,
    'num_envs': 1, 'gae_segment_steps': None,
}


PPO_COBFIG = {
    # 训练id
    'id': run_id,
    'log_dir': f'logs/{run_id}',
    'algo': algo, 
    'seed': 100,#42,
    'collect_eval_data': True,
    'squash_gaussian_action': True,  # P4：线性高斯均值，执行动作时 tanh；离散动作忽略此项
    'final_eval_seeds': FINAL_EVAL_SEEDS,
    'iteration_eval': {'interval': 1},  # 按迭代训练时，每完成几次 PPO_learn 做一次评估
    # 恢复路径仅用于单个实验。批量训练按各自的日志目录保存，避免多个种子共用断点。
    'checkpoint': {
        'enabled': True,      # 完整保存训练与在线评估现场。关闭后仍保留 best、final 权重
        'interval': 50,       # 第 1 次、每 50 次更新和达到目标迭代数时，覆盖同一份 latest
        'resume_path': None,  # 已有 model_latest.pth 或 team_latest.pth，预算按累计更新次数计算
    },

    # cpu 全程 CPU；cuda 采样推理和更新都用 GPU；hybrid 在 CPU 采样、评估，在 GPU 更新。
    # 环境本身仍在 CPU 运行。选择 cuda 或 hybrid 时必须有可用的 CUDA 设备。
    'device_mode': 'cpu',
    'cpu_threads': 1,  # 每个 CPU 训练进程内的 PyTorch 计算线程数

    # 一个任务只训练一个策略。num_envs 控制每个策略的采样环境数，与并发任务数 TRAIN_WORKERS 无关。
    'num_envs': 1,    # 按迭代训练可改成 8，每个环境采 horizon / 8 步
    'use_speed': True,  # 普通 PPO 和 Trick PPO 共用 CPU 加速，False 只关闭加速，保留算法和 Trick

    # pendulum
    # 's_dim': 3,
    # 'a_dim': 1,

    # cartpole
    's_dim': s_dim[run_id],
    'a_dim': a_dim[run_id],
    'discrete': run_id == 'CartPole-v1',


    
    # PPO2_trpo.py 的两种 TRPO 共用这些参数；小批版本另外复用 PPO 的 K_epochs 和 mini_batch_size。
    'TRPO': {
        'max_kl': 0.01,
        'damping': 0.1,  # 连续动作的阻尼；离散动作按参考笔记本使用 0
        'cg_iters': 10,
        'backtrack_coeff': 0.5,
        'backtrack_iters': 15,
    },
    'PPO': {
        ## liner
        'policy_mlp_dim': 128,  # 每层宽度。主 PPO、Trick 和 TCN 也可用 policy_mlp_layers 指定隐藏层数，默认 2
        'activation':'ReLU', # ReLU, Leakyrelu, Elu, Swish
        'dropout':0.0, #0.01,
        'layernorm':False,

        ## actor log_std range
        'log_std_min': -10,
        'log_std_max': 2,

        ## GAE
        'adv_norm': True, # Trick :advantage normalization

        'p_lr': 3e-4, #1e-3,
        'v_lr': 3e-4, #1e-3,
        # PPO_lr_decay 和 TRGPPO_lr_decay 共用参考实验的初始学习率和分段长度（训练环境步）。
        'reference_lr_decay': {'initial_lr': 3e-4, 'block_steps': 262144},
        'horizon': 2048,
        'gamma': 0.99,
        'lam': 0.95,
        'clip_epsilon': 0.2,
        'K_epochs': 6, #10,
        'value_loss_coef': 1,
        'ent_weight': 0.0,
        'mini_batch_size': 256,#64,
        'eval_interval': 5, #2,
        'eval_episodes':1,
        
        'use_sapo': False,
        'sapo_tau_pos': 15.0,
        'sapo_tau_neg': 15.05,
        
        'use_fipo': False,
        'fipo_decay_rate': 32,
        'fipo_clip_range': 0.2,
        'fipo_clip_high_only': True,
        'fipo_delta': 10.0,
        'fipo_safety_threshold': 4.0,
    },

}


# 独立算法和历史 Walker 消融的起始配置（A 组）。
LEGACY_PPO_CONFIG = deepcopy(PPO_COBFIG)
LEGACY_PPO_CONFIG.pop('checkpoint')  # 旧算法仍沿用原来的权重保存方式
LEGACY_PPO_CONFIG.update(num_envs=1, use_speed=False)  # 历史实验保留各自的采样与更新实现
LEGACY_PPO_CONFIG['PPO']['ent_weight'] = 0.01
LEGACY_PPO_CONFIG['squash_gaussian_action'] = False
LEGACY_PPO_CONFIG['final_eval_seeds'] = ()

'''
activation 可选参数：
[
    "Threshold",
    "ReLU",
    "RReLU",
    "Hardtanh",
    "ReLU6",
    "Sigmoid",
    "Hardsigmoid",
    "Tanh",
    "SiLU",
    "Mish",
    "Hardswish",
    "ELU",
    "CELU",
    "SELU",
    "GLU",
    "GELU",
    "Hardshrink",
    "LeakyReLU",
    "LogSigmoid",
    "Softplus",
    "Softshrink",
    "MultiheadAttention",
    "PReLU",
    "Softsign",
    "Tanhshrink",
    "Softmin",
    "Softmax",
    "Softmax2d",
    "LogSoftmax",
]
'''

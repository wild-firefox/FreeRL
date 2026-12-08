import os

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
TRAIN_ITERATIONS = {'CartPole-v1': 100, 'Pendulum-v1': 100, 'BipedalWalker-v3': 2000}
TRAIN_WORKERS = 2  # 批量实验同时运行的独立训练进程数，每组占一个进程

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
    'env_reproducible': True, # True 时 训练效果可复现
    'collect_eval_data': True,
    'iteration_eval': {'interval': 1},  # 按迭代训练时，每完成几次 PPO_learn 做一次评估

    'num_workers': 1,
    'use_gpu': False,
    'cpu_threads': 1,  # 每个 CPU 训练进程内的 PyTorch 计算线程数


    'normalize_obs': False, # 是否归一化obs 到[-1,1]，如果环境obs空间有inf边界，建议设置为False
    # pendulum
    # 's_dim': 3,
    # 'a_dim': 1,

    # cartpole
    's_dim': s_dim[run_id],
    'a_dim': a_dim[run_id],
    'discrete': False, # 是否离散动作空间，离散动作空间需要修改ppo的损失函数


    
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
        'policy_mlp_dim': 128,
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
        'ent_weight': 0.01,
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

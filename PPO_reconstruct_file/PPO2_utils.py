import torch
import torch.nn as nn
import torch.nn.functional as F

import random
from collections import namedtuple
from contextlib import contextmanager, ExitStack

import numpy as np
import gymnasium as gym
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter


@contextmanager
def training_env(config, make_env=None):
    """按主配置构造并关闭训练环境。评估始终使用独立单环境，网络维度也以单环境为准。"""
    with ExitStack() as stack:
        # 只在启动时给环境设种子。之后 wrapper 用 reset(seed=None)，
        # 各回合沿同一随机序列取初始状态；重跑同一 seed 可复现该序列。
        if config['num_envs'] == 1:
            env = stack.enter_context(gym.make(config['id']) if make_env is None else make_env(config))
            env.reset(seed=config['seed'])
            config['env_seeds'] = [config['seed']]
            training = gymEnvWrapper(env, config)
            obs, actions = env.observation_space, env.action_space
        else:
            training = VectorEnv(config, make_env)
            stack.callback(training.close)
            training.seed_once()
            obs, actions = training.env.single_observation_space, training.actions

        discrete = isinstance(actions, gym.spaces.Discrete)
        config.update(discrete=discrete, s_dim=obs.shape[0],
                      a_dim=int(actions.n) if discrete else actions.shape[0])
        yield training


@contextmanager
def online_eval_env(config, eval_env_wrapper=None, make_eval_env=None):
    """在线评估独立建环境。调用方已提供的环境由调用方设种、恢复和关闭。"""
    if eval_env_wrapper is not None:
        yield eval_env_wrapper
        return

    env = gym.make(config['id']) if make_eval_env is None else make_eval_env(config)
    with env:
        # 与训练入口一致，首次重置只用来设种，后续由 wrapper.reset() 推进。
        env.reset(seed=config['seed'])
        yield gymEnvWrapper(env, config)


@torch.inference_mode()
def evaluate_fixed_seeds(agent, config, seeds, *, make_eval_env=None):
    """对已加载的策略，每个指定种子创建一个环境并确定性评估一回合。"""
    returns = []
    for seed in seeds:
        env = gym.make(config['id']) if make_eval_env is None else make_eval_env(config)
        with env:
            wrapper = gymEnvWrapper(env, config)
            wrapper.seed = seed  # evaluate 调用 reset 时显式传入这个种子
            returns.append(float(agent.evaluate(wrapper, num_episodes=1)))
    return returns


def resume_scalar_writer(log_dir, next_episode, next_eval, next_diagnostic=None):
    """从 checkpoint 续写同一个 run。三个参数分别是各横轴上允许重写的第一步。"""
    events = EventAccumulator(log_dir, size_guidance={"scalars": 0}).Reload()
    history = {tag: events.Scalars(tag) for tag in events.Tags()["scalars"]}
    cutoffs = {}
    for tag in history:
        if tag == "Episode Reward":
            cutoffs[tag] = next_episode
        elif tag.startswith(("TRPO_minibatch/", "LearningRate/")) and next_diagnostic is not None:
            cutoffs[tag] = next_diagnostic
        else:
            cutoffs[tag] = next_eval

    # TensorBoard 的 purge_step 对整个 run 生效。回退到旧 checkpoint 时，
    # 先清除失效点，再把其它横轴上仍有效的点按原时间戳写回。
    purge_step = min((p.step for tag, points in history.items() for p in points
                      if p.step >= cutoffs[tag]), default=None)
    writer = SummaryWriter(log_dir=log_dir, purge_step=purge_step)
    if purge_step is not None:
        for tag, points in history.items():
            for p in points:
                if purge_step <= p.step < cutoffs[tag]:
                    writer.add_scalar(tag, p.value, p.step, walltime=p.wall_time)
    return writer


'''
此文件部分内容copy from TD-MPC2 common文件夹下 layers.py
'''
class NormedLinear(nn.Linear):

    def __init__(self, *args, act=None, dropout=0.,  layernorm=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.ln = nn.LayerNorm(self.out_features) if layernorm else nn.Identity()
        if act is None:
            act = nn.Mish(inplace=False)
        self.act = act
        self.dropout = nn.Dropout(dropout, inplace=False) if dropout else None

    def forward(self, x):
        x = super().forward(x)
        if self.dropout:
            x = self.dropout(x)
        return self.act(self.ln(x))

    def __repr__(self):
        repr_dropout = f", dropout={self.dropout.p}" if self.dropout else ""
        return f"NormedLinear(in_features={self.in_features}, " \
               f"out_features={self.out_features}, " \
               f"bias={self.bias is not None}{repr_dropout}, " \
               f"act={self.act.__class__.__name__})"


def mlp(in_dim, mlp_dims, out_dim, act=None ,out_act=None, dropout=0., layernorm=True):
    """
	Basic building block of TD-MPC2.
	MLP with LayerNorm, Mish activations, and optionally dropout.
	"""
    if isinstance(mlp_dims, int):
        mlp_dims = [mlp_dims]
    dims = [in_dim] + mlp_dims + [out_dim]
    mlp = nn.ModuleList()
    for i in range(len(dims) - 2):
        mlp.append(NormedLinear(dims[i], dims[i + 1], act=act, dropout=dropout * (i == 0),layernorm = layernorm))
    mlp.append(NormedLinear(dims[-2], dims[-1], act=out_act) if out_act else nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*mlp)


class Memory(object):
    # --- 2. 修改 __init__ 方法以接收字段定义 ---
    def __init__(self, fields=('state', 'action', 'next_state', 'mask')):
        # 将 Trajectory 定义为实例属性
        self.Trajectory = namedtuple('Trajectory', fields)
        self.memory = []

    def push(self, *args):
        """Saves a transition."""
        self.memory.append(self.Trajectory(*args))

    def sample(self, batch_size=None):
        if batch_size is None:
            return self.Trajectory(*zip(*self.memory))
        else:
            random_batch = random.sample(self.memory, batch_size)
            return self.Trajectory(*zip(*random_batch))

    def append(self, new_memory):
        self.memory += new_memory.memory

    def clear(self):
        self.memory.clear()

    def __len__(self):
        return len(self.memory)
    

class gymEnvWrapper:
    rollout_action = None  # speed 只替换动作格式转换，环境交互和观测处理仍在 step

    def __init__(self, env, config):
        self.env = env
        self.config = config
        # 通过 @reproducible.setter 装饰器触发 setter 逻辑
        self.reproducible = config['env_reproducible']
        self.device = torch.device("cuda" if torch.cuda.is_available() and config.get('use_gpu', False) else "cpu")

    @property
    def reproducible(self):
        """获取可复现性状态"""
        return self._reproducible

    @reproducible.setter
    def reproducible(self, value: bool):
        """
        设置可复现性状态。
        当这个属性被赋值时，此方法会自动被调用。
        """
        self._reproducible = value
        self.seed = self.config['seed'] if self._reproducible else None
        #print(f"Environment reproducibility set to {self._reproducible}. Seed is now: {self.seed}")


    def reset(self):
        state = self.env.reset(seed=self.seed)[0]
        if self.config['normalize_obs']:
            # 归一state 到[-1,1]：处理 inf 边界
            low = self.env.observation_space.low
            high = self.env.observation_space.high
            if not (np.any(np.isinf(low)) or np.any(np.isinf(high))):
                state = 2 * (state - low) / (high - low) - 1
            
        return torch.as_tensor(state, dtype=torch.float32).to(self.device)

    def to_env_action(self, action):
        if self.config.get('discrete', False):
            if isinstance(action, torch.Tensor):
                return int(action.cpu().numpy().squeeze())
            return int(action)
        low, high = self.env.action_space.low, self.env.action_space.high
        action_np = np.clip(action.cpu().numpy(), -1.0, 1.0)
        return action_np * (high - low) / 2 + (high + low) / 2

    def step(self, state, action):
        with torch.no_grad(): # 如果是环境模型有梯度，则要加上这个
            action_np = (self.rollout_action or self.to_env_action)(action)
            next_state, reward, terminate, truncation, info = self.env.step(action_np)

            done = terminate or truncation

            info['terminate'] = torch.as_tensor(terminate, dtype=torch.float32).to(self.device)

            if self.config['normalize_obs']:
                # 归一state 到[-1,1]：处理 inf 边界
                low = self.env.observation_space.low
                high = self.env.observation_space.high
                if not (np.any(np.isinf(low)) or np.any(np.isinf(high))):
                    next_state = 2 * (next_state - low) / (high - low) - 1
                
            return (torch.as_tensor(next_state, dtype=torch.float32).to(self.device),
                    torch.as_tensor(reward, dtype=torch.float32).to(self.device),
                    torch.as_tensor(done, dtype=torch.float32).to(self.device),
                    info)


class VectorEnv:
    """每个子进程运行一个环境，训练进程持有策略并按批采样动作。"""
    rollout_action = None

    def __init__(self, config, make_env, *, num_envs=None):
        from functools import partial
        from config import VEC_SEED_STRIDE

        n = config['num_envs'] if num_envs is None else num_envs
        self.num_envs = n
        if type(n) is not int or n < 2 or config['PPO']['horizon'] % n:
            raise ValueError('horizon must be divisible by the number of environments')
        if config['env_reproducible']:
            raise ValueError('VecEnv requires env_reproducible=False to continue each reset sequence')
        self.seeds = [config['seed'] + VEC_SEED_STRIDE * i for i in range(n)]
        config['env_seeds'] = self.seeds
        self.device = torch.device('cuda' if config.get('use_gpu') and torch.cuda.is_available() else 'cpu')
        self.normalize = config['normalize_obs']
        # 绑定顶层函数的参数，Windows 的向量环境子进程可以直接调用。
        factory = partial(gym.make, config['id']) if make_env is None else partial(make_env, config)
        # 每一步等待全部环境。SAME_STEP 能保证每次 step 都产生 n 个有效样本。
        self.env = gym.vector.AsyncVectorEnv(
            [factory] * n, context='spawn', shared_memory=True,
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
        self.actions = self.env.single_action_space

    def close(self):
        self.env.close()

    def seed_once(self):
        # 与单环境入口一致，第一次 reset 只设种。train_init 再无参 reset。
        self.env.reset(seed=self.seeds)

    def observation(self, obs):
        if self.normalize:
            space = self.env.single_observation_space
            if np.isfinite(space.low).all() and np.isfinite(space.high).all():
                obs = 2 * (obs - space.low) / (space.high - space.low) - 1
        return torch.as_tensor(obs, dtype=torch.float32, device=self.device)

    def reset(self):
        return self.observation(self.env.reset()[0])

    def to_env_action(self, action):
        action = action.detach().cpu().numpy()
        if isinstance(self.actions, gym.spaces.Box):
            low, high = self.actions.low, self.actions.high
            action = np.clip(action, -1., 1.) * (high - low) / 2 + (high + low) / 2
        return action

    def step(self, action):
        actions = (self.rollout_action or self.to_env_action)(action)
        obs, reward, terminated, truncated, info = self.env.step(actions)
        # SAME_STEP 返回的 obs 已含新回合起点。取回真正的末状态，另存重置后的起点。
        done = terminated | truncated
        starts = None
        if done.any():
            starts = self.observation(obs[done])
            obs[done] = np.stack(info['final_obs'][done])
        rewards = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        return self.observation(obs), rewards, terminated, truncated, starts

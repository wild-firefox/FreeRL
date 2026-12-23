# 先加载配置中的 OpenMP 等待策略，再导入 PyTorch。
if __package__:
    from .config import VEC_SEED_STRIDE
else:
    from config import VEC_SEED_STRIDE

import torch
import torch.nn as nn
import torch.nn.functional as F

import copy
import random
import json
from pathlib import Path
from collections import namedtuple
from contextlib import contextmanager, ExitStack

import numpy as np
import gymnasium as gym
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter


def device_mode(config):
    """读取历史配置时才使用旧的布尔开关。新实验只保存 device_mode。"""
    mode = config.get('device_mode', 'cuda' if config.get('use_gpu') else 'cpu')
    if mode not in ('cpu', 'cuda', 'hybrid'):
        raise ValueError(f"device_mode 必须是 cpu、cuda 或 hybrid，收到 {mode!r}")
    return mode


def get_devices(config):
    """依次返回采样与评估设备、学习设备。显式请求 GPU 时不静默改用 CPU。"""
    mode = device_mode(config)
    if mode != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError(f"device_mode={mode} 需要 CUDA，当前不可用，请检查环境或选择 cpu")
    return (torch.device('cuda' if mode == 'cuda' else 'cpu'),
            torch.device('cpu' if mode == 'cpu' else 'cuda'))


def make_rollout_model(agent):
    """同设备复用模型。混合模式只有学习端持有优化器，采样端复用同一份配置。"""
    if agent.rollout_device == agent.device:
        return agent.P_model
    if agent.config['PPO'].get('dropout', 0):
        raise ValueError('混合模式需要确定性前向，旧动作概率不能用随机 Dropout 重算')
    model = copy.deepcopy(agent.P_model, {id(agent.config): agent.config})
    return model.to(agent.rollout_device).requires_grad_(False)


def rollout_policy(agent):
    """同设备时保留算法对 pi 和 value 的定制，异设备时走采样副本。"""
    return agent if agent.rollout_model is agent.P_model else agent.rollout_model


@torch.no_grad()
def sync_rollout_model(agent):
    """更新或载入权重后调用，下一段采样和评估立即使用最新参数。"""
    if agent.rollout_model is not agent.P_model:
        agent.rollout_model.load_state_dict(agent.P_model.state_dict())
        agent.rollout_model.P.train(agent.P.training)
        agent.rollout_model.V.train(agent.V.training)


@torch.no_grad()
def sync_rollout_buffers(agent):
    """把采样端积累的运行统计量送回学习模型，保留学习端参数及优化器。"""
    for dst, src in zip(agent.P_model.buffers(), agent.rollout_model.buffers(), strict=True):
        dst.copy_(src)


def move_batch(batch, device):
    """整批移动张量，非张量字段保留原类型。"""
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def prepare_update(agent, batch, last_value):
    """在批次边界传输数据。CPU 采样时累积的 ObsRMS / RewardRMS 要随批次带回。"""
    if agent.rollout_model is agent.P_model:
        return batch, last_value
    sync_rollout_buffers(agent)
    # P4 用采样端的权重和原始输入整批重算分母，避免把 GPU 前向结果当作行为概率。
    if 'old_log_probs' not in batch:
        dist = agent.rollout_model.pi(batch['states'], return_dist=True)
        actions = batch['actions']
        if hasattr(agent, 'action_log_prob'):
            old_log_probs = agent.action_log_prob(dist, actions)
        elif agent.config['discrete']:
            old_log_probs = dist.log_prob(actions.view(-1).long()).unsqueeze(-1)
        else:
            old_log_probs = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        batch = dict(batch, old_log_probs=old_log_probs)
    if last_value is not None:
        last_value = last_value.to(agent.device)
    return move_batch(batch, agent.device), last_value


def checkpoint_interval(config):
    options = config.get('checkpoint', {})
    if not options.get('enabled'):
        if options.get('resume_path'):
            raise ValueError('设置 resume_path 时请开启 checkpoint.enabled')
        return 0
    interval = options.get('interval')
    if type(interval) is not int or interval <= 0:
        raise ValueError('checkpoint.interval 必须是正整数')
    if options.get('resume_path'):
        options['resume_path'] = str(options['resume_path'])
    return interval


def validate_resume(config, saved, completed, *, allow_cpu_to_hybrid=False):
    """默认保持原设备；显式迁移仅允许保留 CPU 采样、改用 GPU 更新。"""
    if not config.get('checkpoint', {}).get('enabled'):
        raise ValueError('完整恢复需要开启 checkpoint.enabled')
    keys = ('id', 'seed', 'algo', 'PPO', 'tricks', 'multi', 'variant', 'preset',
            'use_speed', 'cpu_threads', 'num_envs',
            'iteration_eval', 'squash_gaussian_action', 'seaquest_frame_size', 'final_eval_seeds')
    different = [key for key in keys if json.dumps(config.get(key), sort_keys=True) !=
                 json.dumps(saved.get(key), sort_keys=True)]
    transition = (device_mode(saved), device_mode(config))
    if transition[0] != transition[1] and not (allow_cpu_to_hybrid and transition == ('cpu', 'hybrid')):
        different.append('device_mode')
    if different:
        raise ValueError(f'续训配置不匹配 {different}')
    budget = config.get('num_iterations')
    if (budget is None) != (saved.get('num_iterations') is None) or (budget is not None and budget < completed):
        raise ValueError('续训预算类型改变，或目标小于已完成的更新次数')
    if config.get('tricks', {}).get('linear_lr') and budget != saved['num_iterations']:
        raise ValueError('LinearLR 只能按原定总预算恢复，更改终点会改变整条学习率曲线')


def atomic_torch_save(data, path):
    """在同目录写完再替换，写入中断不会破坏上一次成功的断点。"""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(data, tmp)
    tmp.replace(path)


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
    # 复评脚本可能直接装载了 final 的 Actor 权重。
    if hasattr(agent, 'rollout_model'):
        sync_rollout_model(agent)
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


def policy_hidden_dims(config):
    """P4 默认的 Actor 和 Critic 各有两个等宽隐藏层。层数扫描时可单独指定深度。"""
    depth = config['PPO'].get('policy_mlp_layers', 2)
    if type(depth) is not int or depth < 1:
        raise ValueError('policy_mlp_layers 需要正整数')
    return [config['PPO']['policy_mlp_dim']] * depth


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
        self.seed = None  # 训练和在线评估沿用环境的随机序列，仅固定种子复评会指定 seed。
        self.device, _ = get_devices(config)

    def reset(self):
        state = self.env.reset(seed=self.seed)[0]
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

            return (torch.as_tensor(next_state, dtype=torch.float32).to(self.device),
                    torch.as_tensor(reward, dtype=torch.float32).to(self.device),
                    torch.as_tensor(done, dtype=torch.float32).to(self.device),
                    info)


class VectorEnv:
    """每个子进程运行一个环境，训练进程持有策略并按批采样动作。"""
    rollout_action = None

    def __init__(self, config, make_env, *, num_envs=None):
        from functools import partial

        n = config['num_envs'] if num_envs is None else num_envs
        self.num_envs = n
        if type(n) is not int or n < 2 or config['PPO']['horizon'] % n:
            raise ValueError('horizon must be divisible by the number of environments')
        self.seeds = [config['seed'] + VEC_SEED_STRIDE * i for i in range(n)]
        config['env_seeds'] = self.seeds
        self.device, _ = get_devices(config)
        # 绑定顶层函数的参数，Windows 的向量环境子进程可以直接调用。
        factory = partial(gym.make, config['id']) if make_env is None else partial(make_env, config)
        if config.get('checkpoint', {}).get('enabled'):
            from env_checkpoint import make_checkpoint_env
            factory = partial(make_checkpoint_env, factory)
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

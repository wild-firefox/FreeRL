
'''
Trick 版 PPO。采样、归一化、探索奖励、策略更新和续训由本文件管理。
与主 PPO 共用 CPU 加速组件，开关为 config['use_speed']。
总体逻辑一致，若效果有区别：检查cpu/gpu训练，adv_norm,环境状态归一化。
'''


import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import PPO_COBFIG, TRAIN_ITERATIONS  # 先设置 OpenMP 等待策略
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import os
import time
import numpy as np
from torch import nn
import copy
from contextlib import closing
from PPO2_utils import get_devices, make_rollout_model, rollout_policy, prepare_update, sync_rollout_model, sync_rollout_buffers
from PPO2_utils import policy_hidden_dims, mlp, Memory, training_env, resume_scalar_writer, evaluate_fixed_seeds, online_eval_env
from torch.distributions import Normal, Categorical, kl_divergence
from experience.trick.trick_config import BASE_SWITCHES
from experience.speed.adaptive_ppo import PPOAcceleration, SingleMaskMemory, pack_rollout
import random
import env_checkpoint
from PPO2_utils import checkpoint_interval, validate_resume, atomic_torch_save


class RunningMoments(nn.Module):
    """逐维 Welford 统计。缓冲区随相应网络一起保存和加载。"""
    def __init__(self, shape):
        super().__init__()
        self.register_buffer('count', torch.tensor(1e-4, dtype=torch.float64))
        self.register_buffer('mean', torch.zeros(shape, dtype=torch.float64))
        self.register_buffer('m2', torch.full(shape, 1e-4, dtype=torch.float64))

    @torch.no_grad()
    def update(self, sample):
        self.count.add_(1)
        delta = sample.double() - self.mean
        self.mean.add_(delta / self.count)
        self.m2.add_(delta * (sample - self.mean))

    def std(self):
        return (self.m2 / self.count + 1e-8).sqrt()

class Actor(nn.Module):
    rollout_backbone = None  # 仅在 speed 的 CPU 推理期间绑定，保留 forward 的其他处理

    def __init__(self, config, s_dim: int, hidden_dims ,a_dim: int, act=None, out_act=None, dropout=0.,layernorm=True):
        super().__init__()
        self.config = config
        self.backbone = mlp(s_dim, hidden_dims, a_dim, act=act ,out_act=out_act, dropout=dropout,layernorm=layernorm)

        initial = config.get('tricks', {}).get('log_std_init', 0.0)
        self.log_std = nn.Parameter(torch.full((1, a_dim), float(initial)))
        # 仅 speed 在一次采样或评估期间启用。梯度更新始终重新计算。
        self.rollout_std_cache = None

    def forward(self, s: torch.Tensor):
        # 主干等价于原来的 l1、l2、mean_layer 连在一起，输出高斯均值。
        # log_std 仍是状态无关的独立参数，只在这里展开。
        mean = (self.rollout_backbone or self.backbone)(s)
        if not self.config.get('squash_gaussian_action', False):
            mean = torch.tanh(mean)  # 旧模型在高斯均值上做 tanh
        cache = self.rollout_std_cache
        if cache is not None and torch.is_inference_mode_enabled() and mean.ndim == 2:
            if mean.shape not in cache:
                cache[mean.shape] = self._std(self.log_std.expand_as(mean))
            return mean, cache[mean.shape]
        if s.dim() == 1:
            log_std = self.log_std.squeeze(0)
        else:
            log_std = self.log_std.expand_as(mean)
        return mean, self._std(log_std)

    def _std(self, log_std):
        log_std = torch.clamp(log_std, self.config['PPO']['log_std_min'], self.config['PPO']['log_std_max'])
        return torch.exp(log_std)
    

# 新增：离散动作用的 Actor（输出 logits）
class ActorDiscrete(nn.Module):
    rollout_backbone = None

    def __init__(self, config, s_dim: int, hidden_dims, a_dim: int):
        super().__init__()
        self.config = config
        # 输出维度为 a_dim (logits)
        self.backbone = mlp(s_dim, hidden_dims, a_dim, act=getattr(nn, config['PPO']['activation'])(), out_act=None,
                            dropout=config['PPO']['dropout'], layernorm=config['PPO']['layernorm'])

    def forward(self, s: torch.Tensor):
        logits = (self.rollout_backbone or self.backbone)(s)  # no tanh
        return logits

class Critic(nn.Module):
    def __init__(self, config, s_dim: int, hidden_dims ,a_dim: int, act=None, out_act=None, dropout=0.,layernorm=True):
        super().__init__()
        self.config = config
        self.backbone = mlp(s_dim, hidden_dims, a_dim, act=act ,out_act=out_act, dropout=dropout,layernorm=layernorm)

    def forward(self, s: torch.Tensor):
        v_out = self.backbone(s)
        return v_out

    
class PolicyModel(nn.Module):
    rollout_sampler = None  # 仅替换随机抽样，更新和评估仍使用原分布或均值

    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.get('tricks', {}).get('cnn'):
            from experience.trick.components.seaquest_cnn import SeaquestCNN
            self.P = SeaquestCNN(config, config['a_dim'])
            self.V = SeaquestCNN(config, 1)
            return
        hidden_dims = policy_hidden_dims(config)
        act = getattr(nn, config['PPO']['activation'])()
        # 支持离散/连续分支
        if self.config.get('discrete', False):
            self.P = ActorDiscrete(config, config['s_dim'], hidden_dims, config['a_dim'])
        else:
            self.P = Actor(config, config['s_dim'], hidden_dims, config['a_dim'],
                           act=act, dropout=config['PPO']['dropout'], layernorm=config['PPO']['layernorm'])
        self.V = Critic(config, config['s_dim'], hidden_dims, 1,
                        act=act, dropout=config['PPO']['dropout'], layernorm=config['PPO']['layernorm'])

    def distribution_spec(self, s):
        """采样和新旧策略的 log_prob 统一从这里取得分布类型和构造参数。"""
        if self.config['discrete']:
            return Categorical, {'logits': self.P(s)}
        mean, std = self.P(s)
        return Normal, {'loc': mean, 'scale': std}

    def pi(self, s: torch.Tensor, return_dist: bool = False, return_mean: bool = False):
        """策略网络前向传播，支持离散与连续动作。确定性评估不消耗采样随机数。"""
        dist_type, params = self.distribution_spec(s)
        if return_mean:
            # 评估不消耗采样随机数。常用分布直接取众数或均值。
            if dist_type is Categorical and 'logits' in params:
                # 离散动作确定性评估直接取概率最大的动作索引。
                return params['logits'].argmax(dim=-1)
            if dist_type is Normal:
                return params['loc']
            dist = dist_type(**params)
            return dist.mode if self.config['discrete'] else dist.mean

        if not return_dist and self.rollout_sampler is not None:
            action = self.rollout_sampler(dist_type, params)
            if action is not NotImplemented:
                return action

        dist = dist_type(**params)
        return dist if return_dist else dist.sample()


    def value(self, s: torch.Tensor):
        v_out = self.V(s)
        return v_out
    
def reference_learning_rate(env_steps, initial_lr, block_steps):
    """复现 gym_benchmark/train_long.py，env_steps 是本批采样前已完成的训练环境步数。"""
    # 从第 1 个 block 末开始线性衰减，降到初始值的 10% 后保持。
    first_factor = max(0.1, 1 - max(env_steps - block_steps, 0) / block_steps)
    # 从第 9 个 block 末到第 12 个 block 末，再线性降到上一个平台的 10%。
    progress = min(1, max(env_steps - 9 * block_steps, 0) / (3 * block_steps))
    # 第 16 个 block 末之后，分母随训练步数继续增长。
    tail_divisor = 1 + max(env_steps - 16 * block_steps, 0) / block_steps
    return initial_lr * first_factor * (1 - 0.9 * progress) / tail_divisor


class PPO:
    eval_by_episode = False  # 基础 PPO 的评估横轴始终是学习迭代次数

    def __init__(self, config):
        self.global_seed(config['seed'])
        self.config = config
        self.learn_iterations = 0  # 每完整执行一次 PPO_learn 加 1
        self.max_reward = -float('inf')

        self.rollout_device, self.device = get_devices(config)
        
        self.P_model = PolicyModel(config).to(self.device)
        self.P = self.P_model.P
        self.V = self.P_model.V
        self.tricks = config.setdefault('tricks', dict(BASE_SWITCHES))
        self.num_envs = self.tricks.get('num_envs', 1)
        # VecEnv 属于消融条件。按实验组确定采样环境数，避免主配置覆盖历史协议。
        config.update(num_envs=self.num_envs, agent_class=type(self).__name__)
        if self.tricks['obs_rms']:
            self.P.obs_rms = RunningMoments((config['s_dim'],)).to(self.device)
        if self.tricks['reward_rms']:
            self.V.reward_rms = RunningMoments(()).to(self.device)
        if self.tricks['orthogonal']:
            for net, head_gain in ((self.P, 0.01), (self.V, 1.0)):
                for layer in net.backbone:
                    gain = head_gain if layer is net.backbone[-1] else np.sqrt(2.0)
                    nn.init.orthogonal_(layer.weight, gain=gain)
                    nn.init.zeros_(layer.bias)
        if 'actor_head_gain' in self.tricks:
            # 只重置 Actor 最后一层，保留其余层、Critic 及后续采样的随机数序列。
            head = self.P.backbone[-1]
            with torch.random.fork_rng(devices=[]):
                nn.init.orthogonal_(head.weight, gain=self.tricks['actor_head_gain'])
                nn.init.zeros_(head.bias)
        self.pi = self.P_model.pi
        self.value = self.P_model.value
        self.rollout_model = make_rollout_model(self)
        
        ## 优化器
        # 优化器写成一个但是分别设置两个lr
        # if self.config.get('D', {'gp_coef':0}).get('gp_coef', 0) > 0:
        #     betas = [0.5, 0.9]
        # else:
        betas = [0.9, 0.999]

        self.optim = torch.optim.Adam(
            [
                {'params': self.P.parameters() , 'lr': config['PPO']['p_lr'] , 'betas' : betas},
                {'params': self.V.parameters(), 'lr': config['PPO']['v_lr'] ,'betas' : betas},
            ],
            eps=self.tricks.get('adam_eps', 1e-8),
        )
        self.speed = PPOAcceleration(self, config)

    def global_seed(self, seed: int):
        ''' 设置随机种子 '''
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    

    def load_model(self, path: str, *, resume_training=False):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if resume_training:
            self._resume = checkpoint.get('training_state')
            if self._resume is not None:
                validate_resume(self.config, self._resume['config'], checkpoint['learn_iterations'])
                if checkpoint['training_env_steps'] != checkpoint['learn_iterations'] * self.config['PPO']['horizon']:
                    raise ValueError('断点步数与已完成的更新次数不一致')
            elif self.config.get('checkpoint', {}).get('resume_path'):
                raise ValueError('resume_path 需要完整的 model_latest.pth，旧模型不含环境现场')
        self.config['squash_gaussian_action'] = checkpoint.get('squash_gaussian_action', False)
        ## 解析存储地址
        self.config['log_dir'] = os.path.dirname(os.path.abspath(path))

        self.P.load_state_dict(checkpoint['P_state_dict'])
        self.V.load_state_dict(checkpoint['V_state_dict'])
        sync_rollout_model(self)
        self.optim.load_state_dict(checkpoint['optim_state_dict'])
        self.speed.configure_optimizer()
        torch.set_rng_state(checkpoint['cpu_rng_state'])
        if torch.cuda.is_available() and checkpoint.get('cuda_rng_state') is not None:
            torch.cuda.set_rng_state(checkpoint['cuda_rng_state'])
        np.random.set_state(checkpoint['numpy_rng_state'])
        if resume_training:
            if self.tricks.get('count_global'):
                self.visit_count = checkpoint['visit_count']
            # 旧 checkpoint 只记录了回合数，续训时从零开始统计新的学习次数。
            self.learn_iterations = checkpoint.get('learn_iterations', 0)
            self.step = checkpoint.get('training_env_steps', self.learn_iterations * self.config['PPO']['horizon'])
            self.max_reward = checkpoint.get('max_reward', -float('inf'))

        iteration = checkpoint.get('iteration', 0)
        return iteration

    def save_model(self, path: str = None,iteration: int =0, name='', *, episode_state=None, training_state=None):
        '''
        iteration: 
            'best': 当前训练的episode数 以0开始
            'final': 总训练episode数 = 之后读取时要继续训练的开始episode数
        '''

        name = f'_{name}' if name != '' else ''
        self.model_pth = os.path.join(self.config["log_dir"] , f'model{name}.pth')
        path = path if path is not None else self.model_pth 

        # 第 0 次评估就可能保存 best。首帧的 ObsRMS 此时还没有经过 prepare_update。
        if self.rollout_model is not self.P_model:
            sync_rollout_buffers(self)
        P_model = copy.deepcopy(self.P_model).to('cpu')
        
        atomic_torch_save({
            **({'training_state': training_state} if training_state is not None else {}),
            **({'elapsed_seconds': self.elapsed_seconds} if hasattr(self, 'elapsed_seconds') else {}),
            'squash_gaussian_action': self.config.get('squash_gaussian_action', False),
            'iteration': iteration,  # 已完成的回合数，兼容已有 checkpoint
            'learn_iterations': self.learn_iterations,
            'training_env_steps': getattr(self, 'step', 0),
            'max_reward': self.max_reward,
            'P_state_dict': P_model.P.state_dict(),
            'V_state_dict': P_model.V.state_dict(),
            'optim_state_dict': self.optim.state_dict(),
            'cpu_rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            'numpy_rng_state': np.random.get_state(),
            **({'episode_state': episode_state} if episode_state is not None else {}),
            **({'visit_count': self.visit_count} if self.tricks.get('count_global') else {}),
        }, path)
        del P_model

    
    @torch.no_grad()
    def GAE(self, rewards, values, masks_1, masks_2, gamma, lam, last_value=None,
            MC=False, adv_norm=False):
        """计算 GAE 优势函数，参考 https://zhuanlan.zhihu.com/p/512327050 第 3.1 节。

        单环境输入形状为 [T]，向量环境为 [T, N]。仅沿时间轴倒推，各列是独立轨迹。
        masks_1（TD 残差）原本为 1 - terminated，控制是否使用下一状态的价值。
        masks_2（GAE 递推）为 1 - done，done = terminated or truncated，防止跨回合递推。
        真终止不补价值。纯时间截断的 γV(末状态) 已计入传入的 rewards，此时 masks_1
        也置零，避免把 reset 后的初始状态价值再算进去。详见 explore_env。
        本环境的截断来自 step 返回的 truncated。若外部数据只给回合边界、没有
        terminated 信息，调用方需要另行判断终止；未传入 masks_1 时按全 1 处理。
        批末未结束的环境用 last_value 补下一状态估值，不提供时按 0 处理。

        返回 advantages 更新 Actor，returns 更新 Critic。默认使用 TD(λ) 目标
        A + V，MC=True 时对学习奖励计算蒙特卡洛折扣回报。
        """
        if last_value is None:
            last_value = values.new_zeros(values.shape[1:])
        next_values = torch.cat((values[1:], last_value.reshape(1, *values.shape[1:])))
        # δ_t = r_t + γ V(s_{t+1}) mask_1 - V(s_t)
        deltas = rewards + gamma * next_values * masks_1 - values
        # A_t = δ_t + γ λ mask_2 A_{t+1}
        advantages = self.speed.discounted_sum(deltas, gamma * lam * masks_2)
        # 先计算 Monte Carlo 折扣回报或 TD(λ) 目标，再标准化策略使用的优势。
        returns = self.speed.discounted_sum(rewards, gamma * masks_2) if MC else advantages + values
        if adv_norm:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages, returns
    
    def action_log_prob(self, dist, actions):
        """每条样本一个联合 log_prob，输出 [batch, 1]，已经是联合分布时保留批次轴。"""
        if self.config['discrete']:
            actions = actions.reshape(-1).long()
        log_prob = dist.log_prob(actions)
        if log_prob.ndim == 1:
            return log_prob.unsqueeze(-1)
        return log_prob.flatten(1).sum(dim=-1, keepdim=True)

    def PPO_learn(self,batch,last_value=None):
        batch, last_value = prepare_update(self, batch, last_value)
        batch_states = batch['states'] # [batch, s_dim]
        batch_actions = batch['actions'] # [batch, a_dim] or [batch,1] for discrete
        rewards = batch['rewards']  # [batch, ]

        with torch.no_grad():
            value = self.value(batch_states).squeeze(-1)
            # 无动作掩码的 P4 在首次更新前整批算一次旧概率，各轮共用。输入沿用采样时
            # 的观测和变换前动作。权重不变、前向确定时数学等价，FP32 舍入可能略有差异。
            # Dropout 或对历史观测重新归一化会破坏这个条件。
            track = self.config.get('diagnostics') or self.tricks.get('adaptive_kl')
            # 斗地主已记录所选合法动作的概率。仅在计算完整 KL 时还需要旧分布。
            p_log_probs = batch.get('old_log_probs')
            old_dist = None
            if p_log_probs is None or track:
                old_dist = self.pi(batch_states, return_dist=True)
            if p_log_probs is None:
                p_log_probs = self.action_log_prob(old_dist, batch_actions)
            else:
                # 防止 [B] 与 [B, 1] 相减广播为 [B, B]，或将逐维概率误作联合概率。
                n = batch_actions.shape[0]
                if p_log_probs.shape not in ((n,), (n, 1)):
                    raise ValueError(f'old_log_probs 应为 [{n}, 1] 或 [{n}]，实际为 {tuple(p_log_probs.shape)}')
                p_log_probs = p_log_probs.detach().reshape(n, 1)
            if not torch.isfinite(p_log_probs).all():
                raise FloatingPointError('old_log_probs 中有非有限值')

        # 计算优势函数
        ## mask 处理
        # 如果batch 有masks_1 这个键
        
        mask_1 = batch['masks_1'] if 'masks_1' in batch else torch.ones_like(rewards) # 最好是使用mask_1 来处理 terminate
        mask_2 = batch['masks_2'] # [batch, ]

        # 多环境的 rewards 是 [T, N]。保留环境维度，GAE 只沿时间轴倒推。
        # GAE 内部用整批样本标准化优势，返回后再按与状态相同的顺序展平。
        advantages, returns = self.GAE(rewards, value.reshape_as(rewards), mask_1, mask_2,
                                       gamma=self.config['PPO']['gamma'], 
                                       lam=self.config['PPO']['lam'],
                                       last_value=last_value,
                                       adv_norm = self.config['PPO'].get('adv_norm', False))        
        advantages = advantages.reshape(-1,1)
        returns = returns.reshape(-1,1)
        

        ppo_mini_batch_size = self.config['PPO']['mini_batch_size']

        grad_norms = []
        for k in range(self.config['PPO']['K_epochs']):
            # 随机打乱数据顺序,
            new_index = torch.randperm(batch_states.shape[0])
            indexs = [new_index[i : i + ppo_mini_batch_size] for i in range(0, batch_states.shape[0], ppo_mini_batch_size)]
            for index in indexs:
                mini_batch_states = batch_states[index]
                mini_batch_actions = batch_actions[index]
                mini_log_probs = p_log_probs[index]   ### 
                mini_advantages = advantages[index]
                mini_returns = returns[index]

                # 计算新的log概率
                p_dist = self.pi(mini_batch_states, return_dist=True)
                new_log_probs = self.action_log_prob(p_dist, mini_batch_actions)

                # 计算比例
                ratio = torch.exp(new_log_probs - mini_log_probs)

                # 计算策略损失
                surr1 = ratio * mini_advantages
                eps = self.config['PPO']['clip_epsilon']
                surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * mini_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                # P4 的熵系数为 0，跳过这个小批的熵计算。诊断用的整批熵仍在 track_update 里计算。
                if self.config['PPO']['ent_weight'] != 0:
                    entropy = p_dist.entropy()
                    if entropy.ndim > 1:
                        entropy = entropy.flatten(1).sum(dim=-1)
                    policy_loss = policy_loss - self.config['PPO']['ent_weight'] * entropy.mean()

                # 计算价值损失
                value_pred = self.value(mini_batch_states) # [batch,1]
                value_loss = F.mse_loss(value_pred, mini_returns)

                value_loss = self.config['PPO']['value_loss_coef'] * value_loss

                loss = policy_loss + value_loss

                # 更新所有网络
                self.optim.zero_grad()
                loss.backward()
                norm_p = torch.nn.utils.clip_grad_norm_(self.P.parameters(), 0.5)
                norm_v = torch.nn.utils.clip_grad_norm_(self.V.parameters(), 0.5)
                if track:
                    grad_norms.append(torch.stack((norm_p, norm_v)))
                self.optim.step()

        self.learn_iterations += 1
        sync_rollout_model(self)
        if track:
            self.track_update(batch_states, batch_actions, old_dist, p_log_probs,
                              value, returns, torch.stack(grad_norms).mean(0))

    @torch.no_grad()
    def track_update(self, states, actions, old_dist, old_log_probs, values, returns, grad_norms):
        """用同一批旧状态比较更新前后的完整策略，不混用不同小批的权重。"""
        dist = self.pi(states, return_dist=True)
        if self.config['discrete']:
            # Categorical(logits=...) 的 .logits 已是各动作的 log π。
            # 直接算 KL(旧 || 新)，避免极小的新概率在 float32 下变成 0，被误判为无穷大。
            kl = (old_dist.probs * (old_dist.logits - dist.logits)).sum(dim=-1)
            log_probs = dist.log_prob(actions.view(-1).long())
            entropy = dist.entropy()
        else:
            kl = kl_divergence(old_dist, dist).sum(-1)  # 对角高斯先沿动作维求和，再对状态取均值
            log_probs = dist.log_prob(actions).sum(-1)
            entropy = dist.entropy().sum(-1)
            for i, std in enumerate(dist.scale[0]):
                self.writer.add_scalar(f'Policy/Std_{i}', std.item(), self.learn_iterations)
            near_bound = (actions.tanh().abs() > 0.95).float().mean()
            self.writer.add_scalar('Policy/NearBoundFraction', near_bound.item(), self.learn_iterations)

        mean_kl = kl.mean().item()
        if not np.isfinite(mean_kl):
            raise FloatingPointError('Non-finite policy KL')
        delta = log_probs - old_log_probs.flatten()
        clip = self.config['PPO']['clip_epsilon']
        diagnostics = {
            'Policy/KL_old_new': mean_kl,
            'Policy/ApproxKL': (delta.expm1() - delta).mean(),
            'Policy/ClipFraction': ((delta.exp() - 1).abs() > clip).float().mean(),
            'Policy/Entropy': entropy.mean(),
            'Gradient/Actor': grad_norms[0], 'Gradient/Critic': grad_norms[1],
            'LearningRate/Actor': self.optim.param_groups[0]['lr'],
        }
        target = returns.flatten()
        if target.var() > 1e-12:
            diagnostics['Value/ExplainedVariance'] = 1 - (target - values).var() / target.var()
        for name, metric in diagnostics.items():
            self.writer.add_scalar(name, float(metric), self.learn_iterations)

        # 只改下一次 Actor 学习率。Critic 仍使用 P4 的固定学习率。
        rule = self.tricks.get('adaptive_kl')
        if rule:
            actor = self.optim.param_groups[0]
            if mean_kl > 2 * rule['target']:
                actor['lr'] = max(rule['min_lr'], actor['lr'] / rule['factor'])
            elif 0 < mean_kl < rule['target'] / 2:
                actor['lr'] = min(rule['max_lr'], actor['lr'] * rule['factor'])

    
    def _init_logging(self ,resume: bool = False, start_iteration: int =0):
        '''
        resume: 是否是续训。如果是 True，则复用现有的 log_dir。
        '''
        if not resume:
            # 新训练：创建新目录
            current_time = time.strftime("%Y%m%d-%H%M%S")
            ## 当前文件地址的父文件夹
            current_dir = os.path.dirname(os.path.abspath(__file__))
            self.config["log_dir"] = os.path.abspath(os.path.join(
                current_dir, self.config["log_dir"], self.config['algo'], current_time))
        else:
            # 续训：log_dir 已经在 load_model 里被设置成了 checkpoint 所在的目录
            print(f"Resuming logging in existing directory: {self.config['log_dir']}")
        
        os.makedirs(self.config["log_dir"] , exist_ok=True)
        # 一个训练目录对应一个 run。每条曲线的横轴由 add_scalar 的 step 决定。
        if resume:
            by_iteration = self.config.get('num_iterations') is not None
            next_eval = start_iteration + 1 if self.eval_by_episode and not by_iteration else self.learn_iterations + 1
            if by_iteration and self.learn_iterations == 0:
                next_eval = 0  # train 将重新评估初始策略
            self.writer = resume_scalar_writer(self.config["log_dir"], start_iteration, next_eval,
                                               next_diagnostic=self.learn_iterations + 1)
        else:
            self.writer = SummaryWriter(log_dir=self.config["log_dir"])
        
        print("Logging to:", self.config["log_dir"])
        

        self.eval_history = []

        # 保存配置文件
        self.save_config()
    
    def save_config(self, path: str= None):
        path = path if path is not None else f"{self.config['log_dir']}/config.json"
        with open(path, 'w') as f:
            json.dump(self.config, f, indent=4)

    
    def env_action(self, raw_action):
        if not self.config['discrete'] and self.config.get('squash_gaussian_action', False):
            return raw_action.tanh()
        return raw_action

    def observation(self, state, *, update):
        if not self.tricks['obs_rms']:
            return state
        rms = self.rollout_model.P.obs_rms
        if update:
            if state.ndim == 1:
                rms.update(state)
            else:
                for sample in state:
                    rms.update(sample)
        return ((state - rms.mean) / rms.std()).clamp(-10, 10).float()

    @torch.no_grad()
    def explore_vec_env(self, env):
        """每个环境走 T 步，共用一个策略。批次结束保留每条轨迹的现场。"""
        policy = rollout_policy(self)
        n = self.num_envs
        length = self.horizon // n
        states = torch.empty((length, n, self.config['s_dim']), device=self.rollout_device)
        if self.config['discrete']:
            actions = torch.empty((length, n), dtype=torch.long, device=self.rollout_device)
        else:
            actions = torch.empty((length, n, self.config['a_dim']), device=self.rollout_device)
        rewards = torch.empty((length, n), device=self.rollout_device)
        masks = torch.ones_like(rewards)
        gamma = self.config['PPO']['gamma']
        with self.speed.inference(env):
            for t in range(length):
                states[t] = self.state
                actions[t] = policy.pi(self.state)
                # 连续动作只在执行时做 tanh，训练保留原始的高斯样本。
                next_state, reward, terminated, truncated, starts = env.step(self.env_action(actions[t]))
                self.step += n
                self.episode_reward += reward
                done = terminated | truncated
                rewards[t] = reward
                if self.tricks['reward_rms']:
                    self.discounted_reward.mul_(gamma).add_(reward)
                    for sample in self.discounted_reward:
                        self.rollout_model.V.reward_rms.update(sample)
                    rewards[t] = (reward / self.rollout_model.V.reward_rms.std()).clamp(-10, 10)
                    self.discounted_reward[done] = 0
                if self.tricks['count_beta']:
                    for i, obs in enumerate(next_state.cpu().numpy()):
                        rewards[t, i] += self.count_bonus(obs, self.lane_counts[i], done[i])

                self.state = self.observation(next_state, update=True)
                if done.any():
                    # 时间截断补入末状态价值，真正终止不补。两者都在此处切断 GAE。
                    timeout = truncated & ~terminated
                    if timeout.any():
                        rewards[t, timeout] += gamma * policy.value(self.state[timeout]).squeeze(-1)
                    masks[t, done] = 0
                    for i in np.flatnonzero(done):
                        total = self.episode_reward[i].item()
                        self.writer.add_scalar('Episode Reward', total, self.episode_num)
                        self.train_return.append(total)
                        self.episode_num += 1
                    self.episode_reward[done] = 0
                    self.state[done] = self.observation(starts, update=True)
        if torch.is_inference(self.state):
            self.state = self.state.clone()
        # 时间和环境两个轴按同一顺序展平，确保每个状态和动作始终配对。
        return dict(states=states.flatten(0, 1), actions=actions.flatten(0, 1),
                    rewards=rewards, masks_1=masks, masks_2=masks)

    def count_bonus(self, obs, counts, done):
        # N6 只使用可见网格和朝向。CountGlobal 跨环境、跨回合共用计数。
        persistent = self.tricks.get('count_global', False)
        key = np.packbits(obs.astype(np.uint8)).tobytes() if persistent else obs.tobytes()
        visits = counts.get(key, 0) + 1
        counts[key] = visits
        if done and not persistent:
            counts.clear()
        return self.tricks['count_beta'] / np.sqrt(visits)

    def explore_env(self, env_wrapper):
        policy = rollout_policy(self)
        if self.num_envs > 1:
            return self.explore_vec_env(env_wrapper)
        with self.speed.inference(env_wrapper):
            # 截断补偿已计入学习奖励，两个 mask 都要在回合结束时断开。
            keep = torch.ones((), device=self.rollout_device)
            stop = torch.zeros_like(keep)
            # 采满一批或完成指定回合数。离散索引由 wrapper 转成整数，连续动作由 wrapper 缩放。
            while len(self.memory) < self.horizon:
                self.step += 1
                state = torch.as_tensor(self.state, dtype=torch.float32)
                action = policy.pi(state.unsqueeze(0)).reshape(-1)
                # Buffer 保留原始高斯样本用于新旧策略的 log_prob，仅在执行时做 tanh 和环境动作缩放。
                next_state, reward, done, info = env_wrapper.step(self.state, self.env_action(action))
                learn_reward = reward
                if self.tricks['reward_rms']:
                    self.discounted_reward = self.config['PPO']['gamma'] * self.discounted_reward + reward
                    self.rollout_model.V.reward_rms.update(self.discounted_reward)
                    learn_reward = (reward / self.rollout_model.V.reward_rms.std()).clamp(-10, 10).float()
                    if done:
                        self.discounted_reward = 0.0
                if self.tricks['count_beta']:
                    learn_reward = learn_reward + self.count_bonus(next_state.cpu().numpy(), self.visit_count, done)
                next_state = self.observation(next_state, update=True)
                if done and not info['terminate']:
                    # 纯时间截断本应 mask_1=1、mask_2=0，仍需用 reset 前的末状态估值。
                    # Buffer 不存 next_state，values[t+1] 可能已是新回合的起点。
                    # 先令 learn_reward = r_t + γ V(s_{t+1})，替代这一步由 mask_1
                    # 控制的估值项，再将 mask_1 置零。因此两个 mask 入库时相同。
                    # 真实回合得分仍累加原始 reward。
                    # PPO_file/PPO.py 存储真实 s_，可直接计算 V(s_)。这里省去每步的 s_，
                    # 因此在归一化和探索奖励处理后，仅在纯截断时补入末状态价值。
                    learn_reward = learn_reward + self.config['PPO']['gamma'] * policy.value(next_state).squeeze(-1)
                mask = stop if done else keep
                # 两个 mask 都等于 1 - done，GAE 不跨回合递推。
                self.memory.push(state, action, learn_reward, mask, mask)
                self.state = next_state
                self.episode_reward += reward

                if done:
                    self.writer.add_scalar('Episode Reward', self.episode_reward, self.episode_num)
                    self.train_return.append(self.episode_reward)
                    self.episode_num += 1
                    target = f"/{self.max_episodes}" if self.max_episodes is not None else ""
                    print(f"Episode {self.episode_num}{target}, Reward: {self.episode_reward}")
                    if self.max_episodes is not None and self.episode_num >= self.max_episodes:
                        return None
                    # episode 结束时重置，起点只更新一次观测统计量。
                    self.state = self.observation(env_wrapper.reset(), update=True)
                    self.episode_reward = 0.0

        # 离开 inference_mode 后组装普通张量，供末状态估值及反向传播使用。
        if isinstance(self.state, torch.Tensor) and torch.is_inference(self.state):
            self.state = self.state.clone()
        return pack_rollout(self.memory, self.rollout_device)

    def rollout_state(self):
        """只在一批数据已更新且缓冲区已清空时保存，恢复后直接采下一步。"""
        return dict(env=env_checkpoint.get_state(self.train_env), state=self.state,
                    episode_num=self.episode_num, episode_reward=self.episode_reward,
                    train_return=[float(x) for x in self.train_return],
                    discounted_reward=self.discounted_reward, visit_count=self.visit_count,
                    lane_counts=getattr(self, 'lane_counts', None))

    def restore_rollout(self, saved):
        env_checkpoint.set_state(self.train_env, saved['env'])
        self.state = saved['state'].to(self.rollout_device)
        self.episode_num = saved['episode_num']
        self.episode_reward = saved['episode_reward']
        if torch.is_tensor(self.episode_reward):
            self.episode_reward = self.episode_reward.to(self.rollout_device)
        self.train_return = saved['train_return']
        self.discounted_reward = saved['discounted_reward']
        if torch.is_tensor(self.discounted_reward):
            self.discounted_reward = self.discounted_reward.to(self.rollout_device)
        self.visit_count = saved['visit_count']
        if self.num_envs > 1:
            self.lane_counts = saved['lane_counts']

    def save_latest(self):
        self.writer.flush()
        progress = dict(config=self.config, rollout=self.rollout_state(),
                        evaluation=env_checkpoint.get_state(self.eval_env),
                        eval_history=self.eval_history, python_rng=random.getstate(),
                        elapsed_seconds=self.elapsed_seconds)
        self.save_model(name='latest', iteration=self.episode_num, training_state=progress)

    def train_init(self, env_wrapper, num_episodes, model_path: str = None):
        """训练前的初始化工作"""
        self.visit_count = {}
        self._resume = None
        if model_path is not None:
            if not os.path.isfile(model_path):
                raise FileNotFoundError(model_path)
            start_iter = self.load_model(model_path, resume_training=True)
            resume = True
        else:
            resume = False
            start_iter = 0
            self.learn_iterations = 0
            self.step = 0
            self.max_reward = -float('inf')

        self._init_logging(resume=resume, start_iteration=start_iter)

        self.horizon = self.config['PPO']['horizon']
        self.max_episodes = num_episodes
        self.eval_interval = (self.config['iteration_eval']['interval'] if num_episodes is None
                              else self.config['PPO']['eval_interval'])

        self.episode_num = start_iter
        self.episode_reward = 0.0
        self.train_return = []
        
        self.discounted_reward = 0.0
        if self.num_envs > 1:
            self.episode_reward = torch.zeros(self.num_envs, device=self.rollout_device)
            self.discounted_reward = torch.zeros_like(self.episode_reward)
            self.lane_counts = [self.visit_count if self.tricks.get('count_global') else {}
                                for _ in range(self.num_envs)]
        if self._resume is not None:
            # 恢复已处理过的观测，不能再 reset，也不能让 ObsRMS 多统计一次。
            self.restore_rollout(self._resume['rollout'])
        else:
            self.state = self.observation(env_wrapper.reset(), update=True)
        # 普通版保留两个独立字段。CPU 加速版复用已做截断补偿的同一份掩码。
        if self.speed is not None and self.speed.enabled:
            self.memory = SingleMaskMemory()
        else:
            self.memory = Memory(fields=('state', 'action', 'reward', 'mask_1', 'mask_2'))

    def eval_and_save(self, env_wrapper):
        """每完成 eval_interval 次 PPO_learn 评估一次，横轴为学习迭代次数。"""
        if self.eval_interval > 0 and self.learn_iterations % self.eval_interval == 0:
            avg_reward = self.evaluate(env_wrapper, self.config['PPO']['eval_episodes'])
            self.writer.add_scalar('Eval/Average Return', avg_reward, self.learn_iterations)
            self.eval_history.append((self.learn_iterations, avg_reward))
            if avg_reward > self.max_reward:
                self.max_reward = avg_reward
                self.save_model(name='best', iteration=self.episode_num)
                self.writer.add_scalar('Eval/Best Return', self.max_reward, self.learn_iterations)
                print(f"New best model saved with average return: {self.max_reward}")

    def evaluate_checkpoint(self, make_eval_env):
        """独立固定场景复评，保留在线环境和训练随机数状态。"""
        step = self.learn_iterations
        self.save_model(name=f'update_{step}', iteration=self.episode_num)
        seeds = self.config['final_eval_seeds']
        numpy_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                scores = evaluate_fixed_seeds(self, self.config, seeds, make_eval_env=make_eval_env)
        finally:
            np.random.set_state(numpy_state)
        row = dict(iterations=step, eval_seeds=seeds, fixed_seed_returns=scores,
                   fixed_seed_mean=float(np.mean(scores)))
        path = Path(self.config['log_dir']) / f'eval_{step}.json'
        path.write_text(json.dumps(row, allow_nan=False), encoding='utf-8')
        self.writer.add_scalar('Eval/FixedSeedMean', row['fixed_seed_mean'], step)

    def train_post(self, env_wrapper):
        """训练结束后的收尾工作"""
        self.save_model(name='final', iteration=self.episode_num)
        for_best_model_eval = self.eval_interval > 0 and os.path.isfile(
            os.path.join(self.config['log_dir'], 'model_best.pth'))
        self.evaluate(env_wrapper, 10, for_best_model_eval=for_best_model_eval,for_eval_data=self.config['collect_eval_data'])

    
    def train(self, env_wrapper, num_episodes=None, model_path: str = None, *, num_iterations=None,
              eval_env_wrapper=None, make_eval_env=None, episode_checkpoint=None):
        """二选一：训练到指定回合数，或训练到累计完成 N 次 PPO_learn。"""
        if (num_episodes is None) == (num_iterations is None):
            raise ValueError("Specify exactly one of num_episodes and num_iterations")
        if num_iterations is not None and (type(num_iterations) is not int or num_iterations < 1):
            raise ValueError("num_iterations must be a positive integer")
        self.config.update(num_episodes=num_episodes, num_iterations=num_iterations)
        if self.num_envs > 1 and (num_iterations is None or episode_checkpoint is not None):
            raise ValueError('VecEnv uses iteration budgets without single-environment episode checkpoints')
        if self.tricks['linear_lr'] and num_iterations is None:
            raise ValueError("LinearLR requires num_iterations")
        self.train_env = env_wrapper

        interval = 0 if episode_checkpoint is not None else checkpoint_interval(self.config)
        path = self.config.get('checkpoint', {}).get('resume_path')
        if path and model_path is not None and os.path.abspath(path) != os.path.abspath(model_path):
            raise ValueError('model_path 与 checkpoint.resume_path 指向不同文件')
        if interval:
            env_checkpoint.track_env(self.train_env)
        self.train_init(self.train_env, num_episodes, path or model_path)
        use_lr_decay = self.config['algo'].upper() in ('PPO_LR_DECAY', 'TRGPPO_LR_DECAY')

        with closing(self.writer), online_eval_env(self.config, eval_env_wrapper, make_eval_env) as self.eval_env:
            if interval or self._resume is not None:
                env_checkpoint.track_env(self.eval_env)
            elapsed = 0.0
            if self._resume is not None:
                env_checkpoint.set_state(self.eval_env, self._resume['evaluation'])
                self.eval_history = self._resume['eval_history']
                random.setstate(self._resume['python_rng'])
                elapsed = self._resume['elapsed_seconds']
                self._resume = None
            started = time.monotonic()
            if episode_checkpoint is not None:
                episode_checkpoint.restore(self)
            if num_iterations is not None and self.learn_iterations == 0:
                self.eval_and_save(self.eval_env)  # 第 0 次是更新前的基线
            while num_iterations is None or self.learn_iterations < num_iterations:
                if num_episodes is not None and self.episode_num >= num_episodes:
                    break
                if use_lr_decay:
                    lr = reference_learning_rate(self.step, **self.config['PPO']['reference_lr_decay'])
                    for group in self.optim.param_groups:  # Actor 和 Critic 使用同一学习率
                        group['lr'] = lr
                if self.tricks['linear_lr']:
                    factor = 1 - self.learn_iterations / num_iterations
                    for group, key in zip(self.optim.param_groups, ('p_lr', 'v_lr')):
                        group['lr'] = self.config['PPO'][key] * factor
                batch = self.explore_env(self.train_env)
                if batch is None:
                    break

                with torch.no_grad():
                    # 只到采样段末时，按各环境自己的下一状态补值，无须 reset。
                    last_value = self.rollout_model.value(self.state).squeeze(-1) if self.num_envs > 1 else self.rollout_model.value(self.state.unsqueeze(0)).squeeze()
                self.PPO_learn(batch, last_value)
                if use_lr_decay:
                    self.writer.add_scalar('LearningRate/ActorAndCritic', lr, self.learn_iterations)
                self.eval_and_save(self.eval_env)
                self.memory.clear()
                if self.num_envs > 1 and (self.learn_iterations <= 3 or self.learn_iterations % 10 == 0):
                    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} updates={self.learn_iterations}/{num_iterations} "
                          f"steps={self.step} episodes={self.episode_num}", flush=True)
                if self.learn_iterations == self.config.get('checkpoint_eval'):
                    self.evaluate_checkpoint(make_eval_env)
                # 本批已经完成评估并清空缓冲区，Seaquest 可在此处保存游戏现场。
                if episode_checkpoint is not None:
                    episode_checkpoint.after_update(self)

                if interval and (self.learn_iterations in (1, num_iterations) or self.learn_iterations % interval == 0):
                    self.elapsed_seconds = elapsed + time.monotonic() - started
                    self.save_latest()

            if interval:
                self.elapsed_seconds = elapsed + time.monotonic() - started
            self.train_post(self.eval_env)
        if (num_iterations is not None and self.eval_interval == 1 and
                self.config['PPO']['eval_episodes'] == 1 and self.config.get('final_eval_seeds')):
            from ppo_report import write_run_report
            write_run_report(self.config['log_dir'], type(self), make_eval_env=make_eval_env)
                
    
    def evaluate(self, env_wrapper, num_episodes: int,for_best_model_eval=False,best_model_path=None,for_eval_data=False) -> float:
        policy = rollout_policy(self)
        if for_best_model_eval:
            best_model_path = best_model_path if best_model_path is not None else os.path.join(self.config["log_dir"] , 'model_best.pth')
            self.load_model(best_model_path)
        
        if for_eval_data:
            states = []
            actions = []
        
        total_reward = []
        total_step = []
        with self.speed.inference(env_wrapper):
            for episode in range(num_episodes):
                state = env_wrapper.reset()
                done = False
                episode_reward = 0.0
                episode_steps = 0

                while not done:

                    state_tensor = self.observation(state, update=False).unsqueeze(0)
                    action = self.env_action(policy.pi(state_tensor,return_mean=True).squeeze(0).detach())
                    if for_eval_data:
                        states.append(state.cpu().numpy())
                        actions.append(action.cpu().numpy())
                    next_state, reward, done, info = env_wrapper.step(state, action)
                    episode_reward += reward
                    episode_steps += 1
                    state = next_state


                total_reward.append(episode_reward.cpu().numpy())
                total_step.append(episode_steps)
        #avg_reward_step = [reward/step for reward, step in zip(total_reward, total_step)]

        if for_eval_data:
            np.savez(os.path.join(self.config["log_dir"] , 'eval_data.npz'), states=np.array(states), actions=np.array(actions),index = np.array(total_step))

        if for_best_model_eval:
            episode_avg_rewards = sum(total_reward) / num_episodes
            np.savez(os.path.join(self.config["log_dir"] , 'eval_rewards.npz'), episode_rewards=total_reward, episode_avg_rewards=episode_avg_rewards)
            return episode_avg_rewards , total_reward  

        return np.mean(total_reward)
    
if __name__ == "__main__":

    '''
    直接专用终端运行
    FreeRL> python PPO_reconstruct_file/experience/trick/PPO2.py
    '''
    config = copy.deepcopy(PPO_COBFIG)
    config['num_envs'] = config.get('tricks', {}).get('num_envs', 1)
    torch.set_num_threads(config['cpu_threads'])

    with training_env(config) as env_wrapper:
        ppo = PPO(config)
        ppo.train(env_wrapper, num_iterations=TRAIN_ITERATIONS[config['id']])
        if config['use_speed']:
            print('采样优化', ppo.speed.last_rollout_optimizations)

        # ppo.evaluate(env_wrapper, num_episodes=10, for_best_model_eval=True, best_model_path='logs/Pendulum-v1/GAIL/20251218-111642/model_best.pth')
        ###

"""普通 PPO 和 Trick PPO 共用的 CPU 加速组件。采样、更新和分布的定义在各自的 PPO2.py。

从 PPO_reconstruct_file 运行 python experience/speed/adaptive_ppo.py --env Pendulum-v1
加 --baseline 关闭优化，输出在 logs/speed/ 下。
"""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import random
import sys
import warnings

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

import config  # 在命令行直接运行时，也在导入 PyTorch 前设置 OpenMP 等待策略。
from PPO2_utils import Memory, NormedLinear, VectorEnv, gymEnvWrapper
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical, Normal


def make_backbone(backbone):
    """只展开已知层。保存参数引用，不复制权重，不跳过自定义模块、钩子或随机层。"""
    if type(backbone) is not nn.Sequential or not len(backbone):
        return None
    for module in backbone.modules():
        if ('forward' in vars(module) or module._forward_hooks or module._forward_pre_hooks
                or module._backward_hooks):
            return None
    layers = []
    for layer in backbone:
        norm = activate = None
        if type(layer) is NormedLinear:
            if layer.dropout is not None or type(layer.ln) not in (nn.Identity, nn.LayerNorm):
                return None
            if type(layer.ln) is nn.LayerNorm:
                norm = layer.ln
            activate = {nn.ReLU: torch.relu_, nn.Tanh: torch.tanh_}.get(type(layer.act))
            if activate is None:
                return None
        elif type(layer) is not nn.Linear:
            return None
        layers.append((layer.weight, layer.bias, norm, activate))

    def forward(x):
        for weight, bias, norm, activate in layers:
            x = F.linear(x, weight, bias)
            if norm is not None:
                x = norm(x)
            if activate is not None:
                activate(x)  # 仅修改这一层新产生的临时结果
        return x

    return forward


def sample_discrete(logits):
    # 和 Categorical 一样先归一化 logits，再转概率。multinomial 会检查非法概率。
    probs = (logits - logits.logsumexp(-1, keepdim=True)).softmax(-1)
    return torch.multinomial(probs, 1, replacement=True).squeeze(-1)


def sample_continuous(mean, std):
    if not torch.isfinite(mean).all() or not (std > 0).all():
        raise ValueError('高斯参数无效')
    return torch.normal(mean, std)


def make_action(space, vector=False):
    if type(space) is gym.spaces.Discrete:
        if vector:
            return lambda action: action.numpy()
        return lambda action: int(action.item())
    if type(space) is not gym.spaces.Box or len(space.shape) != 1 or space.dtype != np.float32:
        return None
    low, high = space.low, space.high
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        return None
    # 保留原始裁剪语义，兼容没有 tanh 的策略。不要原地修改将写入 buffer 的动作。
    if np.all(low == -1) and np.all(high == 1):
        return lambda action: action.clamp(-1, 1).numpy()
    span, center = high - low, (high + low) / 2
    return lambda action: action.clamp(-1, 1).numpy() * span / 2 + center


@contextmanager
def isolated_checks():
    """试算不消耗正式采样的随机序列，也不 reset 或 step 真实环境。"""
    numpy_rng, python_rng = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.default_generator.manual_seed(123)
            yield
    finally:
        np.random.set_state(numpy_rng)
        random.setstate(python_rng)


def validate_backbone(actor, candidate, size, num_envs):
    # 自定义 forward 可能维护外部状态。此时只碰已识别的主干，外层每步照常调用。
    check_actor = ('forward' not in vars(actor) and not actor._forward_hooks
                   and not actor._forward_pre_hooks and '_std' not in vars(actor))
    reference = deepcopy(actor if check_actor else actor.backbone)
    if check_actor:
        optimized = deepcopy(reference)
        optimized.rollout_backbone = candidate
    else:
        optimized = candidate
    states = [torch.zeros(1, size), torch.ones(1, size), -torch.ones(1, size),
              torch.linspace(-2., 2., size).reshape(1, -1), torch.randn(1, size)]
    if num_envs > 1:
        states.append(torch.randn(num_envs, size))
    for state in states:
        # 连续 Actor 比较 (mean, std)，离散 Actor 比较 logits。
        torch.testing.assert_close(optimized(state), reference(state), rtol=0, atol=0)


def validate_sampler(discrete, size, sample, batch_size):
    for scale in (0., 0.25, 3., 10.):
        params = torch.randn(batch_size, size) * scale
        if discrete:
            args = (params,)
            dist = Categorical(logits=params)
        else:
            args = (params, torch.linspace(0.25, 1.5, size).repeat(batch_size, 1))
            dist = Normal(*args)
        before = torch.get_rng_state()
        expected = dist.sample()
        after = torch.get_rng_state()
        torch.set_rng_state(before)
        actual = sample(*args)
        torch.testing.assert_close(torch.get_rng_state(), after, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(dist.log_prob(actual), dist.log_prob(expected), rtol=0, atol=0)


def validate_action(wrapper, convert):
    space = wrapper.actions if isinstance(wrapper, VectorEnv) else wrapper.env.action_space
    if type(space) is gym.spaces.Discrete:
        actions = [torch.tensor([int(space.start) + i]) for i in range(min(space.n, 16))]
    else:
        actions = [torch.full(space.shape, x) for x in (-1.5, -1., -0.25, 0., 0.25, 1., 1.5)]
        actions.append(torch.randn(*space.shape))
    if isinstance(wrapper, VectorEnv):
        actions = [torch.stack([actions[(i + j) % len(actions)] for j in range(wrapper.num_envs)])
                   for i in range(len(actions))]
        if type(space) is gym.spaces.Discrete:
            actions = [a.squeeze(-1) for a in actions]
    for action in actions:
        original = action.clone()
        expected = wrapper.to_env_action(action)
        actual = convert(action)
        np.testing.assert_array_equal(expected, actual, strict=True)
        torch.testing.assert_close(original, action, rtol=0, atol=0)


def checked(name, candidate, validate):
    if candidate is None:
        return None
    try:
        with isolated_checks():
            validate(candidate)
    except (AssertionError, ValueError, RuntimeError, TypeError) as exc:
        warnings.warn(f'{name} 自动优化校验失败，使用原实现。{exc}', RuntimeWarning, stacklevel=2)
        return None
    return candidate


class SingleMaskMemory(Memory):
    """只用于已把时间截断的末状态估值计入奖励的采样器。"""

    def __init__(self):
        super().__init__(fields=('state', 'action', 'reward', 'mask'))

    def push(self, state, action, reward, mask_1, mask_2):
        # 采样端明确传入同一个 mask 才能合并。不能静默丢掉两个含义不同的掩码。
        if mask_1 is not mask_2:
            raise ValueError('单掩码加速要求截断补偿已完成，并传入同一个 GAE 掩码')
        self.memory.append(self.Trajectory(state, action, reward, mask_1))


def pack_rollout(memory, device):
    """按原接口返回两个只读的 GAE 输入。单掩码模式只 stack 一次，共用底层存储。"""
    mem = memory.sample()
    if isinstance(memory, SingleMaskMemory):
        masks_1 = masks_2 = torch.stack(mem.mask).to(device)
    else:
        masks_1 = torch.stack(mem.mask_1).to(device)
        masks_2 = torch.stack(mem.mask_2).to(device)
    return dict(states=torch.stack(mem.state).to(device),
                actions=torch.stack(mem.action).to(device),
                rewards=torch.stack(mem.reward).to(device),
                masks_1=masks_1, masks_2=masks_2)


class PPOAcceleration:
    """只负责执行优化。由各个 PPO 在网络和优化器初始化完成后创建，不继承训练类。"""

    def __init__(self, agent, config):
        self.agent = agent
        self.config = config
        # 老实验的 config.json 没有 use_speed，按未启用加速处理。
        self.enabled = config.get('use_speed', False) and agent.rollout_device.type == 'cpu'
        self.configure_optimizer()
        self._model_key = self._backbone = None
        self._converters = {}  # 训练与评估的动作形状可能不同，分开校验并缓存。
        self._sample_key = self._sample = None
        self.optimizations = {}
        self.last_rollout_optimizations = {}

    def configure_optimizer(self):
        """加载断点后也按当前开关选择 Adam 实现，保留学习率、eps 和历史动量。"""
        optim = self.agent.optim
        if type(optim) is torch.optim.Adam:
            for group in optim.param_groups:
                if 'fused' in group and not group.get('foreach'):
                    group['fused'] = True if self.enabled and self.agent.device.type == 'cpu' else None

    def discounted_sum(self, terms, discounts):
        """逆序累积 y[t] = terms[t] + discounts[t] * y[t+1]，不改输入。"""
        result = terms.clone()
        data = result
        if (self.enabled and result.device.type == 'cpu' and result.ndim in (1, 2)
                and result.dtype == discounts.dtype == torch.float32):
            # NumPy 和 CPU Tensor 共享内存，同一个递推循环省去逐标量的 PyTorch 调用。
            data, discounts = result.numpy(), discounts.numpy()
        for t in range(len(data) - 2, -1, -1):
            data[t] += discounts[t] * data[t + 1]
        return result

    def _prepare_model(self):
        actor = self.agent.rollout_model.P
        backbone = getattr(actor, 'backbone', None)
        # 优化器原位更新参数无需重建。换层、换参数对象、注册钩子则重新判断。
        modules = tuple((id(m), id(vars(m).get('forward')), bool(m._forward_hooks),
                         bool(m._forward_pre_hooks), bool(m._backward_hooks)) for m in actor.modules())
        n = self.config.get('num_envs', 1)
        key = (id(self.agent.rollout_model), self.config['s_dim'], n, modules,
               tuple(id(p) for p in actor.parameters()))
        if key == self._model_key:
            return
        # 仅有显式接口的 MLP 可以替换主干。SeaquestCNN 必须保留完整的卷积编码器。
        candidate = make_backbone(backbone) if hasattr(actor, 'rollout_backbone') else None
        self._backbone = checked('网络主干', candidate, lambda fn:
                                 validate_backbone(actor, fn, self.config['s_dim'], n))
        self._model_key = key

    def _sample_action(self, dist_type, params):
        """只接受 PPO2 明确指定的原生分布和已验证的参数形式，其他一律由原分布抽样。"""
        if dist_type is Categorical and params.keys() == {'logits'}:
            args = (params['logits'],)
            candidate = sample_discrete
        elif dist_type is Normal and params.keys() == {'loc', 'scale'}:
            args = (params['loc'], params['scale'])
            candidate = sample_continuous
        else:
            self.optimizations['sample'] = False
            return NotImplemented
        n = self.config.get('num_envs', 1)
        if any(not torch.is_tensor(x) or x.device.type != 'cpu'
               or x.dtype != torch.float32 or x.shape != (n, self.config['a_dim'])
               for x in args):
            self.optimizations['sample'] = False
            return NotImplemented
        key = (dist_type, self.config['a_dim'], n)
        if key != self._sample_key:
            self._sample = checked('动作采样', candidate, lambda fn:
                                   validate_sampler(dist_type is Categorical, key[1], fn, n))
            self._sample_key = key
        self.optimizations['sample'] = self._sample is not None
        return self._sample(*args) if self._sample is not None else NotImplemented

    def _prepare_action(self, wrapper):
        vector = isinstance(wrapper, VectorEnv)
        base = VectorEnv if vector else gymEnvWrapper
        # 子类可以额外记录游戏现场，但不能绕过子类自定义的动作转换。
        if (not isinstance(wrapper, base) or 'to_env_action' in vars(wrapper)
                or type(wrapper).to_env_action is not base.to_env_action):
            return None
        space = wrapper.actions if vector else wrapper.env.action_space
        n = wrapper.num_envs if vector else 1
        if type(space) is gym.spaces.Discrete and self.config['discrete']:
            key = ('discrete', n, space.n, space.start)
        elif type(space) is gym.spaces.Box and not self.config['discrete']:
            key = ('box', n, space.shape, space.dtype, space.low.tobytes(), space.high.tobytes())
        else:
            return None
        if key not in self._converters:
            self._converters[key] = checked('环境动作', make_action(space, vector),
                                            lambda fn: validate_action(wrapper, fn))
        return self._converters[key]

    @contextmanager
    def inference(self, env_wrapper=None):
        if not self.enabled or torch.get_default_dtype() != torch.float32:
            with torch.no_grad():
                yield
            return
        with torch.inference_mode():
            actor, policy = self.agent.rollout_model.P, self.agent.rollout_model
            self._prepare_model()
            convert = self._prepare_action(env_wrapper)
            self.optimizations.update(backbone=self._backbone is not None, env_action=convert is not None)
            sampler = self._sample_action if hasattr(policy, 'rollout_sampler') else None
            # 绑定仅在本段推理内有效。更新、保存和异常退出后恢复原调用。
            bindings = [(actor, 'rollout_backbone', self._backbone),
                        (actor, 'rollout_std_cache', {} if hasattr(actor, 'rollout_std_cache') else None),
                        (policy, 'rollout_sampler', sampler),
                        (env_wrapper, 'rollout_action', convert)]
            restore = []
            try:
                for obj, attr, fn in bindings:
                    if fn is not None:
                        restore.append((obj, attr, getattr(obj, attr)))
                        setattr(obj, attr, fn)
                yield
                if env_wrapper is not None and env_wrapper is getattr(self.agent, 'train_env', None):
                    self.last_rollout_optimizations = self.optimizations.copy()
            finally:
                for obj, attr, previous in reversed(restore):
                    setattr(obj, attr, previous)


def main():
    from train_ppo_trpo import run_single_ppo
    run_single_ppo(__doc__, speed_logs=True)


if __name__ == '__main__':
    main()

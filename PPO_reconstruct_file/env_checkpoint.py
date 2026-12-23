"""Gymnasium 环境现场。只保存模拟器、封装器及其随机状态，不依赖 PPO 或 Torch。

在一次性设种后、第一次正式 reset 前开始记录。恢复时用相同工厂和种子建新环境。
仅反序列化自己生成的可信断点。重放使用已经交给环境的动作，不调用策略。
"""
from copy import deepcopy
import pickle

import gymnasium as gym
import numpy as np


WALKER = 'BipedalWalker-v3'
LANDER = 'LunarLander-v3'
HUMANOID = 'Humanoid-v5'
SEA = 'ALE/Seaquest-v5'


class EnvCheckpoint(gym.Wrapper):
    """每个环境一份记录。AsyncVectorEnv 的每个子进程也使用这个封装。"""

    def __init__(self, env):
        super().__init__(env)
        self.task = env.spec.id if env.spec else type(env.unwrapped).__name__
        self.recording = False
        self.pending_state = None

    def start_capture(self):
        # 向量环境的 seed_once() 已完成，不把播种用的 reset 再重放一次。
        self.recording = True
        self.actions = bytearray()
        self.resets = []
        self.start = None
        self.last = None

    def reset(self, *, seed=None, options=None):
        if self.recording and self.task in (WALKER, LANDER):
            if self.task == LANDER:
                self.actions.clear()
                self.resets.clear()
            if not self.resets:
                self.start = deepcopy(self.np_random.bit_generator.state)
            self.resets.append((len(self.actions), seed, options))
        obs, info = self.env.reset(seed=seed, options=options)
        if self.recording and self.task == SEA:
            # ALE 的模拟器状态之外，FrameStackObservation 还维护了最近四帧。
            self.start = (self.unwrapped.clone_state(include_rng=True),
                          deepcopy(self.np_random.bit_generator.state),
                          list(self.env.env.obs_queue))
            self.actions.clear()
        self.last = obs
        return obs, info

    def step(self, action):
        result = self.env.step(action)
        if self.recording:
            if self.task == WALKER:
                # Box2D 跨回合复用 world。连续存放 float32，避免为每一步保留 Python 对象。
                self.actions.extend(np.asarray(action, dtype=np.float32).tobytes())
            elif self.task in (LANDER, SEA):
                self.actions.append(int(action))
        self.last = result[0]
        return result

    def get_state(self):
        env = self.unwrapped
        state = dict(task=self.task, gym=gym.__version__, limit=self.spec.max_episode_steps if self.spec else None,
                     rng=deepcopy(self.np_random.bit_generator.state), last=self.last)
        if self.task in (WALKER, LANDER, SEA):
            state.update(start=self.start, resets=list(self.resets), actions=bytes(self.actions))
        elif self.task == HUMANOID:
            import mujoco
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            physics = np.empty(mujoco.mj_stateSize(env.model, spec))
            mujoco.mj_getState(env.model, env.data, physics, spec)
            # 下一步奖励用 step 前后的质心差。只保存 qpos、qvel 会使首步奖励出错。
            state.update(physics=physics, xipos=env.data.xipos.copy(), elapsed=self.env._elapsed_steps)
        elif self.task in ('CartPole-v1', 'Pendulum-v1'):
            state.update(physical=deepcopy(env.state), elapsed=self.env._elapsed_steps,
                         extra=env.steps_beyond_terminated if self.task == 'CartPole-v1' else env.last_u)
        elif self.task.startswith('MiniGrid-'):
            state['grid'] = pickle.dumps(self.env, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            raise ValueError(f'{self.task} 暂无精确恢复实现，可关闭 checkpoint.enabled')
        return state

    def _replay(self, state):
        self.start = state['start']
        self.actions = bytearray(state['actions'])
        self.resets = list(state['resets'])
        if self.start is None:  # 例如未启用在线评估
            return
        if self.task == SEA:
            simulator, rng, frames = self.start
            self.unwrapped.restore_state(simulator)
            self.np_random.bit_generator.state = rng
            queue = self.env.env.obs_queue
            queue.clear()
            queue.extend(frames)
            obs = np.stack(frames).reshape(-1)
            for action in self.actions:
                obs = self.env.step(action)[0]
        else:
            self.np_random.bit_generator.state = self.start
            ends = [entry[0] for entry in self.resets[1:]] + [len(self.actions)]
            for (offset, seed, options), end in zip(self.resets, ends, strict=True):
                obs, _ = self.env.reset(seed=seed, options=options)
                segment = memoryview(state['actions'])[offset:end]
                if self.task == WALKER:
                    segment = np.frombuffer(segment, dtype=np.float32).reshape(-1, 4)
                for action in segment:
                    obs = self.env.step(action)[0]
        if not np.array_equal(obs, state['last']) or self.np_random.bit_generator.state != state['rng']:
            raise RuntimeError(f'{self.task} 重放结果与断点不一致，已停止恢复')

    def set_state(self, state):
        limit = self.spec.max_episode_steps if self.spec else None
        if (state['task'], state['gym'], state['limit']) != (self.task, gym.__version__, limit):
            raise ValueError('环境 ID、Gymnasium 版本或时间上限与断点不一致')
        env = self.unwrapped
        if self.task in (WALKER, LANDER, SEA):
            self._replay(state)
        elif self.task == HUMANOID:
            import mujoco
            mujoco.mj_setState(env.model, env.data, state['physics'], mujoco.mjtState.mjSTATE_INTEGRATION)
            env.data.xipos[:] = state['xipos']
            self.env._elapsed_steps = state['elapsed']
        elif self.task in ('CartPole-v1', 'Pendulum-v1'):
            env.state = state['physical']
            if self.task == 'CartPole-v1':
                env.steps_beyond_terminated = state['extra']
            else:
                env.last_u = state['extra']
            self.env._elapsed_steps = state['elapsed']
        elif self.task.startswith('MiniGrid-'):
            restored = pickle.loads(state['grid'])
            self.env.close()
            self.env = restored
        else:
            raise ValueError(f'无法恢复 {self.task}')
        self.np_random.bit_generator.state = state['rng']
        self.last = state['last']
        self.recording = True

    def restore_pending(self):
        # set_attr 逐进程分发状态，call 只传命令，不向每个 worker 广播所有轨迹。
        self.set_state(self.pending_state)
        self.pending_state = None


def make_checkpoint_env(factory):
    return EnvCheckpoint(factory())


def track_env(wrapper):
    """wrapper 是项目已有的单环境或向量环境封装。"""
    if isinstance(wrapper.env, gym.vector.VectorEnv):
        wrapper.env.call('start_capture')
    else:
        if not isinstance(wrapper.env, EnvCheckpoint):
            wrapper.env = EnvCheckpoint(wrapper.env)
        wrapper.env.start_capture()


def get_state(wrapper):
    env = wrapper.env
    return env.call('get_state') if isinstance(env, gym.vector.VectorEnv) else env.get_state()


def set_state(wrapper, state):
    env = wrapper.env
    if isinstance(env, gym.vector.VectorEnv):
        if len(state) != env.num_envs:
            raise ValueError('向量环境数量与断点不一致')
        env.set_attr('pending_state', state)
        env.call('restore_pending')
    else:
        env.set_state(state)

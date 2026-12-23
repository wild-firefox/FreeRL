"""从 PPO_reconstruct_file 运行 python -m unittest experience.trick.tests.test_vecenv。"""
from copy import deepcopy
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import torch

from config import PPO_COBFIG
from experience.benchmark.benchmark_envs import make_env_from_config
from experience.trick.PPO2 import PPO
from experience.trick.trick_config import BASE_SWITCHES
from experience.trick.components.vec_env import VectorEnv


def sample_agent(**switches):
    cfg = deepcopy(PPO_COBFIG)
    cfg.update(device_mode='cpu', seed=0, discrete=True, s_dim=1, a_dim=3,
               tricks=dict(BASE_SWITCHES, num_envs=3, **switches))
    cfg['PPO'].update(horizon=6, gamma=0.5, lam=0.5)
    agent = PPO(cfg)
    agent._init_logging = Mock()
    agent.writer = Mock()
    agent.pi = lambda states: torch.arange(3)
    agent.value = lambda states: states
    return agent


def example_env():
    # 三个环境同一时刻依次是继续、时间截断、真正终止且恰好超时。
    env = VectorEnv.__new__(VectorEnv)
    env.num_envs = 3
    env.device = torch.device('cpu')
    env.actions = gym.spaces.Discrete(3)
    end = np.array([False, False, True])
    limit = np.array([False, True, True])
    finals = np.empty(3, dtype=object)
    finals[1:] = [np.array([6.]), np.array([11.])]
    env.env = SimpleNamespace(
        reset=lambda: (np.zeros((3, 1)), {}),
        step=Mock(side_effect=[
            (np.array([[2.], [77.], [88.]]), np.ones(3), end, limit, {'final_obs': finals}),
            (np.array([[10.], [20.], [30.]]), np.ones(3), np.zeros(3, bool), np.zeros(3, bool), {}),
        ]))
    return env


class VectorTests(unittest.TestCase):
    def test_seed_streams_match_individual_envs_across_resets(self):
        # 与单环境使用相同的预设动作。检查 spawn、设种、截断末观测以及下一局起点。
        cfg = dict(PPO_COBFIG, seed=2, id='CartPole-v1', tricks={'num_envs': 2})
        with ExitStack() as stack:
            vec = VectorEnv(cfg, make_env_from_config)
            stack.callback(vec.close)
            vec.seed_once()
            states = vec.reset()
            self.assertEqual(cfg['env_seeds'], [2, 10002])
            refs = [stack.enter_context(make_env_from_config(cfg)) for _ in range(2)]
            for i, env in enumerate(refs):
                env.reset(seed=cfg['env_seeds'][i])
                np.testing.assert_array_equal(states[i].numpy(), env.reset()[0])
            finished = np.zeros(2, dtype=int)
            for _ in range(40):
                states, rewards, ends, limits, starts = vec.step(torch.tensor([0, 1]))
                next_starts = []
                for i, env in enumerate(refs):
                    obs, score, end, limit, _ = env.step(i)
                    np.testing.assert_array_equal(states[i].numpy(), obs)
                    self.assertEqual((rewards[i].item(), ends[i], limits[i]), (score, end, limit))
                    if end or limit:
                        finished[i] += 1
                        next_starts.append(env.reset()[0])
                if next_starts:
                    np.testing.assert_array_equal(starts.numpy(), np.stack(next_starts))
                else:
                    self.assertIsNone(starts)
            self.assertTrue((finished > 0).all())

    def test_gae_is_separate_per_environment_and_truncation_bootstraps_once(self):
        agent, env = sample_agent(), example_env()
        agent.train_init(env, None)
        batch = agent.explore_env(env)
        self.assertEqual((agent.step, agent.episode_num), (6, 2))
        self.assertEqual(agent.train_return, [1., 1.])
        self.assertEqual(batch['actions'].tolist(), [0, 1, 2, 0, 1, 2])
        self.assertEqual(batch['rewards'].tolist(), [[1., 4., 1.], [1., 1., 1.]])
        self.assertEqual(batch['states'].flatten().tolist(), [0., 0., 0., 2., 77., 88.])
        self.assertNotIn('old_log_probs', batch)
        adv, ret = agent.GAE(batch['rewards'], batch['states'].view(2, 3),
                             batch['masks_1'], batch['masks_2'], 0.5, 0.5,
                             last_value=agent.state.flatten())
        # 最后一行目标 = 1 + 0.5 * [10,20,30]。第一行只有第 0 个环境向后递推。
        self.assertEqual(ret.tolist(), [[3., 4., 1.], [6., 11., 16.]])
        self.assertEqual(adv.tolist(), [[3., 4., 1.], [4., -66., -72.]])

    def test_rms_preserves_episode_boundaries(self):
        agent, env = sample_agent(obs_rms=True, reward_rms=True), example_env()
        agent.train_init(env, None)
        agent.explore_env(env)
        self.assertEqual(agent.discounted_reward.tolist(), [1.5, 1., 1.])
        self.assertAlmostEqual(agent.V.reward_rms.count.item(), 6.0001)
        self.assertAlmostEqual(agent.P.obs_rms.count.item(), 11.0001)

    def test_action_scaling_and_episode_counts(self):
        env = example_env()
        env.actions = gym.spaces.Box(-2., 4., shape=(1,))
        env.step(torch.tensor([[-2.], [0.], [1.]]))
        np.testing.assert_equal(env.env.step.call_args.args[0], [[-2.], [1.], [4.]])
        agent = sample_agent()
        counts = {}
        agent.tricks['count_beta'] = 1.
        obs = np.array([1., 0.])
        self.assertEqual(agent.count_bonus(obs, counts, False), 1.)
        self.assertAlmostEqual(agent.count_bonus(obs, counts, True), 1 / np.sqrt(2))
        self.assertFalse(counts)


if __name__ == '__main__':
    unittest.main()

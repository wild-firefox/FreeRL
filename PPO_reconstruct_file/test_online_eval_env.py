"""在线环境按训练种子独立初始化，固定复评和续训环境保留各自的种子。"""
import unittest
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import torch

from PPO2_utils import evaluate_fixed_seeds, gymEnvWrapper, online_eval_env


class OnlineEvalTest(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(id='BipedalWalker-v3', seed=3, device_mode='cpu')

    def test_walker_terrain_sequence(self):
        with gym.make(self.cfg['id']) as train:
            train.reset(seed=self.cfg['seed'])
            wrapper = gymEnvWrapper(train, self.cfg)
            with online_eval_env(self.cfg) as online:
                self.assertIsNot(train.unwrapped, online.env.unwrapped)
                self.assertIsNot(train.np_random, online.env.np_random)
                # 两路以不同速度重置，按各自的回合序号仍应得到相同地形。
                terrain = []
                for _ in range(3):
                    wrapper.reset()
                    terrain.append(np.array(train.unwrapped.terrain_y))
                self.assertFalse(np.array_equal(terrain[0], terrain[1]))
                for expected in terrain:
                    online.reset()
                    np.testing.assert_array_equal(expected, online.env.unwrapped.terrain_y)

    def test_owned_environment_closes_on_failure(self):
        with gym.make('CartPole-v1') as raw:
            env = gym.wrappers.FlattenObservation(raw)
            env.close = Mock(wraps=env.close)
            factory = Mock(return_value=env)
            with self.assertRaisesRegex(RuntimeError, 'failed evaluation'):
                with online_eval_env(self.cfg, make_eval_env=factory) as wrapper:
                    self.assertIs(wrapper.env, env)
                    self.assertEqual(env.unwrapped.np_random_seed, self.cfg['seed'])
                    raise RuntimeError('failed evaluation')
            factory.assert_called_once_with(self.cfg)
            env.close.assert_called_once_with()

    def test_existing_environment_keeps_its_state(self):
        supplied = Mock()
        factory = Mock()
        with online_eval_env(self.cfg, supplied, factory) as online:
            self.assertIs(online, supplied)
        factory.assert_not_called()
        self.assertEqual(supplied.mock_calls, [])

    def test_fixed_seeds_override_training_seed(self):
        seeds = [91000, 91001]
        agent = Mock()
        def evaluate(wrapper, num_episodes):
            wrapper.reset()
            return wrapper.env.unwrapped.np_random_seed
        agent.evaluate.side_effect = evaluate
        self.assertEqual(evaluate_fixed_seeds(agent, self.cfg, seeds), seeds)

    def test_raw_observations_across_resets(self):
        # Pendulum 的角速度有有限上下界，reset 和 step 都应保留环境原值。
        cfg = dict(self.cfg, id='Pendulum-v1', discrete=False)
        with gym.make(cfg['id']) as env, gym.make(cfg['id']) as ref:
            env.reset(seed=cfg['seed'])
            ref.reset(seed=cfg['seed'])
            wrapper = gymEnvWrapper(env, cfg)
            for _ in range(3):
                state = wrapper.reset()
                np.testing.assert_array_equal(state.numpy(), ref.reset()[0])
                obs, *_ = wrapper.step(state, torch.zeros(1))
                np.testing.assert_array_equal(obs.numpy(), ref.step(np.zeros(1, dtype=np.float32))[0])


if __name__ == '__main__':
    unittest.main()

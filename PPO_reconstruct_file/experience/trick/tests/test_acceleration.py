"""固定种子，检查加速开关是否改变 Trick 的统计量、学习率、探索和 CNN。"""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from config import PPO_COBFIG
from experience.speed.adaptive_ppo import PPOAcceleration
from experience.trick.PPO2 import PPO
from experience.trick.trick_config import ADAPTIVE_KL, BASE_SWITCHES
from PPO2_utils import gymEnvWrapper, training_env
import gymnasium as gym
import torch


class TrickAccelerationTest(unittest.TestCase):
    def run_updates(self, use_speed):
        cfg = deepcopy(PPO_COBFIG)
        # 缩短回合以反复触发截断，降低目标 KL 以确保触发调节。
        cfg.update(id='Pendulum-v1', seed=0, device_mode='cpu', num_envs=1, use_speed=use_speed,
                   tricks=dict(BASE_SWITCHES, obs_rms=True, reward_rms=True,
                               adaptive_kl=dict(ADAPTIVE_KL, target=1e-12)))
        cfg['PPO'].update(horizon=32, mini_batch_size=16, K_epochs=2)

        def short_env(settings):
            return gym.make(settings['id'], max_episode_steps=8)

        with training_env(cfg, short_env) as wrapper, short_env(cfg) as evaluation, redirect_stdout(StringIO()):
            evaluation.reset(seed=0)
            agent = PPO(cfg)
            self.assertIsInstance(agent.speed, PPOAcceleration)
            self.assertEqual(agent.speed.enabled, use_speed)
            agent.writer, agent._init_logging = Mock(), Mock()
            agent.train_env = wrapper
            agent.train_init(wrapper, None)
            batches = []
            for _ in range(2):
                batch = agent.explore_env(wrapper)
                batches.append(batch)
                with torch.no_grad():
                    last = agent.value(agent.state.unsqueeze(0)).squeeze()
                agent.PPO_learn(batch, last)
                agent.memory.clear()

            self.assertEqual(agent.episode_num, 8)
            self.assertLess(agent.optim.param_groups[0]['lr'], cfg['PPO']['p_lr'])
            self.assertEqual(agent.optim.param_groups[1]['lr'], cfg['PPO']['v_lr'])
            score = agent.evaluate(gymEnvWrapper(evaluation, cfg), num_episodes=1)
            # 训练 64 步、初始 1 次及 8 次 reset，评估不增加计数。
            self.assertAlmostEqual(agent.P.obs_rms.count.item(), 73.0001)
            self.assertAlmostEqual(agent.V.reward_rms.count.item(), 64.0001)
            if use_speed:
                self.assertEqual(agent.speed.last_rollout_optimizations,
                                 dict(backbone=True, sample=True, env_action=True))
            return (batches, score, agent.P_model.state_dict(), agent.optim.state_dict()['state'],
                    agent.optim.param_groups[0]['lr'], torch.get_rng_state())

    def test_normalization_and_adaptive_kl(self):
        torch.testing.assert_close(self.run_updates(False), self.run_updates(True), rtol=0, atol=0)

    def test_count_global_restored_across_speed_switch(self):
        cfg = deepcopy(PPO_COBFIG)
        cfg.update(id='CartPole-v1', seed=1, device_mode='cpu', use_speed=True, num_envs=1,
                   tricks=dict(BASE_SWITCHES, count_beta=0.05, count_global=True))
        cfg['PPO']['horizon'] = 32
        with training_env(cfg) as wrapper, TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            agent = PPO(cfg)
            agent.writer, agent._init_logging = Mock(), Mock()
            agent.train_init(wrapper, None)
            agent.explore_env(wrapper)
            self.assertEqual(sum(agent.visit_count.values()), 32)
            path = Path(tmp) / 'count.pth'
            agent.save_model(path=path)
            resumed = PPO(dict(cfg, use_speed=False))
            resumed.load_model(path, resume_training=True)
            self.assertEqual(resumed.visit_count, agent.visit_count)
            self.assertFalse(resumed.optim.param_groups[0]['fused'])

    def test_seaquest_preserves_encoder_and_sampling(self):
        cfg = deepcopy(PPO_COBFIG)
        cfg.update(id='ALE/Seaquest-v5', device_mode='cpu', discrete=True, a_dim=18, use_speed=True,
                   seaquest_frame_size=84, s_dim=4 * 84 * 84, tricks=dict(BASE_SWITCHES, cnn=True))
        agent = PPO(cfg)
        obs = torch.rand(1, cfg['s_dim'])
        start = torch.get_rng_state()
        expected = agent.pi(obs)
        end = torch.get_rng_state()
        torch.set_rng_state(start)
        hook = Mock(return_value=None)
        with agent.P.encoder.register_forward_hook(hook), agent.speed.inference():
            action = agent.pi(obs)
            self.assertFalse(agent.speed.optimizations['backbone'])
            self.assertTrue(agent.speed.optimizations['sample'])
        hook.assert_called_once()
        self.assertTrue(torch.equal(action, expected))
        self.assertTrue(torch.equal(torch.get_rng_state(), end))
        self.assertIsNone(agent.P_model.rollout_sampler)


if __name__ == '__main__':
    unittest.main()

"""验证 PPO 单一算法入口、分布切换、CPU 推理优化与逐项回退。"""
from copy import deepcopy
from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import random

from config import PPO_COBFIG, TRAIN_WORKERS
from PPO2 import PPO
from PPO2_utils import VectorEnv, gymEnvWrapper, training_env
from experience.speed.adaptive_ppo import PPOAcceleration, SingleMaskMemory
import numpy as np
import gymnasium as gym
import torch


def agents(discrete, size):
    config = deepcopy(PPO_COBFIG)
    # 单环境断言使用单条观测，独立于用户在 config.py 中选择的采样环境数。
    config.update(discrete=discrete, a_dim=size, s_dim=4, device_mode='cpu', seed=7, num_envs=1)
    return PPO(dict(deepcopy(config), use_speed=False)), PPO(dict(config, use_speed=True))


class SpeedTests(unittest.TestCase):
    def test_plain_rollout_and_old_policy_forward(self):
        from experience.trick.PPO2 import PPO as TrickPPO
        from experience.multi_ppo.PPO2 import PPO as MultiPPO
        from experience.trick.trick_config import BASE_SWITCHES
        for cls in (PPO, TrickPPO, MultiPPO):
            for env_id in ("CartPole-v1", "Pendulum-v1"):
                for speed in (False, True):
                    with self.subTest(cls=cls.__module__, env=env_id, speed=speed):
                        cfg = deepcopy(PPO_COBFIG)
                        cfg.update(id=env_id, device_mode='cpu', use_speed=speed, num_envs=1,
                                   seed=0, tricks=dict(BASE_SWITCHES), multi={"group": "A"})
                        cfg["PPO"].update(horizon=12, K_epochs=2, mini_batch_size=6)
                        with training_env(cfg) as env, redirect_stdout(StringIO()):
                            agent = cls(cfg)
                            agent.writer, agent._init_logging = Mock(), Mock()
                            agent.train_init(env, None)
                            batch = agent.explore_env(env)
                            mask_fields = ("mask",) if speed else ("mask_1", "mask_2")
                            self.assertEqual(agent.memory.Trajectory._fields, ("state", "action", "reward") + mask_fields)
                            self.assertTrue(torch.equal(batch["masks_1"], batch["masks_2"]))
                            self.assertEqual(batch["masks_1"].data_ptr() == batch["masks_2"].data_ptr(), speed)
                            self.assertEqual(set(batch), {"states", "actions", "rewards", "masks_1", "masks_2"})
                            # 首次梯度更新前整批调用一次。后续 2 轮各有 2 个小批，不重复计算旧概率。
                            with patch.object(agent, "pi", wraps=agent.pi) as policy:
                                agent.PPO_learn(batch, torch.tensor(0.))
                            self.assertEqual([call.args[0].shape[0] for call in policy.call_args_list],
                                             [12, 6, 6, 6, 6])

    def test_single_mask_requires_shared_boundary(self):
        memory = SingleMaskMemory()
        # 未做截断补偿时两个掩码不同，不能把它们静默合并。
        with self.assertRaises(ValueError):
            memory.push(torch.zeros(2), torch.zeros(1), torch.ones(()), torch.ones(()), torch.zeros(()))
        self.assertEqual(len(memory), 0)
        # 原 GAE 仍能接受两个独立掩码。截断时保留下一状态估值，切断优势递推。
        for agent in agents(False, 1):
            adv, _ = agent.GAE(torch.tensor([1., 7.]), torch.tensor([2., 6.]),
                               torch.ones(2), torch.tensor([0., 1.]), 0.5, 0.5, torch.tensor(0.))
            torch.testing.assert_close(adv, torch.tensor([2., 1.]))

    def test_trick_supplied_denominator_with_and_without_kl(self):
        from experience.trick.PPO2 import PPO as TrickPPO
        from experience.trick.trick_config import BASE_SWITCHES
        for track in (False, True):
            cfg = deepcopy(PPO_COBFIG)
            cfg.update(discrete=True, a_dim=2, s_dim=4, device_mode='cpu', num_envs=1,
                       diagnostics=track, tricks=dict(BASE_SWITCHES))
            cfg["PPO"].update(K_epochs=1, mini_batch_size=4)
            agent = TrickPPO(cfg)
            agent.track_update = Mock()
            states, actions = torch.zeros(4, 4), torch.ones(4, 1, dtype=torch.long)
            dist = agent.pi(states, return_dist=True)
            # 人为改变分母。首批 log ratio 必须是 0.25，不能被重算值替换为零。
            saved = (dist.log_prob(actions[:, 0]) - 0.25).detach().requires_grad_()
            batch = dict(states=states, actions=actions, rewards=torch.ones(4), masks_2=torch.ones(4),
                         old_log_probs=saved)
            with self.assertRaises(ValueError):
                agent.PPO_learn(dict(batch, old_log_probs=torch.zeros(4, 2)))
            with patch.object(agent, "pi", wraps=agent.pi) as calls, patch("torch.exp", wraps=torch.exp) as exp:
                agent.PPO_learn(batch, torch.tensor(0.))
            self.assertEqual(calls.call_count, 1 + int(track))
            torch.testing.assert_close(exp.call_args.args[0], torch.full((4, 1), 0.25))
            self.assertIsNone(saved.grad)
            if track:
                old_log_probs = agent.track_update.call_args.args[3]
                self.assertFalse(old_log_probs.requires_grad)
                torch.testing.assert_close(old_log_probs, saved.detach()[:, None])

    @torch.inference_mode()
    def test_samples_and_rng(self):
        for discrete, size in [(True, 2), (True, 18), (False, 1), (False, 4), (False, 17)]:
            with self.subTest(discrete=discrete, size=size):
                base, auto = agents(discrete, size)
                states = torch.randn(128, 4)
                if not discrete:
                    # 检验非单位标准差，每个动作维度使用不同参数。
                    base.P.log_std.copy_(torch.linspace(-1.5, 0.5, size))
                auto.P.load_state_dict(base.P.state_dict())
                for deterministic in (False, True):
                    rng = torch.get_rng_state()
                    expected = [base.pi(s[None], return_mean=deterministic).reshape(-1) for s in states]
                    after = torch.get_rng_state()
                    torch.set_rng_state(rng)
                    with auto.speed.inference():
                        actual = [auto.pi(s[None], return_mean=deterministic).reshape(-1) for s in states]
                    self.assertTrue(torch.equal(after, torch.get_rng_state()))
                    self.assertTrue(torch.equal(torch.stack(expected), torch.stack(actual)))
                    self.assertTrue(auto.speed.optimizations['backbone'])
                    self.assertTrue(auto.speed.optimizations['sample'])

    def test_ppo_update(self):
        for discrete, size in [(True, 4), (False, 4)]:
            for entropy in (0., 0.01):
                with self.subTest(discrete=discrete, entropy=entropy):
                    base, fast = agents(discrete, size)
                    # 末小批不足 256，GAE 中途切断，最后一条需要 bootstrap。
                    n = 273
                    states = torch.randn(n, 4)
                    mask = torch.ones(n)
                    mask[70] = 0
                    batch = dict(states=states, actions=base.pi(states), rewards=torch.randn(n),
                                 masks_1=mask, masks_2=mask)
                    rng = torch.get_rng_state()
                    for agent in (base, fast):
                        agent.config['PPO']['ent_weight'] = entropy
                        torch.set_rng_state(rng)
                        agent.PPO_learn(batch, torch.tensor(0.5))
                    for p, q in zip(base.P_model.parameters(), fast.P_model.parameters(), strict=True):
                        self.assertTrue(torch.equal(p, q))
                        for key in ('step', 'exp_avg', 'exp_avg_sq'):
                            self.assertTrue(torch.equal(base.optim.state[p][key], fast.optim.state[q][key]))

    def test_gae_and_mc(self):
        base, fast = agents(False, 1)
        # 第 2 步为回合边界，第 3 步是新回合，需使用批末估值。
        rewards = torch.tensor([1., 3., 5.])
        values = torch.tensor([1., 2., 3.])
        mask = torch.tensor([1., 0., 1.])
        for agent in (base, fast):
            for mc in (False, True):
                adv, target = agent.GAE(rewards, values, mask, mask, 0.5, 0.5, torch.tensor(4.), MC=mc)
                self.assertTrue(torch.equal(adv, torch.tensor([1.25, 1., 4.])))
                expected = torch.tensor([2.5, 3., 5.]) if mc else torch.tensor([2.25, 3., 7.])
                self.assertTrue(torch.equal(target, expected))
        self.assertTrue(torch.equal(rewards, torch.tensor([1., 3., 5.])))

    def test_distribution_switch(self):
        # 同一推理上下文中切换分布，不能复用上一次绑定的高斯抽样器。
        _, agent = agents(False, 2)
        x = torch.ones(1, 4)
        with agent.speed.inference():
            agent.pi(x)
            self.assertTrue(agent.speed.optimizations['sample'])
            normal_spec = agent.P_model.distribution_spec
            agent.P_model.distribution_spec = lambda s: (torch.distributions.Laplace, normal_spec(s)[1])
            dist = agent.pi(x, return_dist=True)
            self.assertIs(type(dist), torch.distributions.Laplace)
            rng = torch.get_rng_state()
            expected = dist.sample()
            after = torch.get_rng_state()
            torch.set_rng_state(rng)
            actual = agent.pi(x)
            self.assertFalse(agent.speed.optimizations['sample'])
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(after, torch.get_rng_state()))
            self.assertTrue(torch.equal(agent.pi(x, return_mean=True), dist.mean))
            agent.P_model.distribution_spec = normal_spec
            agent.pi(x)
            self.assertTrue(agent.speed.optimizations['sample'])

    def test_joint_log_prob_keeps_batch_axis(self):
        _, agent = agents(False, 2)
        states = torch.randn(7, 4)
        normal = agent.pi(states, return_dist=True)
        joint = torch.distributions.Independent(normal, 1)
        actions = joint.sample()
        for dist in (normal, joint):
            actual = agent.action_log_prob(dist, actions)
            self.assertEqual(actual.shape, (7, 1))
            self.assertTrue(torch.equal(actual[:, 0], joint.log_prob(actions)))

    def test_categorical_probs_and_subclass(self):
        _, agent = agents(True, 3)
        class OnlyLast(torch.distributions.Categorical):
            def sample(self, sample_shape=torch.Size()):
                return torch.tensor([2])
        with agent.speed.inference():
            x = torch.ones(1, 4)
            for cls, result in [(torch.distributions.Categorical, 1), (OnlyLast, 2)]:
                agent.P_model.distribution_spec = lambda s: (cls, {'probs': torch.tensor([[0., 1., 0.]])})
                self.assertEqual(agent.pi(x).item(), result)
                self.assertFalse(agent.speed.optimizations['sample'])
            agent.P_model.distribution_spec = lambda s: (OnlyLast, {'logits': torch.zeros(1, 3)})
            self.assertEqual(agent.pi(x).item(), 2)
            self.assertFalse(agent.speed.optimizations['sample'])

    def test_shared_actor_and_wrapper(self):
        """缩放第三维观测，只在 Actor 里做。环境奖励改动只在 wrapper.step 里做。"""
        class Wrapper(gymEnvWrapper):
            steps = 0

            def step(self, state, action):
                self.steps += 1
                obs, reward, done, info = super().step(state, action)
                return obs, reward + 0.25, done, info

        def run(use_speed, folder):
            cfg = deepcopy(PPO_COBFIG)
            cfg.update(id='Pendulum-v1', seed=0, discrete=False, a_dim=1, s_dim=3,
                       device_mode='cpu', num_envs=1, use_speed=use_speed, log_dir=str(folder / str(use_speed)))
            cfg['PPO'].update(horizon=32, mini_batch_size=16, K_epochs=2, activation='Tanh')
            agent = PPO(cfg)
            original = agent.P.forward
            scale = torch.tensor([1., 1., 8.])
            calls = []

            def scaled(obs):
                calls.append(obs.shape[0])
                return original(obs / scale)

            agent.P.forward = scaled
            with gym.make(cfg['id'], max_episode_steps=8) as env:
                env.reset(seed=0)
                wrapper = Wrapper(env, cfg)
                agent.train_init(wrapper, None)
                with closing(agent.writer):
                    batch = agent.explore_env(wrapper)
                    self.assertEqual(calls, [1] * 32)
                    self.assertEqual(wrapper.steps, 32)
                    self.assertEqual(batch['masks_2'].sum().item(), 28)
                    self.assertIsNone(agent.P.rollout_std_cache)
                    agent.PPO_learn(batch)
                    self.assertEqual(calls[32:], [32, 16, 16, 16, 16])  # 先整批算一次旧概率
                    calls.clear()
                    score = agent.evaluate(wrapper, num_episodes=1)
                    self.assertEqual(calls, [1] * 8)
                    self.assertEqual(wrapper.steps, 40)
                    return batch, agent.P_model.state_dict(), score

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            original = run(False, Path(tmp))
            result = run(True, Path(tmp))
            for before, after in zip(original[:2], result[:2]):
                for key in before:
                    self.assertTrue(torch.equal(before[key], after[key]), key)
            self.assertEqual(original[2], result[2])

    def test_std_cache_lifetime(self):
        _, agent = agents(False, 2)
        x = torch.zeros(1, 4)
        with self.assertRaisesRegex(RuntimeError, 'stop'):
            with agent.speed.inference():
                std = agent.P(x)[1]
                self.assertIs(std, agent.P(x)[1])
                raise RuntimeError('stop')
        self.assertIsNone(agent.P.rollout_std_cache)
        self.assertTrue(agent.P(x)[1].requires_grad)
        with torch.no_grad():
            agent.P.log_std.add_(0.1)
        with agent.speed.inference():
            self.assertFalse(torch.equal(std, agent.P(x)[1]))


class AdaptiveTests(unittest.TestCase):
    def test_layernorm_tanh_and_live_weights(self):
        cfg = deepcopy(PPO_COBFIG)
        cfg.update(s_dim=3, a_dim=1, device_mode='cpu', num_envs=1, discrete=False, squash_gaussian_action=False)
        cfg['PPO'].update(policy_mlp_dim=64, activation='Tanh', layernorm=True)
        agent = PPO(dict(cfg, use_speed=True))
        self.assertIsInstance(agent.speed, PPOAcceleration)
        state = torch.tensor([[0.5, -1., 0.4]])
        previous = None
        for _ in range(2):
            with torch.no_grad():
                dist = agent.pi(state, return_dist=True)
            with agent.speed.inference():
                self.assertTrue(agent.speed.optimizations['backbone'])
                current = agent.pi(state, return_dist=True)
                self.assertTrue(torch.equal(dist.mean, current.mean))
                self.assertTrue(torch.equal(dist.stddev, current.stddev))
                if previous is not None:
                    self.assertFalse(torch.equal(previous, current.mean))
                previous = current.mean
            with torch.no_grad():
                agent.P.backbone[-1].bias.add_(0.2)
                agent.P.log_std.add_(0.2)

    def test_unrecognized_layer_and_hook(self):
        _, agent = agents(True, 2)
        with agent.speed.inference():
            self.assertTrue(agent.speed.optimizations['backbone'])
        seen = []
        handle = agent.P.backbone[0].register_forward_hook(lambda *args: seen.append(True))
        with agent.speed.inference():
            self.assertFalse(agent.speed.optimizations['backbone'])
            agent.pi(torch.ones(1, 4))
            self.assertTrue(agent.speed.optimizations['sample'])
        self.assertEqual(seen, [True])
        handle.remove()
        agent.P.backbone[0].act = torch.nn.SiLU()
        with agent.speed.inference():
            self.assertFalse(agent.speed.optimizations['backbone'])
            self.assertTrue(agent.speed.optimizations['sample'])
        agent.P.backbone[0].act = torch.nn.ReLU()
        agent.P.backbone[0].dropout = torch.nn.Dropout(0.3)
        with agent.speed.inference():
            self.assertFalse(agent.speed.optimizations['backbone'])

    def test_bad_sampler_falls_back_without_random_drift(self):
        base, agent = agents(False, 1)
        state = torch.zeros(1, 4)
        before = torch.get_rng_state()
        py_state, np_state = random.getstate(), np.random.get_state()
        def broken(mean, std):
            result = torch.normal(mean, std)
            random.random()
            np.random.rand()
            torch.rand(1)  # 动作完全相同，但随机数顺序不同，也必须拒用。
            return result
        with patch('experience.speed.adaptive_ppo.sample_continuous', broken):
            with self.assertWarnsRegex(RuntimeWarning, '动作采样'):
                with agent.speed.inference():
                    self.assertTrue(agent.speed.optimizations['backbone'])
                    self.assertTrue(torch.equal(before, torch.get_rng_state()))
                    action = agent.pi(state)
                    after = torch.get_rng_state()
                    self.assertFalse(agent.speed.optimizations['sample'])
                    self.assertEqual(py_state, random.getstate())
                    np.testing.assert_equal(np_state, np.random.get_state())
        torch.set_rng_state(before)
        self.assertTrue(torch.equal(action, base.pi(state)))
        self.assertTrue(torch.equal(after, torch.get_rng_state()))

    def test_action_bounds_and_cleanup(self):
        _, agent = agents(False, 1)
        with gym.make('Pendulum-v1') as env:
            wrapper = gymEnvWrapper(env, agent.config)
            rng = deepcopy(env.unwrapped.np_random.bit_generator.state)
            for high in (2., 5.):
                env.action_space.high[:] = high
                with self.assertRaisesRegex(RuntimeError, 'abort'):
                    with agent.speed.inference(wrapper):
                        self.assertTrue(all(agent.speed.optimizations.values()))
                        self.assertEqual(wrapper.rollout_action(torch.tensor([2.])).item(), high)
                        raise RuntimeError('abort')
                self.assertIsNone(wrapper.rollout_action)
                self.assertIsNone(agent.P.rollout_backbone)
                self.assertIsNone(agent.P.rollout_std_cache)
                self.assertIsNone(agent.P_model.rollout_sampler)
                self.assertEqual(rng, env.unwrapped.np_random.bit_generator.state)

    def test_bad_backbone_and_bad_converter(self):
        _, agent = agents(False, 1)
        with gym.make('Pendulum-v1') as env:
            wrapper = gymEnvWrapper(env, agent.config)
            with patch('experience.speed.adaptive_ppo.make_backbone', return_value=lambda s: torch.ones(1, 1)):
                with self.assertWarnsRegex(RuntimeWarning, '网络主干'):
                    with agent.speed.inference(wrapper):
                        self.assertFalse(agent.speed.optimizations['backbone'])
                        self.assertTrue(agent.speed.optimizations['env_action'])
                        agent.pi(torch.ones(1, 4))
                        self.assertTrue(agent.speed.optimizations['sample'])
            _, agent = agents(False, 1)
            with patch('experience.speed.adaptive_ppo.make_action', return_value=lambda a: a.numpy()):
                with self.assertWarnsRegex(RuntimeWarning, '环境动作'):
                    with agent.speed.inference(wrapper):
                        self.assertIsNone(wrapper.rollout_action)
                        self.assertTrue(agent.speed.optimizations['backbone'])
                        agent.pi(torch.ones(1, 4))
                        self.assertTrue(agent.speed.optimizations['sample'])


class EntryPointTests(unittest.TestCase):
    def test_main_config_and_cli_overrides(self):
        import train_p4
        import train_ppo_trpo
        import train_trgppo
        from experience.benchmark import train_benchmark
        from experience.benchmark.benchmark_config import BENCHMARK_WORKERS
        from train_batch import resolve_agent_class

        # 在内存中修改默认值，验证每个入口都读取主配置，命令行覆盖不影响下一次启动。
        with patch.dict(PPO_COBFIG, num_envs=4, use_speed=False, device_mode='cpu'):
            for flags, expected_speed, count, device in (
                (['--use-speed', '--num-envs', '2', '--device-mode', 'hybrid'], True, 2, 'hybrid'),
                ([], False, 4, 'cpu'),
            ):
                for entry in (train_p4, train_ppo_trpo, train_trgppo, train_benchmark):
                    mode = ['--by-iteration'] if entry in (train_ppo_trpo, train_trgppo) else []
                    with self.subTest(entry=entry.__name__, flags=flags), patch.object(entry, 'run_batch') as run:
                        with patch('sys.argv', [entry.__name__, *mode, *flags]):
                            entry.main()
                        launch, modules, _, _, workers = run.call_args.args
                        self.assertIs(resolve_agent_class(modules['PPO']), PPO)
                        self.assertIs(launch.keywords['use_speed'], expected_speed)
                        self.assertEqual(launch.keywords['device_mode'], device)
                        expected_workers = BENCHMARK_WORKERS if entry is train_benchmark else TRAIN_WORKERS
                        self.assertEqual((launch.keywords['num_envs'], workers), (count, expected_workers))
                        if 'TRPO' in modules:
                            self.assertEqual(modules['TRPO'], 'PPO2_trpo')
                        if 'TRGPPO' in modules:
                            self.assertEqual(modules['TRGPPO'], 'PPO2_trgppo')
                for speed_logs in (False, True):
                    with patch('sys.argv', ['single', *flags]), patch.object(train_ppo_trpo, 'train_one') as run:
                        with redirect_stdout(StringIO()):
                            train_ppo_trpo.run_single_ppo('test', speed_logs=speed_logs)
                        self.assertIs(run.call_args.kwargs['agent_class'], PPO)
                        self.assertIs(run.call_args.kwargs['base_config']['use_speed'], expected_speed)
                        self.assertEqual(run.call_args.kwargs['base_config']['device_mode'], device)
                        self.assertEqual(run.call_args.kwargs['num_envs'], count)
            self.assertEqual((PPO_COBFIG['num_envs'], PPO_COBFIG['use_speed']), (4, False))

    def test_benchmark_workers_override_is_local(self):
        from experience.benchmark import train_benchmark
        from experience.benchmark.benchmark_config import BENCHMARK_WORKERS

        with patch.object(train_benchmark, 'run_batch') as run:
            for flags, workers in ((['--workers', '1'], 1), ([], BENCHMARK_WORKERS)):
                with patch('sys.argv', ['train_benchmark.py', *flags]):
                    train_benchmark.main()
                self.assertEqual(run.call_args.args[4], workers)

    def test_non_ppo_jobs_keep_their_single_environment(self):
        from train_ppo_trpo import train_one

        for algo in ('TRPO_minibatch', 'TRGPPO'):
            with self.subTest(algo=algo), tempfile.TemporaryDirectory() as root:
                create = Mock()
                with redirect_stdout(StringIO()):
                    train_one('CartPole-v1', algo, 5, num_iterations=1, agent_class=create,
                              base_config=dict(PPO_COBFIG, num_envs=8, use_speed=True), num_envs=8, log_root=root)
                cfg = create.call_args.args[0]
                self.assertEqual((cfg['num_envs'], cfg['use_speed'], cfg['env_seeds']), (1, False, [5]))
                self.assertIsInstance(create.return_value.train.call_args.args[0], gymEnvWrapper)

    def test_episode_budget_rejects_vector_ppo_before_launching_workers(self):
        import train_ppo_trpo

        with patch.object(train_ppo_trpo, 'run_batch') as run, redirect_stderr(StringIO()) as err:
            with patch('sys.argv', ['train_ppo_trpo.py', '--algo', 'PPO', '--num-envs', '8']):
                with self.assertRaises(SystemExit):
                    train_ppo_trpo.main()
            self.assertIn('--by-iteration', err.getvalue())
            run.assert_not_called()

    @patch.dict(PPO_COBFIG, num_envs=1, use_speed=True)
    def test_benchmark_dispatches_the_requested_speed(self):
        from experience.benchmark import train_benchmark
        from train_batch import _train_job

        for flags, expected_speed, count in (([], True, 1), (['--baseline'], False, 1),
                                           (['--num-envs', '8'], True, 8),
                                           (['--num-envs', '8', '--no-use-speed'], False, 8)):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as folder:
                with patch('sys.argv', ['train_benchmark.py', *flags]), patch.object(train_benchmark, 'run_batch') as run:
                    train_benchmark.main()
                launcher, modules, budgets = run.call_args.args[:3]
                self.assertEqual(launcher.keywords['num_envs'], count)
                # 让真实调度器解析模块和类名，仅跳过耗时的环境训练。
                train = Mock()
                _train_job(train, (next(iter(budgets)), 0, 'PPO'), modules['PPO'],
                           2, True, folder, Path(folder) / 'job.log')
                self.assertIs(train.call_args.kwargs['agent_class'], PPO)
                self.assertIs(launcher.keywords['use_speed'], expected_speed)


class VectorSpeedTests(unittest.TestCase):
    def test_rollout_and_gae_keep_trajectories_separate(self):
        # 同一步中，三个环境分别继续、超时、真终止且超时。价值函数取 V(s) = s。
        cfg = deepcopy(PPO_COBFIG)
        cfg.update(discrete=True, s_dim=1, a_dim=3, device_mode='cpu', num_envs=3)
        cfg['PPO'].update(horizon=6, gamma=0.5, lam=0.5)
        for use_speed in (False, True):
            with self.subTest(use_speed=use_speed):
                env = Mock(num_envs=3)
                env.reset.return_value = torch.zeros(3, 1)
                env.step.side_effect = [
                    (torch.tensor([[2.], [6.], [11.]]), torch.ones(3),
                     np.array([False, False, True]), np.array([False, True, True]),
                     torch.tensor([[77.], [88.]])),
                    (torch.tensor([[10.], [20.], [30.]]), torch.ones(3),
                     np.zeros(3, bool), np.zeros(3, bool), None),
                ]
                agent = PPO(dict(deepcopy(cfg), use_speed=use_speed))
                agent._init_logging = Mock()
                agent.writer = Mock()
                agent.pi = lambda states: torch.arange(3)
                agent.value = lambda states: states
                agent.train_init(env, None)
                batch = agent.explore_env(env)
                self.assertEqual((agent.step, agent.episode_num), (6, 2))
                self.assertEqual(agent.train_return, [1., 1.])
                self.assertEqual(batch['states'].flatten().tolist(), [0., 0., 0., 2., 77., 88.])
                self.assertEqual(batch['masks_1'].data_ptr() == batch['masks_2'].data_ptr(), use_speed)
                self.assertNotIn('old_log_probs', batch)
                self.assertEqual(batch['rewards'].tolist(), [[1., 4., 1.], [1., 1., 1.]])
                # 只补 γV(6)，不能补 V(77)，第 3 列的真终止不补价值。
                adv, ret = agent.GAE(batch['rewards'], batch['states'].view(2, 3),
                                     batch['masks_1'], batch['masks_2'], 0.5, 0.5,
                                     last_value=agent.state.flatten())
                self.assertEqual(ret.tolist(), [[3., 4., 1.], [6., 11., 16.]])
                self.assertEqual(adv.tolist(), [[3., 4., 1.], [4., -66., -72.]])

    def test_batched_policy_matches_ppo_and_restores_single_env_actions(self):
        for discrete, size in ((True, 7), (False, 17)):
            with self.subTest(discrete=discrete):
                base, fast = agents(discrete, size)
                fast.config['num_envs'] = 8
                space = gym.spaces.Discrete(size) if discrete else gym.spaces.Box(-2., 2., (size,))
                vec = VectorEnv.__new__(VectorEnv)
                vec.actions, vec.num_envs = space, 8
                single = gymEnvWrapper(Mock(action_space=space), fast.config)
                states = torch.randn(8, 4)
                before = torch.get_rng_state()
                expected = base.pi(states)
                after = torch.get_rng_state()
                torch.set_rng_state(before)
                with fast.speed.inference(vec):
                    actual = fast.pi(states)
                    self.assertEqual(fast.speed.optimizations, dict(backbone=True, env_action=True, sample=True))
                    self.assertTrue(torch.equal(actual, expected))
                    np.testing.assert_array_equal(vec.rollout_action(actual), vec.to_env_action(expected))
                self.assertIsNone(vec.rollout_action)
                self.assertTrue(torch.equal(after, torch.get_rng_state()))
                with fast.speed.inference(single):
                    action = actual[0].reshape(-1)
                    np.testing.assert_array_equal(single.rollout_action(action), single.to_env_action(action))
                    if discrete:
                        self.assertIsInstance(single.rollout_action(action), int)
                self.assertIsNone(single.rollout_action)

    def test_invalid_rollout_budget(self):
        agent, _ = agents(True, 2)
        agent.config['num_envs'] = 3
        with self.assertRaisesRegex(ValueError, 'horizon'):
            agent.train_init(Mock(num_envs=3), None)
        agent.config['num_envs'] = 8
        with self.assertRaisesRegex(ValueError, 'num_envs'):
            agent.train_init(Mock(num_envs=2), None)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
